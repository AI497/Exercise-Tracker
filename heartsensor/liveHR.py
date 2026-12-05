"""
Live heart rate stuff

Called in app.py

Loop:
- saves new raw readings to recordings/live_<time>.csv
- gets heart rate from the last 10s
- logs to hr_logs/live_<time>_hr.csv with clock time and newest index
- sends it to app.py over UDP: {"clock": ..., "hr": 87.2 or null, "status": ...}

status: searching, no_data, no_finger, unclear, live

Will attempt reconnecting but hasn't worked yet
"""

import asyncio
import csv
import datetime
import json
import os
import signal
import socket
import time

import numpy as np
from bleak import BleakClient, BleakScanner
from bleak.exc import BleakError

import analyze_nk as nka


# Settings

DEVICE_NAME = "ESP32-PulseRaw"  # has to match pulse_raw_ble.ino
DATA_UUID = "8f1d0102-6b2a-4c3e-9d3a-2f5b8c7e1a01"

SAMPLE_RATE = nka.SAMPLE_RATE

WINDOW_SECONDS = 10  # heart rate uses this much recent data
EDGE_SECONDS = 1  # skip beats near the window edges, filter is off there
MIN_GAPS = 3  # need at least this many clean beat gaps, otherwise "--"
NO_FINGER_IR = 50000  # IR under this = no finger
UDP_PORT = 5005  # app.py listens here. None = don't send

# Beat checks. Same numbers as analyze_nk, copied so they can be tuned separately.
QUALITY_THRESHOLD = 0.8  # beat shape vs average beat, 0-1
BEAT_SIZE_RANGE = (0.5, 2.0)  # beat height vs typical height
GAP_TOLERANCE = 0.15  # drop gaps more than 15% off the typical gap
MIN_HR, MAX_HR = 40, 180  # bpm


# Receiving

def parse_line(text):
    """'index,red,ir' -> (index, red, ir). None if it's not a reading."""
    parts = text.strip().split(",")
    if len(parts) != 3:
        return None
    try:
        return tuple(int(p) for p in parts)
    except ValueError:
        return None


class Receiver:
    """Keeps every reading. bleak calls on_data for each packet."""

    def __init__(self):
        self.rows = []  # (index, red, ir, clock)
        self.offset = 0  # keeps the index going up if the ESP32 restarts
        self.status = None  # last "#" status line from the ESP32

    def on_data(self, _sender, data):
        now = time.time()

        # Last piece is empty or a cut-off line. Drop it.
        readings = []
        for line in data.decode("ascii", errors="replace").split("\n")[:-1]:
            if line.startswith("#"):
                status = line[1:].strip()
                if status.split(", up")[0] != (self.status or "").split(", up")[0]:
                    print(f"ESP32 status: {status}")
                self.status = status
                continue
            reading = parse_line(line)
            if reading:
                readings.append(reading)

        for i, (index, red, ir) in enumerate(readings):
            clock = now - (len(readings) - 1 - i) / SAMPLE_RATE  # newest one arrived now

            if self.rows and index + self.offset <= self.rows[-1][0]:
                # Index went backwards, so the ESP32 restarted.
                # Skip ahead by the time that passed so it shows as a gap.
                last_index, _, _, last_clock = self.rows[-1]
                self.offset = last_index + 1 + round((clock - last_clock) * SAMPLE_RATE) - index
                print("ESP32 restarted")

            self.rows.append((index + self.offset, red, ir, clock))


# Heart rate

def live_heart_rate(rows):
    """bpm from the last WINDOW_SECONDS. None if the signal isn't clean enough."""
    needed = WINDOW_SECONDS * SAMPLE_RATE
    newest = rows[-1][0]
    window = [r for r in rows[-2 * needed:] if r[0] > newest - needed]
    if len(window) < 0.8 * needed:
        return None  # not enough data yet, or a big gap

    index = np.array([r[0] for r in window])
    ir = np.array([r[2] for r in window], dtype=float)
    if np.median(ir) < NO_FINGER_IR:
        return None

    every_index = np.arange(index[0], index[-1] + 1)
    ir = np.interp(every_index, index, ir)  # fill lost readings
    t = (every_index - every_index[0]) / SAMPLE_RATE

    try:
        pulse = nka.clean_signal(ir)
        beats = nka.detect_beats(pulse)
        if len(beats) < MIN_GAPS + 1:
            return None
        quality = nka.signal_quality(pulse, beats)
    except Exception:
        return None  # NeuroKit chokes on junk (movement, no sensor)

    # Good beat = away from the edges, normal shape, normal size
    beat_t = t[beats]
    good = (beat_t >= EDGE_SECONDS) & (beat_t <= t[-1] - EDGE_SECONDS) & (quality[beats] >= QUALITY_THRESHOLD)
    if good.sum() < MIN_GAPS + 1:
        return None
    heights = pulse[beats]
    typical_height = np.median(heights[good])
    good &= (heights >= BEAT_SIZE_RANGE[0] * typical_height) & (heights <= BEAT_SIZE_RANGE[1] * typical_height)

    # Good gap = both beats good, believable bpm, close to the typical gap
    gaps = np.diff(beat_t)
    ok = good[:-1] & good[1:] & (gaps >= 60 / MAX_HR) & (gaps <= 60 / MIN_HR)
    if ok.sum() < MIN_GAPS:
        return None
    typical_gap = np.median(gaps[ok])
    ok &= np.abs(gaps - typical_gap) <= GAP_TOLERANCE * typical_gap
    if ok.sum() < MIN_GAPS:
        return None

    return float(60 / np.median(gaps[ok]))


# Main loop

async def run(raw_path, hr_path):
    receiver = Receiver()
    udp = socket.socket(socket.AF_INET, socket.SOCK_DGRAM) if UDP_PORT else None
    saved = 0  # rows already in the raw file

    def send(status, hr=None):
        """Status (and bpm) to app.py."""
        if not udp:
            return
        message = {"clock": time.time(), "hr": round(hr, 1) if hr else None, "status": status}
        try:
            udp.sendto(json.dumps(message).encode(), ("127.0.0.1", UDP_PORT))
        except OSError:
            pass

    with open(raw_path, "w", newline="") as raw_file, open(hr_path, "w", newline="") as hr_file:
        raw = csv.writer(raw_file)
        raw.writerow(["index", "time_s", "red", "ir"])
        hr_log = csv.writer(hr_file)
        hr_log.writerow(["clock", "local_time", "index", "hr"])

        while True:  # reconnect forever
            print(f"Looking for {DEVICE_NAME}...")
            send("searching")
            device = await BleakScanner.find_device_by_name(DEVICE_NAME, timeout=10)
            if device is None:
                print("  not found, trying again")
                continue

            disconnected = asyncio.Event()
            try:
                async with BleakClient(device, disconnected_callback=lambda _: disconnected.set()) as client:
                    await client.start_notify(DATA_UUID, receiver.on_data)
                    print("Connected. Ctrl+C to stop.")
                    connected_at = time.time()
                    last_warning = 0

                    while not disconnected.is_set():
                        await asyncio.sleep(1)

                        # Connected but nothing coming in. Warn every 5 s.
                        last_data = receiver.rows[-1][3] if receiver.rows else connected_at
                        if time.time() - last_data > 5:
                            send("no_data")
                            if time.time() - last_warning > 5:
                                print("No data from the ESP32. The sensor probably isn't found (loose wire): "
                                      "check with wiring_check.ino or the Serial Monitor.")
                                last_warning = time.time()
                            continue
                        if not receiver.rows:
                            send("no_data")
                            continue

                        # Save new raw readings
                        first = receiver.rows[0][0]
                        for index, red, ir, _ in receiver.rows[saved:]:
                            raw.writerow([index, f"{(index - first) / SAMPLE_RATE:.2f}", red, ir])
                        saved = len(receiver.rows)
                        raw_file.flush()

                        # Heart rate: print, log, send
                        hr = live_heart_rate(receiver.rows)
                        now = time.time()
                        local = datetime.datetime.now().strftime("%H:%M:%S")
                        print(f"{local}   HR {hr:4.0f} bpm" if hr else f"{local}   HR   -- bpm")

                        hr_log.writerow([f"{now:.3f}", local, receiver.rows[-1][0], f"{hr:.1f}" if hr else ""])
                        hr_file.flush()

                        if hr:
                            send("live", hr)
                        else:
                            # No finger, or finger on but messy signal
                            recent_ir = [r[2] for r in receiver.rows[-SAMPLE_RATE:]]
                            send("no_finger" if np.median(recent_ir) < NO_FINGER_IR else "unclear")

            except (BleakError, OSError) as error:
                print(f"Bluetooth error: {error}")
            print("Disconnected, reconnecting...")


def main():
    stamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    # Always save next to this file, wherever it's run from
    here = os.path.dirname(os.path.abspath(__file__))
    os.makedirs(os.path.join(here, "recordings"), exist_ok=True)
    os.makedirs(os.path.join(here, "hr_logs"), exist_ok=True)
    raw_path = os.path.join(here, "recordings", f"live_{stamp}.csv")
    hr_path = os.path.join(here, "hr_logs", f"live_{stamp}_hr.csv")

    # app.py stops us with Ctrl+Break (Windows) or SIGTERM. Treat it like Ctrl+C.
    def stop(*_):
        raise KeyboardInterrupt
    for name in ("SIGBREAK", "SIGTERM"):
        if hasattr(signal, name):
            signal.signal(getattr(signal, name), stop)

    try:
        asyncio.run(run(raw_path, hr_path))
    except KeyboardInterrupt:
        pass

    # Header only = nothing received. Don't leave empty files.
    with open(raw_path) as f:
        lines = sum(1 for _ in f)
    if lines <= 1:
        os.remove(raw_path)
        os.remove(hr_path)
        print("\nStopped. No data was received, nothing saved.")
        return

    print(f"\nStopped. Raw data: {raw_path}   Heart rate log: {hr_path}")
    print(f"Full analysis:  python analyze_nk.py {raw_path}")


if __name__ == "__main__":
    main()
