"""
Heart rate and SpO2 from a recording, done with NeuroKit2.

    python analyze_nk.py              newest file in recordings/
    python analyze_nk.py <file.csv>   that file

Shows raw, cleaned and heart rate graphs (scrollable) and saves <file>_nk.png.
liveHR.py and the exercise review use the same functions, so results match.

Steps:
1. load, fill lost readings
2. filter (band-pass, Elgendi 2013)
3. find beats (MSPTDfast, Charlton 2025)
4. fix missed/extra beats (Kubios, Lipponen & Tarvainen 2019)
5. score beat shape (template match, Orphanidou 2015)
6. drop edge, odd-shape and odd-size beats
7. heart rate = 60 / median gap
8. SpO2 = ratio of ratios. Not calibrated, rough.
"""

import glob
import os
import sys
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.widgets import Slider
import neurokit2 as nk

#Settings
SAMPLE_RATE = 50
TRIM_SECONDS = 1
BEAT_METHOD = "charlton" #Beat finder - charlton is fastest
CORRECT_ARTIFACTS = True  #fix missed signal sections
QUALITY_THRESHOLD = 0.8
BEAT_SIZE_RANGE = (0.5, 2.0) #0.5x-2x of avg
MIN_HR, MAX_HR = 40, 180

# SpO2 = SPO2_A - SPO2_B * R. Generic numbers, not fitted to this sensor.
# To calibrate against a real oximeter: SPO2_A = reference + SPO2_B * R (R gets printed)
SPO2_A = 110
SPO2_B = 25

WINDOW_SECONDS = 10  # seconds on screen at once


# Files and graphs

def newest_recording():
    """Newest CSV in recordings/."""
    here = os.path.dirname(os.path.abspath(__file__))
    files = glob.glob(os.path.join(here, "recordings", "*.csv"))
    if not files:
        sys.exit("No recordings found in the recordings folder.")
    return max(files, key=os.path.getmtime)


def load_recording(path):
    """1. Returns time, red, ir
    fill lost recordings"""
    data = np.genfromtxt(path, delimiter=",", names=True)
    index = data["index"].astype(int)

    every_index = np.arange(index[0], index[-1] + 1)
    red = np.interp(every_index, index, data["red"])
    ir = np.interp(every_index, index, data["ir"])

    time = (every_index-every_index[0])/SAMPLE_RATE
    return time, red, ir


def plot_results(path, time, raw_ir, pulse, quality, beats, good_beat, gap_times, gap_hr, heart_rate, spo2):
    """Raw, cleaned and heart rate graphs"""
    plt.rcParams["toolbar"] = "None"
    fig, (top, middle, bottom) = plt.subplots(3, 1, sharex=True, figsize=(12, 8))
    fig.suptitle(f"{os.path.basename(path)}    Heart rate {heart_rate:.0f} bpm    SpO2 ~{spo2:.0f}%")

    top.plot(time, raw_ir)
    top.set_ylabel("Raw IR")
    top.set_title("1. Raw input", loc="left", fontsize=10)

    # Grey = low quality, ignored
    middle.fill_between(time, 0, 1, where=quality < QUALITY_THRESHOLD, color="grey", alpha=0.2,
                        transform=middle.get_xaxis_transform(), label="low quality (ignored)")
    middle.plot(time, pulse)
    middle.plot(time[beats[good_beat]], pulse[beats[good_beat]], "o", color="red", label="beat")
    middle.plot(time[beats[~good_beat]], pulse[beats[~good_beat]], "x", color="grey", label="beat (ignored)")
    middle.set_ylabel("Cleaned pulse")
    middle.set_title("2. Cleaned signal, red dot = heartbeat", loc="left", fontsize=10)
    middle.legend(loc="upper right", fontsize=8)

    bottom.plot(gap_times, gap_hr, "o-", color="red")
    bottom.axhline(heart_rate, linestyle="--", color="red")
    bottom.set_ylabel("Heart rate (bpm)")
    bottom.set_xlabel("Time (s)")
    bottom.set_title("3. Heart rate, dashed line = overall", loc="left", fontsize=10)

    # Lock the y scales so scrolling doesn't rescale
    for panel in (top, middle, bottom):
        panel.set_ylim(panel.get_ylim())

    fig.tight_layout()
    fig.savefig(os.path.splitext(path)[0] + "_nk.png", dpi=120)

    start, end = time[0], time[-1]
    window = min(WINDOW_SECONDS, end - start)
    bottom.set_xlim(start, start + window)

    scrollbar = None
    if end - start > window:
        fig.subplots_adjust(bottom=0.12)
        scrollbar_area = fig.add_axes([0.1, 0.03, 0.8, 0.03])
        scrollbar = Slider(scrollbar_area, "Time", start, end - window, valinit=start, valfmt="%.0f s")

        def scroll_to(position):
            bottom.set_xlim(position, position + window)
            fig.canvas.draw_idle()

        def mouse_wheel(event):  # 1 s per click
            step = 1 if event.button == "down" else -1
            scrollbar.set_val(np.clip(scrollbar.val + step, start, end - window))

        scrollbar.on_changed(scroll_to)
        fig.canvas.mpl_connect("scroll_event", mouse_wheel)

    plt.show()


# Processing

def clean_signal(signal):
    """Step 2. Band-pass 0.5-8 Hz, run both ways so beats don't shift.
    Flipped first: IR dips on a beat, NeuroKit wants peaks."""
    return nk.ppg_clean(-signal, sampling_rate=SAMPLE_RATE, method="elgendi")


def detect_beats(pulse):
    """Steps 3 + 4. Finds beats, then fixes missed/extra ones based on the gaps.
    Returns beat positions (sample numbers)."""
    _, info = nk.ppg_peaks(pulse, sampling_rate=SAMPLE_RATE, method=BEAT_METHOD,
                           correct_artifacts=CORRECT_ARTIFACTS)
    return np.asarray(info["PPG_Peaks"], dtype=int)


def signal_quality(pulse, beats):
    """Step 5. How much each beat looks like the average beat, 0-1.
    Movement and bad contact score low. One score per sample."""
    return np.asarray(nk.ppg_quality(pulse, peaks=beats, sampling_rate=SAMPLE_RATE, method="templatematch"))


def select_beats(time, pulse, beats, quality):
    """Step 6. True per beat if it's away from the edges, the right shape and the right size."""
    beat_times = time[beats]
    away_from_edges = (beat_times >= TRIM_SECONDS) & (beat_times <= time[-1] - TRIM_SECONDS)
    good_quality = quality[beats] >= QUALITY_THRESHOLD

    heights = pulse[beats]
    typical_height = np.median(heights[away_from_edges])
    normal_size = (heights >= BEAT_SIZE_RANGE[0] * typical_height) & (heights <= BEAT_SIZE_RANGE[1] * typical_height)

    # Why beats got dropped (one beat can fail more than one)
    print(f"Ignored beats by reason:  near edges {(~away_from_edges).sum()},  "
          f"odd shape (quality < {QUALITY_THRESHOLD}) {(~good_quality).sum()},  "
          f"odd size {(~normal_size).sum()}")
    print(f"Quality scores of beats:  median {np.median(quality[beats]):.2f},  "
          f"middle half {np.percentile(quality[beats], 25):.2f}-{np.percentile(quality[beats], 75):.2f}")

    return away_from_edges & good_quality & normal_size


def calculate_heart_rate(time, beats, good_beat):
    """Step 7. Only gaps where both beats are good and the bpm is believable.
    Returns (heart_rate, gap_times, gap_hr, good_gap)."""
    beat_times = time[beats]
    gaps = np.diff(beat_times)
    good_gap = good_beat[:-1] & good_beat[1:] & (gaps >= 60 / MAX_HR) & (gaps <= 60 / MIN_HR)

    if good_gap.sum() < 2:
        sys.exit("Not enough clean beats to calculate heart rate. Try re-recording "
                 "(light pressure, warm fingers, keep still) or lower QUALITY_THRESHOLD.")

    heart_rate = 60 / np.median(gaps[good_gap])
    return heart_rate, beat_times[1:][good_gap], 60 / gaps[good_gap], good_gap


def estimate_spo2(red, ir, red_clean, ir_clean, beats, good_gap):
    """Step 8. Per good beat: R = (AC/DC red) / (AC/DC IR).
    AC = beat size (cleaned), DC = average level (raw).
    More oxygen = lower R. Rough, not calibrated."""
    ratios = []
    for start, end, is_good in zip(beats[:-1], beats[1:], good_gap):
        if not is_good:
            continue
        red_pulse = np.ptp(red_clean[start:end]) / np.mean(red[start:end])
        ir_pulse = np.ptp(ir_clean[start:end]) / np.mean(ir[start:end])
        ratios.append(red_pulse / ir_pulse)

    ratio = np.median(ratios)
    spo2 = SPO2_A - SPO2_B * ratio
    print(f"R = {ratio:.2f}  ->  formula gives {spo2:.1f}% before capping at 100")
    return min(spo2, 100)


def main():
    path = sys.argv[1] if len(sys.argv) > 1 else newest_recording()
    print(f"Analyzing {path}")

    time, red, ir = load_recording(path)                              # 1
    pulse = clean_signal(ir)                                          # 2, IR
    red_clean = clean_signal(red)                                     # 2, red (for SpO2)
    beats = detect_beats(pulse)                                       # 3, 4
    quality = signal_quality(pulse, beats)                            # 5
    good_beat = select_beats(time, pulse, beats, quality)             # 6
    heart_rate, gap_times, gap_hr, good_gap = calculate_heart_rate(time, beats, good_beat)   # 7
    spo2 = estimate_spo2(red, ir, red_clean, pulse, beats, good_gap)  # 8

    print(f"Beats found: {len(beats)}  ({(~good_beat).sum()} ignored: edges, bad shape, or bad size)")
    print(f"Heart rate:  {heart_rate:.0f} bpm")
    print(f"SpO2:       ~{spo2:.0f}%")

    plot_results(path, time, ir, pulse, quality, beats, good_beat, gap_times, gap_hr, heart_rate, spo2)


if __name__ == "__main__":
    main()
