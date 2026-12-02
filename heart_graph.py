"""
Heart-rate graphs for the exercise review.

At export, finds the raw recording that HeartSensor/liveHR.py made during the
session, runs it through analyze_nk.py's processing (same filter, beat
detection, quality checks), and lines the result up with the review video.

Returns data for two graphs (the review page draws them as a 10 s window that
follows the video):
    1. cleaned pulse signal, with heartbeats and low-quality stretches
    2. beat-by-beat heart rate, with the overall heart rate

How the times line up:
    liveHR writes hr_logs/live_<time>_hr.csv once a second with the computer's
    clock and the newest raw reading's index. That gives the clock time of
    every raw reading. The recorder notes the clock time when each set starts
    and stops, which maps clock time to video time (breaks aren't in the video).

The sensor code lives in heartsensor/ in this project (liveHR.py saves its
recordings there). Set the HEARTSENSOR_DIR environment variable to use a
different folder.
Needs: pip install neurokit2 scipy matplotlib
"""

import glob
import os
import sys

import numpy as np

HEARTSENSOR_DIR = os.environ.get(
    "HEARTSENSOR_DIR",
    os.path.join(os.path.dirname(os.path.abspath(__file__)), "heartsensor")
)

# Extra raw data processed before/after each set, so the filter has settled
# by the time the set starts (filters misbehave near the ends of the data).
MARGIN_SECONDS = 5


def _load_analyze_nk():
    """Import HeartSensor/analyze_nk.py (the same code liveHR.py uses)."""
    os.environ.setdefault("MPLBACKEND", "Agg")  # never open plot windows here
    folder = os.path.abspath(HEARTSENSOR_DIR)
    if folder not in sys.path:
        sys.path.insert(0, folder)
    import analyze_nk
    return analyze_nk


def _find_live_recording(start_clock, end_clock):
    """
    The liveHR recording that covers the session: (raw_csv, hr_log_csv), or
    (None, None). Newest first, so a running liveHR session wins.
    """
    pattern = os.path.join(HEARTSENSOR_DIR, "hr_logs", "live_*_hr.csv")

    for hr_path in sorted(glob.glob(pattern), key=os.path.getmtime, reverse=True):
        name = os.path.basename(hr_path)[:-len("_hr.csv")]
        raw_path = os.path.join(HEARTSENSOR_DIR, "recordings", name + ".csv")
        if not os.path.exists(raw_path):
            continue

        try:
            log = np.genfromtxt(hr_path, delimiter=",", names=True, usecols=("clock", "index"))
        except Exception:
            continue
        log = np.atleast_1d(log)
        if log.size == 0:
            continue

        # overlaps the session?
        if log["clock"].min() <= end_clock and log["clock"].max() >= start_clock:
            return raw_path, log

    return None, None


def _clock_of_index(log, sample_rate):
    """Function: raw reading index -> computer clock time."""
    # Each log line says "at this clock time, the newest reading was this index".
    # Readings are evenly spaced, so clock = offset + index / sample_rate.
    offset = np.median(log["clock"] - log["index"] / sample_rate)
    return lambda index: offset + index / sample_rate


def _to_video_time(clock, segments):
    """
    Clock times -> video times. NaN where the clock time isn't inside a
    recorded set (before the start, during a break, after the end).
    """
    video_time = np.full(len(clock), np.nan)
    segment_of = np.full(len(clock), -1)
    for number, seg in enumerate(segments):
        inside = (clock >= seg["clock_start"]) & (clock <= seg["clock_end"])
        video_time[inside] = seg["video_start"] + (clock[inside] - seg["clock_start"])
        segment_of[inside] = number
    return video_time, segment_of


def build_heart_graph(segments):
    """
    segments: one per recorded set, {"clock_start", "clock_end", "video_start"}.
    Returns graph data for the review page, or None if there's no usable
    heart data (liveHR wasn't running, no finger on the sensor, etc.).
    """
    if not segments:
        return None

    start_clock = segments[0]["clock_start"]
    end_clock = segments[-1]["clock_end"]

    raw_path, log = _find_live_recording(start_clock, end_clock)
    if raw_path is None:
        print("Heart graph: no liveHR recording covers this session.")
        return None

    nka = _load_analyze_nk()
    rate = nka.SAMPLE_RATE

    # --- Load raw readings for the session (+ margin), fill lost readings ---
    data = np.atleast_1d(np.genfromtxt(raw_path, delimiter=",", names=True))
    if data.size < rate * 4:
        return None

    clock_of = _clock_of_index(log, rate)
    index = data["index"].astype(int)
    keep = (clock_of(index) >= start_clock - MARGIN_SECONDS) & (clock_of(index) <= end_clock + MARGIN_SECONDS)
    if keep.sum() < rate * 4:
        print("Heart graph: not enough sensor data during the session.")
        return None
    index = index[keep]

    every_index = np.arange(index[0], index[-1] + 1)
    ir = np.interp(every_index, index, data["ir"][keep])
    t = (every_index - every_index[0]) / rate

    # --- Same processing as analyze_nk.py (steps 2-6) ---
    try:
        pulse = nka.clean_signal(ir)
        beats = nka.detect_beats(pulse)
        quality = nka.signal_quality(pulse, beats)
        good_beat = nka.select_beats(t, pulse, beats, quality)
    except Exception as error:
        print("Heart graph: couldn't process the sensor data:", error)
        return None

    # --- Step 7, beat-by-beat heart rate (as analyze_nk, without exiting) ---
    beat_t = t[beats]
    gaps = np.diff(beat_t)
    good_gap = good_beat[:-1] & good_beat[1:] & (gaps >= 60 / nka.MAX_HR) & (gaps <= 60 / nka.MIN_HR)

    # --- Line everything up with the video ---
    video_t, segment_of = _to_video_time(clock_of(every_index), segments)
    in_video = ~np.isnan(video_t)
    if not in_video.any():
        return None

    low_quality = quality < nka.QUALITY_THRESHOLD

    # Pulse line, one list per set, so the line isn't drawn across a break.
    pulse_segments = []
    for number in range(len(segments)):
        rows = np.flatnonzero(segment_of == number)
        if rows.size:
            pulse_segments.append([
                [round(float(video_t[i]), 3), round(float(pulse[i]), 2), int(low_quality[i])]
                for i in rows
            ])

    # A heart-rate point needs both beats in the same set (no gap across a break).
    same_set = segment_of[beats[:-1]] == segment_of[beats[1:]]
    good_gap &= same_set

    beat_points = [
        [round(float(video_t[b]), 3), round(float(pulse[b]), 2), int(good)]
        for b, good in zip(beats, good_beat)
        if in_video[b]
    ]

    hr_points = [
        [round(float(video_t[b]), 3), round(float(60 / gap), 1)]
        for b, gap, ok in zip(beats[1:], gaps, good_gap)
        if ok and in_video[b]
    ]

    # Fixed vertical scales for the whole session (like analyze_nk's locked axes).
    # Percentiles, so a movement spike doesn't squash everything else flat.
    shown = pulse[in_video]
    low, high = np.percentile(shown, [1, 99])
    pad = (high - low) * 0.15 or 1
    pulse_range = [round(float(low - pad), 2), round(float(high + pad), 2)]

    overall = None
    if hr_points:
        values = np.array([p[1] for p in hr_points])
        overall = round(float(np.median(values)), 1)
        hr_range = [float(np.floor(values.min() / 5) * 5 - 5), float(np.ceil(values.max() / 5) * 5 + 5)]
    else:
        hr_range = [nka.MIN_HR, 120]

    print(f"Heart graph: {len(beat_points)} beats, {len(hr_points)} heart-rate points from {raw_path}")

    return {
        "source": os.path.basename(raw_path),
        "pulse": pulse_segments,
        "beats": beat_points,
        "hr": hr_points,
        "overall_hr": overall,
        "pulse_range": pulse_range,
        "hr_range": hr_range,
        "quality_threshold": nka.QUALITY_THRESHOLD,
    }
