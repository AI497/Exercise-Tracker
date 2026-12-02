import os
import cv2
import csv
import json
import time
import shutil
import subprocess
import threading
import numpy as np
from datetime import datetime
from html import escape


# BGR colours used for the timeline drawn into the video.
COLOR_BAR_BG = (38, 28, 20)
COLOR_TRACK = (237, 230, 220)
COLOR_PROGRESS = (197, 139, 57)
COLOR_ORANGE = (54, 139, 242)
COLOR_WHITE = (255, 255, 255)
COLOR_TICK = (170, 150, 130)

BAR_HEIGHT = 128


class SessionRecorder:
    """
    Records the annotated camera feed and exports:

      * exercise_review_<time>.mp4 - the video (H.264, with chapter markers
        for every form issue so players like VLC can jump between them);
      * exercise_review_<time>.html - an interactive review page: video on
        top, a clickable timeline with orange markers wherever a form issue
        was detected. Double-click it to open it; keep it next to the MP4.

    finish() returns "video_path" (MP4) and "report_path" (HTML).
    """

    # Ignore repeat events with the same label within this many seconds.
    EVENT_COOLDOWN = 2.0

    # Chapters start this many seconds before the issue.
    CHAPTER_LEAD_IN = 1.0

    def __init__(self, output_folder="reports", fps=20):
        self.output_folder = os.path.join(
            os.path.dirname(os.path.abspath(__file__)),
            output_folder
        )
        os.makedirs(self.output_folder, exist_ok=True)

        self.fps = fps
        self.width = 0
        self.height = 0

        self.raw_video_path = None
        self.final_video_path = None
        self.report_path = None
        self.writer = None
        self.codec = None

        self.frame_count = 0
        self.recording = False
        self.paused = False
        self.finished = False

        # Real recording time (seconds), excluding paused periods.
        self._active_accum = 0.0
        self._active_started = None

        self.set_number = 0
        self.set_marks = []

        self.form_events = []
        self.heart_rate_samples = []
        self.previous_status = {}
        self.last_event_time = {}

        # Clock time (time.time()) when each recorded stretch starts/stops,
        # and where it starts in the video. Lines up heart data with the video.
        self.segments = []

        self.lock = threading.Lock()

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _open_writer(self, path, width, height):
        """Open a VideoWriter, preferring H.264 over mp4v."""
        for name in ("avc1", "H264", "mp4v"):
            writer = cv2.VideoWriter(
                path,
                cv2.VideoWriter_fourcc(*name),
                self.fps,
                (width, height)
            )
            if writer.isOpened():
                return writer, name
            writer.release()
        return None, None

    @staticmethod
    def _find_ffmpeg():
        exe = shutil.which("ffmpeg")
        if exe:
            return exe
        try:
            import imageio_ffmpeg
            return imageio_ffmpeg.get_ffmpeg_exe()
        except Exception:
            return None

    @staticmethod
    def format_time(seconds):
        seconds = max(0, int(seconds))
        return f"{seconds // 60:02d}:{seconds % 60:02d}"

    # ------------------------------------------------------------------
    # Recording
    # ------------------------------------------------------------------

    def start(self, frame):
        with self.lock:
            if self.recording:
                return

            self.height, self.width = frame.shape[:2]
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

            self.raw_video_path = os.path.join(
                self.output_folder, f"raw_session_{timestamp}.mp4"
            )
            self.final_video_path = os.path.join(
                self.output_folder, f"exercise_review_{timestamp}.mp4"
            )
            # Interactive review page, saved next to the video.
            self.report_path = self.final_video_path[:-4] + ".html"

            self.writer, self.codec = self._open_writer(
                self.raw_video_path, self.width, self.height
            )

            if self.writer is None:
                raise RuntimeError("Could not create the recording video.")

            self.frame_count = 0
            self.form_events = []
            self.heart_rate_samples = []
            self.previous_status = {}
            self.last_event_time = {}

            self.set_number = 1
            self.set_marks = [{"time": 0.0, "set": 1}]

            self._active_accum = 0.0
            self._active_started = time.monotonic()

            self.segments = [{
                "clock_start": time.time(),
                "clock_end": None,
                "video_start": 0.0
            }]

            self.recording = True
            self.paused = False
            self.finished = False

    def _active_time(self):
        # Caller must hold the lock.
        total = self._active_accum
        if self._active_started is not None:
            total += time.monotonic() - self._active_started
        return total

    def write_frame(self, frame):
        with self.lock:
            if not self.recording or self.paused or self.writer is None:
                return

            if frame.shape[1] != self.width or frame.shape[0] != self.height:
                frame = cv2.resize(frame, (self.width, self.height))

            # Write in real time: duplicate/skip frames so the video's
            # speed matches what actually happened, whatever the camera
            # loop speed is.
            target = int(self._active_time() * self.fps) + 1
            copies = target - self.frame_count

            if copies <= 0:
                return

            copies = min(copies, int(self.fps * 5))

            for _ in range(copies):
                self.writer.write(frame)

            self.frame_count += copies

    def elapsed(self):
        with self.lock:
            return self.frame_count / self.fps

    def pause(self):
        with self.lock:
            if self.recording and not self.paused:
                if self._active_started is not None:
                    self._active_accum += (
                        time.monotonic() - self._active_started
                    )
                    self._active_started = None
                self.paused = True
                if self.segments and self.segments[-1]["clock_end"] is None:
                    self.segments[-1]["clock_end"] = time.time()

    def resume(self):
        with self.lock:
            if self.recording and not self.finished and self.paused:
                self._active_started = time.monotonic()
                self.paused = False

                self.segments.append({
                    "clock_start": time.time(),
                    "clock_end": None,
                    "video_start": round(self.frame_count / self.fps, 3)
                })

                # Pause -> resume means the next set has started.
                self.set_number += 1
                self.set_marks.append({
                    "time": round(self.frame_count / self.fps, 3),
                    "set": self.set_number
                })
                self.previous_status = {}

    def record_form_status(self, statuses):
        with self.lock:
            if not self.recording or self.paused:
                return

            timestamp = self.frame_count / self.fps

            for label, status in statuses.items():
                previous = self.previous_status.get(label)

                if status == "Bad" and previous != "Bad":
                    last = self.last_event_time.get(label)

                    if last is None or timestamp - last >= self.EVENT_COOLDOWN:
                        self.form_events.append({
                            "time": round(timestamp, 3),
                            "label": label,
                            "set": self.set_number
                        })
                        self.last_event_time[label] = timestamp

                self.previous_status[label] = status

    def add_heart_rate_sample(self, bpm, clock=None):
        """Store one heart-rate reading (bpm may be None = no clean reading).

        "time" is the position in the review video, so the readings line up
        with it. "clock" is the computer's time (time.time()) when the
        reading was made, to match the HeartSensor logs.
        """
        with self.lock:
            if not self.recording or self.paused:
                return

            self.heart_rate_samples.append({
                "time": round(self.frame_count / self.fps, 3),
                "clock": clock if clock is not None else time.time(),
                "set": self.set_number,
                "bpm": bpm
            })

    def _write_heart_rate_csv(self, path, samples):
        """Save the heart-rate readings next to the video. Returns the path,
        or None if there were no readings (no sensor running)."""
        if not samples:
            return None

        with open(path, "w", newline="", encoding="utf-8") as file:
            writer = csv.writer(file)
            writer.writerow(["video_time_s", "clock", "local_time", "set", "hr"])

            for sample in samples:
                local = datetime.fromtimestamp(sample["clock"]).strftime("%H:%M:%S")
                bpm = sample["bpm"]
                writer.writerow([
                    f"{sample['time']:.3f}",
                    f"{sample['clock']:.3f}",
                    local,
                    sample["set"],
                    f"{bpm:.1f}" if bpm is not None else ""
                ])

        return path

    # ------------------------------------------------------------------
    # Finishing
    # ------------------------------------------------------------------

    def finish(self):
        with self.lock:
            if self.finished:
                if self.report_path and os.path.exists(self.report_path):
                    return {
                        "video_path": self.final_video_path,
                        "report_path": self.report_path
                    }
                raise RuntimeError("This recording has already been finalized.")

            if not self.recording or self.writer is None:
                raise RuntimeError("There is no active recording to export.")

            self.writer.release()
            self.writer = None

            self.recording = False
            self.paused = False

            raw_path = self.raw_video_path
            final_path = self.final_video_path
            report_path = self.report_path
            codec = self.codec

            frame_count = self.frame_count
            duration = frame_count / self.fps
            events = list(self.form_events)
            sets = list(self.set_marks)
            heart_rate_samples = list(self.heart_rate_samples)
            width, height = self.width, self.height

            if self.segments and self.segments[-1]["clock_end"] is None:
                self.segments[-1]["clock_end"] = time.time()
            segments = [dict(s) for s in self.segments]

            self.finished = True

        if frame_count <= 0 or not raw_path or not os.path.exists(raw_path):
            raise RuntimeError("The recording contains no video frames.")

        # 0) Heart-rate readings: exercise_review_<time>_hr.csv
        hr_path = self._write_heart_rate_csv(
            final_path[:-4] + "_hr.csv",
            heart_rate_samples
        )

        # 1) Make the MP4 H.264 (browser-playable) with chapter markers.
        playable = self._finalize_video(
            raw_path,
            final_path,
            codec,
            events,
            duration
        )

        # Heart-rate graphs from HeartSensor's liveHR recording. Optional:
        # a problem here must never stop the review from being exported.
        heart = None
        try:
            from heart_graph import build_heart_graph
            heart = build_heart_graph(segments)
        except Exception as error:
            print("Heart graph skipped:", error)

        # 2) Interactive review page: video + clickable orange markers.
        self._create_html_report(
            heart=heart,
            report_path=report_path,
            video_filename=os.path.basename(final_path),
            duration=duration,
            width=width,
            height=height,
            events=events,
            sets=sets,
            playable=playable
        )

        return {
            "video_path": final_path,
            "report_path": report_path,
            "hr_path": hr_path
        }

    # ------------------------------------------------------------------
    # Timeline drawn into the video
    # ------------------------------------------------------------------

    def _burn_in_timeline(self, raw_path, width, height, duration, events, sets):
        bar_h = BAR_HEIGHT + (height % 2)  # keep total height even
        out_h = height + bar_h

        annotated_path = raw_path.replace("raw_session_", "annotated_")

        writer, codec = self._open_writer(annotated_path, width, out_h)

        if writer is None:
            raise RuntimeError("Could not create the final video.")

        capture = cv2.VideoCapture(raw_path)

        margin = 24
        track_x0 = margin
        track_x1 = max(track_x0 + 1, width - margin)
        track_w = track_x1 - track_x0
        track_y = height + 62

        def x_at(t):
            ratio = 0.0 if duration <= 0 else max(0.0, min(t / duration, 1.0))
            return int(track_x0 + ratio * track_w)

        font = cv2.FONT_HERSHEY_SIMPLEX

        index = 0

        try:
            while True:
                ok, frame = capture.read()

                if not ok:
                    break

                t = index / self.fps
                index += 1

                canvas = np.empty((out_h, width, 3), dtype=np.uint8)
                canvas[:height] = frame
                canvas[height:] = COLOR_BAR_BG

                # Track and progress.
                cv2.line(canvas, (track_x0, track_y), (track_x1, track_y),
                         COLOR_TRACK, 8, cv2.LINE_AA)
                cv2.line(canvas, (track_x0, track_y), (x_at(t), track_y),
                         COLOR_PROGRESS, 8, cv2.LINE_AA)

                # Set boundaries.
                for s in sets:
                    if s["time"] > 0:
                        x = x_at(s["time"])
                        cv2.line(canvas, (x, track_y - 12), (x, track_y + 12),
                                 COLOR_TICK, 2, cv2.LINE_AA)

                # Orange form-issue markers.
                for event in events:
                    x = x_at(event["time"])
                    cv2.circle(canvas, (x, track_y), 11, COLOR_WHITE, -1,
                               cv2.LINE_AA)
                    cv2.circle(canvas, (x, track_y), 8, COLOR_ORANGE, -1,
                               cv2.LINE_AA)

                # Playhead.
                px = x_at(t)
                cv2.line(canvas, (px, track_y - 16), (px, track_y + 16),
                         COLOR_WHITE, 3, cv2.LINE_AA)

                # Text.
                cv2.putText(
                    canvas,
                    f"{self.format_time(t)} / {self.format_time(duration)}",
                    (track_x0, height + 28),
                    font, 0.55, COLOR_WHITE, 1, cv2.LINE_AA
                )

                label = (
                    f"{len(events)} form issue"
                    f"{'' if len(events) == 1 else 's'}"
                )
                (tw, _), _ = cv2.getTextSize(label, font, 0.55, 1)
                lx = track_x1 - tw
                cv2.circle(canvas, (lx - 14, height + 23), 6, COLOR_ORANGE,
                           -1, cv2.LINE_AA)
                cv2.putText(
                    canvas, label, (lx, height + 28),
                    font, 0.55, COLOR_WHITE, 1, cv2.LINE_AA
                )

                writer.write(canvas)

        finally:
            capture.release()
            writer.release()

        if index == 0:
            raise RuntimeError("The recording contains no video frames.")

        return annotated_path, codec

    # ------------------------------------------------------------------
    # Final MP4 (H.264 + chapters)
    # ------------------------------------------------------------------

    def _chapters(self, events, duration):
        """Return [(start_sec, end_sec, title)] covering the whole video."""
        starts = [(0.0, "Start")]

        for event in events:
            start = max(0.0, event["time"] - self.CHAPTER_LEAD_IN)

            # Strictly increasing start times.
            if start <= starts[-1][0] + 0.1:
                start = starts[-1][0] + 0.1

            if start >= duration:
                continue

            starts.append(
                (start, f"Set {event['set']}: {event['label']} issue")
            )

        chapters = []

        for i, (start, title) in enumerate(starts):
            end = starts[i + 1][0] if i + 1 < len(starts) else duration
            end = max(end, start + 0.1)
            chapters.append((start, end, title))

        return chapters

    @staticmethod
    def _escape_meta(text):
        for char in ("\\", "=", ";", "#", "\n"):
            text = text.replace(char, "\\" + char)
        return text

    def _finalize_video(self, annotated_path, final_path, codec, events, duration):
        ffmpeg = self._find_ffmpeg()

        if ffmpeg is None:
            # Orange markers are already drawn into the video, but without
            # ffmpeg there are no chapter markers and mp4v may not play
            # everywhere.
            print(
                "ffmpeg not found: exporting without chapter markers. "
                "Install ffmpeg (or `pip install imageio-ffmpeg`) for "
                "seek-bar chapters and wider player support."
            )
            os.replace(annotated_path, final_path)
            return codec in ("avc1", "H264")

        meta_path = annotated_path + ".ffmeta"

        lines = [";FFMETADATA1"]

        for start, end, title in self._chapters(events, duration):
            lines += [
                "[CHAPTER]",
                "TIMEBASE=1/1000",
                f"START={int(start * 1000)}",
                f"END={int(end * 1000)}",
                f"title={self._escape_meta(title)}",
            ]

        with open(meta_path, "w", encoding="utf-8") as file:
            file.write("\n".join(lines) + "\n")

        if codec in ("avc1", "H264"):
            video_args = ["-c:v", "copy"]
        else:
            video_args = [
                "-c:v", "libx264",
                "-preset", "ultrafast",
                "-crf", "20",
                "-pix_fmt", "yuv420p",
                "-vf", "scale=trunc(iw/2)*2:trunc(ih/2)*2",
            ]

        command = (
            [
                ffmpeg, "-y", "-loglevel", "error",
                "-i", annotated_path,
                "-i", meta_path,
                "-map", "0:v",
                "-map_metadata", "1",
                "-map_chapters", "1",
            ]
            + video_args
            + ["-an", "-movflags", "+faststart", final_path]
        )

        try:
            subprocess.run(command, check=True, timeout=900)
            os.remove(annotated_path)
            return True
        except Exception as error:
            print("ffmpeg export failed, keeping unconverted video:", error)
            if os.path.exists(final_path):
                os.remove(final_path)
            os.replace(annotated_path, final_path)
            return codec in ("avc1", "H264")
        finally:
            if os.path.exists(meta_path):
                os.remove(meta_path)

    # ------------------------------------------------------------------
    # Interactive review page
    # ------------------------------------------------------------------

    def _create_html_report(
        self,
        report_path,
        video_filename,
        duration,
        width,
        height,
        events,
        sets,
        playable,
        heart=None
    ):
        def as_json(value):
            return json.dumps(value).replace("</", "<\\/")

        html = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>Exercise Session Review</title>
<style>
:root {
    --page: #edf5fb; --surface: #ffffff; --ink: #20364a; --muted: #718397;
    --blue: #398bc5; --blue-light: #e4f2fc; --orange: #f28b36;
    --orange-light: #fff1e4; --border: #dce7ef;
}
* { box-sizing: border-box; }
body { margin: 0; background: var(--page); color: var(--ink); font-family: Arial, sans-serif; }
.page { width: min(1200px, 96%); margin: 0 auto; padding: 24px 0 50px; }
header { margin-bottom: 18px; }
h1 { margin: 0; font-size: clamp(22px, 3vw, 32px); }
.subtitle { color: var(--muted); margin-top: 6px; }
.card {
    background: var(--surface); border: 1px solid var(--border); border-radius: 16px;
    padding: clamp(14px, 2vw, 24px); margin-bottom: 20px;
    box-shadow: 0 5px 20px rgba(39, 75, 102, .045);
}
.player { position: sticky; top: 10px; z-index: 10; box-shadow: 0 10px 30px rgba(39, 75, 102, .14); }
h2 { font-size: 18px; margin: 0; }
.section-heading { display: flex; justify-content: space-between; align-items: center; gap: 12px; margin-bottom: 14px; }
.small { color: var(--muted); font-size: 13px; }
.video-wrap { width: 100%; background: #101820; border-radius: 12px; overflow: hidden; }
video { display: block; width: 100%; max-height: 52vh; aspect-ratio: __VIDEO_RATIO__; object-fit: contain; background: #101820; }
.notice { margin-top: 12px; padding: 12px 14px; border-radius: 10px; background: var(--orange-light); color: #8a4a0f; font-size: 13px; line-height: 1.5; }
.controls { display: flex; align-items: center; gap: 10px; margin-top: 14px; flex-wrap: wrap; }
button, select {
    border: 0; border-radius: 9px; padding: 10px 14px; background: var(--blue-light);
    color: #246f9f; font-weight: 700; font-size: 14px; cursor: pointer;
}
button:hover { filter: brightness(.97); }
.spacer { flex: 1; }
.time { color: var(--muted); font-size: 13px; min-width: 100px; text-align: right; }
.legend { display: flex; gap: 8px; align-items: center; color: var(--muted); font-size: 13px; }
.legend-dot { width: 10px; height: 10px; border-radius: 50%; background: var(--orange); }
.timeline { position: relative; height: 62px; margin: 14px 14px 0; cursor: pointer; touch-action: none; user-select: none; }
.track { position: absolute; top: 22px; left: 0; right: 0; height: 8px; border-radius: 10px; background: #dce6ed; overflow: hidden; }
.progress { height: 100%; width: 0; border-radius: inherit; background: var(--blue); }
.set-tick { position: absolute; top: 18px; width: 2px; height: 16px; background: #9db3c4; pointer-events: none; }
.set-label { position: absolute; top: 40px; font-size: 11px; color: var(--muted); transform: translateX(4px); pointer-events: none; white-space: nowrap; }
.marker {
    position: absolute; top: 13px; width: 24px; height: 24px; padding: 0;
    transform: translateX(-50%); border: 3px solid white; border-radius: 50%;
    background: var(--orange); box-shadow: 0 1px 6px #0003; z-index: 3;
}
.marker:hover, .marker.current { transform: translateX(-50%) scale(1.25); }
.playhead { position: absolute; top: 7px; left: 0; height: 38px; width: 2px; margin-left: -1px; background: #244f70; z-index: 4; pointer-events: none; }
.issue-list { display: grid; gap: 9px; }
.issue {
    display: flex; align-items: center; justify-content: space-between; gap: 12px; width: 100%;
    text-align: left; background: #f5f8fb; color: var(--ink); padding: 13px 15px; border: 1px solid var(--border);
}
.issue.active { background: var(--orange-light); border-color: var(--orange); }
.issue-name { font-weight: 700; }
.issue-meta { color: var(--muted); font-size: 13px; display: flex; gap: 14px; }
.empty { color: var(--muted); padding: 18px; background: #f5f8fb; border-radius: 10px; }
body.has-heart video { max-height: 38vh; }
/* With the heart graphs the player card is too tall to stick to the top:
   it would cover the form-issue list below it. */
body.has-heart .player { position: static; }
.heart { margin-top: 14px; padding-top: 12px; border-top: 1px solid var(--border); }
.heart-head { display: flex; align-items: baseline; gap: 12px; flex-wrap: wrap; margin-bottom: 6px; }
.heart-head h2 { font-size: 16px; }
.chart-label { color: var(--muted); font-size: 12px; margin: 8px 0 3px; }
.chart { display: block; width: 100%; height: 105px; cursor: pointer; }
.heart-missing { margin-top: 12px; }
@media (max-width: 650px) { .page { width: 94%; } .player { position: static; } }
</style>
</head>
<body>
<main class="page">
<header>
    <h1>Exercise Session Review</h1>
    <div class="subtitle">Watch your sets and jump straight to the moments your form slipped.</div>
</header>

<section class="card player">
    <div class="video-wrap">
        <video id="video" playsinline preload="metadata">
            <source src="__VIDEO_URL__" type="video/mp4">
        </video>
    </div>
    <div class="notice" id="notice" hidden></div>

    <div class="controls">
        <button id="play">&#9654; Play</button>
        <button id="back">&minus; 5s</button>
        <button id="forward">+ 5s</button>
        <button id="prev-issue">&#9664; Issue</button>
        <button id="next-issue">Issue &#9654;</button>
        <span class="spacer"></span>
        <select id="speed" aria-label="Playback speed">
            <option value="0.5">0.5x</option>
            <option value="1" selected>1x</option>
            <option value="1.5">1.5x</option>
            <option value="2">2x</option>
        </select>
        <span class="time" id="current-time">00:00 / __DURATION_LABEL__</span>
    </div>

    <div class="timeline" id="timeline" aria-label="Video timeline">
        <div class="track"><div class="progress" id="progress"></div></div>
        <div class="playhead" id="playhead"></div>
    </div>
    <div class="section-heading" style="margin:6px 0 0">
        <span class="small" id="issue-count"></span>
        <div class="legend"><span class="legend-dot"></span> Form issue &mdash; click a dot to jump there</div>
    </div>

    <div class="heart" id="heart" hidden>
        <div class="heart-head">
            <h2>Heart rate</h2>
            <span class="small" id="heart-summary"></span>
        </div>
        <div class="chart-label">Cleaned pulse signal &mdash; red dot = heartbeat, grey = low quality (ignored). 10 s window, centre line = now. Click to jump.</div>
        <canvas class="chart" id="pulse-chart"></canvas>
        <div class="chart-label">Heart rate (bpm) &mdash; dashed line = overall for the session</div>
        <canvas class="chart" id="hr-chart"></canvas>
    </div>
    <div class="small heart-missing" id="heart-missing" hidden>
        No heart-rate graph for this session (liveHR.py wasn't running, or the sensor gave no clean signal).
    </div>
</section>

<section class="card">
    <div class="section-heading">
        <h2>Recorded form issues</h2>
    </div>
    <div class="issue-list" id="issues"></div>
</section>
</main>

<script>
const events = __EVENTS__;
const sets = __SETS__;
const duration = __DURATION__;
const playable = __PLAYABLE__;
const videoName = "__VIDEO_URL__";
const LEAD_IN = 1.5;

const $ = (id) => document.getElementById(id);
const video = $("video");
const timeline = $("timeline");
const track = timeline.querySelector(".track");
const progress = $("progress");
const playhead = $("playhead");
const currentTime = $("current-time");
const playBtn = $("play");
const issues = $("issues");
const markerEls = [];
const itemEls = [];

function fmt(s) {
    s = Math.max(0, Math.floor(s || 0));
    return String(Math.floor(s / 60)).padStart(2, "0") + ":" + String(s % 60).padStart(2, "0");
}
function ratioOf(t) { return duration > 0 ? Math.max(0, Math.min(t / duration, 1)) : 0; }
function seek(t) { video.currentTime = Math.max(0, Math.min(t, duration)); updateUI(); }
function jumpToEvent(e) { seek(e.time - LEAD_IN); video.play().catch(() => {}); }

sets.forEach((s) => {
    const left = ratioOf(s.time) * 100 + "%";
    if (s.time > 0) {
        const tick = document.createElement("div");
        tick.className = "set-tick"; tick.style.left = left; timeline.appendChild(tick);
    }
    const label = document.createElement("div");
    label.className = "set-label"; label.style.left = left; label.textContent = "Set " + s.set;
    timeline.appendChild(label);
});

events.forEach((event) => {
    const marker = document.createElement("button");
    marker.className = "marker";
    marker.style.left = ratioOf(event.time) * 100 + "%";
    marker.title = "Set " + event.set + " — " + event.label + " (" + fmt(event.time) + ")";
    marker.setAttribute("aria-label", "Jump to " + event.label + " at " + fmt(event.time));
    marker.addEventListener("pointerdown", (e) => e.stopPropagation());
    marker.addEventListener("click", (e) => { e.stopPropagation(); jumpToEvent(event); });
    timeline.appendChild(marker);
    markerEls.push(marker);

    const item = document.createElement("button");
    item.className = "issue";
    item.innerHTML = '<span class="issue-name"></span><span class="issue-meta"><span class="s"></span><span class="t"></span></span>';
    item.querySelector(".issue-name").textContent = event.label;
    item.querySelector(".s").textContent = "Set " + event.set;
    item.querySelector(".t").textContent = fmt(event.time);
    item.addEventListener("click", () => { window.scrollTo({ top: 0, behavior: "smooth" }); jumpToEvent(event); });
    issues.appendChild(item);
    itemEls.push(item);
});

$("issue-count").textContent = events.length + (events.length === 1 ? " form issue" : " form issues");
if (events.length === 0) {
    const empty = document.createElement("div");
    empty.className = "empty";
    empty.textContent = "No form issues were recorded during this session. Nice work!";
    issues.appendChild(empty);
}

let dragging = false;
function seekFromPointer(e) {
    const r = track.getBoundingClientRect();
    const x = Math.max(0, Math.min(e.clientX - r.left, r.width));
    seek((x / r.width) * duration);
}
timeline.addEventListener("pointerdown", (e) => { dragging = true; timeline.setPointerCapture(e.pointerId); seekFromPointer(e); });
timeline.addEventListener("pointermove", (e) => { if (dragging) seekFromPointer(e); });
timeline.addEventListener("pointerup", () => { dragging = false; });
timeline.addEventListener("pointercancel", () => { dragging = false; });

// ---------------- Heart-rate graphs (10 s window following the video) ----------------
const heart = __HEART__;
const WINDOW = 10;
const CHART_PAD = { left: 42, right: 10, top: 8, bottom: 18 };
const pulseChart = $("pulse-chart");
const hrChart = $("hr-chart");

if (heart) {
    $("heart").hidden = false;
    document.body.classList.add("has-heart");
    $("heart-summary").textContent =
        (heart.overall_hr ? "Overall " + Math.round(heart.overall_hr) + " bpm · " : "") +
        heart.beats.filter((b) => b[2]).length + " clean beats · sensor file " + heart.source;
} else {
    $("heart-missing").hidden = false;
}

// First index whose time is >= t (rows are sorted by time).
function lowerBound(rows, t) {
    let lo = 0, hi = rows.length;
    while (lo < hi) { const mid = (lo + hi) >> 1; if (rows[mid][0] < t) lo = mid + 1; else hi = mid; }
    return lo;
}

function prepareCanvas(canvas) {
    const dpr = window.devicePixelRatio || 1;
    const w = canvas.clientWidth, h = canvas.clientHeight;
    if (canvas.width !== Math.round(w * dpr) || canvas.height !== Math.round(h * dpr)) {
        canvas.width = Math.round(w * dpr); canvas.height = Math.round(h * dpr);
    }
    const ctx = canvas.getContext("2d");
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, w, h);
    const plot = { x: CHART_PAD.left, y: CHART_PAD.top, w: w - CHART_PAD.left - CHART_PAD.right, h: h - CHART_PAD.top - CHART_PAD.bottom };
    return { ctx, plot };
}

function drawFrame(ctx, plot, start, yRange, yLabels) {
    const xOf = (t) => plot.x + ((t - start) / WINDOW) * plot.w;
    const yOf = (v) => plot.y + plot.h - ((v - yRange[0]) / (yRange[1] - yRange[0])) * plot.h;

    ctx.fillStyle = "#f7fafc"; ctx.fillRect(plot.x, plot.y, plot.w, plot.h);

    // Outside the video (before 0:00 / after the end)
    ctx.fillStyle = "#e9eff4";
    if (start < 0) ctx.fillRect(plot.x, plot.y, Math.min(xOf(0), plot.x + plot.w) - plot.x, plot.h);
    if (start + WINDOW > duration) { const x = Math.max(xOf(duration), plot.x); ctx.fillRect(x, plot.y, plot.x + plot.w - x, plot.h); }

    // Second grid lines, time labels every 2 s
    ctx.font = "10px Arial"; ctx.textAlign = "center"; ctx.textBaseline = "top";
    for (let s = Math.ceil(start); s <= start + WINDOW; s++) {
        const x = xOf(s);
        ctx.strokeStyle = "#e3ebf1"; ctx.lineWidth = 1;
        ctx.beginPath(); ctx.moveTo(x, plot.y); ctx.lineTo(x, plot.y + plot.h); ctx.stroke();
        if (s % 2 === 0 && s >= 0 && s <= duration) { ctx.fillStyle = "#8a9aab"; ctx.fillText(fmt(s), x, plot.y + plot.h + 4); }
    }

    // Set boundaries
    sets.forEach((s) => {
        if (s.time <= 0 || s.time < start || s.time > start + WINDOW) return;
        const x = xOf(s.time);
        ctx.strokeStyle = "#9db3c4"; ctx.setLineDash([4, 3]);
        ctx.beginPath(); ctx.moveTo(x, plot.y); ctx.lineTo(x, plot.y + plot.h); ctx.stroke();
        ctx.setLineDash([]);
        ctx.fillStyle = "#718397"; ctx.textAlign = "left"; ctx.fillText("Set " + s.set, x + 3, plot.y + 2);
    });

    // Y labels
    ctx.fillStyle = "#8a9aab"; ctx.textAlign = "right"; ctx.textBaseline = "middle";
    yLabels.forEach((v) => ctx.fillText(String(v), plot.x - 5, yOf(v)));

    return { xOf, yOf };
}

function drawPlayhead(ctx, plot) {
    const x = plot.x + plot.w / 2;
    ctx.strokeStyle = "#244f70"; ctx.lineWidth = 2;
    ctx.beginPath(); ctx.moveTo(x, plot.y); ctx.lineTo(x, plot.y + plot.h); ctx.stroke();
}

function drawPulse(start) {
    const { ctx, plot } = prepareCanvas(pulseChart);
    const { xOf, yOf } = drawFrame(ctx, plot, start, heart.pulse_range, []);
    const end = start + WINDOW;

    ctx.save();
    ctx.beginPath(); ctx.rect(plot.x, plot.y, plot.w, plot.h); ctx.clip();

    heart.pulse.forEach((seg) => {
        const i0 = Math.max(0, lowerBound(seg, start) - 1);
        const i1 = Math.min(seg.length, lowerBound(seg, end) + 1);
        if (i1 <= i0) return;

        // Low-quality stretches, shaded grey
        ctx.fillStyle = "rgba(113, 131, 151, 0.2)";
        let runStart = null;
        for (let i = i0; i < i1; i++) {
            if (seg[i][2] && runStart === null) runStart = seg[i][0];
            if ((!seg[i][2] || i === i1 - 1) && runStart !== null) {
                const x0 = xOf(runStart);
                ctx.fillRect(x0, plot.y, Math.max(1, xOf(seg[i][0]) - x0), plot.h);
                runStart = null;
            }
        }

        // Signal
        ctx.strokeStyle = "#398bc5"; ctx.lineWidth = 1.5;
        ctx.beginPath();
        for (let i = i0; i < i1; i++) {
            const x = xOf(seg[i][0]), y = yOf(seg[i][1]);
            if (i === i0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
        }
        ctx.stroke();
    });

    // Heartbeats: red dot = used, grey x = ignored
    const b0 = lowerBound(heart.beats, start), b1 = lowerBound(heart.beats, end);
    for (let i = b0; i < b1; i++) {
        const [t, v, good] = heart.beats[i];
        const x = xOf(t), y = yOf(v);
        if (good) {
            ctx.fillStyle = "#d64545"; ctx.beginPath(); ctx.arc(x, y, 3.5, 0, Math.PI * 2); ctx.fill();
        } else {
            ctx.strokeStyle = "#8a9aab"; ctx.lineWidth = 1.5; ctx.beginPath();
            ctx.moveTo(x - 3, y - 3); ctx.lineTo(x + 3, y + 3); ctx.moveTo(x + 3, y - 3); ctx.lineTo(x - 3, y + 3); ctx.stroke();
        }
    }
    ctx.restore();
    drawPlayhead(ctx, plot);
}

function drawHeartRate(start) {
    const { ctx, plot } = prepareCanvas(hrChart);
    const [lo, hi] = heart.hr_range;
    const step = hi - lo > 60 ? 20 : 10;
    const labels = [];
    for (let v = Math.ceil(lo / step) * step; v <= hi; v += step) labels.push(v);
    const { xOf, yOf } = drawFrame(ctx, plot, start, heart.hr_range, labels);
    const end = start + WINDOW;

    ctx.save();
    ctx.beginPath(); ctx.rect(plot.x, plot.y, plot.w, plot.h); ctx.clip();

    if (heart.overall_hr) {
        ctx.strokeStyle = "rgba(214, 69, 69, 0.6)"; ctx.lineWidth = 1; ctx.setLineDash([6, 4]);
        const y = yOf(heart.overall_hr);
        ctx.beginPath(); ctx.moveTo(plot.x, y); ctx.lineTo(plot.x + plot.w, y); ctx.stroke();
        ctx.setLineDash([]);
    }

    const i0 = Math.max(0, lowerBound(heart.hr, start) - 1);
    const i1 = Math.min(heart.hr.length, lowerBound(heart.hr, end) + 1);

    // Line between beats, broken across gaps (breaks, ignored stretches)
    ctx.strokeStyle = "#d64545"; ctx.lineWidth = 1.5; ctx.beginPath();
    for (let i = i0; i < i1; i++) {
        const x = xOf(heart.hr[i][0]), y = yOf(heart.hr[i][1]);
        if (i === i0 || heart.hr[i][0] - heart.hr[i - 1][0] > 3) ctx.moveTo(x, y); else ctx.lineTo(x, y);
    }
    ctx.stroke();
    ctx.fillStyle = "#d64545";
    for (let i = i0; i < i1; i++) {
        ctx.beginPath(); ctx.arc(xOf(heart.hr[i][0]), yOf(heart.hr[i][1]), 3, 0, Math.PI * 2); ctx.fill();
    }
    ctx.restore();
    drawPlayhead(ctx, plot);
}

function drawHeart(t) {
    if (!heart) return;
    const start = t - WINDOW / 2;
    drawPulse(start);
    drawHeartRate(start);
}

[pulseChart, hrChart].forEach((canvas) => {
    canvas.addEventListener("click", (e) => {
        const r = canvas.getBoundingClientRect();
        const plotW = r.width - CHART_PAD.left - CHART_PAD.right;
        const start = (video.currentTime || 0) - WINDOW / 2;
        seek(start + ((e.clientX - r.left - CHART_PAD.left) / plotW) * WINDOW);
    });
});
window.addEventListener("resize", () => drawHeart(video.currentTime || 0));

function updateUI() {
    const t = video.currentTime || 0;
    drawHeart(t);
    const r = ratioOf(t);
    progress.style.width = r * 100 + "%";
    playhead.style.left = r * 100 + "%";
    currentTime.textContent = fmt(t) + " / " + fmt(duration);
    playBtn.innerHTML = video.paused ? "&#9654; Play" : "&#10074;&#10074; Pause";
    let active = -1;
    events.forEach((e, i) => { if (e.time <= t + 0.05) active = i; });
    const on = active >= 0 && t - events[active].time < 3;
    itemEls.forEach((el, i) => el.classList.toggle("active", on && i === active));
    markerEls.forEach((el, i) => el.classList.toggle("current", on && i === active));
}
function loop() { updateUI(); if (!video.paused && !video.ended) requestAnimationFrame(loop); }

video.addEventListener("play", () => requestAnimationFrame(loop));
["pause", "ended", "seeked", "timeupdate", "loadedmetadata"].forEach((n) => video.addEventListener(n, updateUI));

playBtn.addEventListener("click", () => { if (video.paused) video.play().catch(() => {}); else video.pause(); });
$("back").addEventListener("click", () => seek(video.currentTime - 5));
$("forward").addEventListener("click", () => seek(video.currentTime + 5));
$("speed").addEventListener("change", (e) => { video.playbackRate = Number(e.target.value); });
$("next-issue").addEventListener("click", () => {
    const next = events.find((e) => e.time - LEAD_IN > video.currentTime + 0.3);
    if (next) jumpToEvent(next);
});
$("prev-issue").addEventListener("click", () => {
    const earlier = events.filter((e) => e.time - LEAD_IN < video.currentTime - 0.3);
    if (earlier.length) jumpToEvent(earlier[earlier.length - 1]);
});
document.addEventListener("keydown", (e) => {
    const tag = (e.target.tagName || "").toLowerCase();
    if (tag === "select" || tag === "input") return;
    if (e.code === "Space" && tag !== "button") { e.preventDefault(); playBtn.click(); }
    if (e.code === "ArrowLeft") seek(video.currentTime - 5);
    if (e.code === "ArrowRight") seek(video.currentTime + 5);
});

function showNotice(message) {
    const n = $("notice");
    n.hidden = false;
    n.textContent = message + " Keep the .mp4 and .html files in the same folder.";
}
if (!playable) {
    showNotice("This video was saved in a format most browsers can't play (no ffmpeg was found).");
}
video.addEventListener("error", () => showNotice("The video couldn't be loaded."), true);

updateUI();
</script>
</body>
</html>
"""

        # The video is referenced by file name, so the .html and .mp4 work
        # when opened straight from the folder (double-click the .html).
        html = html.replace("__VIDEO_URL__", escape(video_filename, quote=True))
        html = html.replace("__VIDEO_RATIO__", f"{width} / {height}")
        html = html.replace("__DURATION_LABEL__", self.format_time(duration))
        html = html.replace("__DURATION__", f"{duration:.3f}")
        html = html.replace("__EVENTS__", as_json(events))
        html = html.replace("__SETS__", as_json(sets))
        html = html.replace("__PLAYABLE__", "true" if playable else "false")
        html = html.replace("__HEART__", as_json(heart))

        with open(report_path, "w", encoding="utf-8") as file:
            file.write(html)

    # ------------------------------------------------------------------
    # Discard
    # ------------------------------------------------------------------

    def discard(self):
        with self.lock:
            if self.writer is not None:
                self.writer.release()
                self.writer = None

            self.recording = False
            self.paused = False
            self.finished = True

            paths = [
                self.raw_video_path,
                self.raw_video_path.replace("raw_session_", "annotated_")
                if self.raw_video_path else None,
                self.final_video_path,
                self.report_path,
            ]

        for path in paths:
            if path and os.path.exists(path):
                os.remove(path)