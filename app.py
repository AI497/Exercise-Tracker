import os
import cv2
import mediapipe as mp
import time
import threading

from flask import Flask, Response, jsonify, send_from_directory

from joint_calculations import toVector, jointAngle2D, jointAngle3D

from exercise_detection import (
    CurlTracker,
    RepCounterArms,
    WristTracker,
    ShoulderTracker
)

from report_generator import SessionRecorder


# --------------------------------------------------
# FLASK SETUP
# --------------------------------------------------

app = Flask(__name__)

stop_event = threading.Event()
reset_trackers_event = threading.Event()

frame_lock = threading.Lock()
feedback_lock = threading.Lock()

latest_frame = None
feedback_message = "Waiting for session..."

camera_thread = None
camera_status = "stopped"

# Video recorder
recorder = None

# Reports folder
REPORTS_FOLDER = os.path.join(
    os.path.dirname(os.path.abspath(__file__)),
    "reports"
)

os.makedirs(REPORTS_FOLDER, exist_ok=True)

# --------------------------------------------------
# BACKGROUND EXPORT STATE
# --------------------------------------------------

export_lock = threading.Lock()
export_thread = None

export_state = {
    "status": "idle",
    "message": "",
    "report_url": None,
    "filename": None,
    "video_filename": None,
    "error": None
}


# --------------------------------------------------
# EXERCISE SETTINGS
# --------------------------------------------------

REP_TARGET = 9

right_reps = 0
left_reps = 0

right_complete = False
left_complete = False

# Framing information shared with website.
in_frame = False
frame_check_active = True

# Required landmarks for dumbbell curls.
FRAME_LANDMARKS = [11, 12, 13, 14, 15, 16]

# Minimum landmark visibility confidence.
VISIBILITY_THRESHOLD = 0.5

# Keep person away from edges of frame.
FRAME_MARGIN = 0.05


# --------------------------------------------------
# MEDIAPIPE SETUP
# --------------------------------------------------

BaseOptions = mp.tasks.BaseOptions
PoseLandmarker = mp.tasks.vision.PoseLandmarker
PoseLandmarkerOptions = mp.tasks.vision.PoseLandmarkerOptions
RunningMode = mp.tasks.vision.RunningMode

options = PoseLandmarkerOptions(
    base_options=BaseOptions(
        model_asset_path="pose_landmarker_lite.task"
    ),
    running_mode=RunningMode.VIDEO,
    num_poses=3
)

face_landmarks = [
    0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10
]


# --------------------------------------------------
# CHECK WHETHER PERSON IS IN FRAME
# --------------------------------------------------

def check_person_in_frame(landmarks):

    for index in FRAME_LANDMARKS:

        landmark = landmarks[index]

        if landmark.visibility < VISIBILITY_THRESHOLD:
            return False

        if not (
            FRAME_MARGIN <= landmark.x <= 1 - FRAME_MARGIN
            and FRAME_MARGIN <= landmark.y <= 1 - FRAME_MARGIN
        ):
            return False

    return True


# --------------------------------------------------
# CAMERA PROCESSING
# --------------------------------------------------

def camera_loop():

    global latest_frame
    global camera_status
    global feedback_message

    global right_reps, left_reps
    global right_complete, left_complete

    global in_frame, frame_check_active
    global recorder

    camera = cv2.VideoCapture(0)

    if not camera.isOpened():

        print("Could not access camera.")
        camera_status = "error"

        with feedback_lock:
            feedback_message = "Could not access camera."
            in_frame = False

        camera.release()
        return

    print("Camera started!")
    camera_status = "running"

    try:

        with PoseLandmarker.create_from_options(options) as landmarker:

            start_time = time.monotonic()

            # ----------------------------------
            # INITIALIZE EXERCISE TRACKERS
            # ----------------------------------

            trackerRE = CurlTracker()
            repCounterRE = RepCounterArms()

            trackerLE = CurlTracker()
            repCounterLE = RepCounterArms()

            right_wristCondition = WristTracker()
            left_wristCondition = WristTracker()

            right_ShoulderTracker = ShoulderTracker()
            left_ShoulderTracker = ShoulderTracker()

            # True once the person has actually left the frame, so the
            # "back in frame" message is shown once on return, instead of
            # on every frame (which overwrote the form feedback).
            was_out_of_frame = False

            while not stop_event.is_set():

                # ----------------------------------
                # RESET TRACKERS FOR NEXT SET
                # ----------------------------------

                if reset_trackers_event.is_set():

                    trackerRE = CurlTracker()
                    repCounterRE = RepCounterArms()

                    trackerLE = CurlTracker()
                    repCounterLE = RepCounterArms()

                    right_wristCondition = WristTracker()
                    left_wristCondition = WristTracker()

                    right_ShoulderTracker = ShoulderTracker()
                    left_ShoulderTracker = ShoulderTracker()

                    with feedback_lock:

                        right_reps = 0
                        left_reps = 0

                        right_complete = False
                        left_complete = False

                        in_frame = False
                        frame_check_active = True

                        feedback_message = "Let's begin!"

                    reset_trackers_event.clear()

                # ----------------------------------
                # READ CAMERA FRAME
                # ----------------------------------

                success, frame = camera.read()

                if not success:
                    print("Could not read camera frame.")
                    break

                frame = cv2.flip(frame, 1)

                # Start recording on the first frame.
                if recorder is not None and not recorder.recording:
                    recorder.start(frame)

                rgb_frame = cv2.cvtColor(
                    frame,
                    cv2.COLOR_BGR2RGB
                )

                mp_image = mp.Image(
                    image_format=mp.ImageFormat.SRGB,
                    data=rgb_frame
                )

                timestamp_ms = int(
                    (time.monotonic() - start_time) * 1000
                )

                result = landmarker.detect_for_video(
                    mp_image,
                    timestamp_ms
                )

                # ----------------------------------
                # DETERMINE WHETHER FRAME CHECK IS ACTIVE
                # ----------------------------------

                with feedback_lock:

                    frame_check_active = not (
                        right_complete and left_complete
                    )

                # ----------------------------------
                # COUNT DETECTED PEOPLE
                # ----------------------------------

                person_count = len(result.pose_landmarks)

                pose_detected = person_count > 0
                multiple_people = person_count > 1

                person_in_frame = False

                if pose_detected:

                    # Use first detected person for tracking.
                    pose_landmarks = result.pose_landmarks[0]
                    world = result.pose_world_landmarks[0]

                    if not multiple_people:

                        person_in_frame = check_person_in_frame(
                            pose_landmarks
                        )

                # ----------------------------------
                # UPDATE FRAME STATUS AND FEEDBACK
                # ----------------------------------

                if frame_check_active:

                    with feedback_lock:

                        if multiple_people:

                            in_frame = False
                            was_out_of_frame = True

                            feedback_message = (
                                "Only one person should be in the frame."
                            )

                        elif not person_in_frame:

                            in_frame = False
                            was_out_of_frame = True

                            feedback_message = (
                                "Please come into the frame."
                            )

                        else:

                            in_frame = True

                            # Only announce the return once. Otherwise
                            # leave the current feedback alone so form
                            # messages stay on screen.
                            if was_out_of_frame:

                                feedback_message = (
                                    "You're back in frame. "
                                    "Continue your exercise."
                                )

                                was_out_of_frame = False

                else:

                    # During breaks, don't interrupt feedback.
                    with feedback_lock:
                        in_frame = True

                # ----------------------------------
                # DEFAULT FORM STATUSES
                # ----------------------------------

                right_wrist_status = "Good"
                left_wrist_status = "Good"

                right_shoulder_status = "Good"
                left_shoulder_status = "Good"

                # ----------------------------------
                # EXERCISE TRACKING
                # ----------------------------------

                if (
                    pose_detected
                    and not multiple_people
                    and person_in_frame
                    and frame_check_active
                ):

                    right_shoulder = pose_landmarks[11]
                    right_elbow = pose_landmarks[13]
                    right_wrist = pose_landmarks[15]

                    right_wrist_depth = world[15]
                    right_index_depth = world[19]

                    right_hip = world[23]
                    right_shoulder_depth = world[11]
                    right_elbow_depth = world[13]

                    left_shoulder = pose_landmarks[12]
                    left_elbow = pose_landmarks[14]
                    left_wrist = pose_landmarks[16]

                    left_wrist_depth = world[16]
                    left_index_depth = world[20]

                    left_hip = world[24]
                    left_shoulder_depth = world[12]
                    left_elbow_depth = world[14]

                    # ----------------------------------
                    # VECTOR CALCULATIONS
                    # ----------------------------------

                    vectorRS_RE = toVector(
                        right_shoulder, right_elbow
                    )

                    vectorRW_RE = toVector(
                        right_wrist, right_elbow
                    )

                    vectorRE_RW = toVector(
                        right_elbow_depth, right_wrist_depth
                    )

                    vectorRI_RW = toVector(
                        right_index_depth, right_wrist_depth
                    )

                    vectorRH_RS = toVector(
                        right_hip, right_shoulder_depth
                    )

                    vectorRE_RS = toVector(
                        right_elbow_depth, right_shoulder_depth
                    )

                    vectorLS_LE = toVector(
                        left_shoulder, left_elbow
                    )

                    vectorLW_LE = toVector(
                        left_wrist, left_elbow
                    )

                    vectorLE_LW = toVector(
                        left_elbow_depth, left_wrist_depth
                    )

                    vectorLI_LW = toVector(
                        left_index_depth, left_wrist_depth
                    )

                    vectorLH_LS = toVector(
                        left_hip, left_shoulder_depth
                    )

                    vectorLE_LS = toVector(
                        left_elbow_depth, left_shoulder_depth
                    )

                    # ----------------------------------
                    # JOINT ANGLES
                    # ----------------------------------

                    angleRE = jointAngle2D(
                        vectorRS_RE, vectorRW_RE
                    )

                    angleLE = jointAngle2D(
                        vectorLS_LE, vectorLW_LE
                    )

                    angleRW = jointAngle3D(
                        vectorRE_RW, vectorRI_RW
                    )

                    angleLW = jointAngle3D(
                        vectorLE_LW, vectorLI_LW
                    )

                    angleRS = jointAngle3D(
                        vectorRH_RS, vectorRE_RS
                    )

                    angleLS = jointAngle3D(
                        vectorLH_LS, vectorLE_LS
                    )

                    # ----------------------------------
                    # FORM TRACKING
                    # ----------------------------------

                    right_wrist_status = right_wristCondition.update(
                        angleRW
                    )

                    left_wrist_status = left_wristCondition.update(
                        angleLW
                    )

                    right_shoulder_status = right_ShoulderTracker.update(
                        angleRS
                    )

                    left_shoulder_status = left_ShoulderTracker.update(
                        angleLS
                    )

                    movementRE = trackerRE.update(
                        angleRE,
                        timestamp_ms / 1000
                    )

                    movementLE = trackerLE.update(
                        angleLE,
                        timestamp_ms / 1000
                    )

                    # ----------------------------------
                    # CHECK FORM FLAGS
                    # ----------------------------------

                    repCounterRE.update_form_flags(
                        shoulder_flag=(right_shoulder_status == "Bad"),
                        wrist_flag=(right_wrist_status == "Bad")
                    )

                    repCounterLE.update_form_flags(
                        shoulder_flag=(left_shoulder_status == "Bad"),
                        wrist_flag=(left_wrist_status == "Bad")
                    )

                    # ----------------------------------
                    # COUNT VALID REPETITIONS
                    # ----------------------------------

                    repsRE = repCounterRE.countRep(
                        movementRE, angleRE
                    )

                    repsLE = repCounterLE.countRep(
                        movementLE, angleLE
                    )

                    current_right_reps = min(repsRE, REP_TARGET)
                    current_left_reps = min(repsLE, REP_TARGET)

                    current_right_complete = (
                        current_right_reps >= REP_TARGET
                    )

                    current_left_complete = (
                        current_left_reps >= REP_TARGET
                    )

                    with feedback_lock:

                        right_reps = current_right_reps
                        left_reps = current_left_reps

                        right_complete = current_right_complete
                        left_complete = current_left_complete

                        if (
                            current_right_complete
                            and current_left_complete
                        ):

                            feedback_message = (
                                "Great! Now take a break."
                            )

                        else:

                            messages = [
                                repCounterRE.message,
                                repCounterLE.message,
                                right_wristCondition.message,
                                left_wristCondition.message,
                                right_ShoulderTracker.message,
                                left_ShoulderTracker.message
                            ]

                            for message in messages:

                                if message is not None:

                                    feedback_message = message
                                    break

                    # ----------------------------------
                    # DISPLAY DEBUG TEXT
                    # ----------------------------------

                    cv2.putText(
                        frame,
                        f"Right Elbow: {angleRE:.0f}",
                        (20, 40),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.5,
                        (0, 0, 0),
                        2
                    )

                    cv2.putText(
                        frame,
                        f"Left Elbow: {angleLE:.0f}",
                        (20, 20),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.5,
                        (0, 0, 0),
                        2
                    )

                    cv2.putText(
                        frame,
                        f"Right Movement: {movementRE}",
                        (20, 90),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.7,
                        (0, 0, 0),
                        2
                    )

                    cv2.putText(
                        frame,
                        f"Left Movement: {movementLE}",
                        (20, 70),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.7,
                        (0, 0, 0),
                        2
                    )

                    cv2.putText(
                        frame,
                        f"Right Reps: {current_right_reps}/{REP_TARGET}",
                        (20, 110),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.7,
                        (0, 0, 0),
                        2
                    )

                    cv2.putText(
                        frame,
                        f"Left Reps: {current_left_reps}/{REP_TARGET}",
                        (20, 130),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.7,
                        (0, 0, 0),
                        2
                    )

                # ----------------------------------
                # DRAW POSE SKELETON
                # ----------------------------------

                if pose_detected:

                    pose_landmarks = result.pose_landmarks[0]

                    connections = (
                        mp.tasks.vision.PoseLandmarksConnections
                        .POSE_LANDMARKS
                    )

                    h, w, _ = frame.shape

                    for connection in connections:

                        if (
                            connection.start in face_landmarks
                            or connection.end in face_landmarks
                        ):
                            continue

                        start = pose_landmarks[connection.start]
                        end = pose_landmarks[connection.end]

                        x1 = int(start.x * w)
                        y1 = int(start.y * h)

                        x2 = int(end.x * w)
                        y2 = int(end.y * h)

                        cv2.line(
                            frame,
                            (x1, y1),
                            (x2, y2),
                            (0, 255, 0)
                            if person_in_frame and not multiple_people
                            else (0, 0, 255),
                            2
                        )

                    for i, landmark in enumerate(pose_landmarks):

                        if i in face_landmarks:
                            continue

                        x = int(landmark.x * w)
                        y = int(landmark.y * h)

                        cv2.circle(
                            frame,
                            (x, y),
                            5,
                            (0, 0, 255),
                            -1
                        )

                # ----------------------------------
                # DISPLAY MULTIPLE-PERSON WARNING
                # ----------------------------------

                if multiple_people and frame_check_active:

                    cv2.putText(
                        frame,
                        "ONLY ONE PERSON SHOULD BE IN THE FRAME",
                        (20, 40),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.7,
                        (0, 0, 255),
                        2
                    )

                # ----------------------------------
                # RECORD FORM EVENTS AND VIDEO
                # ----------------------------------

                if recorder is not None and recorder.recording:

                    if not recorder.paused:

                        if (
                            pose_detected
                            and not multiple_people
                            and person_in_frame
                            and frame_check_active
                        ):

                            recorder.record_form_status({
                                "Right wrist": right_wrist_status,
                                "Left wrist": left_wrist_status,
                                "Right shoulder": right_shoulder_status,
                                "Left shoulder": left_shoulder_status
                            })

                        recorder.write_frame(frame)

                # ----------------------------------
                # ENCODE FRAME FOR WEBSITE
                # ----------------------------------

                success, buffer = cv2.imencode(
                    ".jpg",
                    frame
                )

                if success:

                    with frame_lock:
                        latest_frame = buffer.tobytes()

    except Exception as error:

        print("Camera processing error:", error)
        camera_status = "error"

        with feedback_lock:
            feedback_message = "Camera processing error."
            in_frame = False

    finally:

        camera.release()

        with frame_lock:
            latest_frame = None

        if camera_status != "error":
            camera_status = "stopped"

        print("Camera stopped!")


# --------------------------------------------------
# FLASK ROUTES
# --------------------------------------------------

@app.route("/health", methods=["GET"])
def health():

    return jsonify({
        "status": "online",
        "message": "Exercise Tracker Flask server is running."
    })


# --------------------------------------------------
# START SESSION
# --------------------------------------------------

@app.route("/start", methods=["POST"])
def start_camera():

    global camera_thread
    global camera_status
    global feedback_message

    global right_reps, left_reps
    global right_complete, left_complete

    global in_frame, frame_check_active
    global recorder
    global export_state

    # Do not start a new session while an export is running.
    with export_lock:

        if export_state["status"] == "processing":
            return jsonify({
                "status": "export_in_progress"
            }), 409

    if camera_thread is not None and camera_thread.is_alive():
        return jsonify({
            "status": "already_running"
        })

    stop_event.clear()
    reset_trackers_event.clear()

    camera_status = "starting"

    # Create a fresh recorder for this workout.
    recorder = SessionRecorder(
        output_folder="reports",
        fps=20
    )

    # Reset previous export information.
    with export_lock:

        export_state = {
            "status": "idle",
            "message": "",
            "report_url": None,
            "filename": None,
            "video_filename": None,
            "error": None
        }

    with feedback_lock:

        feedback_message = "Get ready to begin!"

        right_reps = 0
        left_reps = 0

        right_complete = False
        left_complete = False

        in_frame = False
        frame_check_active = True

    camera_thread = threading.Thread(
        target=camera_loop,
        daemon=True
    )

    camera_thread.start()

    return jsonify({
        "status": "starting"
    })


# --------------------------------------------------
# PAUSE RECORDING DURING BREAK
# --------------------------------------------------

@app.route("/pause_recording", methods=["POST"])
def pause_recording():

    if recorder is not None and recorder.recording:
        recorder.pause()

    return jsonify({
        "status": "recording_paused"
    })


# --------------------------------------------------
# START NEXT SET
# --------------------------------------------------

@app.route("/next_set", methods=["POST"])
def next_set():

    global feedback_message

    global right_reps, left_reps
    global right_complete, left_complete

    global in_frame, frame_check_active

    if camera_thread is None or not camera_thread.is_alive():
        return jsonify({
            "status": "camera_not_running"
        }), 409

    if recorder is None or not recorder.recording:
        return jsonify({
            "status": "recording_not_active"
        }), 409

    with feedback_lock:

        right_reps = 0
        left_reps = 0

        right_complete = False
        left_complete = False

        in_frame = False
        frame_check_active = True

        feedback_message = "Let's begin!"

    reset_trackers_event.set()

    # Resume recording for the next set.
    recorder.resume()

    return jsonify({
        "status": "next_set_started"
    })


# --------------------------------------------------
# BACKGROUND EXPORT WORKER
# --------------------------------------------------

def export_worker():

    global camera_status
    global feedback_message
    global export_state

    try:

        # Stop camera processing.
        stop_event.set()

        # Wait for camera processing and video writing to finish.
        if camera_thread is not None and camera_thread.is_alive():
            camera_thread.join()

        if recorder is None:
            raise RuntimeError("No recording was found.")

        with export_lock:
            export_state["message"] = "Preparing your recording..."

        # Finalize the recording and generate the HTML report.
        result = recorder.finish()

        report_filename = os.path.basename(
            result["report_path"]
        )

        video_filename = os.path.basename(
            result["video_path"]
        )

        with export_lock:

            export_state.update({
                "status": "completed",
                "message": "Your exercise review is ready.",
                "report_url": (
                    f"http://127.0.0.1:5000/reports/{report_filename}"
                ),
                "filename": report_filename,
                "video_filename": video_filename,
                "error": None
            })

        camera_status = "completed"

        with feedback_lock:
            feedback_message = (
                "Your exercise review is ready."
            )

        print("\nExercise review successfully exported:")
        print(result["report_path"])
        print(result["video_path"])

    except Exception as error:

        print("\nExercise review export error:", error)

        with export_lock:

            export_state.update({
                "status": "error",
                "message": "The export failed.",
                "error": str(error)
            })

        camera_status = "error"

        with feedback_lock:
            feedback_message = "Exercise review export failed."


# --------------------------------------------------
# START BACKGROUND EXPORT
# --------------------------------------------------

@app.route("/complete_workout", methods=["POST"])
def complete_workout():

    global export_thread
    global export_state

    with export_lock:

        # An export is already running.
        if export_state["status"] == "processing":

            return jsonify({
                "status": "processing",
                "message": export_state["message"]
            }), 202

        # The report has already been exported.
        if export_state["status"] == "completed":

            return jsonify(
                dict(export_state)
            )

        if recorder is None:

            return jsonify({
                "status": "error",
                "message": "No recording was found."
            }), 400

        export_state = {
            "status": "processing",
            "message": "Preparing your recording...",
            "report_url": None,
            "filename": None,
            "video_filename": None,
            "error": None
        }

        # Start the export without blocking the Flask request.
        export_thread = threading.Thread(
            target=export_worker,
            daemon=True
        )

        export_thread.start()

    # Respond immediately. The frontend checks /export_status.
    return jsonify({
        "status": "processing",
        "message": "Your exercise review is being prepared."
    }), 202


# --------------------------------------------------
# CHECK EXPORT STATUS
# --------------------------------------------------

@app.route("/export_status", methods=["GET"])
def get_export_status():

    with export_lock:
        return jsonify(
            dict(export_state)
        )


# --------------------------------------------------
# SERVE HTML REPORT AND VIDEO FILES
# --------------------------------------------------

@app.route("/reports/<path:filename>", methods=["GET"])
def serve_report_file(filename):

    return send_from_directory(
        REPORTS_FOLDER,
        filename
    )


# --------------------------------------------------
# STOP SESSION WITHOUT EXPORTING
# --------------------------------------------------

@app.route("/stop", methods=["POST"])
def stop_camera():

    global feedback_message
    global camera_status

    global in_frame, frame_check_active
    global recorder

    # Do not discard a recording while it is being exported.
    with export_lock:

        if export_state["status"] == "processing":

            return jsonify({
                "status": "export_in_progress",
                "message": "Please wait for the export to finish."
            }), 409

    stop_event.set()

    if camera_thread is not None:
        camera_thread.join(timeout=10)

    if camera_thread is not None and camera_thread.is_alive():

        return jsonify({
            "status": "error",
            "message": "Camera did not stop in time."
        }), 500

    # Manual stop discards the unfinished recording.
    if recorder is not None:
        recorder.discard()

    with feedback_lock:

        feedback_message = "Waiting for session..."

        in_frame = False
        frame_check_active = True

    camera_status = "stopped"

    return jsonify({
        "status": "stopped"
    })


# --------------------------------------------------
# VIDEO FEED
# --------------------------------------------------

@app.route("/video_feed", methods=["GET"])
def video_feed():

    def generate():

        while True:

            with frame_lock:
                frame = latest_frame

            if frame is not None:

                yield (
                    b"--frame\r\n"
                    b"Content-Type: image/jpeg\r\n\r\n"
                    + frame
                    + b"\r\n"
                )

            if (
                stop_event.is_set()
                and (
                    camera_thread is None
                    or not camera_thread.is_alive()
                )
            ):
                break

            time.sleep(0.03)

    return Response(
        generate(),
        mimetype="multipart/x-mixed-replace; boundary=frame"
    )


# --------------------------------------------------
# CAMERA STATUS
# --------------------------------------------------

@app.route("/status", methods=["GET"])
def status():

    return jsonify({
        "status": camera_status
    })


# --------------------------------------------------
# FEEDBACK AND REPETITION COUNTS
# --------------------------------------------------

@app.route("/feedback", methods=["GET"])
def get_feedback():

    with feedback_lock:

        message = feedback_message

        current_right_reps = right_reps
        current_left_reps = left_reps

        current_right_complete = right_complete
        current_left_complete = left_complete

        current_in_frame = in_frame
        current_frame_check_active = frame_check_active

    return jsonify({

        "message": message,

        "right_reps": current_right_reps,
        "left_reps": current_left_reps,

        "right_complete": current_right_complete,
        "left_complete": current_left_complete,

        "in_frame": current_in_frame,
        "frame_check_active": current_frame_check_active

    })


# --------------------------------------------------
# CORS
# --------------------------------------------------

@app.after_request
def allow_local_website(response):

    response.headers["Access-Control-Allow-Origin"] = "*"

    response.headers["Access-Control-Allow-Methods"] = (
        "GET, POST, OPTIONS"
    )

    response.headers["Access-Control-Allow-Headers"] = (
        "Content-Type"
    )

    return response


# --------------------------------------------------
# START FLASK SERVER
# --------------------------------------------------

if __name__ == "__main__":

    print("\nStarting Exercise Tracker server...")
    print("\nRegistered Flask routes:")

    for route in app.url_map.iter_rules():
        print(f"  {route.rule}  ->  {route.endpoint}")

    print("\nServer running at http://127.0.0.1:5000\n")

    app.run(
        host="127.0.0.1",
        port=5000,
        threaded=True,
        debug=False,
        use_reloader=False
    )