
import cv2
import mediapipe as mp
import time

from joint_calculations import toVector
from joint_calculations import jointAngle2D
from joint_calculations import jointAngle3D

from exercise_detection import CurlTracker
from exercise_detection import RepCounterArms
from exercise_detection import WristTracker
from exercise_detection import ShoulderTracker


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


# --------------------------------------------------
# CAMERA SETUP
# --------------------------------------------------

camera = cv2.VideoCapture(0)

face_landmarks = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10]


# --------------------------------------------------
# EXERCISE TRACKERS
# --------------------------------------------------

trackerRE = CurlTracker()
repCounterRE = RepCounterArms()

trackerLE = CurlTracker()
repCounterLE = RepCounterArms()

right_wristCondition = WristTracker()
left_wristCondition = WristTracker()

right_ShoulderTracker = ShoulderTracker()
left_ShoulderTracker = ShoulderTracker()


# --------------------------------------------------
# CAMERA PROCESSING
# --------------------------------------------------

with PoseLandmarker.create_from_options(options) as landmarker:

    start_time = time.monotonic()

    while camera.isOpened():

        success, frame = camera.read()

        if not success:
            print("Could not access camera")
            break

        frame = cv2.flip(frame, 1)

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

        # ------------------------------------------
        # COUNT DETECTED PEOPLE
        # ------------------------------------------

        person_count = len(result.pose_landmarks)

        # ------------------------------------------
        # MULTIPLE PEOPLE DETECTED
        # ------------------------------------------

        if person_count > 1:

            cv2.putText(
                frame,
                "ONLY ONE PERSON SHOULD BE IN THE FRAME",
                (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 0, 255),
                2
            )

            cv2.putText(
                frame,
                f"People detected: {person_count}",
                (20, 75),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 0, 255),
                2
            )

            # Do not perform exercise tracking.
            # Existing repetition counts are preserved.

        # ------------------------------------------
        # EXACTLY ONE PERSON DETECTED
        # ------------------------------------------

        elif person_count == 1:

            pose_landmarks = result.pose_landmarks[0]
            world = result.pose_world_landmarks[0]

            # --------------------------------------
            # RETRIEVE BODY LANDMARKS
            # --------------------------------------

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

            # --------------------------------------
            # VECTOR CALCULATIONS
            # --------------------------------------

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

            # --------------------------------------
            # JOINT ANGLES
            # --------------------------------------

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

            # --------------------------------------
            # WRIST AND SHOULDER FORM CHECKS
            # --------------------------------------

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

            # --------------------------------------
            # DISPLAY ELBOW ANGLES
            # --------------------------------------

            cv2.putText(
                frame,
                f"Right Elbow Angle: {angleRE:.0f}",
                (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (0, 0, 0),
                2
            )

            cv2.putText(
                frame,
                f"Left Elbow Angle: {angleLE:.0f}",
                (20, 20),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (0, 0, 0),
                2
            )

            # --------------------------------------
            # MOVEMENT TRACKING
            # --------------------------------------

            movementRE = trackerRE.update(
                angleRE,
                timestamp_ms / 1000
            )

            movementLE = trackerLE.update(
                angleLE,
                timestamp_ms / 1000
            )

            cv2.putText(
                frame,
                f"Movement: {movementRE}",
                (20, 90),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 0, 0),
                2
            )

            cv2.putText(
                frame,
                f"Movement: {movementLE}",
                (20, 70),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 0, 0),
                2
            )

            # --------------------------------------
            # REP COUNTING
            # --------------------------------------

            repsRE = repCounterRE.countRep(
                movementRE, angleRE
            )

            repsLE = repCounterLE.countRep(
                movementLE, angleLE
            )

            cv2.putText(
                frame,
                f"Right Arm Reps: {repsRE}",
                (20, 110),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 0, 0),
                2
            )

            cv2.putText(
                frame,
                f"Left Arm Reps: {repsLE}",
                (20, 130),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 0, 0),
                2
            )

            # --------------------------------------
            # DISPLAY WRIST AND SHOULDER ANGLES
            # --------------------------------------

            cv2.putText(
                frame,
                f"Right Wrist Angle: {angleRW:.1f}",
                (20, 150),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 0, 255),
                2
            )

            cv2.putText(
                frame,
                f"Left Wrist Angle: {angleLW:.1f}",
                (20, 175),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 0, 255),
                2
            )

            cv2.putText(
                frame,
                f"Right Shoulder Angle: {angleRS:.1f}",
                (20, 200),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 0, 255),
                2
            )

            cv2.putText(
                frame,
                f"Left Shoulder Angle: {angleLS:.1f}",
                (20, 225),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 0, 255),
                2
            )

            # --------------------------------------
            # DRAW THE PERSON'S SKELETON
            # --------------------------------------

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
                    (0, 255, 0),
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

        # ------------------------------------------
        # NO PEOPLE DETECTED
        # ------------------------------------------

        else:

            cv2.putText(
                frame,
                "No person detected",
                (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 0, 255),
                2
            )

        # ------------------------------------------
        # DISPLAY CAMERA
        # ------------------------------------------

        cv2.imshow(
            "Exercise Tracker - Pose Tracking",
            frame
        )

        if cv2.waitKey(1) & 0xFF == ord(' '):
            break


# --------------------------------------------------
# CLOSE CAMERA
# --------------------------------------------------

camera.release()
cv2.destroyAllWindows()
