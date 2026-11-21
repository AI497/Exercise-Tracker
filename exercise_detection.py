
from collections import deque
import random


# Returns True only if all three form checks pass.
# A True flag means a problem was detected.
def check_rep_form(shoulder_flag, arm_raise_flag, wrist_flag):
    return not (shoulder_flag or arm_raise_flag or wrist_flag)


# Determines the direction of an arm curl by tracking changes in the elbow angle over time.
class CurlTracker:

    def __init__(
        self,
        smoothing=0.3,
        window_s=0.4,
        start_speed=8.0,
        stop_speed=3.0,
        confirm_frames=3,
    ):
        self.smoothing = smoothing
        self.window_s = window_s
        self.start_speed = start_speed
        self.stop_speed = stop_speed
        self.confirm_frames = confirm_frames

        self.smoothed = None
        self.history = deque()
        self.state = "Holding"
        self._candidate = "Holding"
        self._candidate_count = 0

    def update(self, angle, t):

        if self.smoothed is None:
            self.smoothed = angle
        else:
            self.smoothed += self.smoothing * (angle - self.smoothed)

        self.history.append((t, self.smoothed))

        while len(self.history) > 2 and t - self.history[1][0] >= self.window_s:
            self.history.popleft()

        t0, a0 = self.history[0]
        dt = t - t0

        if dt < 0.1:
            return self.state

        speed = (self.smoothed - a0) / dt

        if speed < -self.start_speed:
            target = "Raising"

        elif speed > self.start_speed:
            target = "Lowering"

        elif self.state == "Raising" and speed < -self.stop_speed:
            target = "Raising"

        elif self.state == "Lowering" and speed > self.stop_speed:
            target = "Lowering"

        else:
            target = "Holding"

        if target == self.state:
            self._candidate = target
            self._candidate_count = 0

        elif target == self._candidate:
            self._candidate_count += 1

            if self._candidate_count >= self.confirm_frames:
                self.state = target
                self._candidate_count = 0

        else:
            self._candidate = target
            self._candidate_count = 1

        return self.state


# Counts completed dumbbell curl repetitions and monitors elbow angles.
class RepCounterArms:

    def __init__(self):
        self.state = "Waiting"
        self.reps = 0
        self.reached_top = False

        self.message = None
        self.rep_completed = False
        self.last_rep_valid = None

        # Remember form problems throughout each repetition.
        self.shoulder_flagged = False
        self.wrist_flagged = False

        self.good_messages = [
            "Great rep! Keep it up!",
            "Excellent work!",
            "Nice repetition!",
            "Perfect! Keep going!",
            "Good job! Maintain that form!",
            "Well done! You're doing great!"
        ]

        self.bad_messages = [
            "Try to raise your arm fully up.",
            "Raise your arm a little higher on the next repetition.",
            "Focus on completing the full movement.",
            "Try using lighter weights if you're having difficulty."
        ]

    # Records shoulder and wrist problems during a repetition.
    def update_form_flags(self, shoulder_flag, wrist_flag):

        # Include Bottom so problems are not missed just before Raising.
        if self.state in ("Bottom", "Raising", "Top", "Lowering"):

            if shoulder_flag:
                self.shoulder_flagged = True

            if wrist_flag:
                self.wrist_flagged = True

    def countRep(self, movement, angle):

        # This is an event that lasts for one frame.
        self.rep_completed = False
        self.message = None

        if movement is None or angle is None:
            return self.reps

        if self.state == "Waiting":

            if angle > 135:
                self.state = "Bottom"

        elif self.state == "Bottom":

            if movement == "Raising":
                self.state = "Raising"

        elif self.state == "Raising":

            if angle < 45:
                self.state = "Top"
                self.reached_top = True

            elif movement == "Lowering":
                self.state = "Lowering"

        elif self.state == "Top":

            if movement == "Lowering":
                self.state = "Lowering"

        elif self.state == "Lowering":

            if angle > 160:
                self.state = "Bottom"

                # A rep must reach the top and pass both form checks.
                arm_raise_flag = not self.reached_top

                valid_rep = check_rep_form(
                    self.shoulder_flagged,
                    arm_raise_flag,
                    self.wrist_flagged
                )

                self.rep_completed = True
                self.last_rep_valid = valid_rep

                if valid_rep:
                    self.reps += 1
                    self.message = random.choice(self.good_messages)

                else:
                    if self.shoulder_flagged:
                        self.message = "Keep your shoulder stable."

                    elif self.wrist_flagged:
                        self.message = "Try to keep your wrist straight."

                    else:
                        self.message = random.choice(self.bad_messages)

                # Reset flags for the next repetition.
                self.reached_top = False
                self.shoulder_flagged = False
                self.wrist_flagged = False

        return self.reps


class WristTracker:

    def __init__(self):
        self.target_angle = 160
        self.deviation = 20

        self.state = "Good"
        self.candidate_state = "Good"
        self.smoothed_angle = None

        self.smoothing = 0.2
        self.confirm_frames = 10
        self.candidate_count = 0

        self.message = None

    def update(self, angle):

        self.message = None

        if self.smoothed_angle is None:
            self.smoothed_angle = angle
        else:
            self.smoothed_angle += self.smoothing * (
                angle - self.smoothed_angle
            )

        if abs(self.target_angle - self.smoothed_angle) <= self.deviation:
            target = "Good"
        else:
            target = "Bad"

        if target == self.state:
            self.candidate_state = target
            self.candidate_count = 0

        elif target == self.candidate_state:
            self.candidate_count += 1

            if self.candidate_count >= self.confirm_frames:
                self.state = target
                self.candidate_count = 0

                if self.state == "Bad":
                    self.message = "Try to keep your wrist straight."

        else:
            self.candidate_state = target
            self.candidate_count = 1

        return self.state


class ShoulderTracker:

    def __init__(self):
        self.target_angle = 15
        self.deviation = 20

        self.state = "Good"
        self.candidate_state = "Good"
        self.smoothed_angle = None

        self.smoothing = 0.25
        self.confirm_frames = 8
        self.candidate_count = 0

        self.message = None

    def reset(self):
        self.__init__()

    def update(self, angle):

        self.message = None

        if self.smoothed_angle is None:
            self.smoothed_angle = angle
        else:
            self.smoothed_angle += self.smoothing * (
                angle - self.smoothed_angle
            )

        if abs(self.target_angle - self.smoothed_angle) <= self.deviation:
            target = "Good"
        else:
            target = "Bad"

        if target == self.state:
            self.candidate_state = target
            self.candidate_count = 0

        elif target == self.candidate_state:
            self.candidate_count += 1

            if self.candidate_count >= self.confirm_frames:
                self.state = target
                self.candidate_count = 0

                if self.state == "Bad":
                    self.message = "Try to keep your shoulder stable."

        else:
            self.candidate_state = target
            self.candidate_count = 1

        return self.state
