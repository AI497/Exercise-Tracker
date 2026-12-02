// ==========================================
// SESSION ELEMENTS
// ==========================================

const startButton = document.getElementById("start-button");
const stopButton = document.getElementById("stop-button");
const exportButton = document.getElementById("export-button");

const cameraDisplay = document.getElementById("camera-display");
const cameraPlaceholder = document.getElementById("camera-placeholder");
const cameraActive = document.getElementById("camera-active");
const cameraFeed = document.getElementById("camera-feed");

const sessionStatus = document.getElementById("session-status");
const cameraStatus = document.getElementById("camera-status");
const statusDot = document.getElementById("status-dot");
const feedback = document.getElementById("feedback");

const currentSet = document.getElementById("current-set");

const rightReps = document.getElementById("right-reps");
const leftReps = document.getElementById("left-reps");

const rightArmCard = document.getElementById("right-arm-card");
const leftArmCard = document.getElementById("left-arm-card");

const rightArmStatus = document.getElementById("right-arm-status");
const leftArmStatus = document.getElementById("left-arm-status");

const breakTimer = document.getElementById("break-timer");
const timerValue = document.getElementById("timer-value");
const breakDescription = document.getElementById("break-description");

const completionBanner = document.getElementById("completion-banner");

const reviewLink = document.getElementById("review-link");

const heartRate = document.getElementById("heart-rate");
const heartRateStatus = document.getElementById("heart-rate-status");

const BACKEND_URL = "http://127.0.0.1:5000";

const TOTAL_SETS = 3;
const BREAK_DURATION = 90;

let feedbackInterval = null;
let breakInterval = null;
let frameFadeTimeout = null;

let breakStarted = false;
let startingNextSet = false;
let workoutCompleted = false;
let exportingReview = false;

let remainingSeconds = BREAK_DURATION;
let completedSets = 0;


// ==========================================
// CAMERA FRAME INDICATOR
// ==========================================

function updateFrameIndicator(data) {

    if (
        !data.frame_check_active ||
        breakStarted ||
        startingNextSet ||
        workoutCompleted
    ) {
        cameraDisplay.classList.remove(
            "frame-out",
            "frame-in",
            "frame-fade"
        );

        return;
    }

    if (frameFadeTimeout !== null) {
        clearTimeout(frameFadeTimeout);
        frameFadeTimeout = null;
    }

    if (!data.in_frame) {

        cameraDisplay.classList.remove(
            "frame-in",
            "frame-fade"
        );

        cameraDisplay.classList.add("frame-out");

        cameraStatus.textContent = "Out of frame";

    } else {

        cameraDisplay.classList.remove("frame-out");

        cameraDisplay.classList.add("frame-in");

        cameraStatus.textContent = "In frame";

        frameFadeTimeout = setTimeout(() => {

            cameraDisplay.classList.remove("frame-in");
            cameraDisplay.classList.add("frame-fade");

        }, 2000);

    }

}


// ==========================================
// RESET FRAME INDICATOR
// ==========================================

function resetFrameIndicator() {

    if (frameFadeTimeout !== null) {
        clearTimeout(frameFadeTimeout);
        frameFadeTimeout = null;
    }

    cameraDisplay.classList.remove(
        "frame-out",
        "frame-in",
        "frame-fade"
    );

}


// ==========================================
// UPDATE REPETITION COUNTERS
// ==========================================

function updateRepCounters(data) {

    if (startingNextSet || workoutCompleted || exportingReview) {
        return;
    }

    rightReps.textContent = data.right_reps;
    leftReps.textContent = data.left_reps;


    // RIGHT ARM

    if (data.right_complete) {

        rightArmCard.classList.add("completed");
        rightArmStatus.textContent = "Completed!";

    } else {

        rightArmCard.classList.remove("completed");
        rightArmStatus.textContent = "In progress";

    }


    // LEFT ARM

    if (data.left_complete) {

        leftArmCard.classList.add("completed");
        leftArmStatus.textContent = "Completed!";

    } else {

        leftArmCard.classList.remove("completed");
        leftArmStatus.textContent = "In progress";

    }


    if (
        data.right_complete &&
        data.left_complete &&
        !breakStarted
    ) {

        startBreakTimer();

    }

}


// ==========================================
// FORMAT TIMER
// ==========================================

function formatTime(seconds) {

    const minutes = Math.floor(seconds / 60);
    const remaining = seconds % 60;

    return (
        String(minutes).padStart(2, "0") +
        ":" +
        String(remaining).padStart(2, "0")
    );

}


// ==========================================
// START BREAK TIMER
// ==========================================

async function startBreakTimer() {

    if (breakStarted || workoutCompleted || exportingReview) {
        return;
    }

    breakStarted = true;
    remainingSeconds = BREAK_DURATION;

    // Pause video recording during the rest period.
    try {

        const response = await fetch(
            `${BACKEND_URL}/pause_recording`,
            { method: "POST" }
        );

        if (!response.ok) {
            throw new Error("Could not pause recording.");
        }

    } catch (error) {

        console.error("Recording pause error:", error);

    }

    if (frameFadeTimeout !== null) {
        clearTimeout(frameFadeTimeout);
        frameFadeTimeout = null;
    }

    breakTimer.hidden = false;

    timerValue.textContent = formatTime(remainingSeconds);

    breakDescription.textContent = "Take a moment to rest.";

    feedback.textContent = "Great! Now take a break.";


    breakInterval = setInterval(() => {

        remainingSeconds--;

        timerValue.textContent = formatTime(remainingSeconds);


        if (remainingSeconds <= 0) {

            clearInterval(breakInterval);
            breakInterval = null;

            timerValue.textContent = "00:00";

            breakDescription.textContent = "Break complete!";


            if (completedSets + 1 >= TOTAL_SETS) {

                completeWorkout();

            } else {

                feedback.textContent = "Let's begin!";

                startNextSet();

            }

        }

    }, 1000);

}


// ==========================================
// START NEXT SET
// ==========================================

async function startNextSet() {

    if (startingNextSet || workoutCompleted || exportingReview) {
        return;
    }

    startingNextSet = true;

    completedSets++;

    currentSet.textContent = completedSets;

    resetRepCounters();

    resetFrameIndicator();


    try {

        const response = await fetch(`${BACKEND_URL}/next_set`, {
            method: "POST"
        });

        if (!response.ok) {

            throw new Error(
                `Next set reset failed: ${response.status}`
            );

        }

        const data = await response.json();

        console.log("Next set response:", data);

        breakStarted = false;
        startingNextSet = false;

        breakTimer.hidden = true;

        remainingSeconds = BREAK_DURATION;

        timerValue.textContent = formatTime(BREAK_DURATION);

        breakDescription.textContent = "Take a moment to rest.";

        feedback.textContent = "Let's begin!";

    }

    catch (error) {

        console.error("Could not start the next set:", error);

        startingNextSet = false;

        feedback.textContent =
            "Could not reset the next set. Please check the connection.";

    }

}


// ==========================================
// WAIT FOR BACKGROUND EXPORT
// ==========================================

async function waitForExport(data) {

    let failures = 0;

    while (data.status !== "completed") {

        if (data.status === "error") {

            throw new Error(
                data.error || data.message || "Video export failed."
            );

        }

        await new Promise((resolve) => setTimeout(resolve, 700));

        try {

            const response = await fetch(
                `${BACKEND_URL}/export_status?t=${Date.now()}`,
                { cache: "no-store" }
            );

            data = await response.json();

            failures = 0;

        } catch (error) {

            failures++;

            if (failures >= 5) {
                throw new Error("Lost connection to the Python server.");
            }

        }

    }

    return data;

}


// ==========================================
// EXPORT REVIEW VIDEO
// ==========================================

async function exportReview(isFullWorkout = false) {

    if (exportingReview) {
        return;
    }

    exportingReview = true;

    if (isFullWorkout) {
        workoutCompleted = true;
    }

    // Stop timers and feedback polling.
    stopFeedbackUpdates();
    resetBreakTimer();
    resetFrameIndicator();

    exportButton.disabled = true;
    stopButton.disabled = true;

    feedback.textContent = "Exporting your review video...";
    sessionStatus.textContent = "Exporting review...";
    cameraStatus.textContent = "Please wait";

    try {

        const response = await fetch(
            `${BACKEND_URL}/complete_workout`,
            {
                method: "POST"
            }
        );

        let data = await response.json();

        // The server starts the export in the background (202) and
        // answers right away, so wait until it reports "completed".
        if (!response.ok && response.status !== 202) {

            throw new Error(
                data.message || "Video export failed."
            );

        }

        data = await waitForExport(data);

        console.log("Review successfully exported:", data);

        // Stop displaying the camera feed.
        cameraFeed.removeAttribute("src");

        cameraStatus.textContent = "Review exported";

        sessionStatus.textContent = "Review saved";

        statusDot.classList.add("active");

        if (isFullWorkout) {

            completedSets = TOTAL_SETS;

            currentSet.textContent = TOTAL_SETS;

            rightReps.textContent = "9";
            leftReps.textContent = "9";

            rightArmCard.classList.add("completed");
            leftArmCard.classList.add("completed");

            rightArmStatus.textContent = "Completed!";
            leftArmStatus.textContent = "Completed!";

            completionBanner.hidden = false;

            feedback.textContent = "Good job for today!";

        } else {

            feedback.textContent =
                `Review exported successfully: ${data.filename}`;

        }

        // Prevent Stop from deleting the exported video.
        stopButton.disabled = true;
        exportButton.disabled = true;

        // Button to open the review page (served by the Python server).
        reviewLink.href = data.report_url;
        reviewLink.hidden = false;

    }

    catch (error) {

        console.error("Video export error:", error);

        exportingReview = false;

        workoutCompleted = false;

        exportButton.disabled = false;
        stopButton.disabled = false;

        sessionStatus.textContent = "Session active";

        cameraStatus.textContent = "Recording";

        feedback.textContent =
            "Export failed. You can try exporting again.";

        alert(
            "Could not export the review video.\n\n" +
            error.message
        );

        startFeedbackUpdates();

    }

}


// ==========================================
// COMPLETE WORKOUT
// ==========================================

function completeWorkout() {

    if (workoutCompleted || exportingReview) {
        return;
    }

    completedSets = TOTAL_SETS;

    currentSet.textContent = TOTAL_SETS;

    rightReps.textContent = "9";
    leftReps.textContent = "9";

    rightArmCard.classList.add("completed");
    leftArmCard.classList.add("completed");

    rightArmStatus.textContent = "Completed!";
    leftArmStatus.textContent = "Completed!";

    feedback.textContent = "Good job for today!";

    // Automatically export after the final set.
    exportReview(true);

}


// ==========================================
// RESET BREAK TIMER
// ==========================================

function resetBreakTimer() {

    if (breakInterval !== null) {

        clearInterval(breakInterval);
        breakInterval = null;

    }

    breakStarted = false;
    startingNextSet = false;

    remainingSeconds = BREAK_DURATION;

    breakTimer.hidden = true;

    timerValue.textContent = formatTime(BREAK_DURATION);

    breakDescription.textContent = "Take a moment to rest.";

}


// ==========================================
// GET FEEDBACK AND REPETITION COUNTS
// ==========================================

async function updateFeedback() {

    if (exportingReview || workoutCompleted) {
        return;
    }

    try {

        const response = await fetch(
            `${BACKEND_URL}/feedback?t=${Date.now()}`,
            { cache: "no-store" }
        );

        if (!response.ok) {

            throw new Error(
                `Feedback request failed: ${response.status}`
            );

        }

        const data = await response.json();

        if (typeof data.message !== "string") {

            throw new Error(
                "Invalid feedback response from Python."
            );

        }

        updateFrameIndicator(data);

        updateRepCounters(data);

        updateHeartRate(data.heart_rate, data.sensor_status);


        if (
            data.frame_check_active &&
            !data.in_frame &&
            !breakStarted &&
            !startingNextSet &&
            !workoutCompleted
        ) {

            feedback.textContent = "Please come into the frame.";

            return;

        }


        if (
            !breakStarted &&
            !startingNextSet &&
            !workoutCompleted
        ) {

            feedback.textContent = data.message;

        }

    }

    catch (error) {

        console.error("Feedback error:", error);

    }

}


// ==========================================
// HEART RATE (from HeartSensor/liveHR.py)
// ==========================================

const SENSOR_MESSAGES = {
    off: "Sensor off",
    starting: "Starting heart sensor...",
    searching: "Searching for sensor (Bluetooth)...",
    no_data: "Connected, but no data: check the sensor wiring",
    no_finger: "Connected: place your finger on the sensor",
    unclear: "Reading... keep your finger still",
    live: "Live from sensor"
};

function updateHeartRate(bpm, status) {

    heartRate.textContent =
        typeof bpm === "number" ? Math.round(bpm) : "--";

    heartRateStatus.textContent =
        SENSOR_MESSAGES[status] || "Waiting for sensor";

}


// ==========================================
// START CHECKING FOR FEEDBACK
// ==========================================

function startFeedbackUpdates() {

    stopFeedbackUpdates();

    updateFeedback();

    feedbackInterval = setInterval(
        updateFeedback,
        500
    );

}


// ==========================================
// STOP CHECKING FOR FEEDBACK
// ==========================================

function stopFeedbackUpdates() {

    if (feedbackInterval !== null) {

        clearInterval(feedbackInterval);

        feedbackInterval = null;

    }

    // The server stops the heart sensor whenever polling stops
    // (stop, export, failed start).
    updateHeartRate(null, "off");

}


// ==========================================
// RESET REPETITION COUNTERS
// ==========================================

function resetRepCounters() {

    rightReps.textContent = "0";
    leftReps.textContent = "0";

    rightArmCard.classList.remove("completed");
    leftArmCard.classList.remove("completed");

    rightArmStatus.textContent = "In progress";
    leftArmStatus.textContent = "In progress";

}


// ==========================================
// START SESSION
// ==========================================

async function startSession() {

    startButton.disabled = true;

    completedSets = 0;

    currentSet.textContent = "0";

    workoutCompleted = false;
    exportingReview = false;

    completionBanner.hidden = true;
    reviewLink.hidden = true;

    exportButton.disabled = false;
    stopButton.disabled = false;

    resetRepCounters();
    resetBreakTimer();
    resetFrameIndicator();

    cameraStatus.textContent = "Connecting...";

    feedback.textContent = "Starting camera...";


    try {

        const response = await fetch(
            `${BACKEND_URL}/start`,
            {
                method: "POST"
            }
        );

        if (!response.ok) {

            throw new Error(
                `Camera startup failed: ${response.status}`
            );

        }

        const data = await response.json();

        console.log("Camera response:", data);

        cameraPlaceholder.hidden = true;

        cameraActive.hidden = false;

        cameraDisplay.classList.add("active");

        cameraFeed.src =
            `${BACKEND_URL}/video_feed?t=${Date.now()}`;

        sessionStatus.textContent = "Session active";

        cameraStatus.textContent = "Camera starting...";

        statusDot.classList.add("active");

        startFeedbackUpdates();

    }

    catch (error) {

        console.error("Camera startup error:", error);

        stopFeedbackUpdates();

        resetBreakTimer();
        resetFrameIndicator();

        cameraPlaceholder.hidden = false;

        cameraActive.hidden = true;

        cameraDisplay.classList.remove("active");

        sessionStatus.textContent = "Session not started";

        cameraStatus.textContent = "Connection failed";

        statusDot.classList.remove("active");

        feedback.textContent = "Could not connect to Python.";

        alert(
            "Could not connect to the Python camera. " +
            "Check that Flask is running."
        );

    }

    finally {

        startButton.disabled = false;

    }

}


// ==========================================
// STOP SESSION WITHOUT EXPORTING
// ==========================================

async function stopSession() {

    if (exportingReview) {
        return;
    }

    stopButton.disabled = true;

    stopFeedbackUpdates();

    resetBreakTimer();
    resetFrameIndicator();


    try {

        const response = await fetch(
            `${BACKEND_URL}/stop`,
            {
                method: "POST"
            }
        );

        if (!response.ok) {

            const data = await response.json();

            throw new Error(
                data.message || `Camera shutdown failed: ${response.status}`
            );

        }

        console.log("Camera stopped. Unfinished recording discarded.");

    }

    catch (error) {

        console.error("Camera shutdown error:", error);

        alert("Could not stop the camera properly: " + error.message);

    }


    cameraFeed.removeAttribute("src");

    cameraPlaceholder.hidden = false;

    cameraActive.hidden = true;

    cameraDisplay.classList.remove("active");

    sessionStatus.textContent = "Session not started";

    cameraStatus.textContent = "Not connected";

    statusDot.classList.remove("active");

    feedback.textContent = "Waiting for session...";

    resetRepCounters();

    completedSets = 0;

    currentSet.textContent = "0";

    workoutCompleted = false;
    exportingReview = false;

    completionBanner.hidden = true;
    reviewLink.hidden = true;

    exportButton.disabled = false;
    stopButton.disabled = false;

}


// ==========================================
// BUTTON EVENTS
// ==========================================

startButton.addEventListener("click", startSession);

stopButton.addEventListener("click", stopSession);

exportButton.addEventListener("click", () => {
    exportReview(false);
});


// ==========================================
// INITIAL STATE
// ==========================================

console.log("Exercise Tracker JavaScript loaded.");

feedback.textContent = "Waiting for session...";

currentSet.textContent = "0";

completionBanner.hidden = true;

exportButton.disabled = false;

resetRepCounters();

resetBreakTimer();

resetFrameIndicator();