// ── MEDIAPIPE IMPORT ─────────────────────────────────────────────
// ObjectDetector  — the AI model runner
// FilesetResolver — fetches the WASM binary that runs the model in-browser
import { ObjectDetector, FilesetResolver } from "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.0";

// ── DOM REFERENCES ───────────────────────────────────────────────
// Grab all elements we'll need to read or write during runtime.
const video        = document.getElementById('webcam');
const canvas       = document.getElementById('canvas');
const ctx          = canvas.getContext('2d');        // 2D drawing context for canvas
const statusText   = document.getElementById('status');
const logContainer = document.getElementById('log-container');
const targetsList  = document.getElementById('targets-list');
const uniquesList  = document.getElementById('uniques-list');
const alertFlash   = document.getElementById('alert-flash');
const statFps      = document.getElementById('stat-fps');
const statDetFps   = document.getElementById('stat-det-fps');
const statUnique   = document.getElementById('stat-unique');
const statActive   = document.getElementById('stat-active');

// ── GLOBAL STATE ─────────────────────────────────────────────────
let objectDetector;           // MediaPipe model instance, set during init()

// lastDetections caches the most recent detector output.
// The render loop reads this every frame — it never runs the detector itself.
// This is the key to keeping the camera smooth.
let lastDetections = [];

let lastAlertTime  = 0;       // timestamp of last red-border alert (prevents spam)

const uniqueObjects = new Set();   // tracks class names we've already catalogued
const logCooldowns  = {};          // { objectName: lastLoggedTimestamp } — prevents log spam
const LOG_COOLDOWN  = 2500;        // ms — min gap between repeated log entries for the same object

// ── FPS TRACKING ─────────────────────────────────────────────────
// Two separate frame counters: one for render, one for detection.
// Every second both are written to the stat boxes, then reset.
let renderFrames = 0;
let detFrames    = 0;
let lastFpsTick  = performance.now();

// ── THREAT CLASSIFICATION ────────────────────────────────────────
// Maps MediaPipe class names → threat category string.
// Any class not listed here falls back to 'OBJECT' (lowest threat).
const THREAT_MAP = {
    person:   'PERSON',
    bicycle:  'VEHICLE', car:      'VEHICLE', motorcycle: 'VEHICLE',
    airplane: 'VEHICLE', bus:      'VEHICLE', train:      'VEHICLE',
    truck:    'VEHICLE', boat:     'VEHICLE',
    dog:      'ANIMAL',  cat:      'ANIMAL',  bird:       'ANIMAL',
    horse:    'ANIMAL',  cow:      'ANIMAL',  sheep:      'ANIMAL',
    bear:     'ANIMAL',  elephant: 'ANIMAL',  zebra:      'ANIMAL',
    giraffe:  'ANIMAL',
};

// Color to use when drawing bounding boxes on canvas, keyed by threat category
const THREAT_COLORS = {
    PERSON:  '#ff2020',
    VEHICLE: '#ff6a00',
    ANIMAL:  '#ffe600',
    OBJECT:  '#00ffcc',
};

// Numeric priority for the threat meter (0=lowest, 3=highest)
const THREAT_LEVEL = { OBJECT:0, ANIMAL:1, VEHICLE:2, PERSON:3 };

// Looks up the threat category for a class name, defaults to OBJECT
const getThreat = name => THREAT_MAP[name.toLowerCase()] || 'OBJECT';

// ── TIMESTAMP HELPER ─────────────────────────────────────────────
// Returns current time as "HH:MM:SS" — used in log entries.
function ts() {
    return [new Date().getHours(), new Date().getMinutes(), new Date().getSeconds()]
        .map(v => String(v).padStart(2, '0')).join(':');
}

// ── ADD LOG ENTRY ────────────────────────────────────────────────
// Appends a row to the event log panel.
// Uses logCooldowns to skip entries if the same object was logged recently,
// preventing the log from flooding with hundreds of identical lines per second.
function addLog(name, score, threat) {
    const now = performance.now();
    const key = name.toLowerCase();

    // Skip if this object was logged less than LOG_COOLDOWN ms ago
    if (logCooldowns[key] && now - logCooldowns[key] < LOG_COOLDOWN) return;
    logCooldowns[key] = now;

    const entry = document.createElement('div');
    entry.className = 'log-entry';
    entry.innerHTML =
        `<span class="log-time">[${ts()}]</span>` +
        `<span class="log-tag tag-${threat}">${threat}</span>` +
        `<span class="log-name">${name.toUpperCase()}</span> ` +
        `<span style="color:rgba(255,255,255,0.45);font-size:0.9rem;">${score}%</span>`;

    logContainer.appendChild(entry);
    logContainer.scrollTop = logContainer.scrollHeight; // auto-scroll to bottom

    // Cap the log at 80 entries — remove oldest when over limit
    if (logContainer.children.length > 80) {
        logContainer.removeChild(logContainer.firstChild);
    }
}

// ── ADD UNIQUE TAG ───────────────────────────────────────────────
// Adds a class name to the "Objects Catalogued" tag cloud.
// The Set ensures each name only appears once regardless of how many detections occur.
function addUnique(name) {
    const key = name.toLowerCase();
    if (uniqueObjects.has(key)) return;  // already catalogued, skip
    uniqueObjects.add(key);
    statUnique.textContent = uniqueObjects.size;

    const tag = document.createElement('div');
    tag.className = 'unique-tag';
    tag.textContent = name.toUpperCase();
    uniquesList.appendChild(tag);
}

// ── PERSON ALERT FLASH ───────────────────────────────────────────
// Briefly shows a red border around the camera feed when a person is detected.
// A 3-second cooldown prevents constant flashing if a person stays in frame.
function triggerAlert() {
    const now = performance.now();
    if (now - lastAlertTime < 3000) return;   // within cooldown, skip
    lastAlertTime = now;

    // Remove and re-add .active to restart the CSS animation from the beginning
    alertFlash.classList.remove('active');
    void alertFlash.offsetWidth;              // force browser reflow to reset animation
    alertFlash.classList.add('active');
}

// ── THREAT LEVEL METER ───────────────────────────────────────────
// Lights up 0–4 bars in the threat meter based on the highest-threat
// object currently in frame. Pass -1 to turn all bars off.
function setThreatLevel(level) {
    for (let i = 0; i < 4; i++) {
        const bar = document.getElementById(`tb${i}`);
        bar.className = 'threat-bar';           // reset all bars to default grey
        if (i <= level) bar.classList.add(`active-${level}`); // color active bars
    }
}

// ── UPDATE ACTIVE TARGETS PANEL ──────────────────────────────────
// Rebuilds the target chip list from the latest detection array.
// Also updates the active count stat and threat meter.
function updateTargetsPanel(dets) {
    statActive.textContent = dets.length;

    // If nothing detected, show placeholder and reset meter
    if (dets.length === 0) {
        targetsList.innerHTML = `<div style="color:rgba(255,255,255,0.2);font-size:1rem;">NO TARGETS IN VIEW</div>`;
        setThreatLevel(-1);
        return;
    }

    targetsList.innerHTML = '';           // clear previous chips
    let maxThreat = -1;
    let personSeen = false;

    for (const d of dets) {
        const name   = d.categories[0].categoryName;
        const score  = Math.round(d.categories[0].score * 100);
        const threat = getThreat(name);

        // Build the chip row
        const chip = document.createElement('div');
        chip.className = `target-chip threat-${threat.toLowerCase()}`;
        chip.innerHTML =
            `<span class="target-name">${name.toUpperCase()}</span>` +
            `<span class="target-conf" style="color:${THREAT_COLORS[threat]}">${score}%</span>`;
        targetsList.appendChild(chip);

        // Track the highest threat level seen this tick
        const tl = THREAT_LEVEL[threat];
        if (tl > maxThreat) maxThreat = tl;
        if (threat === 'PERSON') personSeen = true;
    }

    setThreatLevel(maxThreat);
    if (personSeen) triggerAlert();        // flash red border if a person is in frame
}

// ════════════════════════════════════════════════════════════════
// RENDER LOOP
// Runs via requestAnimationFrame — synced to the display refresh
// rate (typically 60fps). Its ONLY job is drawing. It reads the
// cached lastDetections array but never calls the AI model itself.
// Keeping detection out of here is what makes the camera smooth.
// ════════════════════════════════════════════════════════════════
function renderLoop() {

    // Step 1 — Paint the current video frame onto the canvas
    ctx.drawImage(video, 0, 0, canvas.width, canvas.height);

    // Step 2 — Draw the overlay for each cached detection result
    for (const det of lastDetections) {
        const name   = det.categories[0].categoryName;
        const score  = Math.round(det.categories[0].score * 100);
        const threat = getThreat(name);
        const color  = THREAT_COLORS[threat];
        const { originX:x, originY:y, width, height } = det.boundingBox;
        const ch = 14;   // crosshair arm length in pixels

        // — Bounding box rectangle
        ctx.strokeStyle = color; ctx.lineWidth = 2;
        ctx.strokeRect(x, y, width, height);

        // — Corner crosshair marks (4 corners, 2 lines each)
        ctx.beginPath(); ctx.strokeStyle = color; ctx.lineWidth = 2.5;
        ctx.moveTo(x, y+ch);        ctx.lineTo(x, y);        ctx.lineTo(x+ch, y);           // top-left
        ctx.moveTo(x+width-ch, y);  ctx.lineTo(x+width, y);  ctx.lineTo(x+width, y+ch);     // top-right
        ctx.moveTo(x, y+height-ch); ctx.lineTo(x, y+height); ctx.lineTo(x+ch, y+height);    // bottom-left
        ctx.moveTo(x+width-ch, y+height); ctx.lineTo(x+width, y+height); ctx.lineTo(x+width, y+height-ch); // bottom-right
        ctx.stroke();

        // — Center targeting dot
        ctx.fillStyle = color;
        ctx.beginPath();
        ctx.arc(x + width/2, y + height/2, 3, 0, Math.PI * 2);
        ctx.fill();

        // — Confidence bar below the bounding box
        // Dark background track, then colored fill proportional to confidence score
        ctx.fillStyle = 'rgba(0,0,0,0.6)';  ctx.fillRect(x, y+height+2, width, 5);           // track
        ctx.fillStyle = color;               ctx.fillRect(x, y+height+2, width*(score/100), 5); // fill

        // — Label box: dark background + colored text
        const label = `${name.toUpperCase()} [${score}%]`;
        ctx.font = '16px "VT323", monospace';
        const tw = ctx.measureText(label).width + 10; // measure text to fit the box
        ctx.fillStyle = 'rgba(0,0,0,0.75)'; ctx.fillRect(x, y-24, tw, 22); // background
        ctx.fillStyle = color;               ctx.fillText(label, x+5, y-7); // text
    }

    // Step 3 — FPS accounting: count this frame and update stats every second
    renderFrames++;
    const now = performance.now();
    if (now - lastFpsTick >= 1000) {
        statFps.textContent    = renderFrames;   // camera frames per second
        statDetFps.textContent = detFrames;      // detection runs per second
        renderFrames = 0;
        detFrames    = 0;
        lastFpsTick  = now;
    }

    // Schedule the next render frame — creates a smooth 60fps loop
    requestAnimationFrame(renderLoop);
}

// ════════════════════════════════════════════════════════════════
// DETECTION LOOP
// Runs via setInterval every 50ms (~20fps). Calls the AI model,
// stores results in lastDetections, then updates the UI panels.
// Completely decoupled from the render loop — if detection is
// slow it only reduces DET FPS, never the camera's CAM FPS.
// ════════════════════════════════════════════════════════════════
function detectionLoop() {

    // Run the model on the current video frame
    // performance.now() timestamps the frame for the model's temporal tracking
    const startMs = performance.now();
    const result  = objectDetector.detectForVideo(video, startMs);
    const dets    = result.detections || [];

    // Cache results — renderLoop will pick these up on its next frame
    lastDetections = dets;
    detFrames++;    // count this detection tick for the DET FPS stat

    // Log new/changed detections and add to the catalogued set
    for (const d of dets) {
        const name   = d.categories[0].categoryName;
        const score  = Math.round(d.categories[0].score * 100);
        addLog(name, score, getThreat(name));
        addUnique(name);
    }

    // Rebuild the Active Targets panel and threat meter
    updateTargetsPanel(dets);
}

// ════════════════════════════════════════════════════════════════
// INIT — runs once on page load
// Loads the AI model, starts the webcam, then kicks off both loops.
// ════════════════════════════════════════════════════════════════
async function init() {
    statusText.innerText = "LOADING MEDIAPIPE...";

    // Step 1 — Download and initialize the WASM runtime
    // forVisionTasks fetches the .wasm binary that lets the model run in-browser
    const vision = await FilesetResolver.forVisionTasks(
        "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.0/wasm"
    );

    // Step 2 — Load EfficientDet-Lite0 model
    // Lite0 is used here instead of Lite2 because it's ~3x faster at inference,
    // which is critical for keeping the detection loop snappy.
    // delegate: "GPU" offloads math to the graphics card via WebGL — much faster
    // than CPU inference. Falls back to CPU automatically if GPU isn't available.
    // scoreThreshold: 0.45 — only report detections with ≥45% confidence.
    //   Lower = more detections but more false positives.
    //   Higher = fewer but more reliable.
    objectDetector = await ObjectDetector.createFromOptions(vision, {
        baseOptions: {
            modelAssetPath: "https://storage.googleapis.com/mediapipe-models/object_detector/efficientdet_lite0/float16/1/efficientdet_lite0.tflite",
            delegate: "GPU"
        },
        scoreThreshold: 0.45,
        maxResults: 10,         // cap at 10 simultaneous detections
        runningMode: "VIDEO"    // VIDEO mode enables temporal optimizations vs IMAGE mode
    });

    statusText.innerText = "ACCESSING OPTICS...";

    // Step 3 — Request webcam access
    // Ideal: 1280×720 @ 60fps. The browser negotiates the closest supported mode.
    // min: 30 ensures we get at least 30fps even on slower cameras.
    const stream = await navigator.mediaDevices.getUserMedia({
        video: {
            width:     { ideal: 1280 },
            height:    { ideal: 720 },
            frameRate: { ideal: 60, min: 30 }
        },
        audio: false
    });

    video.srcObject = stream;

    // Step 4 — Once the first video frame is ready, start both loops
    video.addEventListener("loadeddata", () => {
        // Match canvas dimensions to actual video resolution
        canvas.width  = video.videoWidth;
        canvas.height = video.videoHeight;

        statusText.innerText = ">> OPTICS ONLINE. MONITORING ACTIVE.";

        // Render loop: runs at display refresh rate (~60fps) via rAF
        requestAnimationFrame(renderLoop);

        // Detection loop: runs every 50ms = ~20fps, completely independent of render
        setInterval(detectionLoop, 50);
    });
}

// Kick everything off
init();
