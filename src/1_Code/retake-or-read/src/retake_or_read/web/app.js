/* Retake or Read: browser client (SRS IF-01, IF-05 to IF-07, FR-04, FR-05, NFR-01, NFR-06; SDD 6 and 7.3).

   Everything lives in memory. Nothing is written to localStorage, sessionStorage,
   IndexedDB, the Cache API or cookies, so no image outlives the tab.

   The client supplements server advice with a caution for flagged Continue results. */

"use strict";

(() => {
  const API = "/api/v1";
  const DECISIONS = ["Continue", "Unsure", "Retake"];
  const FLAW_THRESHOLD_KEYS = [
    ["blur", "TB"], ["darkness", "TD"], ["overexposure", "TE"],
    ["obstruction", "TO"], ["framing", "TF"], ["rotation", "TR"],
  ];
  // EXT-09 image conditions. The names come from the server; these labels are the fallback.
  const CONDITION_LABELS = {
    rain: "Rain",
    dust: "Dust or haze",
    water: "Water on the lens",
    old: "Old or faded photo",
    blurry: "Blurry",
    degraded: "Degraded (noise, compression or low resolution)",
  };

  // Fallback limits if /config fails. The server validates every upload.
  const DEFAULTS = {
    ready: false,
    model_version: null,
    synthetic_model: false,
    limits: { max_file_bytes: 10000000, accepted_types: ["image/jpeg", "image/png"] },
    thresholds: null,
    timeouts: { response_seconds: 20, upload_seconds: 120 },
    session: { inactivity_seconds: 900, warning_seconds: 60 },
    repeated_blur: { enabled: false, count: 3, message: "" },
    conditions: { enabled: false, names: Object.keys(CONDITION_LABELS), labels: CONDITION_LABELS },
  };

  const $ = (id) => document.getElementById(id);
  const el = {
    demoBanner: $("demo-banner"),
    viewfinder: $("viewfinder"),
    camera: $("camera"),
    cameraHint: $("camera-hint"),
    cameraToggle: $("camera-toggle"),
    capture: $("capture"),
    upload: $("upload"),
    file: $("file"),
    status: $("status"),
    alert: $("alert"),
    announcer: $("announcer"),
    result: $("result"),
    verdict: $("verdict"),
    decision: $("decision"),
    advice: $("advice"),
    repeatedBlur: $("repeated-blur"),
    conditions: $("conditions"),
    conditionsList: $("conditions-list"),
    conditionsTable: $("conditions-table"),
    accepted: $("accepted"),
    retake: $("retake"),
    use: $("use"),
    speak: $("speak"),
    preview: $("preview"),
    autoSpeech: $("auto-speech"),
    autoSpeechHint: $("auto-speech-hint"),
    endSession: $("end-session"),
    inactivityMinutes: $("inactivity-minutes"),
    timeoutDialog: $("timeout-dialog"),
    timeoutSeconds: $("timeout-seconds"),
    keepSession: $("keep-session"),
    endNow: $("end-now"),
    modelVersion: $("model-version"),
    requestId: $("request-id"),
  };

  // In-memory state
  let config = DEFAULTS;
  let session = null; // { id, blurStreak, imageUrl, accepted, lastSource }
  let autoSpeech = false; // off by default (IF-07)
  let cameraStream = null;
  let busy = false;
  let lastResultText = "";
  let inactivityTimer = null;
  let warningTimer = null;
  let countdownTimer = null;
  let focusBeforeDialog = null;
  let lastTouch = 0;
  const liveTimers = new WeakMap();
  const speechAvailable = "speechSynthesis" in window && typeof SpeechSynthesisUtterance !== "undefined";

  // Live regions and control state
  function setLive(node, text) {
    // Clear the live region between identical messages so screen readers announce both.
    clearTimeout(liveTimers.get(node));
    node.textContent = "";
    node.classList.toggle("is-filled", Boolean(text));
    if (text) {
      liveTimers.set(node, setTimeout(() => { node.textContent = text; }, 60));
    }
  }

  // What the page is doing, shown and read aloud. It also clears the last spoken result.
  function announce(text, options = {}) {
    el.status.classList.toggle("is-busy", Boolean(options.busy));
    setLive(el.status, text);
    setLive(el.announcer, "");
  }

  // A result is read aloud without being printed a second time next to the result panel.
  function announceResult(text) {
    el.status.classList.remove("is-busy");
    setLive(el.status, "");
    setLive(el.announcer, text);
  }

  function showAlert(text) {
    setLive(el.alert, text);
  }

  function clearAlert() {
    setLive(el.alert, "");
  }

  // aria-disabled keeps a control focusable, so keyboard focus is not lost while a photo is assessed.
  function setDisabled(button, disabled) {
    button.setAttribute("aria-disabled", disabled ? "true" : "false");
  }

  function isDisabled(button) {
    return button.getAttribute("aria-disabled") === "true";
  }

  function setBusy(value) {
    busy = value;
    setDisabled(el.capture, value || !cameraStream);
    setDisabled(el.upload, value);
    setDisabled(el.retake, value);
    el.result.setAttribute("aria-busy", value ? "true" : "false");
  }

  // Speech (IF-06, IF-07)
  function speak(text) {
    if (!speechAvailable || !text) {
      return false;
    }
    window.speechSynthesis.cancel();
    const utterance = new SpeechSynthesisUtterance(text);
    utterance.lang = "en-US";
    window.speechSynthesis.speak(utterance);
    return true;
  }

  function stopSpeaking() {
    if (speechAvailable) {
      window.speechSynthesis.cancel();
    }
  }

  // Session (SDD 6.1)
  function newSessionId() {
    if (window.crypto && typeof window.crypto.randomUUID === "function") {
      return window.crypto.randomUUID();
    }
    const bytes = new Uint8Array(16);
    window.crypto.getRandomValues(bytes);
    return Array.from(bytes, (b) => b.toString(16).padStart(2, "0")).join("");
  }

  function ensureSession() {
    if (!session) {
      // Keep the session ID local to this tab.
      session = { id: newSessionId(), blurStreak: 0, imageUrl: null, accepted: false, lastSource: null };
      setDisabled(el.endSession, false);
    }
    armInactivityTimer();
  }

  function releasePhoto() {
    if (session && session.imageUrl) {
      URL.revokeObjectURL(session.imageUrl);
      session.imageUrl = null;
    }
    el.preview.removeAttribute("src");
  }

  function setPhoto(blob) {
    releasePhoto(); // replacing a photo releases the previous one; the session continues
    session.imageUrl = URL.createObjectURL(blob);
    el.preview.src = session.imageUrl;
  }

  function clearResult() {
    el.result.hidden = true;
    el.verdict.dataset.decision = "";
    el.decision.textContent = "";
    el.advice.replaceChildren();
    el.repeatedBlur.textContent = "";
    el.repeatedBlur.hidden = true;
    el.conditions.hidden = true;
    el.conditionsList.replaceChildren();
    el.conditionsTable.hidden = true;
    for (const name of Object.keys(CONDITION_LABELS)) {
      $(`condition-${name}`).textContent = "";
      $(`condition-state-${name}`).textContent = "";
    }
    el.accepted.hidden = true;
    lastResultText = "";
  }

  function conditionLabel(name) {
    const labels = (config.conditions && config.conditions.labels) || CONDITION_LABELS;
    return labels[name] || CONDITION_LABELS[name] || name;
  }

  // Shows the detected conditions with their confidence and fills the details table.
  // Returns the sentence that is spoken with the result ("" when the server sent none).
  function showConditions(body, detected) {
    const conditions = body.conditions;
    if (!conditions || typeof conditions !== "object") {
      return "";
    }
    const percent = (value) => Math.round(value * 100);
    const items = detected.map((name) => {
      const item = document.createElement("li");
      item.textContent = `${conditionLabel(name)}: ${percent(conditions[name].confidence)}% confidence`;
      return item;
    });
    if (!items.length) {
      const item = document.createElement("li");
      item.textContent = "None detected.";
      items.push(item);
    }
    el.conditionsList.replaceChildren(...items);
    el.conditions.hidden = false;
    for (const name of Object.keys(CONDITION_LABELS)) {
      const entry = conditions[name];
      const known = entry && typeof entry.confidence === "number";
      $(`condition-${name}`).textContent = known ? `${percent(entry.confidence)}%` : "";
      $(`condition-state-${name}`).textContent = known ? (entry.detected ? "Yes" : "No") : "";
    }
    el.conditionsTable.hidden = false;
    if (!detected.length) {
      return "No image conditions detected.";
    }
    const spoken = detected.map((name) => `${conditionLabel(name)}, ${percent(conditions[name].confidence)} percent confidence`);
    return `Image conditions: ${spoken.join("; ")}.`;
  }

  function endSession(message, asAlert) {
    disarmTimers();
    if (el.timeoutDialog.open) {
      el.timeoutDialog.close();
    }
    releasePhoto();
    clearResult();
    stopCamera(false);
    stopSpeaking();
    session = null;
    autoSpeech = false; // the speech preference belongs to the session
    el.autoSpeech.checked = false;
    setDisabled(el.endSession, true);
    clearAlert();
    announce("");
    if (message) {
      (asAlert ? showAlert : announce)(message);
    }
  }

  // Inactivity limit with a warning that can be extended (NFR-06, WCAG 2.2 SC 2.2.1)
  function disarmTimers() {
    clearTimeout(inactivityTimer);
    clearTimeout(warningTimer);
    clearInterval(countdownTimer);
    inactivityTimer = warningTimer = countdownTimer = null;
  }

  function armInactivityTimer() {
    disarmTimers();
    if (!session) {
      return;
    }
    const total = config.session.inactivity_seconds * 1000;
    const warning = Math.min(config.session.warning_seconds * 1000, total);
    warningTimer = setTimeout(showTimeoutWarning, total - warning);
    inactivityTimer = setTimeout(() => {
      const minutes = Math.round(config.session.inactivity_seconds / 60);
      endSession(`The session ended after ${minutes} minutes without activity. The photo was cleared.`, true);
    }, total);
  }

  function showTimeoutWarning() {
    let remaining = config.session.warning_seconds;
    el.timeoutSeconds.textContent = String(remaining);
    clearInterval(countdownTimer);
    countdownTimer = setInterval(() => {
      remaining = Math.max(0, remaining - 1);
      el.timeoutSeconds.textContent = String(remaining);
    }, 1000);
    if (typeof el.timeoutDialog.showModal === "function") {
      focusBeforeDialog = document.activeElement;
      el.timeoutDialog.showModal();
      el.keepSession.focus();
    } else {
      showAlert(`The session ends in ${remaining} seconds and the photo will be cleared. Press any key to keep it.`);
    }
  }

  function keepSession() {
    if (el.timeoutDialog.open) {
      el.timeoutDialog.close();
    }
    clearAlert();
    armInactivityTimer();
    if (focusBeforeDialog && typeof focusBeforeDialog.focus === "function") {
      focusBeforeDialog.focus();
    }
    focusBeforeDialog = null;
    announce("Session kept.");
  }

  function touch() {
    // Ignore background activity until the user responds to the warning.
    if (!session || el.timeoutDialog.open) {
      return;
    }
    const now = Date.now();
    if (now - lastTouch > 1000) {
      lastTouch = now;
      const warningShown = countdownTimer !== null;
      armInactivityTimer();
      if (warningShown) {
        clearAlert(); // the fallback warning (no dialog support) was showing
      }
    }
  }

  // Camera (UC-01)
  async function startCamera() {
    clearAlert();
    if (!window.isSecureContext) {
      showAlert("The camera needs a secure HTTPS connection. You can still upload a photo.");
      return false;
    }
    if (!navigator.mediaDevices || typeof navigator.mediaDevices.getUserMedia !== "function") {
      showAlert("This browser cannot use the camera on this page. You can still upload a photo.");
      return false;
    }
    try {
      cameraStream = await navigator.mediaDevices.getUserMedia({
        audio: false,
        video: { facingMode: { ideal: "environment" }, width: { ideal: 1920 }, height: { ideal: 1080 } },
      });
    } catch (error) {
      const name = error && error.name;
      if (name === "NotAllowedError" || name === "SecurityError") {
        showAlert("Camera permission was denied. You can still upload a photo.");
      } else if (name === "NotFoundError" || name === "OverconstrainedError") {
        showAlert("No camera was found. You can upload a photo instead.");
      } else {
        showAlert("The camera could not be started. You can upload a photo instead.");
      }
      return false;
    }
    cameraStream.getVideoTracks().forEach((track) => {
      track.addEventListener("ended", () => stopCamera(true));
    });
    el.camera.srcObject = cameraStream;
    el.viewfinder.hidden = false;
    el.cameraHint.hidden = true;
    try {
      await el.camera.play();
    } catch (error) {
      // Autoplay rules: the preview may stay paused, the stream itself is still live.
    }
    el.cameraToggle.textContent = "Stop camera";
    setDisabled(el.capture, busy);
    return true;
  }

  function stopCamera(announceIt) {
    if (cameraStream) {
      cameraStream.getTracks().forEach((track) => track.stop());
      cameraStream = null;
    }
    el.camera.srcObject = null;
    el.viewfinder.hidden = true;
    el.cameraHint.hidden = false;
    el.cameraToggle.textContent = "Start camera";
    setDisabled(el.capture, true);
    if (announceIt) {
      announce("Camera off.");
    }
  }

  async function capturePhoto() {
    const video = el.camera;
    if (!video.videoWidth || !video.videoHeight) {
      showAlert("The camera is not ready yet. Wait a moment and try again.");
      return;
    }
    const canvas = document.createElement("canvas");
    canvas.width = video.videoWidth;
    canvas.height = video.videoHeight;
    canvas.getContext("2d").drawImage(video, 0, 0);
    const blob = await new Promise((resolve) => canvas.toBlob(resolve, "image/jpeg", 0.92));
    canvas.width = canvas.height = 0; // let the browser free the pixels
    if (!blob) {
      ensureSession();
      fail("The photo could not be captured. Try again.", "camera");
      return;
    }
    if (typeof navigator.vibrate === "function") {
      navigator.vibrate(40); // a short tactile cue that the shutter fired
    }
    await assess(blob, "camera");
  }

  // Upload (UC-02)
  function checkFile(file) {
    const limit = config.limits.max_file_bytes;
    if (file.size > limit) {
      return `This file is larger than ${Math.round(limit / 1e6)} MB. Choose a smaller photo.`;
    }
    const typeOk = config.limits.accepted_types.includes(file.type) || (!file.type && /\.(jpe?g|png)$/i.test(file.name));
    if (!typeOk) {
      return "This file type is not supported. Use a JPEG or PNG photo.";
    }
    return "";
  }

  function openFilePicker() {
    el.file.value = "";
    el.file.click();
  }

  // Request
  function postImage(blob) {
    // XMLHttpRequest is used because it reports when the upload has finished: the 20-second
    // response timeout starts there, so a slow connection does not eat into it.
    return new Promise((resolve, reject) => {
      const xhr = new XMLHttpRequest();
      let failure = "network";
      let responseTimer = null;
      const uploadTimer = setTimeout(() => { failure = "upload-timeout"; xhr.abort(); }, config.timeouts.upload_seconds * 1000);
      const startResponseTimer = () => {
        clearTimeout(uploadTimer);
        if (responseTimer === null) {
          responseTimer = setTimeout(() => { failure = "timeout"; xhr.abort(); }, config.timeouts.response_seconds * 1000);
        }
      };
      const finish = () => { clearTimeout(uploadTimer); clearTimeout(responseTimer); };
      xhr.upload.addEventListener("load", startResponseTimer);
      xhr.addEventListener("load", () => {
        finish();
        let body = null;
        try { body = JSON.parse(xhr.responseText); } catch (error) { body = null; }
        resolve({ status: xhr.status, body });
      });
      xhr.addEventListener("error", () => { finish(); reject(new Error("network")); });
      xhr.addEventListener("abort", () => { finish(); reject(new Error(failure)); });
      const form = new FormData();
      form.append("image", blob, blob.type === "image/png" ? "photo.png" : "photo.jpg");
      xhr.open("POST", `${API}/assess`);
      xhr.send(form);
    });
  }

  function validResult(body) {
    return Boolean(body) && DECISIONS.includes(body.decision) && body.scores &&
      ["blur", "darkness", "unrecognizability"].every((key) => typeof body.scores[key] === "number") &&
      (body.issues === undefined || (Array.isArray(body.issues) && body.issues.every((item) => typeof item === "string"))) &&
      Array.isArray(body.advice) && body.advice.every((item) => typeof item === "string");
  }

  async function assess(blob, source) {
    if (busy) {
      return;
    }
    ensureSession();
    session.lastSource = source;
    session.accepted = false;
    clearAlert();
    clearResult(); // the previous result belongs to the previous photo
    setPhoto(blob);
    setBusy(true);
    if (!config.ready) {
      const pending = session;
      announce("Waiting for the photo check service to start.", { busy: true });
      for (let attempt = 0; !config.ready && attempt < 60; attempt++) {
        await new Promise((resolve) => setTimeout(resolve, 500));
        if (session !== pending) {
          setBusy(false);
          return;
        }
      }
      if (!config.ready) {
        setBusy(false);
        fail("The service is still starting. Please try again shortly.", source);
        return;
      }
    }
    announce("Assessing photo", { busy: true });
    let reply;
    try {
      reply = await postImage(blob);
    } catch (error) {
      setBusy(false);
      const messages = {
        "timeout": "The photo check took too long. Try again.",
        "upload-timeout": "Sending the photo took too long. Try a smaller photo or a better connection.",
      };
      fail(messages[error.message] || "Could not reach the photo check service. Check the connection and try again.", source);
      return;
    }
    setBusy(false);
    if (!session) {
      return; // the session was ended while the request was running
    }
    if (reply.status === 200 && validResult(reply.body)) {
      if (reply.body.model_version !== config.model_version) {
        await loadConfig(); // a new model was deployed: its thresholds apply
      }
      showResult(reply.body, source);
    } else {
      const text = reply.body && reply.body.error && typeof reply.body.error.message === "string" ? reply.body.error.message : "";
      fail(text || "The photo could not be checked. Try again.", source);
    }
  }

  function fail(message, source) {
    // An error never shows a quality decision; capture and upload stay available (FR-06).
    clearResult();
    releasePhoto();
    if (session && source === "camera") {
      session.blurStreak = 0; // a failed camera assessment breaks the sequence (SDD 6.2)
    }
    announce("");
    showAlert(message);
    if (autoSpeech) {
      speak(message);
    }
  }

  function formatScore(value) {
    return typeof value === "number" ? value.toFixed(3) : "";
  }

  function showResult(body, source) {
    const detected = (Array.isArray(body.detected_conditions) ? body.detected_conditions : [])
      .filter((name) => typeof body.conditions?.[name]?.confidence === "number");
    const issues = body.issues || [];
    // Confidence measures detection, not severity. Keep the model decision intact.
    const caution = body.decision === "Continue" && (detected.length > 0 || issues.length > 0);
    const heading = caution ? "Continue with caution" : body.decision;
    const advice = [...body.advice];
    if (caution) {
      const flag = issues[0] || detected[0];
      const tips = {
        blur: "Blur may hide details. Try a sharper photo.",
        blurry: "Blur may hide details. Try a sharper photo.",
        darkness: "The photo may be too dark. Try adding light.",
        overexposure: "Bright areas may hide details. Try softer lighting.",
        obstruction: "The view may be blocked. Check that the lens is clear.",
        framing: "Part of the subject may be missing. Try moving back.",
        rotation: "The photo may be tilted. Try holding the camera level.",
        dust: "Dust or haze may reduce contrast. If you need to read text, try a clearer photo.",
        water: "Water may be on the lens. Wipe it dry and try again.",
        rain: "Rain may obscure details. Try a clearer view.",
        old: "Faded areas may be hard to read. Try a higher-contrast copy.",
        degraded: "Fine details may be lost. Try a higher-resolution image.",
      };
      advice.push(tips[flag] || "Try a clearer photo if you need fine details.");
    }
    el.verdict.classList.toggle("has-warning", caution);
    el.verdict.dataset.decision = body.decision;
    el.decision.textContent = heading;
    el.advice.replaceChildren(...advice.map((text) => {
      const item = document.createElement("li");
      item.textContent = text;
      return item;
    }));

    // EXT-06: three camera captures in a row with a blur score at or above TB.
    // Uploads neither count nor reset. The feedback is shown only with a Retake result,
    // because flaw advice belongs to Retake alone (SRS FR-03).
    let repeated = "";
    const thresholds = config.thresholds;
    if (source === "camera" && thresholds && typeof thresholds.TB === "number") {
      session.blurStreak = body.scores.blur >= thresholds.TB ? session.blurStreak + 1 : 0;
      const rule = config.repeated_blur;
      if (rule.enabled && rule.message && session.blurStreak >= rule.count && body.decision === "Retake") {
        repeated = rule.message;
      }
    }
    el.repeatedBlur.textContent = repeated;
    el.repeatedBlur.hidden = !repeated;

    $("score-unrecognizability").textContent = formatScore(body.scores.unrecognizability);
    $("threshold-unrecognizability").textContent = thresholds ? `Continue below ${formatScore(thresholds.TL)}, Retake from ${formatScore(thresholds.TU)}` : "";
    // One row per flaw (SRS 1.6). A score the server did not send leaves its row empty.
    for (const [flaw, key] of FLAW_THRESHOLD_KEYS) {
      const score = body.scores[flaw];
      $(`score-${flaw}`).textContent = typeof score === "number" ? formatScore(score) : "";
      $(`threshold-${flaw}`).textContent = thresholds && typeof thresholds[key] === "number" ? formatScore(thresholds[key]) : "";
    }
    el.modelVersion.textContent = body.model_version || "";
    el.requestId.textContent = body.request_id || "";
    const conditionText = showConditions(body, detected);

    el.accepted.hidden = true;
    el.result.hidden = false;
    lastResultText = [`${heading}.`, ...advice, repeated, conditionText].filter(Boolean).join(" ");
    // Announced through a live region; keyboard focus stays where it is (SDD 7.3).
    announceResult(`Result: ${lastResultText}`);
    // On a small screen the result is below the camera, so bring it into view. Only the
    // scroll position changes, not the focus.
    const calm = window.matchMedia && window.matchMedia("(prefers-reduced-motion: reduce)").matches;
    const cameraPanel = el.camera.closest(".panel--take");
    const resultBox = el.result.getBoundingClientRect();
    const stacked = resultBox.top >= cameraPanel.getBoundingClientRect().bottom;
    if (stacked || resultBox.top < 0) {
      el.result.scrollIntoView({ behavior: calm ? "auto" : "smooth", block: stacked ? "nearest" : "start" });
    }
    if (autoSpeech) {
      speak(lastResultText);
    }
  }

  // Configuration
  let readinessPolls = 0;

  async function loadConfig() {
    try {
      const response = await fetch(`${API}/config`, { cache: "no-store" });
      if (response.ok) {
        const loaded = await response.json();
        config = {
          ...DEFAULTS,
          ...loaded,
          limits: { ...DEFAULTS.limits, ...(loaded.limits || {}) },
          timeouts: { ...DEFAULTS.timeouts, ...(loaded.timeouts || {}) },
          session: { ...DEFAULTS.session, ...(loaded.session || {}) },
          repeated_blur: { ...DEFAULTS.repeated_blur, ...(loaded.repeated_blur || {}) },
          conditions: { ...DEFAULTS.conditions, ...(loaded.conditions || {}) },
        };
      }
    } catch (error) {
      // Keep the defaults; an assessment attempt will report the real problem.
    }
    el.demoBanner.hidden = !config.synthetic_model;
    el.inactivityMinutes.textContent = String(Math.round(config.session.inactivity_seconds / 60));
    return config.ready;
  }

  async function waitForService() {
    const ready = await loadConfig();
    if (ready) {
      if (readinessPolls > 0) {
        announce("The photo check service is ready.");
      }
      return;
    }
    if (readinessPolls === 0) {
      announce("The photo check service is starting. This can take a minute.");
    }
    readinessPolls += 1;
    if (readinessPolls < 60) {
      setTimeout(waitForService, 3000);
    }
  }

  // Wiring
  el.cameraToggle.addEventListener("click", async () => {
    if (cameraStream) {
      stopCamera(true);
    } else if (await startCamera()) {
      announce("Camera on. Aim at the object, then press Take photo.");
    }
  });

  el.capture.addEventListener("click", () => {
    if (busy) {
      announce("Still assessing the previous photo.");
    } else if (!cameraStream) {
      announce("Start the camera first, or upload a photo.");
    } else {
      capturePhoto();
    }
  });

  el.upload.addEventListener("click", () => {
    if (isDisabled(el.upload)) {
      announce("Still assessing the previous photo.");
      return;
    }
    openFilePicker();
  });

  function checkUpload(file) {
    if (!file || el.timeoutDialog.open) {
      return;
    }
    if (busy) {
      announce("Still assessing the previous photo.");
      return;
    }
    const problem = checkFile(file);
    if (problem) {
      ensureSession();
      fail(problem, "upload");
      return;
    }
    assess(file, "upload");
  }

  el.file.addEventListener("change", () => checkUpload(el.file.files[0]));

  document.addEventListener("paste", (event) => {
    if (!event.clipboardData || el.timeoutDialog.open || event.target.isContentEditable) {
      return;
    }
    const image = Array.from(event.clipboardData.files).find((file) => file.type.startsWith("image/"));
    if (image) {
      event.preventDefault();
      checkUpload(image);
    }
  });

  el.retake.addEventListener("click", async () => {
    if (isDisabled(el.retake)) {
      return;
    }
    if (session && session.lastSource === "upload") {
      openFilePicker();
      return;
    }
    if (cameraStream || await startCamera()) {
      el.capture.focus();
      announce("Camera on. Press Take photo when ready.");
    }
  });

  el.use.addEventListener("click", () => {
    if (!session || el.result.hidden) {
      return;
    }
    // Use This Photo is the user's choice and is available after every result (FR-05).
    // It only marks the photo; no other model or service is called.
    session.accepted = true;
    el.accepted.hidden = false;
    announce("This photo is selected for use.");
  });

  el.speak.addEventListener("click", () => {
    if (!lastResultText) {
      return;
    }
    if (!speak(lastResultText)) {
      showAlert("Speech is not available in this browser. The result is shown as text.");
    }
  });

  el.autoSpeech.addEventListener("change", () => {
    if (!speechAvailable) {
      el.autoSpeech.checked = false;
      return;
    }
    autoSpeech = el.autoSpeech.checked;
    if (autoSpeech) {
      // Spoken in response to this tap, which also lets later automatic speech play on iOS.
      speak("Results will be spoken automatically.");
    } else {
      stopSpeaking();
    }
  });

  el.endSession.addEventListener("click", () => {
    if (isDisabled(el.endSession)) {
      announce("There is no session to end.");
      return;
    }
    endSession("Session ended. The photo was cleared.", false);
  });

  el.keepSession.addEventListener("click", keepSession);
  el.endNow.addEventListener("click", () => endSession("Session ended. The photo was cleared.", false));
  el.timeoutDialog.addEventListener("cancel", (event) => {
    event.preventDefault(); // Escape keeps the session
    keepSession();
  });

  ["keydown", "pointerdown", "touchstart", "wheel", "input", "focusin"].forEach((type) => {
    document.addEventListener(type, touch, { capture: true, passive: true });
  });
  window.addEventListener("scroll", touch, { passive: true });

  // Leaving the page ends the session, including when the browser keeps the page in its
  // back/forward cache, so a photo never comes back with the Back button.
  window.addEventListener("pagehide", () => endSession("", false));
  document.addEventListener("visibilitychange", () => {
    if (document.hidden && cameraStream) {
      stopCamera(false);
    }
  });

  if (!speechAvailable) {
    setDisabled(el.speak, true);
    el.autoSpeech.setAttribute("aria-disabled", "true");
    el.autoSpeechHint.textContent = "Speech is not available in this browser. Results are shown as text.";
  }
  setDisabled(el.capture, true);
  waitForService();
})();
