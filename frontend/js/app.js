/**
 * Main app — wires AudioManager, VoiceWebSocket, and DOM together.
 */

// DOM elements
const micBtn = document.getElementById("mic-btn");
const hintEl = micBtn.querySelector(".chu-hint");

// There is no console on a phone. Anything that stops the squirrel working has
// to say so on the squirrel itself, or it looks like a dead app.
function fail(message) {
    hintEl.textContent = message;
    micBtn.classList.add("broken");
}

// A missing <script> above this one leaves these undefined and every listener
// below is never attached — a page that looks perfect and ignores every tap.
if (typeof AudioManager === "undefined" || typeof VoiceWebSocket === "undefined") {
    fail("something is broken");
    throw new Error("audio.js / websocket.js did not load");
}

const audio = new AudioManager();
const socket = new VoiceWebSocket();
const statusEl = document.getElementById("status");
const stateEl = document.getElementById("state-indicator");
const convoEl = document.getElementById("conversation");
const levelBar = document.getElementById("audio-level-bar");
const stageEl = document.querySelector(".stage");
const camBtn = document.getElementById("cam-btn");
const camInput = document.getElementById("cam-input");
const viewfinder = document.getElementById("viewfinder");
const camVideo = document.getElementById("cam-video");

let isActive = false;
let currentAssistantEl = null;

// --- Socket callbacks ---

socket.onConnectionChange = (connected) => {
    statusEl.textContent = connected ? "Online" : "Offline";
    statusEl.className = `status ${connected ? "online" : "offline"}`;
    // The squirrel must never be un-tappable. This used to set micBtn.disabled =
    // !connected, which locked the button the moment a session ended — a tap to
    // stop, a dropped tunnel, a server restart — and the only way back was a page
    // reload, which a 7-year-old will not do. The button is how you START; a
    // closed socket is exactly when it needs to work.
    if (!connected && isActive) stopSession();
};

socket.onStateChange = (state) => {
    stateEl.textContent = state;
    stateEl.className = `state-indicator ${state.toLowerCase()}`;
    // Drives the squirrel: hop when idle, still and wide-eyed when listening.
    document.body.dataset.state = state.toLowerCase();
};

socket.onTranscript = (role, text, final) => {
    if (role === "user") {
        addMessage("user", text);
    } else if (role === "assistant") {
        if (!currentAssistantEl) {
            currentAssistantEl = addMessage("assistant", text, !final);
        } else {
            currentAssistantEl.textContent = text;
            if (final) {
                currentAssistantEl.classList.remove("streaming");
                currentAssistantEl = null;
            }
        }
    }
};

socket.onTTSAudio = (buffer) => {
    audio.queueTTSAudio(buffer);
};

socket.onInterrupt = () => {
    audio.flushPlayback();
    if (currentAssistantEl) {
        currentAssistantEl.classList.remove("streaming");
        currentAssistantEl = null;
    }
};

socket.onTTSConfig = (sampleRate) => {
    audio.setPlaybackSampleRate(sampleRate);
};

// He said something good and ChuChu was delighted by it. Hearts and thumbs come
// up around the squirrel and float away — no score, no total, nothing saved. The
// moment a child is playing for a counter he has stopped playing for the thing
// the counter measures, which is why this vanishes in two seconds.
const CHEERS = ["❤️", "👍", "⭐", "🎉", "💛", "✨"];

socket.onPraise = () => {
    micBtn.classList.remove("pounce");
    void micBtn.offsetWidth;
    micBtn.classList.add("pounce");            // he bounces too

    // Staggered over ~0.7s rather than fired at once: in a video call the
    // reactions trickle up, and a simultaneous burst of eight reads as a
    // loading spinner instead of applause.
    for (let i = 0; i < 8; i++) {
        const cheer = document.createElement("span");
        cheer.className = "cheer";
        cheer.textContent = CHEERS[Math.floor(Math.random() * CHEERS.length)];
        // Spread across the squirrel and stagger the launch, so it reads as a
        // burst of feeling rather than a progress bar filling.
        cheer.style.left = `${10 + Math.random() * 80}%`;
        cheer.style.animationDelay = `${i * 0.09 + Math.random() * 0.12}s`;
        cheer.style.fontSize = `${1.4 + Math.random() * 1.2}rem`;
        stageEl.append(cheer);
        // Both, because animationend is not guaranteed: CSS animations do not
        // advance while the tab is hidden, so a child who locks the phone
        // mid-cheer comes back to a pile of emoji that never leaves. The timer
        // covers reduced-motion too, where the animation never runs at all.
        cheer.addEventListener("animationend", () => cheer.remove());
        setTimeout(() => cheer.remove(), 3600);
    }
};

// --- showing ChuChu something ---

/** Shrink before sending. A modern iPhone photo is 12 megapixels and several
 *  megabytes; the vision model sees 768px either way, and the big version would
 *  block the audio socket it shares for seconds. */
function shrink(file, maxSide = 768) {
    return new Promise((resolve, reject) => {
        const img = new Image();
        img.onload = () => {
            const scale = Math.min(1, maxSide / Math.max(img.width, img.height));
            const canvas = document.createElement("canvas");
            canvas.width = Math.round(img.width * scale);
            canvas.height = Math.round(img.height * scale);
            canvas.getContext("2d").drawImage(img, 0, 0, canvas.width, canvas.height);
            URL.revokeObjectURL(img.src);
            // toDataURL, not toBlob: Safari's toBlob is fine but this keeps the
            // base64 conversion in one step and the sizes here are small.
            resolve(canvas.toDataURL("image/jpeg", 0.72).split(",")[1]);
        };
        img.onerror = reject;
        img.src = URL.createObjectURL(file);
    });
}

let camStream = null;

async function openCamera() {
    // Our own viewfinder rather than the file input, whose iOS flow ends on a
    // "Retake / Use Photo" screen: two words to read and a decision he did not
    // ask for, in an app built so a 7-year-old never has to read anything.
    try {
        camStream = await navigator.mediaDevices.getUserMedia({
            video: { facingMode: { ideal: "environment" } }, audio: false,
        });
    } catch (err) {
        // Refused, or an older iOS. Fall back to the native picker — a clumsy
        // way to show ChuChu something beats no way at all.
        console.warn("no viewfinder, using the picker:", err);
        camInput.click();
        return;
    }
    camVideo.srcObject = camStream;
    viewfinder.hidden = false;
}

function closeCamera() {
    viewfinder.hidden = true;
    if (camStream) {
        camStream.getTracks().forEach((t) => t.stop());   // the light must go off
        camStream = null;
    }
    camVideo.srcObject = null;
}

/** Shrink whatever we captured. A phone frame is far bigger than the 768px the
 *  vision model sees, and the big version would block the audio socket. */
function toJpeg(source, w, h, maxSide = 768) {
    const scale = Math.min(1, maxSide / Math.max(w, h));
    const canvas = document.createElement("canvas");
    canvas.width = Math.round(w * scale);
    canvas.height = Math.round(h * scale);
    canvas.getContext("2d").drawImage(source, 0, 0, canvas.width, canvas.height);
    return canvas.toDataURL("image/jpeg", 0.72).split(",")[1];
}

function shoot() {
    if (!camStream || !isActive) return closeCamera();
    const jpeg = toJpeg(camVideo, camVideo.videoWidth, camVideo.videoHeight);
    closeCamera();                       // straight back to ChuChu, no confirming
    camBtn.classList.add("busy");
    socket.sendImage(jpeg);
    setTimeout(() => camBtn.classList.remove("busy"), 1500);
}

camBtn.addEventListener("click", openCamera);
document.getElementById("cam-shoot").addEventListener("click", shoot);
document.getElementById("cam-close").addEventListener("click", closeCamera);

// Only reached when getUserMedia was refused and the native picker ran instead.
camInput.addEventListener("change", () => {
    const file = camInput.files && camInput.files[0];
    camInput.value = "";
    if (!file || !isActive) return;
    const img = new Image();
    img.onload = () => {
        socket.sendImage(toJpeg(img, img.width, img.height));
        URL.revokeObjectURL(img.src);
    };
    img.src = URL.createObjectURL(file);
});

socket.onError = (msg) => {
    console.error("Server error:", msg);
};

socket.onTiming = (stt, llm, tts) => {
    const lastAssistant = convoEl.querySelector(".message.assistant:last-of-type");
    if (!lastAssistant) return;
    const badge = document.createElement("div");
    badge.className = "latency-badge";
    badge.textContent = `STT: ${stt}ms | LLM: ${llm}ms | TTS: ${tts}ms`;
    lastAssistant.after(badge);
};

// --- Audio callbacks ---

audio.onAudioChunk = (int16Array) => {
    socket.sendAudio(int16Array);
};

audio.onAudioLevel = (level) => {
    const pct = Math.min(level * 500, 100);
    levelBar.style.width = `${pct}%`;
    // The same number drives the squirrel. Him growing while the child talks is
    // the one animation that is about the child rather than about the app, and
    // it is the only feedback that his voice is arriving at all.
    document.body.style.setProperty("--level", Math.min(level * 5, 1).toFixed(3));
};

// Client-side interrupt: user spoke during TTS playback
audio.onUserSpeaking = () => {
    socket.sendInterrupt();
    if (currentAssistantEl) {
        currentAssistantEl.classList.remove("streaming");
        currentAssistantEl = null;
    }
};

// The TTS engine selector lived here. It let one tap change ChuChu's voice for
// every future session, from a control the child can reach — and he did, and the
// bot went silent. The server's config.tts_engine is the only authority now.

// --- UI ---

function addMessage(role, text, streaming = false) {
    const el = document.createElement("div");
    el.className = `message ${role}${streaming ? " streaming" : ""}`;
    el.textContent = text;
    convoEl.appendChild(el);
    convoEl.scrollTop = convoEl.scrollHeight;
    return el;
}

function stopSession() {
    audio.stopMic();
    socket.disconnect();
    micBtn.classList.remove("active");
    camBtn.hidden = true;
    closeCamera();                       // never leave the camera on after a stop
    hintEl.textContent = "tap to talk";
    isActive = false;
    levelBar.style.width = "0%";
    document.body.style.setProperty("--level", 0);
    document.body.dataset.state = "idle";
    stateEl.textContent = "IDLE";
    stateEl.className = "state-indicator";
}

micBtn.addEventListener("click", async () => {
    // Squash-and-stretch on every tap, before anything else can fail. A 7-year-old
    // needs to know the tap landed even when the mic is still waking up.
    micBtn.classList.remove("pounce");
    void micBtn.offsetWidth;               // restart the animation on a fast re-tap
    micBtn.classList.add("pounce");
    // On a timer, not on animationend: the moment the state rules take over they
    // outrank .pounce, so the animation never finishes and the event never fires —
    // leaving a stale class that stops the idle hop after the session ends.
    setTimeout(() => micBtn.classList.remove("pounce"), 420);

    if (!isActive) {
        // Waking the mic takes a moment and asking for permission can take much
        // longer. Say so, rather than looking dead.
        hintEl.textContent = "waking up…";
        try {
            await audio.startMic();
            socket.connect();
            micBtn.classList.add("active");
            isActive = true;
            camBtn.hidden = false;     // only while he is actually talking to him
            hintEl.textContent = "listening";
        } catch (err) {
            console.error("Failed to start:", err);
            // Not alert(): a modal in a home-screen app is a dead end for a child,
            // and it blocks everything behind it.
            fail("let me hear you first");
        }
    } else {
        stopSession();
    }
});
