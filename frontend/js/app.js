/**
 * Main app — wires AudioManager, VoiceWebSocket, and DOM together.
 */

const audio = new AudioManager();
const socket = new VoiceWebSocket();

// DOM elements
const micBtn = document.getElementById("mic-btn");
const statusEl = document.getElementById("status");
const stateEl = document.getElementById("state-indicator");
const convoEl = document.getElementById("conversation");
const levelBar = document.getElementById("audio-level-bar");
const ttsModelSelect = document.getElementById("tts-model");
const ttsStatusEl = document.getElementById("tts-status");

let isActive = false;
let currentAssistantEl = null;

// --- Socket callbacks ---

socket.onConnectionChange = (connected) => {
    statusEl.textContent = connected ? "Online" : "Offline";
    statusEl.className = `status ${connected ? "online" : "offline"}`;
    micBtn.disabled = !connected;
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
};

// Client-side interrupt: user spoke during TTS playback
audio.onUserSpeaking = () => {
    socket.sendInterrupt();
    if (currentAssistantEl) {
        currentAssistantEl.classList.remove("streaming");
        currentAssistantEl = null;
    }
};

// --- TTS model selector ---

ttsModelSelect.addEventListener("change", async () => {
    const engine = ttsModelSelect.value;
    ttsStatusEl.textContent = "Loading…";
    ttsStatusEl.className = "tts-status";
    ttsModelSelect.disabled = true;
    micBtn.disabled = true;

    try {
        const res = await fetch("/api/tts/load", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ engine }),
        });
        const data = await res.json();

        if (!res.ok) {
            ttsStatusEl.textContent = data.error || "Failed";
            ttsStatusEl.className = "tts-status error";
            return;
        }

        ttsStatusEl.textContent = "Ready";
        ttsStatusEl.className = "tts-status ready";
        setTimeout(() => { ttsStatusEl.textContent = ""; }, 2000);
    } catch (err) {
        ttsStatusEl.textContent = "Network error";
        ttsStatusEl.className = "tts-status error";
    } finally {
        ttsModelSelect.disabled = false;
        micBtn.disabled = false;
    }
});

// --- UI ---

function addMessage(role, text, streaming = false) {
    const el = document.createElement("div");
    el.className = `message ${role}${streaming ? " streaming" : ""}`;
    el.textContent = text;
    convoEl.appendChild(el);
    convoEl.scrollTop = convoEl.scrollHeight;
    return el;
}

micBtn.addEventListener("click", async () => {
    if (!isActive) {
        try {
            await audio.startMic();
            socket.connect();
            micBtn.classList.add("active");
            ttsModelSelect.disabled = true;
            isActive = true;
        } catch (err) {
            console.error("Failed to start:", err);
            alert("Microphone access required.");
        }
    } else {
        audio.stopMic();
        socket.disconnect();
        micBtn.classList.remove("active");
        ttsModelSelect.disabled = false;
        isActive = false;
        levelBar.style.width = "0%";
        stateEl.textContent = "IDLE";
        stateEl.className = "state-indicator";
    }
});
