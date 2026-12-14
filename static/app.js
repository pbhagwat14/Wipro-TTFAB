const startBtn = document.getElementById("startBtn");
const stopBtn = document.getElementById("stopBtn");
const resetBtn = document.getElementById("resetBtn");
const modeSelect = document.getElementById("modeSelect");
const textForm = document.getElementById("textForm");
const textInput = document.getElementById("textInput");
const sendBtn = document.getElementById("sendBtn");

const webcamEl = document.getElementById("webcam");
const backendInfo = document.getElementById("backendInfo");
const vadPill = document.getElementById("vadPill");
const framePill = document.getElementById("framePill");
const chatLog = document.getElementById("chatLog");

const ttfabVal = document.getElementById("ttfabVal");
const bargeVal = document.getElementById("bargeVal");
const filterVal = document.getElementById("filterVal");
const tokensVal = document.getElementById("tokensVal");
const framesStat = document.getElementById("framesStat");
const asrStat = document.getElementById("asrStat");
const vlmFirstStat = document.getElementById("vlmFirstStat");
const ttsFirstStat = document.getElementById("ttsFirstStat");

let ws = null;
let mediaStream = null;
let audioCtx = null;
let workletNode = null;
let videoTimer = null;
let ttsSampleRate = 22050;
let nextPlayTime = 0;
let activeSources = [];
let currentTurnId = null;
let currentMsgEl = null;

function appendEvent(html) {
  const div = document.createElement("div");
  div.className = "msg event";
  div.innerHTML = html;
  chatLog.appendChild(div);
  chatLog.scrollTop = chatLog.scrollHeight;
}

function stopPlaybackImmediate() {
  for (const src of activeSources) {
    try { src.stop(); } catch (_) {}
  }
  activeSources = [];
  if (audioCtx) {
    nextPlayTime = audioCtx.currentTime;
  }
}

function playPCM16(int16Buf) {
  if (!audioCtx) return;
  const int16 = new Int16Array(int16Buf);
  const float32 = new Float32Array(int16.length);
  for (let i = 0; i < int16.length; i++) {
    float32[i] = int16[i] / 32768.0;
  }
  const audioBuf = audioCtx.createBuffer(1, float32.length, ttsSampleRate);
  audioBuf.copyToChannel(float32, 0);

  const src = audioCtx.createBufferSource();
  src.buffer = audioBuf;
  src.connect(audioCtx.destination);

  const now = audioCtx.currentTime;
  if (nextPlayTime < now) {
    nextPlayTime = now + 0.01;
  }
  src.start(nextPlayTime);
  nextPlayTime += audioBuf.duration;
  activeSources.push(src);
  src.onended = () => {
    activeSources = activeSources.filter((s) => s !== src);
  };
}

async function startSession() {
  startBtn.disabled = true;
  try {
    mediaStream = await navigator.mediaDevices.getUserMedia({
      audio: {
        echoCancellation: true,
        noiseSuppression: true,
        autoGainControl: true,
      },
      video: { width: { ideal: 640 }, height: { ideal: 480 }, frameRate: { ideal: 15 } },
    });
    webcamEl.srcObject = mediaStream;

    audioCtx = new (window.AudioContext || window.webkitAudioContext)();
    await audioCtx.audioWorklet.addModule("/static/pcm-processor.js");

    const mode = modeSelect.value;
    const proto = location.protocol === "https:" ? "wss" : "ws";
    const qs = mode ? `?mode=${encodeURIComponent(mode)}` : "";
    ws = new WebSocket(`${proto}://${location.host}/ws/stream${qs}`);
    ws.binaryType = "arraybuffer";

    ws.onopen = () => {
      stopBtn.disabled = false;
      resetBtn.disabled = false;
      textInput.disabled = false;
      sendBtn.disabled = false;

      // Mic -> AudioWorklet -> WebSocket [0x01][PCM16]
      const micSrc = audioCtx.createMediaStreamSource(mediaStream);
      workletNode = new AudioWorkletNode(audioCtx, "pcm-capture-processor", {
        processorOptions: { targetRate: 16000 },
      });
      workletNode.port.onmessage = (ev) => {
        if (!ws || ws.readyState !== WebSocket.OPEN) return;
        const pcm = new Uint8Array(ev.data);
        const frame = new Uint8Array(1 + pcm.length);
        frame[0] = 0x01;
        frame.set(pcm, 1);
        ws.send(frame.buffer);
      };
      micSrc.connect(workletNode);

      // Webcam -> Canvas JPEG @ 5 FPS -> WebSocket [0x02][JPEG]
      const canvas = document.createElement("canvas");
      const ctx = canvas.getContext("2d");
      videoTimer = setInterval(() => {
        if (!ws || ws.readyState !== WebSocket.OPEN || webcamEl.videoWidth === 0) return;
        const scale = Math.min(1, 512 / webcamEl.videoWidth);
        canvas.width = Math.round(webcamEl.videoWidth * scale);
        canvas.height = Math.round(webcamEl.videoHeight * scale);
        ctx.drawImage(webcamEl, 0, 0, canvas.width, canvas.height);
        canvas.toBlob(
          async (blob) => {
            if (!blob || !ws || ws.readyState !== WebSocket.OPEN) return;
            const buf = new Uint8Array(await blob.arrayBuffer());
            const frame = new Uint8Array(1 + buf.length);
            frame[0] = 0x02;
            frame.set(buf, 1);
            ws.send(frame.buffer);
          },
          "image/jpeg",
          0.75
        );
      }, 200);
    };

    ws.onmessage = (ev) => {
      if (ev.data instanceof ArrayBuffer) {
        const view = new DataView(ev.data);
        const kind = view.getUint8(0);
        if (kind === 0x01) {
          const turnId = view.getUint32(1);
          if (turnId === currentTurnId) {
            playPCM16(ev.data.slice(5));
          }
        }
        return;
      }

      const msg = JSON.parse(ev.data);
      if (msg.type === "session_ready") {
        ttsSampleRate = msg.tts_sample_rate || 22050;
        backendInfo.textContent = `Connected | VAD: ${msg.vad_backend} | ASR: ${msg.asr_backend || "none"} | VLM: ${msg.vlm_backend} | TTS: ${msg.tts_backend}`;
        appendEvent("Session connected and streaming.");
      } else if (msg.type === "user_transcript") {
        appendEvent(`You (${msg.asr_ms} ms ASR): ${msg.text}`);
        asrStat.textContent = `ASR: ${msg.asr_ms} ms`;
      } else if (msg.type === "vad_state") {
        vadPill.textContent = `VAD: ${msg.state}`;
        if (msg.state === "speaking" && activeSources.length > 0) {
          stopPlaybackImmediate();
          currentTurnId = null;
        }
      } else if (msg.type === "visual_stats") {
        framePill.textContent = msg.kept
          ? `Vision: KEPT (${msg.reason})`
          : `Vision: dropped`;
        filterVal.textContent = `${msg.drop_ratio_pct}%`;
        tokensVal.textContent = `${msg.estimated_tokens_saved}`;
        framesStat.textContent = `Frames: ${msg.frames_kept} kept / ${msg.frames_received} recv`;
      } else if (msg.type === "turn_start") {
        stopPlaybackImmediate();
        currentTurnId = msg.turn_id;
        ttsSampleRate = msg.tts_sample_rate || ttsSampleRate;
        currentMsgEl = document.createElement("div");
        currentMsgEl.className = "msg assistant";
        currentMsgEl.textContent = "";
        chatLog.appendChild(currentMsgEl);
      } else if (msg.type === "assistant_delta" && msg.turn_id === currentTurnId && currentMsgEl) {
        currentMsgEl.textContent += msg.text;
        chatLog.scrollTop = chatLog.scrollHeight;
      } else if (msg.type === "ttfab" && msg.turn_id === currentTurnId) {
        ttfabVal.textContent = `${msg.ttfab_ms} ms`;
        ttfabVal.className = `value ${msg.ttfab_ms < 500 ? "good" : "warn"}`;
      } else if (msg.type === "barge_in") {
        stopPlaybackImmediate();
        currentTurnId = null;
        bargeVal.textContent = `${msg.cancel_latency_ms} ms`;
        bargeVal.className = `value ${msg.cancel_latency_ms < 150 ? "good" : "bad"}`;
        vadPill.textContent = "VAD: Barge-In!";
        appendEvent(`Barge-in triggered: cancelled in <b>${msg.cancel_latency_ms} ms</b>`);
      } else if (msg.type === "turn_end") {
        vadPill.textContent = "VAD: Listening";
        if (msg.asr_ms != null) {
          asrStat.textContent = `ASR: ${msg.asr_ms} ms`;
        }
        if (msg.vad_to_vlm_first_token_ms != null) {
          vlmFirstStat.textContent = `VLM TTFT: ${msg.vad_to_vlm_first_token_ms} ms`;
        }
        if (msg.clause_to_tts_first_byte_ms != null) {
          ttsFirstStat.textContent = `TTS Synth: ${msg.clause_to_tts_first_byte_ms} ms`;
        }
      } else if (msg.type === "error") {
        appendEvent(`Error: ${msg.message}`);
      }
    };

    ws.onclose = () => stopSession();
  } catch (err) {
    appendEvent(`Failed to start: ${err.message}`);
    stopSession();
  }
}

function stopSession() {
  if (videoTimer) { clearInterval(videoTimer); videoTimer = null; }
  stopPlaybackImmediate();
  if (workletNode) { workletNode.disconnect(); workletNode = null; }
  if (audioCtx) { audioCtx.close(); audioCtx = null; }
  if (mediaStream) {
    mediaStream.getTracks().forEach((t) => t.stop());
    mediaStream = null;
  }
  if (ws && ws.readyState === WebSocket.OPEN) { ws.close(); }
  ws = null;
  startBtn.disabled = false;
  stopBtn.disabled = true;
  resetBtn.disabled = true;
  textInput.disabled = true;
  sendBtn.disabled = true;
  backendInfo.textContent = "Disconnected";
  vadPill.textContent = "VAD: Idle";
}

startBtn.addEventListener("click", startSession);
stopBtn.addEventListener("click", stopSession);
resetBtn.addEventListener("click", () => {
  if (ws && ws.readyState === WebSocket.OPEN) {
    stopPlaybackImmediate();
    ws.send(JSON.stringify({ type: "reset" }));
    appendEvent("Conversation and visual buffer reset.");
  }
});

textForm.addEventListener("submit", (e) => {
  e.preventDefault();
  const txt = textInput.value.trim();
  if (!txt || !ws || ws.readyState !== WebSocket.OPEN) return;
  appendEvent(`You: ${txt}`);
  ws.send(JSON.stringify({ type: "text_prompt", text: txt }));
  textInput.value = "";
});
