class PCMCaptureProcessor extends AudioWorkletProcessor {
  constructor(options) {
    super();
    this.targetRate = (options.processorOptions && options.processorOptions.targetRate) || 16000;
    this._buffer = [];
  }

  process(inputs) {
    const input = inputs[0];
    if (!input || !input[0]) return true;
    const channel = input[0];

    // Downsample from AudioContext sampleRate (typically 48000) to 16000 Hz
    const ratio = sampleRate / this.targetRate;
    for (let i = 0; i < channel.length; i += ratio) {
      const idx = Math.floor(i);
      const s = Math.max(-1, Math.min(1, channel[idx]));
      this._buffer.push(s < 0 ? s * 0x8000 : s * 0x7fff);
    }

    // Flush every 512 samples (32ms @ 16kHz) matching Silero VAD frame size
    while (this._buffer.length >= 512) {
      const chunk = new Int16Array(this._buffer.splice(0, 512));
      this.port.postMessage(chunk.buffer, [chunk.buffer]);
    }
    return true;
  }
}

registerProcessor("pcm-capture-processor", PCMCaptureProcessor);
