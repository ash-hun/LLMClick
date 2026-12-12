// The microphone as int16 PCM, 1280 samples (80 ms at 16 kHz) at a time: what the agent's wake word page sends.
const FRAME_SAMPLES = 1280;

class Capture extends AudioWorkletProcessor {
  constructor() {
    super();
    this._frame = new Int16Array(FRAME_SAMPLES);
    this._filled = 0;
  }

  process(inputs) {
    const channel = inputs[0] && inputs[0][0];
    if (!channel) return true;
    for (let i = 0; i < channel.length; i++) {
      const s = Math.max(-1, Math.min(1, channel[i]));
      this._frame[this._filled++] = s < 0 ? s * 0x8000 : s * 0x7fff;
      if (this._filled === FRAME_SAMPLES) {
        this.port.postMessage(this._frame.buffer, [this._frame.buffer]);
        this._frame = new Int16Array(FRAME_SAMPLES);
        this._filled = 0;
      }
    }
    return true;
  }
}

registerProcessor('capture', Capture);
