/* global AudioWorkletProcessor, registerProcessor, sampleRate */

class ParapperPcmProcessor extends AudioWorkletProcessor {
  remaining = sampleRate;
  sum = 0;
  used = 0;
  running = true;

  constructor({ processorOptions }) {
    super();
    this.frameSamples = processorOptions.frameSamples;
    this.targetSampleRate = processorOptions.targetSampleRate;
    this.frames = new Float32Array(this.frameSamples);
    this.port.onmessage = () => {
      this.running = false;
      if (this.used > 0) {
        const tail = this.frames.slice(0, this.used);
        this.port.postMessage(tail, [tail.buffer]);
      }
      this.port.postMessage(null);
    };
  }

  process(inputs) {
    const samples = inputs[0]?.[0];
    if (!this.running || !samples) return true;
    for (const sample of samples) {
      // Average the input sample over the covered portion of each 16 kHz interval.
      let input = this.targetSampleRate;
      while (input >= this.remaining) {
        this.sum += sample * this.remaining;
        input -= this.remaining;
        this.frames[this.used++] = this.sum / sampleRate;
        this.remaining = sampleRate;
        this.sum = 0;
        if (this.used === this.frames.length) {
          this.port.postMessage(this.frames, [this.frames.buffer]);
          this.frames = new Float32Array(this.frameSamples);
          this.used = 0;
        }
      }
      this.sum += sample * input;
      this.remaining -= input;
    }
    return true;
  }
}

registerProcessor("parapper-pcm", ParapperPcmProcessor);
