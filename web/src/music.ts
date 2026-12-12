/** 月映川 / Moonlit River. Original 32-bar score in D, 76 bpm.
 * Each row is one bar: voicing (bass first), then the eight eighth-note
 * positions of the melody. Zero leaves space for the previous note to ring.
 */
const tableScore = [
  [[38, 57, 62, 66, 76], [0, 69, 74, 0, 76, 78, 0, 76]],
  [[33, 52, 59, 61, 69], [73, 0, 0, 0, 0, 69, 71, 73]],
  [[35, 54, 57, 62, 69], [74, 0, 78, 0, 0, 76, 74, 0]],
  [[42, 57, 61, 64, 69], [69, 0, 0, 0, 0, 0, 66, 69]],
  [[43, 55, 59, 62, 69], [71, 0, 0, 74, 0, 76, 78, 0]],
  [[38, 54, 57, 62, 66], [76, 0, 74, 0, 69, 0, 0, 66]],
  [[40, 55, 59, 62, 66], [64, 0, 66, 67, 71, 0, 0, 74]],
  [[33, 52, 57, 62, 71], [69, 0, 0, 0, 0, 0, 0, 0]],

  [[38, 57, 62, 66, 76], [0, 69, 74, 0, 76, 78, 0, 81]],
  [[37, 52, 57, 61, 71], [80, 0, 76, 0, 0, 73, 71, 69]],
  [[35, 54, 57, 62, 69], [71, 0, 0, 74, 78, 0, 81, 0]],
  [[42, 57, 61, 64, 69], [76, 0, 0, 0, 73, 0, 69, 0]],
  [[43, 55, 59, 62, 69], [0, 71, 74, 0, 0, 78, 76, 74]],
  [[42, 54, 57, 62, 69], [69, 0, 0, 66, 0, 69, 74, 0]],
  [[40, 55, 59, 62, 66], [71, 0, 69, 67, 66, 0, 64, 0]],
  [[33, 52, 57, 61, 69], [61, 0, 64, 0, 0, 0, 0, 0]],

  [[35, 54, 59, 62, 69], [66, 0, 0, 69, 71, 0, 0, 0]],
  [[43, 55, 59, 62, 66], [0, 0, 74, 0, 0, 71, 69, 0]],
  [[38, 54, 57, 62, 69], [66, 0, 0, 0, 64, 66, 69, 0]],
  [[33, 52, 57, 61, 71], [64, 0, 0, 0, 0, 0, 0, 0]],
  [[40, 55, 59, 62, 66], [67, 0, 0, 71, 0, 74, 76, 0]],
  [[42, 57, 61, 64, 69], [0, 73, 76, 0, 78, 0, 0, 0]],
  [[43, 55, 59, 62, 69], [79, 0, 78, 0, 74, 0, 71, 0]],
  [[33, 52, 57, 62, 69], [69, 0, 0, 0, 0, 0, 0, 76]],

  [[38, 57, 62, 66, 76], [78, 0, 0, 81, 0, 78, 76, 0]],
  [[37, 52, 57, 61, 71], [73, 0, 0, 69, 71, 0, 73, 0]],
  [[35, 54, 57, 62, 69], [74, 0, 0, 78, 0, 81, 83, 0]],
  [[33, 54, 57, 62, 66], [81, 0, 0, 0, 78, 0, 76, 74]],
  [[43, 55, 59, 62, 69], [71, 0, 0, 69, 67, 0, 0, 0]],
  [[33, 52, 57, 61, 71], [0, 64, 69, 0, 71, 73, 0, 69]],
  [[38, 54, 57, 62, 76], [74, 0, 0, 0, 0, 0, 0, 0]],
  [[33, 52, 57, 62, 71], [0, 0, 0, 0, 0, 0, 0, 0]],
];
/** An original lobby theme in G. The two groups of three eighth notes
 * leave longer rests between phrases than the four-beat table score. */
const lobbyScore = [
  [[43, 55, 59, 62, 69], [71, 0, 74, 0, 76, 0]],
  [[38, 54, 57, 62, 66], [74, 0, 0, 69, 0, 66]],
  [[40, 55, 59, 64, 71], [67, 0, 71, 0, 0, 74]],
  [[35, 54, 59, 62, 69], [66, 0, 0, 0, 0, 0]],
  [[36, 55, 60, 64, 71], [64, 0, 67, 71, 0, 74]],
  [[35, 55, 59, 62, 67], [71, 0, 0, 67, 0, 0]],
  [[33, 52, 57, 60, 67], [69, 0, 71, 72, 0, 0]],
  [[38, 54, 57, 62, 69], [0, 0, 69, 0, 0, 0]],

  [[40, 55, 59, 64, 71], [76, 0, 0, 79, 0, 76]],
  [[38, 54, 57, 62, 69], [74, 0, 0, 0, 0, 69]],
  [[36, 55, 60, 64, 71], [72, 0, 71, 67, 0, 0]],
  [[43, 55, 59, 62, 69], [0, 0, 0, 0, 0, 0]],
  [[33, 52, 57, 60, 67], [69, 0, 72, 0, 76, 0]],
  [[35, 54, 59, 62, 69], [74, 0, 71, 0, 0, 69]],
  [[36, 55, 60, 64, 69], [67, 0, 0, 64, 0, 67]],
  [[38, 54, 57, 62, 69], [69, 0, 0, 0, 0, 0]],

  [[43, 55, 59, 62, 69], [71, 0, 74, 0, 76, 0]],
  [[42, 54, 57, 62, 69], [74, 0, 0, 69, 0, 0]],
  [[40, 55, 59, 64, 71], [67, 0, 71, 74, 0, 76]],
  [[38, 55, 59, 62, 67], [79, 0, 0, 0, 0, 74]],
  [[36, 55, 60, 64, 71], [76, 0, 74, 71, 0, 67]],
  [[38, 54, 57, 62, 69], [69, 0, 0, 66, 0, 0]],
  [[43, 55, 59, 62, 71], [67, 0, 0, 0, 0, 0]],
  [[38, 55, 57, 62, 69], [0, 0, 0, 0, 0, 0]],
];

export type MusicScene = "lobby" | "table";

/** Generate one sample per instrument. Repitch with the audio clock, so
 * rendering frames and polling the table cannot change the rhythm. */
function instrument(ctx: BaseAudioContext, midi: number, seconds: number,
                    synth: (phase: number, t: number, noise: number) => number) {
  const rate = 24000;
  const buffer = ctx.createBuffer(1, rate * seconds, rate);
  const samples = buffer.getChannelData(0);
  const frequency = 440 * 2 ** ((midi - 69) / 12);
  let seed = 123;
  for (let i = 0; i < samples.length; i++) {
    const t = i / rate;
    seed = Math.imul(16807, seed) >>> 0;
    samples[i] = synth(2 * Math.PI * frequency * t, t, seed / 2147483648 - 1)
      * Math.min(1, t * 400, (seconds - t) * 10);
  }
  return { buffer, midi };
}

export function createScore(ctx: BaseAudioContext, output: AudioNode, scene: MusicScene) {
  const lobby = scene === "lobby";
  const score = lobby ? lobbyScore : tableScore;
  const eighth = 30 / (lobby ? 66 : 76);
  const barSeconds = eighth * score[0][1].length;
  const { sin, exp } = Math;
  const koto = instrument(ctx, 74, 3, (p, t, n) => {
    const x = p + 0.17 * (1 - exp(-50 * t));
    return (sin(x) + 0.33 * sin(x * 1.003)) * exp(-2.6 * t)
      + (0.34 * sin(x * 2.002) + 0.18 * sin(x * 3.008)) * exp(-6 * t)
      + 0.12 * sin(x * 5.03) * exp(-12 * t) + 0.08 * n * exp(-120 * t);
  });
  const keys = instrument(ctx, 62, 5, (p, t) =>
    (sin(p + 0.45 * exp(-5 * t) * sin(2 * p)) + 0.25 * sin(p * 1.002)) * exp(-1.8 * t));
  const bass = instrument(ctx, 38, 5, (p, t) =>
    Math.min(1, t * 35) * (sin(p) + 0.36 * sin(p * 2) + 0.1 * sin(p * 3)) * exp(-1.1 * t));
  const strings = instrument(ctx, 65, 6, (p, t) =>
    (1 - exp(-2 * t)) * (sin(p) + sin(p * 1.004) + sin(p * 0.995) + 0.22 * sin(2 * p)) / 3);
  const accent = lobby
    ? instrument(ctx, 81, 4, (p, t) =>
        (sin(p) + 0.21 * sin(2.007 * p) + 0.1 * sin(3.98 * p) * exp(-5 * t)) * exp(-1.55 * t))
    : instrument(ctx, 37, 1, (p, t, n) =>
        sin(p + 4 * (1 - exp(-35 * t))) * exp(-9 * t) + 0.2 * n * exp(-65 * t));

  const mix = ctx.createGain();
  const pulse = ctx.createGain();
  pulse.gain.value = 0;
  pulse.connect(mix);
  mix.connect(output);
  // Two diffuse reflections keep the dry pluck distinct from tile impacts.
  for (const [delay, pan, level] of [[0.19, -0.75, 0.16], [eighth * 1.5, 0.65, 0.12]]) {
    const tap = ctx.createDelay();
    tap.delayTime.value = delay;
    const lowpass = ctx.createBiquadFilter();
    lowpass.frequency.value = 1900;
    const gain = ctx.createGain();
    gain.gain.value = level;
    const stereo = ctx.createStereoPanner();
    stereo.pan.value = pan;
    mix.connect(tap).connect(lowpass).connect(gain).connect(stereo).connect(output);
  }

  function bar(index: number, time: number) {
    const [chord, melody] = score[index % score.length];
    function note(voice: typeof keys, pitch: number, step: number, level: number, pan: number,
                  length = 4, target = mix) {
      const start = time + step * eighth;
      const end = start + length * eighth;
      const source = ctx.createBufferSource();
      source.buffer = voice.buffer;
      source.playbackRate.value = 2 ** ((pitch - voice.midi) / 12);
      const gain = ctx.createGain();
      gain.gain.setValueAtTime(level, start);
      gain.gain.setTargetAtTime(0, end, 0.09);
      const stereo = ctx.createStereoPanner();
      stereo.pan.value = pan;
      source.connect(gain).connect(stereo).connect(target);
      source.start(start);
      source.stop(end + 0.6);
    }
    if (lobby) {
      note(bass, chord[0], 0, 0.16, 0, 5.5);
      note(strings, chord[2], 0, 0.08, -0.5, 5.8);
      note(strings, chord[3], 0.14, 0.07, 0.5, 5.6);
      const pattern = index % 2 ? [1, 3, 2, 4] : [1, 2, 3, 4];
      pattern.forEach((n, i) => note(koto, chord[n], [0, 1, 2, 4][i], 0.069 - i * 0.008, -0.35));
      melody.forEach((pitch, i) => {
        if (!pitch) return;
        note(keys, pitch, i + 0.025, i % 3 ? 0.14 : 0.18, 0.15, 3);
        if (i === 0 && index % 2 === 0) note(accent, pitch + 12, 0.07, 0.045, 0.42);
      });
      return;
    }
    const bridge = index % score.length >= 16 && index % score.length < 24;
    note(bass, chord[0], 0, 0.22, 0, 7);
    for (let i = 1; i <= 3; i++) note(strings, chord[i], 0, 0.075, (i - 2) * 0.6, 7.7);
    const arpeggio = index % 2 ? [1, 3, 4, 2] : [2, 3, 1, 4];
    arpeggio.forEach((n, i) => note(keys, chord[n], [0, 1.5, 3, 6][i], 0.105 - i * 0.012, -0.32));
    melody.forEach((pitch, i) => {
      if (pitch) note(bridge ? keys : koto, pitch, i + 0.03, i % 2 ? 0.14 : 0.185, 0.2);
    });
    if (index % 8 === 7) note(koto, chord[4] + 12, 5, 0.07, -0.58);
    // A synchronized, separately faded rhythm enters at riichi.
    for (const i of [0, 3, 4, 7]) {
      note(accent, 37, i, i % 4 ? 0.085 : 0.2, 0, 1, pulse);
      note(keys, chord[i % 3 + 1] + 12, i + 0.5, 0.08, -0.5, 0.7, pulse);
    }
  }
  return { bar, barSeconds, pulse: pulse.gain };
}
