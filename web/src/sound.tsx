import { useEffect, useRef, useState, useSyncExternalStore } from "react";
import { ChevronDown, Music2, Volume2, VolumeX } from "lucide-react";
import { useI18n } from "./i18n";
import { createScore, type MusicScene } from "./music";
import type { Table } from "./types";

function readVolume(key: string, fallback: number) {
  try {
    const saved = localStorage.getItem(key);
    if (saved !== null && Number.isFinite(+saved)) return Math.max(0, Math.min(1, +saved));
  } catch { /* A private browser may block storage. */ }
  return fallback;
}
let enabled = false;
let musicOn = true;
let volume = readVolume("riichilm.volume", 0.35);
let musicVolume = readVolume("riichilm.musicVolume", 0.25);
try {
  enabled = localStorage.getItem("riichilm.sound") === "on";
  musicOn = localStorage.getItem("riichilm.music") !== "off";
} catch { /* Session settings still work. */ }

const listeners = new Set<() => void>();
const subscribe = (listener: () => void) => { listeners.add(listener); return () => { listeners.delete(listener); }; };
function update() {
  try {
    localStorage.setItem("riichilm.sound", enabled ? "on" : "off");
    localStorage.setItem("riichilm.music", musicOn ? "on" : "off");
    localStorage.setItem("riichilm.volume", String(volume));
    localStorage.setItem("riichilm.musicVolume", String(musicVolume));
  } catch { /* Session settings still work. */ }
  syncMixer();
  listeners.forEach((listener) => listener());
}

let audio: { ctx: AudioContext; effects: GainNode } | undefined;
let music: { output: GainNode; pulse: AudioParam; timer: number } | undefined;
let scene: MusicScene | null = null;
let riichi = false;
const nextBar = { lobby: 0, table: 0 };

function syncMixer() {
  if (!audio) return;
  const { ctx, effects } = audio;
  const audible = enabled && !document.hidden && ctx.state === "running";
  effects.gain.setTargetAtTime(audible ? volume : 0, ctx.currentTime, 0.008);
  if (!audible || !scene || !musicOn || musicVolume === 0) {
    if (music) {
      const { output, timer } = music;
      window.clearInterval(timer);
      output.gain.setTargetAtTime(0, ctx.currentTime, audible && !scene ? 0.12 : 0.008);
      window.setTimeout(() => output.disconnect(), 700);
      music = undefined;
    }
    return;
  }
  if (!music) {
    const output = ctx.createGain();
    output.gain.value = 0;
    output.connect(ctx.destination);
    const track = scene;
    const score = createScore(ctx, output, track);
    let next = ctx.currentTime + 0.02;
    const schedule = () => {
      if (next > ctx.currentTime + 0.65) return;
      // Skip missed time after sleep instead of playing a backlog of notes.
      next = Math.max(next, ctx.currentTime + 0.01);
      score.bar(nextBar[track]++, next);
      next += score.barSeconds;
    };
    schedule();
    music = { output, pulse: score.pulse, timer: window.setInterval(schedule, 250) };
  }
  music.output.gain.setTargetAtTime(musicVolume, ctx.currentTime, 0.08);
  music.pulse.setTargetAtTime(riichi ? 1 : 0, ctx.currentTime, 0.35);
}

async function unlock() {
  if (!enabled || document.hidden || !window.AudioContext) return;
  try {
    if (!audio) {
      const ctx = new AudioContext();
      const effects = ctx.createGain();
      effects.connect(ctx.destination);
      audio = { ctx, effects };
      ctx.onstatechange = syncMixer;
      syncMixer();
    }
    if (audio.ctx.state !== "running") await audio.ctx.resume();
  } catch { /* A browser that denies audio must still allow play. */ }
}

function useMusic(track: MusicScene | null) {
  useEffect(() => {
    if (!track) return;
    scene = track;
    syncMixer();
    return () => {
      scene = null;
      syncMixer();
    };
  }, [track]);
}

/** Catch the actual launch gesture, before the async table request mounts Game. */
export function useArenaAudio(table: Table | null, inLobby: boolean) {
  useMusic(!table && inLobby ? "lobby" : null);
  useEffect(() => { nextBar.table = 0; }, [table?.table_id]);
  useEffect(() => {
    window.addEventListener("pointerdown", unlock);
    window.addEventListener("keydown", unlock);
    document.addEventListener("visibilitychange", syncMixer);
    return () => {
      window.removeEventListener("pointerdown", unlock);
      window.removeEventListener("keydown", unlock);
      document.removeEventListener("visibilitychange", syncMixer);
    };
  }, []);
}

export function toggleSound() {
  enabled = !enabled;
  update();
  if (enabled) void unlock().then(() => playCue("turn"));
}

// Frequencies share the score's tonal palette. The first two short resonances
// of a tile are its sharp face and lower, softer contact with the felt.
const cues = {
  tile: [1580, 493], drawTile: [610, 920], select: [1250], pass: [392, 294],
  turn: [587, 880], response: [440, 587, 740], dora: [1109, 1319],
  chi: [587, 740, 880], pon: [440, 440, 659], kan: [294, 370, 440, 587],
  riichi: [740, 880, 1109, 1479], start: [294, 440, 587, 740],
  ron: [440, 587, 740, 1109], tsumo: [587, 740, 880, 1175, 1480],
  yaku: [880], count: [440, 587, 740, 880], settle: [587, 1175],
  draw: [440, 370, 294], final: [294, 440, 587, 740, 880, 1175],
};
type Cue = keyof typeof cues;

export function playCue(cue: Cue, delay = 0) {
  if (!enabled || !volume || !audio || audio.ctx.state !== "running" || document.hidden) return;
  const { ctx, effects } = audio;
  const contact = cue === "tile" || cue === "drawTile" || cue === "select";
  // A short noisy transient gives the clack an uneven edge. Drawing a tile
  // uses a longer, quieter brush across the felt.
  if (contact) {
    const brush = cue === "drawTile";
    const noise = ctx.createBuffer(1, Math.ceil(ctx.sampleRate * (brush ? 0.12 : 0.04)), ctx.sampleRate);
    const samples = noise.getChannelData(0);
    let previous = 0;
    for (let i = 0; i < samples.length; i++) {
      const t = i / ctx.sampleRate;
      const next = Math.random() * 2 - 1;
      previous = 0.83 * previous + 0.17 * next;
      samples[i] = brush
        ? previous * 0.21 * Math.sin(Math.PI * i / samples.length)
        : (next - previous) * (cue === "tile" ? 0.23 : 0.08) * Math.exp(-t * 220);
    }
    const source = ctx.createBufferSource();
    source.buffer = noise;
    source.connect(effects);
    source.start(ctx.currentTime + delay);
  }
  const ending = cue === "tsumo" || cue === "ron" || cue === "final";
  const step = contact ? 0.011 : cue === "riichi" ? 0.055 : 0.085;
  const duration = contact ? 0.061 : ending ? 0.68 : 0.29;
  const soft = cue === "yaku" || cue === "count" || cue === "settle";
  const amplitude = soft ? 0.065 : cue === "tile" ? 0.31 : contact ? 0.1 : 0.15;
  cues[cue].forEach((frequency, i) => {
    const oscillator = ctx.createOscillator(), gain = ctx.createGain();
    const time = ctx.currentTime + delay + i * step;
    oscillator.type = (contact && !i) || cue === "kan" ? "triangle" : "sine";
    oscillator.frequency.setValueAtTime(frequency, time);
    if (contact) oscillator.frequency.exponentialRampToValueAtTime(frequency * 0.57, time + duration);
    gain.gain.setValueAtTime(0, time);
    gain.gain.linearRampToValueAtTime(amplitude, time + (contact ? 0.001 : 0.005));
    gain.gain.exponentialRampToValueAtTime(0.0001, time + duration);
    oscillator.connect(gain).connect(effects);
    oscillator.start(time);
    oscillator.stop(time + duration);
  });
}

export function SoundControl() {
  const { t } = useI18n();
  useSyncExternalStore(subscribe, () => [enabled, volume, musicVolume, musicOn].join("/"));
  const [open, setOpen] = useState(false);
  const rootRef = useRef<HTMLDivElement>(null);
  const settingsRef = useRef<HTMLButtonElement>(null);
  const musicActive = enabled && musicOn && musicVolume > 0;
  const toggleMusic = () => {
    musicOn = !musicActive;
    if (musicOn) {
      enabled = true;
      if (!musicVolume) musicVolume = 0.25;
    }
    update();
    void unlock();
  };
  useEffect(() => {
    if (!open) return;
    const dismiss = (event: PointerEvent) => {
      if (!rootRef.current?.contains(event.target as Node)) setOpen(false);
    };
    const escape = (event: KeyboardEvent) => {
      if (event.key !== "Escape") return;
      event.stopPropagation();
      setOpen(false);
      settingsRef.current?.focus();
    };
    window.addEventListener("pointerdown", dismiss);
    window.addEventListener("keydown", escape, true);
    return () => {
      window.removeEventListener("pointerdown", dismiss);
      window.removeEventListener("keydown", escape, true);
    };
  }, [open]);

  return (
    <div ref={rootRef} className={`sound-control ${open ? "is-open" : ""}`}>
      <button type="button" className="table-tool sound-toggle"
        aria-label={t(enabled ? "关闭音效" : "开启音效")} aria-pressed={enabled}
        title={t(enabled ? "全部静音" : "开启声音")} onClick={toggleSound}>
        {enabled ? <Volume2 size={17} /> : <VolumeX size={17} />}
      </button>
      <button type="button" ref={settingsRef} className="sound-settings"
        aria-label={t("音量设置")} aria-expanded={open} onClick={() => setOpen(!open)}>
        <ChevronDown size={14} />
      </button>
      {open && (
        <div className="sound-popover" role="group" aria-label={t("音量设置")}>
          <button type="button" className="track-toggle" onClick={toggleMusic} aria-pressed={musicActive}>
            <Music2 size={17} />
            {t(musicActive ? "关闭音乐" : "开启音乐")}
          </button>
          <label>
            {t("音乐音量")}<small>{Math.round(musicVolume * 100)}%</small>
            <input type="range" aria-label={t("音乐音量")} min="0" max="1" step="0.05"
              value={musicVolume} onChange={(event) => {
                musicVolume = Number(event.target.value);
                if (musicVolume) musicOn = true;
                update();
              }} />
          </label>
          <label>
            {t("音效音量")}<small>{Math.round(volume * 100)}%</small>
            <input type="range" aria-label={t("音效音量")} min="0" max="1" step="0.05"
              value={volume} onChange={(event) => { volume = Number(event.target.value); update(); }}
              onPointerUp={() => playCue("turn")} />
          </label>
        </div>
      )}
    </div>
  );
}

export function useTableSound(table: Table, replaying: boolean, impactDelay: number) {
  // The worker can finish several turns ahead of the displayed table.
  useMusic(table.state === "playing" && !table.paused ? "table" : null);
  const previous = useRef<Table | null>(null);
  const settled = useRef<Table | null>(null);
  const pressure = !!table.players?.some(p => p.riichi);
  useEffect(() => {
    riichi = pressure;
    syncMixer();
  }, [pressure]);

  useEffect(() => {
    const old = previous.current;
    previous.current = table;
    // Compare draws and decisions across complete turns. The intermediate
    // animation hides the drawn tile and temporarily disables human actions.
    const priorTurn = settled.current;
    if (!replaying) settled.current = table;
    if (table.state === "playing" && (!old || old.table_id !== table.table_id ||
      old.round_id !== table.round_id || old.state === "loading")) {
      playCue("start");
      return;
    }
    if (!old || old.table_id !== table.table_id) return;
    if (old.state !== table.state && (table.state === "round_result" || table.state === "finished")) {
      const winner = table.result?.winners?.[0];
      playCue(old.state === "round_result" ? "final" : !winner ? "draw" : winner.tsumo ? "tsumo" : "ron");
      return;
    }
    if (table.state !== "playing" || old.viewer !== table.viewer) return;
    for (const p of table.players ?? []) {
      const before = old.players?.find(entry => entry.seat === p.seat);
      if (!before) continue;
      if (!before.riichi && p.riichi) playCue("riichi", 0.055);
      for (const [i, meld] of p.melds.entries()) {
        if (meld.name === before.melds[i]?.name) continue;
        playCue(meld.name === "MELD_CHI" ? "chi" : meld.name === "MELD_PON" ? "pon" : "kan");
      }
      if (p.river.length > before.river.length) {
        playCue("tile", p.seat === (table.viewer ?? 0) ? 0 : impactDelay);
      }
    }
    if (table.dora_indicators.length > old.dora_indicators.length) playCue("dora", 0.28);
    if (replaying || !priorTurn || priorTurn.viewer !== table.viewer) return;
    const viewer = table.viewer ?? 0;
    const before = priorTurn.players?.find(p => p.seat === viewer);
    const now = table.players?.find(p => p.seat === viewer);
    if (now?.drawn && before && (now.drawn !== before.drawn || now.river.length > before.river.length)) {
      playCue("drawTile", 0.06);
    }
    if (!table.spectator && table.candidates.length &&
        (!priorTurn.candidates?.length || table.revision !== priorTurn.revision)) {
      playCue(table.response_window ? "response" : "turn", 0.13);
    }
  }, [table, replaying, impactDelay]);
}
