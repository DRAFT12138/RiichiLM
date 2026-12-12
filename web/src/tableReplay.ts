import type { Meld, Player, Table } from "./types";

export interface DiscardStep {
  kind: "discard";
  seat: number;
  riverIndex: number;
  tile: string;
  tsumogiri: boolean;
  riichi: boolean;
  seq?: number;
  afterCall: boolean;
}

export interface CallStep {
  kind: "call";
  seat: number;
  index: number;
  meld: Meld;
  previous?: Meld;
  source?: { seat: number; riverIndex: number };
}

export type ReplayStep = DiscardStep | CallStep | { kind: "deal"; seat: number };
export type AiPace = "slow" | "standard" | "fast" | "instant";

const noDraw = (meld?: Meld) => meld?.name === "MELD_CHI" || meld?.name === "MELD_PON";

export function stepDelayMs(step: ReplayStep, pace: AiPace, spectatorInterval?: number) {
  if (spectatorInterval != null) return Math.min(1200, spectatorInterval * 900);
  if (step.kind === "call") return { slow: 1900, standard: 1350, fast: 660, instant: 0 }[pace];
  if (step.kind === "deal") return { slow: 1700, standard: 1400, fast: 720, instant: 0 }[pace];
  const delay = { slow: 1700, standard: 1050, fast: 480, instant: 0 }[pace];
  return delay && step.riichi ? delay + 350 : delay;
}

// A poll can land between a chi/pon and its mandatory hand cut. The
// caller still has an extra tile, but has not drawn from the wall.
export function awaitingCut(table: Table, p: Player) {
  const meld = p.melds.at(-1);
  if (!noDraw(meld) || table.response_window || !table.active_seats.includes(p.seat)) return false;
  const source = table.players?.find(other => other.seat === meld?.from)?.river.at(-1);
  return !!source?.called && source.tile === meld?.called_tile &&
    !table.players?.some(other => (other.river.at(-1)?.seq ?? -1) > (source.seq ?? -1));
}

function sameDiscard(step: DiscardStep, call: CallStep) {
  return step.seat === call.source?.seat && step.riverIndex === call.source.riverIndex;
}

// The worker can play several turns between polls, including forced draws
// after riichi. Only use the public river and melds, never a hidden hand.
export function replaySteps(prev: Table, next: Table, viewer: number): ReplayStep[] {
  if (!next.players) return [];
  const opening = prev.state === "loading" || prev.round_id !== next.round_id;
  const self = next.players.find(p => p.seat === viewer);
  // A reconnect or a mid-game spectator view is not a new deal.
  if (opening && (self?.river.length || self?.melds.length ||
      next.players.some(p => p.river.some(r => r.seq == null)))) return [];
  const old = (seat: number) => opening ? undefined : prev.players?.find(p => p.seat === seat);
  const discards: DiscardStep[] = [];
  const claimed: DiscardStep[] = [];
  const calls: CallStep[] = [];
  for (const p of next.players) {
    const before = old(p.seat);
    p.river.forEach((r, riverIndex) => {
      const prior = before?.river[riverIndex];
      if (prior && (!r.called || prior.called)) return;
      const step: DiscardStep = { kind: "discard", seat: p.seat, riverIndex,
        tile: r.tile, tsumogiri: r.tsumogiri, riichi: r.riichi, seq: r.seq, afterCall: false };
      if (r.called) claimed.push(step);
      if (!prior) discards.push(step);
    });
    p.melds.forEach((meld, index) => {
      const previous = before?.melds[index];
      if (previous?.name !== meld.name) calls.push({ kind: "call", seat: p.seat, index, meld, previous });
    });
  }
  const order = (a: DiscardStep, b: DiscardStep) => a.seq != null && b.seq != null
    ? a.seq - b.seq
    : (a.riverIndex - (old(a.seat)?.river.length ?? 0)) - (b.riverIndex - (old(b.seat)?.river.length ?? 0))
      || (a.seat - viewer + 4) % 4 - (b.seat - viewer + 4) % 4;
  discards.sort(order);
  claimed.sort(order);
  // created_event orders the calls, but is in a different sequence from
  // river.seq. Pair by source and exact tile (including red fives).
  calls.sort((a, b) => (a.meld.updated_event ?? a.meld.created_event ?? 0)
    - (b.meld.updated_event ?? b.meld.created_event ?? 0));
  for (const call of calls) {
    if (call.previous || call.meld.from == null) continue;
    const i = claimed.findIndex(d => d.seat === call.meld.from &&
      (call.meld.called_tile == null || d.tile === call.meld.called_tile));
    if (i !== -1) call.source = claimed.splice(i, 1)[0];
  }

  const steps: ReplayStep[] = [];
  if (opening && discards.length && discards[0].seq !== 0) return [];
  if (opening && (discards.length || (!next.spectator && !next.candidates.length && next.live_remaining >= 69))) {
    steps.push({ kind: "deal", seat: next.players.find(p => p.dealer)?.seat ?? 0 });
  }
  // A call can claim a discard that was already shown in the last poll.
  for (const c of calls) {
    if (c.source && !discards.some(d => sameDiscard(d, c))) steps.push(c);
  }
  for (const d of discards) {
    // Ankan and kakan don't take a river tile. Show them before that
    // player's next discard, or at the end if still waiting for a draw.
    for (const c of calls) if (!c.source && c.seat === d.seat && !steps.includes(c)) steps.push(c);
    const before = old(d.seat);
    const previous = steps.at(-1);
    const first = d.riverIndex === (before?.river.length ?? 0);
    d.afterCall = previous?.kind === "call" && previous.seat === d.seat
      ? noDraw(previous.meld)
      : !!(first && before && !d.tsumogiri && awaitingCut(prev, before));
    const call = calls.find(c => sameDiscard(d, c));
    // A direct hand cut already has local click feedback. A drawn tile,
    // declaration, or tile taken by another player needs its own time slot.
    if (d.seat !== viewer || next.spectator || next.result || call || d.riichi || d.tsumogiri) steps.push(d);
    if (call) steps.push(call);
  }
  for (const c of calls) if (!steps.includes(c)) steps.push(c);
  return steps;
}

// Walk pending mutations backwards so every frame contains only the calls
// that have actually happened. A called tile becomes translucent precisely
// when it leaves for the meld, even if that call arrived in a later poll.
export function replayPlayer(player: Player, hidden: ReplayStep[], current: ReplayStep | undefined) {
  let length = player.river.length;
  let river = player.river;
  let melds = player.melds;
  let hiddenRiichi = false;
  for (let i = hidden.length - 1; i >= 0; i--) {
    const step = hidden[i];
    if (step.kind === "discard" && step.seat === player.seat) {
      length = step.riverIndex;
      hiddenRiichi ||= step.riichi;
    }
    if (step.kind !== "call") continue;
    if (step.source?.seat === player.seat) {
      const at = step.source.riverIndex;
      if (river === player.river) river = river.slice();
      river[at] = { ...river[at], called: false };
    }
    if (step.seat === player.seat) {
      if (melds === player.melds) melds = melds.slice();
      if (step.previous) melds[step.index] = step.previous;
      else melds.splice(step.index, 1);
    }
  }
  const beforeCut = current?.kind === "call" && current.seat === player.seat && noDraw(current.meld);
  return { river: length === river.length ? river : river.slice(0, length), melds, hiddenRiichi,
    hand_count: current ? 13 - 3 * melds.length + Number(beforeCut) : player.hand_count };
}
