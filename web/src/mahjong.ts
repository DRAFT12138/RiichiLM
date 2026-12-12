import type { Player, Table } from "./types";

const SUIT_INDEX: Record<string, number> = { m: 0, p: 9, s: 18 };
const HONOR_INDEX: Record<string, number> = { E: 27, S: 28, W: 29, N: 30, P: 31, F: 32, C: 33 };
const INDEX_TILE = [
  "1m", "2m", "3m", "4m", "5m", "6m", "7m", "8m", "9m",
  "1p", "2p", "3p", "4p", "5p", "6p", "7p", "8p", "9p",
  "1s", "2s", "3s", "4s", "5s", "6s", "7s", "8s", "9s",
  "E", "S", "W", "N", "P", "F", "C",
];
const YAOCHUU_INDICES = [0, 8, 9, 17, 18, 26, 27, 28, 29, 30, 31, 32, 33];

export function normalizeTileKind(tile: string): string {
  return tile.replace(/r$/, "");
}

export function tileToIndex(tile: string): number {
  const clean = normalizeTileKind(tile);
  if (clean in HONOR_INDEX) return HONOR_INDEX[clean];
  const m = /^([1-9])([mps])$/.exec(clean);
  if (!m) return -1;
  return SUIT_INDEX[m[2]] + Number(m[1]) - 1;
}

export function indexToTile(index: number): string {
  return INDEX_TILE[index] ?? "";
}

export function doraFromIndicator(indicator: string): string {
  const clean = normalizeTileKind(indicator);
  const winds = ["E", "S", "W", "N"];
  const wi = winds.indexOf(clean);
  if (wi !== -1) return winds[(wi + 1) % 4];
  const dragons = ["P", "F", "C"];
  const di = dragons.indexOf(clean);
  if (di !== -1) return dragons[(di + 1) % 3];
  const m = /^([1-9])([mps])$/.exec(clean);
  if (!m) return clean;
  return `${(Number(m[1]) % 9) + 1}${m[2]}`;
}

export function isDoraTile(tile: string, doraSet: Set<string>): boolean {
  return tile.endsWith("r") || doraSet.has(normalizeTileKind(tile));
}

export function countVisibleTile(table: Table, kind: string, viewer: number): number {
  let count = 0;
  for (const ind of table.dora_indicators || []) {
    if (normalizeTileKind(ind) === kind) count++;
  }
  for (const p of table.players || []) {
    for (const r of p.river) {
      if (!r.called && normalizeTileKind(r.tile) === kind) count++;
    }
    for (const m of p.melds) {
      for (const mt of m.tiles) {
        if (normalizeTileKind(mt) === kind) count++;
      }
    }
    if (p.seat === viewer) {
      for (const ht of p.hand || []) {
        if (normalizeTileKind(ht) === kind) count++;
      }
      if (p.drawn && normalizeTileKind(p.drawn) === kind) count++;
    }
  }
  for (const reveal of table.result?.tenpai ?? []) {
    if (reveal.seat === viewer) continue;
    for (const tile of reveal.hand) {
      if (normalizeTileKind(tile) === kind) count++;
    }
  }
  for (const winner of table.result?.winners ?? []) {
    if (winner.actor === viewer) continue;
    for (const tile of winner.hand) {
      if (normalizeTileKind(tile) === kind) count++;
    }
    // A ron tile was counted in the river, even in a multi-ron.
    if (winner.tsumo && normalizeTileKind(winner.winning_tile) === kind) count++;
  }
  return count;
}

function canFormMelds(counts: Int8Array, neededMelds: number): boolean {
  if (neededMelds === 0) return true;
  let first = -1;
  for (let i = 0; i < 34; i++) {
    if (counts[i] > 0) {
      first = i;
      break;
    }
  }
  if (first === -1) return false;

  if (counts[first] >= 3) {
    counts[first] -= 3;
    const ok = canFormMelds(counts, neededMelds - 1);
    counts[first] += 3;
    if (ok) return true;
  }

  if (first < 27 && first % 9 <= 6 && counts[first + 1] > 0 && counts[first + 2] > 0) {
    counts[first]--;
    counts[first + 1]--;
    counts[first + 2]--;
    const ok = canFormMelds(counts, neededMelds - 1);
    counts[first]++;
    counts[first + 1]++;
    counts[first + 2]++;
    if (ok) return true;
  }

  return false;
}

function isStandardWin(counts: Int8Array, neededMelds: number): boolean {
  for (let i = 0; i < 34; i++) {
    if (counts[i] >= 2) {
      counts[i] -= 2;
      const ok = canFormMelds(counts, neededMelds);
      counts[i] += 2;
      if (ok) return true;
    }
  }
  return false;
}

function isChiitoitsu(counts: Int8Array): boolean {
  let pairs = 0;
  for (let i = 0; i < 34; i++) {
    if (counts[i] === 2) pairs++;
    else if (counts[i] !== 0) return false;
  }
  return pairs === 7;
}

function isKokushi(counts: Int8Array): boolean {
  let hasPair = false;
  for (let i = 0; i < 34; i++) {
    if (!YAOCHUU_INDICES.includes(i)) {
      if (counts[i] !== 0) return false;
      continue;
    }
    if (counts[i] === 0) return false;
    if (counts[i] === 2) {
      if (hasPair) return false;
      hasPair = true;
    } else if (counts[i] > 2) {
      return false;
    }
  }
  return hasPair;
}

export function isCompleteHand(counts: Int8Array, openMelds: number): boolean {
  const neededMelds = 4 - openMelds;
  if (neededMelds < 0) return false;
  if (openMelds === 0 && (isChiitoitsu(counts) || isKokushi(counts))) return true;
  return isStandardWin(counts, neededMelds);
}

export function computeWaitsForCounts(counts: Int8Array, openMelds: number): string[] {
  const expected = 13 - openMelds * 3;
  let total = 0;
  for (let i = 0; i < 34; i++) total += counts[i];
  if (total !== expected) return [];

  const waits: string[] = [];
  for (let i = 0; i < 34; i++) {
    if (counts[i] >= 4) continue;
    counts[i]++;
    if (isCompleteHand(counts, openMelds)) {
      waits.push(INDEX_TILE[i]);
    }
    counts[i]--;
  }
  return waits;
}

function toCounts(tiles: string[]): Int8Array {
  const counts = new Int8Array(34);
  for (const t of tiles) {
    const idx = tileToIndex(t);
    if (idx >= 0) counts[idx]++;
  }
  return counts;
}

export function computeCurrentWaits(hand: string[], openMelds: number): string[] {
  return computeWaitsForCounts(toCounts(hand), openMelds);
}

export function computeDiscardWaits(
  hand: string[],
  drawn: string | null,
  openMelds: number,
): Map<string, string[]> {
  const all = drawn ? [...hand, drawn] : [...hand];
  const expected = 14 - openMelds * 3;
  const result = new Map<string, string[]>();
  if (all.length !== expected) return result;

  const counts = toCounts(all);
  for (let i = 0; i < 34; i++) {
    if (counts[i] === 0) continue;
    counts[i]--;
    const waits = computeWaitsForCounts(counts, openMelds);
    counts[i]++;
    if (waits.length > 0) {
      result.set(INDEX_TILE[i], waits);
    }
  }
  return result;
}

export function isFuriten(waits: string[], ownRiver: Player["river"]): boolean {
  if (!waits.length || !ownRiver.length) return false;
  const waitSet = new Set(waits);
  return ownRiver.some((entry) => waitSet.has(normalizeTileKind(entry.tile)));
}
