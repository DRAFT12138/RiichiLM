/** Cosmetic characters are stable for a table and never affect its strategies. */
export interface Cast {
  host: number;
  seats: number[];
}
export const characterNames = [
  "小樱", "小凛", "小澪", "小桃",
  "绯花", "紫苑", "青岚", "花音", "星乃", "若叶",
  "青羽", "桃香", "小葵",
];

export const lobbyHostIds = characterNames.map((_, id) => id);

export type CastSlot = "host" | number;

// Swap an occupied character without moving the policies bound to the seats.
export function chooseCharacter(cast: Cast, slot: CastSlot, id: number): Cast {
  const current = slot === "host" ? cast.host : cast.seats[slot];
  const swap = (value: number) => value === current ? id : value === id ? current : value;
  return { host: swap(cast.host), seats: cast.seats.map(swap) };
}

export function randomCast(previous?: Cast, random: () => number = Math.random): Cast {
  const pool = characterNames.map((_, id) => id);
  for (let i = pool.length - 1; i > 0; i--) {
    const j = Math.floor(random() * (i + 1));
    [pool[i], pool[j]] = [pool[j], pool[i]];
  }
  const seats = pool.slice(0, 4);
  // Avoid presenting the same lineup twice in a row, even when the shuffle repeats.
  if (previous && seats.every((seat, i) => seat === previous.seats[i])) {
    seats.push(seats.shift()!);
  }
  const choices = lobbyHostIds.filter((id) => id !== previous?.host && !seats.includes(id));
  return { host: choices[Math.floor(random() * choices.length)], seats };
}
