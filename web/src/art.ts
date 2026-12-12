// All representations use the same character index, independent of the viewer's seat.
const full = import.meta.glob<string>("./assets/illustrations/victory-*.webp", { eager: true, import: "default" });
const bust = import.meta.glob<string>("./assets/illustrations/bust-*.webp", { eager: true, import: "default" });
export const characterVictoryArtwork = (id: number) => full[`./assets/illustrations/victory-${id}.webp`];
export const characterBustArtwork = (id: number) => bust[`./assets/illustrations/bust-${id}.webp`];
