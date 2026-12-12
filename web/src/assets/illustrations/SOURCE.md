# Interface illustrations

The character portraits and salon artwork in this directory are original
AI-generated assets bundled locally with RiichiLM. They do not affect policies,
legal actions, scores, or hidden information.

`salon-interlude.webp` was generated on 2026-11-03 using OpenAI image generation
and is used for loading and table scenery. On 2026-11-04 it was edited with
image generation to remove the unrelated hostess, retaining scenery only.

## Moonlit parlor and characters

The lobby and roster were redrawn on 2026-12-12 using the built-in OpenAI
image generator. An illustrated game lobby concept guided the layout.
`veranda.webp` is the Kyoto lake scene. The three game-mode backgrounds
(`hanchan.webp`, `tonpuu.webp`, `single.webp`) come from one landscape
triptych. `launch.webp` is the transparent gold button surround and
`jade-felt.webp` the table surface. Labels and controls are rendered in
React. The original tile SVGs and their attribution remain in `../tiles/`.

Each of the 13 original adult characters has a separate full-length master.
The festival outfits were illustrated from the previous character references
to preserve each face, expression, hairstyle, pose and signature object.
The costumes have individual themes, including Sakura's cherry blossoms,
Mio's embroidered koi, Hibana's cranes, Seiran's jade ornaments, Hoshino's
astrolabe and Aoba's peacock feathers. Portrait framing is individual.
The legacy group images and host references are unused.
IDs follow `characterNames` in `web/src/cast.ts`. A character can be the
guide or occupy one seat. The same seat ID is used for calls, loading,
spectating, and results. Multiple winners can be viewed individually.
Final standings feature the first-place character. Draws use scenery.

The README banner (`assets/brand/riichilm-table.jpg` at the repository
root) features a separate moonlit scene generated with the new Sakura
festival outfit as a reference. Its hand was typeset from the original CC0
tile faces and matches the first example on the homepage.

## Reproducing the two crops

- `victory-N.webp` is the 1024×1536 transparent full-length master, fitted
  without stretching and encoded at quality 94. The lobby frames the upper
  part. The character selector and loading screen show the entire figure.
- `bust-N.webp` is the upper-body crop for the selector and results.
  Start at (x, 0) and use height = width × 5/4.
- `portrait-N.webp` is the square face crop for seats and avatars.

Both crops are taken directly from the **encoded full-length WebP**.
Coordinates below are source pixels from the top left. Use Sharp 0.35.6
`extract`, then `resize` to 960×1200 (bust) or 384×384 (portrait), then
`webp` with effort 5 and quality 90 or 92 respectively. Retain alpha.
There is no separate generation or facial retouching step for either crop.

| ID | Character | Bust x, width | Portrait x, y, side |
| --- | --- | --- | --- |
| 0 | 小樱 | 177, 628 | 376, 24, 298 |
| 1 | 小凛 | 243, 532 | 357, 3, 290 |
| 2 | 小澪 | 160, 648 | 339, 19, 309 |
| 3 | 小桃 | 246, 536 | 346, 10, 347 |
| 4 | 绯花 | 201, 580 | 350, 0, 275 |
| 5 | 紫苑 | 259, 504 | 374, 0, 273 |
| 6 | 青岚 | 216, 544 | 329, 34, 264 |
| 7 | 花音 | 21, 844 | 337, 25, 320 |
| 8 | 星乃 | 202, 568 | 340, 0, 291 |
| 9 | 若叶 | 150, 608 | 247, 10, 334 |
| 10 | 青羽 | 227, 532 | 362, 4, 278 |
| 11 | 桃香 | 201, 608 | 376, 16, 298 |
| 12 | 小葵 | 234, 560 | 364, 22, 285 |

These are original designs, not artwork extracted from Mahjong Soul.
No external image or sound service is contacted at runtime. Sound cues are
original short oscillator sequences synthesized by the browser Web Audio API
in `web/src/sound.tsx`; there are no third-party music or voice recordings.
