import {
  AdditiveBlending, CanvasTexture, DirectionalLight, DoubleSide, Group, HemisphereLight,
  Mesh, MeshBasicMaterial, PerspectiveCamera, PlaneGeometry, RingGeometry, Scene, Vector3,
  WebGLRenderer,
} from "three";
import { playCue, stopTableImpacts, tsumoFlightSeconds, tsumoSpin } from "./sound";
import { createTileSet, HEIGHT, DEPTH, type Finish } from "./tileMesh";
import type { RoundResult } from "./types";

const clamp = (v: number) => Math.max(0, Math.min(1, v));
const arc = (v: number) => 4 * v * (1 - v);
const tau = 2 * Math.PI;

// Reconstruct the CSS camera in CSS pixels. The origin is the score panel,
// +Y points away from the player along the felt and +Z is height above it.
function projection(board: HTMLElement, camera: PerspectiveCamera, floor: Group) {
  const rect = board.getBoundingClientRect();
  const { width, height } = rect;
  const style = getComputedStyle(board.querySelector(".table-plane")!);
  const matrix = new DOMMatrix(style.transform);
  const [cx, cy] = style.transformOrigin.split(" ").map(parseFloat);
  const cos = matrix.m22, sin = matrix.m23;
  const distance = -cos / matrix.m34;
  floor.rotation.x = -Math.atan2(sin, cos);
  camera.position.z = distance;
  camera.fov = Math.atan(height / (2 * distance)) * 360 / Math.PI;
  camera.far = distance * 3;
  camera.setViewOffset(width, height, width / 2 - cx, height / 2 - cy, width, height);
  const point = (x: number, y: number, z = 0) => {
    const depth = ((cy - y) * (1 - z * cos / distance) - z * sin) / (cos - (cy - y) * sin / distance);
    return new Vector3((x - cx) * (1 + (depth * sin - z * cos) / distance), depth, z);
  };
  return { width, height, rect, point, distance, angle: -floor.rotation.x };
}

function softDisc() {
  const canvas = document.createElement("canvas");
  canvas.width = canvas.height = 128;
  const ctx = canvas.getContext("2d")!;
  const fade = ctx.createRadialGradient(64, 64, 0, 64, 64, 64);
  fade.addColorStop(0, "white");
  fade.addColorStop(.48, "#ffffffae");
  fade.addColorStop(1, "#ffffff00");
  ctx.fillStyle = fade;
  ctx.fillRect(0, 0, 128, 128);
  return new CanvasTexture(canvas);
}

// A short ring along the cloth and bright chips of light kicked up from
// the actual contact point. Both contacts in a tsumo reuse the same meshes.
function impact(floor: Group, plane: PlaneGeometry, disc: CanvasTexture, tsumo: boolean) {
  const color = tsumo ? 0x6fffdf : 0xff431a;
  const group = new Group();
  group.visible = false;
  floor.add(group);
  const ring = new Mesh(new RingGeometry(.968, 1, 72), new MeshBasicMaterial({
    color, transparent: true, blending: AdditiveBlending, depthWrite: false,
  }));
  const light = new Mesh(plane, new MeshBasicMaterial({
    color, map: disc, transparent: true, blending: AdditiveBlending, depthWrite: false,
  }));
  const gold = new MeshBasicMaterial({
    color: 0xffdc89, transparent: true, side: DoubleSide, blending: AdditiveBlending, depthWrite: false,
  });
  const sparks = Array.from({ length: 32 }, () => new Mesh(plane, gold));
  group.add(light, ring, ...sparks);
  return {
    update(point: Vector3, size: number, elapsed: number) {
      group.visible = elapsed >= 0 && elapsed < .85;
      if (!group.visible) return;
      group.position.copy(point);
      group.scale.setScalar(size);
      const u = elapsed / .85;
      const radius = .34 + 2.4 * (1 - (1 - u) ** 3);
      ring.scale.setScalar(radius);
      ring.material.opacity = 1 - u;
      light.scale.setScalar(4 + u);
      light.material.opacity = .9 * (1 - u);
      gold.opacity = 1 - u * u;
      sparks.forEach((spark, i) => {
        const angle = i * 2.4;
        const r = radius * (.46 + (i % 9) / 10);
        spark.position.set(r * Math.cos(angle), r * Math.sin(angle), arc(u) * (1 + i % 4) * .43);
        spark.rotation.set(.5, u * tau + i, angle);
        spark.scale.set(.38 * (1 - u), .048, 1);
      });
    },
    dispose() {
      gold.dispose();
      ring.geometry.dispose();
      ring.material.dispose();
      light.material.dispose();
    },
  };
}

type View = ReturnType<typeof projection>;
type Set3D = Awaited<ReturnType<typeof createTileSet>>;
type Piece = ReturnType<Set3D["make"]>;
const slots = ".river .tile, .opponent-tiles .tile, .self-hand .tile, .self-melds .tile";
const half = HEIGHT / 2;
const base = DEPTH / 2;

function finish(el: HTMLElement): Finish {
  if (el.parentElement?.classList.contains("called")) return "called";
  if (el.matches(".matching-tile, .consume-highlight, .selected, .dragging, button:enabled:is(:hover,:focus-visible)")) return "match";
  if (el.closest(".response-tile, .tsumo-draw, [data-open=true] .drawn-tile")) return "response";
  if (el.closest(".last-discard")) return "last";
  if (el.matches(".dim")) return "dim";
  return el.matches(".dora, .aka") ? "gold" : "plain";
}

// Both the static racks and the final reveal use this same pivot. Its
// lower edge stays tangent to the cloth through the entire quarter turn.
function tilt(piece: Piece, angle: number) {
  const { body, shadow } = piece;
  body.rotation.x = angle;
  body.position.set(0, half * Math.cos(angle) - base * Math.sin(angle), 0);
  body.position.z = half * Math.sin(angle) + base * Math.cos(angle);
  shadow.position.set(.045, body.position.y - .035, 0);
  shadow.scale.set(1.78, (HEIGHT * Math.cos(angle) ** 3 + DEPTH * Math.sin(angle)) * 1.85, 1);
}

function place(el: HTMLElement, piece: Piece, view: View) {
  const { root, body, shadow } = piece;
  const river = el.closest(".river"), hand = el.closest<HTMLElement>(".opponent-hand, .self-hand");
  const seat = river ?? el.closest(".opponent-seat");
  const side = [1, 2, 3].find(i => seat?.classList.contains((river ? "river-" : "seat-") + i)) ?? 0;
  const slot = el.closest<HTMLElement>(".opponent-hand-slot") ?? el;
  const box = slot === el || slot.matches(".is-tsumogiri-out, .is-tedashi-out") ? el.getBoundingClientRect() : slot.getBoundingClientRect();
  const x = box.left + box.width / 2 - view.rect.left;
  const y = box.top + box.height / 2 - view.rect.top;
  const style = getComputedStyle(el);
  const width = parseFloat(style.width);
  const kind = el.dataset.tile ?? "";
  const hidden = el.classList.contains("back");
  const flat = !hand || hand.classList.contains("revealed-hand") || hand.dataset.open === "true";
  const angle = side ? Math.PI / 2 : view.angle + .17;
  const tone = finish(el);
  const owner = hand && !side;
  const sideways = river ? el.parentElement!.classList.contains("sideways") : el.classList.contains("sideways");
  const yaw = side + (sideways ? river ? -1 : 1 : 0);
  root.rotation.z = yaw * tau / 4;
  const anchor = view.point(x, y);
  let size = width;
  let offset = !hand ? half : side === 2 ? .14 : .24;
  if (owner) {
    // Match the projected front at the exact button position, including
    // keyboard lift and touch drag. Keep one scale across the full row.
    const z = half * Math.sin(angle) + DEPTH * Math.cos(angle) - DEPTH;
    const unit = view.point(x + width, y).x - anchor.x;
    size = unit / (1 + z * unit / (view.distance * Math.cos(view.angle)));
    anchor.copy(view.point(x, y, size * z));
    offset = half * Math.cos(angle) - DEPTH * Math.sin(angle);
  } else if (!river && (side === 0 || side === 2)) {
    size = view.point(x + width, y).x - anchor.x;
  }
  root.scale.setScalar(size);
  root.position.set(anchor.x, anchor.y, -DEPTH * size);
  if (!hand && !river && side === 0) root.position.y += size * .1;
  root.translateY(-offset * size);
  piece.paint(kind, tone);
  body.rotation.set(0, 0, 0);
  tilt(piece, flat ? 0 : angle);
  if (flat && hidden) body.rotation.x = Math.PI;
  shadow.material.opacity = tone === "called" ? .38 : flat ? .72 : .58;
  body.visible = shadow.visible = true;
  if (slot !== el && el.closest("[data-dealing=true]")) {
    body.visible = shadow.visible = +getComputedStyle(slot).opacity > .15;
  }
  const leaving = slot.matches(".is-tsumogiri-out, .is-tedashi-out");
  const arriving = el.closest(".arriving, .is-new-tile");
  if (leaving || arriving || el.matches(".tile-new")) {
    const opacity = Math.min(+style.opacity, arriving ? +getComputedStyle(arriving).opacity : 1);
    body.visible = shadow.visible = opacity > .15;
    body.position.z += (1 - opacity) * .86;
    shadow.material.opacity *= opacity;
  }
  return { el, piece, angle, side, hand, size };
}

type Placed = ReturnType<typeof place>;

// Both ends are real table slots. Interpolate in the table's coordinates,
// including orientation and scale, so a resize cannot detach a moving tile.
function transfer(from: Placed, to: Placed, progress: number) {
  const u = progress * progress * (3 - 2 * progress);
  const { root, body, shadow } = to.piece;
  root.position.lerp(from.piece.root.position, 1 - u);
  root.quaternion.slerp(from.piece.root.quaternion, 1 - u);
  root.scale.setScalar(from.size + (to.size - from.size) * u);
  body.visible = shadow.visible = true;
  tilt(to.piece, from.piece.body.rotation.x * (1 - u));
  body.position.z += arc(progress) * 1.18;
  shadow.material.opacity = .72 - .5 * arc(progress);
}

function playTurn(board: HTMLElement, placed: Placed[]) {
  // The CSS animation clocks also drive reduced-motion and fallback rendering.
  const progress = (el: Element) => el.getAnimations()[0]?.effect?.getComputedTiming().progress ?? 1;
  const drawing = board.querySelector(".replay-draw");
  if (drawing) {
    const source = placed.find(p => drawing.contains(p.el));
    const river = board.querySelector(".river-0 .arriving");
    const target = river && placed.find(p => river.contains(p.el));
    if (!source || !target) return;
    const t = progress(river);
    if (t >= .46) {
      source.piece.body.visible = source.piece.shadow.visible = false;
      if (t < .74) transfer(source, target, (t - .46) / .28);
    }
    return;
  }
  const call = board.querySelector(".meld.is-calling");
  if (!call) return;
  const t = progress(call);
  if (t >= .58) return;
  const source = placed.find(p => p.el.parentElement?.classList.contains("claim-source"));
  const added = call.getAttribute("data-added-index");
  const extra = added == null ? null : call.querySelectorAll(".tile")[Number(added)];
  for (const dest of placed) {
    if (!call.contains(dest.el) || (extra && dest.el !== extra)) continue;
    if (source && dest.el.classList.contains("sideways")) {
      transfer(source, dest, clamp((t - .06) / .52));
    } else if (extra) {
      // Only the fourth tile moves when a pon is upgraded.
      dest.piece.body.position.z += .95 * (1 - clamp(t / .44) ** 2);
    } else {
      // Turn the caller's exposed tiles over as the sideways tile arrives.
      const u = clamp((t - .10) / .44);
      tilt(dest.piece, Math.PI * .5 * (1 - u * u));
      dest.piece.body.visible = dest.piece.shadow.visible = t >= .10;
    }
  }
}

function choreography(result: RoundResult, viewer: number, burst: ReturnType<typeof impact>) {
  const winner = result.winners[0], tsumo = winner?.tsumo;
  const side = (seat: number) => (seat + 4 - viewer) % 4;
  const reveals = result.winners.length
    ? result.winners.map(w => ({ seat: w.actor, hand: w.hand }))
    : result.tenpai ?? [];
  const slap = .34, land = slap + tsumoFlightSeconds;
  const fallStart = tsumo ? 1.27 : winner ? .43 : .13;
  const stagger = .059, tip = .31, settle = .124;
  const last = Math.max(...reveals.map(h => h.hand.length)) - 1;
  const still = Math.max(fallStart + last * stagger + tip + settle, tsumo ? land + .85 : 1.13);
  let start: number | undefined;
  let previous = -1;
  return (now: number, placed: Placed[], view: View) => {
    start ??= now;
    const t = Math.max(0, (now - start) / 1000);
    const crossed = (at: number) => previous < at && t >= at;
    let hit = false;
    for (const reveal of reveals) {
      const row = placed.filter(p => p.hand && p.side === side(reveal.seat));
      reveal.hand.forEach((kind, i) => {
        if (!row[i]) return;
        const { piece, angle } = row[i];
        const delay = fallStart + i * stagger;
        const u = clamp((t - delay) / tip);
        const rock = Math.sin(clamp((t - delay - tip) / settle) * Math.PI);
        piece.paint(kind, row[i].el.matches(".dora, .aka") ? "gold" : "plain");
        tilt(piece, angle * (1 - u * u) + .084 * rock);
        hit ||= crossed(delay + tip);
      });
    }
    if (hit) playCue("tileFall");
    if (tsumo) {
      // Work in the winner's rack coordinates. The actual drawn tile moves,
      // so switching seats, opening the sidebar or rotating the device can
      // never redirect a self-draw to another player.
      const source = placed.find(p => p.side === side(winner.actor) && p.el.closest(".tsumo-draw, .drawn-tile"));
      if (source) {
        const { piece, angle, size } = source;
        const { root, body, shadow } = piece;
        const down = clamp(t / slap), flight = clamp((t - slap) / (land - slap));
        const bounce = arc(clamp((t - land) / .16));
        const spin = tsumoSpin(flight);
        const travel = arc(down) * .6 + arc(flight);
        // A high bounce near the far rail projects above the table. Keep
        // the peak clear of the score panels and the neighboring rivers.
        const ceiling = source.side === 0 ? .20 : source.side === 2 ? .12 : .16;
        const rise = Math.min(view.height * ceiling / size, 6);
        const lift = rise * (.45 * arc(down) + arc(flight)) + .13 * bounce;
        // First contact just in front of the rack. Ease back into the draw
        // slot, including the original gap, with no residual yaw or roll.
        tilt(piece, angle * (1 - down));
        const returning = clamp((flight - .32) / .68);
        const approach = down * (1 - returning * returning * (3 - 2 * returning));
        const strikeX = -(winner.hand.length + 1) * .36;
        body.position.y += 1.6 * approach + .48 * travel;
        body.position.x = strikeX * approach - .9 * travel;
        body.position.z += lift;
        body.rotation.x += 2 * tau * spin + .12 * bounce;
        body.rotation.y = .41 * arc(flight);
        body.rotation.z = tau * spin;
        body.scale.setScalar(1 + .36 * arc(flight));
        shadow.position.set(body.position.x, body.position.y, 0);
        shadow.scale.multiplyScalar(1 + .13 * lift);
        shadow.material.opacity = .82 / (1 + .64 * lift);
        if (crossed(slap)) playCue("tsumoLaunch");
        if (crossed(land)) playCue("tsumoLand");
        const center = new Vector3(t < land ? strikeX : 0, half + (t < land ? 1.6 : 0), 0);
        center.applyQuaternion(root.quaternion).multiplyScalar(size).add(root.position);
        burst.update(center, size, t < land ? t - slap : t - land);
      }
    } else if (winner && !winner.yaku.includes("Y_CHANKAN")) {
      const discard = placed.find(p => p.el.closest(".river .response-tile"));
      if (discard) {
        const { root, body, shadow } = discard.piece;
        if (crossed(.08)) playCue("ronHit");
        const raise = arc(clamp((t - .08) / 1.04));
        body.position.z = base + 1.32 * raise;
        body.rotation.x = .48 * raise;
        body.scale.setScalar(1 + .52 * raise);
        shadow.material.opacity = .73 - .46 * raise;
        const center = body.position.clone().applyQuaternion(root.quaternion).multiplyScalar(discard.size).add(root.position);
        center.z = 0;
        burst.update(center, discard.size * 1.36, t - .08);
      }
    }
    previous = t;
    return t < still;
  };
}

// One transparent scene for the lifetime of the table. The DOM owns layout,
// pointer/keyboard semantics and visibility. Only its public tile faces enter
// the renderer. The cloth, labels and controls remain regular HTML.
export async function mountTable(canvas: HTMLCanvasElement, signal: AbortSignal) {
  const board = canvas.closest<HTMLElement>(".felt-table")!;
  const tiles = await createTileSet();
  const context = !signal.aborted && canvas.getContext("webgl2", { alpha: true, antialias: false });
  if (!context) { tiles.dispose(); return; }
  const renderer = new WebGLRenderer({ canvas, context, alpha: true });
  const scene = new Scene(), camera = new PerspectiveCamera(), floor = new Group();
  const key = new DirectionalLight(0xfff5e3, 1.29);
  key.position.set(-4, 3, 8);
  const fill = new DirectionalLight(0xf5faff, .99);
  fill.position.set(3, -8, 4);
  const sky = new HemisphereLight(0xfffcf9, 0xb9c7d8, 1.34);
  sky.position.set(0, 0, 1);
  floor.add(key, fill, sky);
  scene.add(floor);
  const plane = new PlaneGeometry(), disc = softDisc();
  const burst = impact(floor, plane, disc, false);
  const launch = impact(floor, plane, disc, true);
  const pool: Piece[] = [];
  let frame = 0, playing = "", stopped = false;
  let motion: ReturnType<typeof choreography> | undefined;
  let view: View;
  let placed: Placed[] = [];
  let dirty = true;
  function updateLayout() {
    const { width, height } = board.getBoundingClientRect();
    // Supersample the print even at DPR 1, with an upper limit on the
    // drawing buffer for high-resolution displays and mobile GPUs.
    const scale = Math.min(2, Math.sqrt(5_760_000 / (width * height)));
    renderer.setDrawingBufferSize(width, height, scale);
    dirty = true;
    schedule();
  }
  function schedule() {
    if (!frame && !stopped) frame = requestAnimationFrame(render);
  }
  function invalidate() {
    dirty = true;
    schedule();
  }
  function render(now: number) {
    frame = 0;
    if (stopped) return;
    // The CSS fallback reserves extra room for standing backs. Switch to
    // the canvas layout before measuring an already-open hand on first paint.
    if (!canvas.dataset.active) board.dataset.tiles = "3d";
    if (dirty) {
      // Opening a response window can shift the table's perspective origin
      // without changing the canvas size.
      view = projection(board, camera, floor);
      const nodes = board.querySelectorAll<HTMLElement>(slots);
      placed = Array.from(nodes, (el, i) => {
        if (i === pool.length) {
          pool.push(tiles.make());
          floor.add(pool[i].root);
        }
        const piece = pool[i];
        piece.root.visible = true;
        piece.body.scale.setScalar(1);
        return place(el, piece, view);
      });
      for (let i = nodes.length; i < pool.length; i++) pool[i].root.visible = false;
      if (board.dataset.motion !== "reduced" && board.dataset.step) playTurn(board, placed);
      // During a CSS movement follow the real button/slot, never an old hit box.
      dirty = board.getAnimations({ subtree: true }).some(a => {
        const effect = a.effect as KeyframeEffect | null;
        return a.playState === "running" && effect?.getTiming().iterations !== Infinity &&
          effect?.target?.matches(".tile, .opponent-hand-slot, .arriving, .meld");
      });
    }
    if (motion?.(now, placed, view) || dirty) schedule();
    renderer.render(scene, camera);
    if (!canvas.dataset.active) canvas.dataset.active = "true";
  }
  const resize = new ResizeObserver(updateLayout);
  resize.observe(board);
  const changes = new MutationObserver(records => {
    if (records.some(r => r.target instanceof Element && r.target !== canvas &&
      (r.type === "childList" || r.target.matches(".tile, .self-hand, .opponent-hand-slot, .river > span, .opponent-seat, .felt-table")))) invalidate();
  });
  changes.observe(board, { subtree: true, childList: true, attributes: true, attributeFilter: ["class", "style", "data-tile", "data-open", "data-step"] });
  function moving(event: Event) {
    if (event.target instanceof Element && event.target.matches(".tile, .opponent-hand-slot, .arriving, .meld")) invalidate();
  }
  const events = ["transitionrun", "transitionend", "animationstart", "animationend", "pointerover", "pointerout", "focusin", "focusout"];
  for (const event of events) board.addEventListener(event, moving);
  function stop() {
    stopped = true;
    cancelAnimationFrame(frame);
    resize.disconnect();
    changes.disconnect();
    for (const event of events) board.removeEventListener(event, moving);
    signal.removeEventListener("abort", stop);
    canvas.removeEventListener("webglcontextlost", stop);
    delete board.dataset.tiles;
    delete canvas.dataset.active;
    canvas.hidden = true;
    stopTableImpacts();
    for (const p of pool) p.dispose();
    tiles.dispose();
    disc.dispose();
    plane.dispose();
    burst.dispose();
    launch.dispose();
    renderer.dispose();
    if (!renderer.getContext().isContextLost()) renderer.forceContextLoss();
  }
  signal.addEventListener("abort", stop, { once: true });
  canvas.addEventListener("webglcontextlost", stop, { once: true });
  canvas.hidden = false;
  updateLayout();
  return (result: RoundResult | null, viewer: number) => {
    const id = result ? `${result.round_id}:${result.revision}:${viewer}` : "";
    if (stopped || playing === id) return;
    playing = id;
    stopTableImpacts();
    burst.update(new Vector3(), 0, -1);
    launch.update(new Vector3(), 0, -1);
    motion = result ? choreography(result, viewer, result.winners[0]?.tsumo ? launch : burst) : undefined;
    invalidate();
  };
}
