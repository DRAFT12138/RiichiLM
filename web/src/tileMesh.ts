import {
  AddOperation, BackSide, CanvasTexture, Color, CubeTexture, Group, Mesh, MeshBasicMaterial,
  MeshPhongMaterial, NoBlending, NoColorSpace, NormalBlending, PlaneGeometry, SRGBColorSpace,
} from "three";
import { RoundedBoxGeometry } from "three/addons/geometries/RoundedBoxGeometry.js";
import { tileArtwork } from "./Tile";

// All lengths, including the hinge used by the reveal, are in tile widths.
export const HEIGHT = 1.36;
export const DEPTH = .62;
const ivory = "#fcf9ef", indigo = "#213754";

// One small studio environment shared by every tile. The two long lights
// catch the upright and face-up rows at different angles. The shorter
// lights show up on the shoulders and reverse as a tile turns.
function studioLights() {
  function panel(x: number, y: number, angle: number, width: number, height: number, color: string) {
    const canvas = document.createElement("canvas");
    canvas.width = canvas.height = 192;
    const ctx = canvas.getContext("2d")!;
    ctx.fillStyle = "black";
    ctx.fillRect(0, 0, 192, 192);
    ctx.translate(x, y);
    ctx.rotate(angle);
    ctx.fillStyle = color;
    ctx.globalAlpha = .68;
    ctx.filter = "blur(10px)";
    ctx.fillRect(-width / 2, -height, width, 2 * height);
    ctx.globalAlpha = .87;
    ctx.filter = "blur(1.6px)";
    ctx.fillRect(-width / 2, -height / 2, width, height);
    ctx.globalAlpha = .54;
    ctx.filter = "blur(1px)";
    ctx.fillRect(-width / 2, -height * 1.3, width, 2);
    return canvas;
  }
  const map = new CubeTexture([
    panel(90, 105, 1.67, 138, 23, "#ffefda"), panel(104, 105, 1.45, 140, 23, "#d7eaff"),
    panel(94, 86, .29, 152, 11, "#fffaf1"), panel(96, 78, -.31, 138, 8, "#aadaff"),
    panel(96, 144, -.29, 154, 9, "#f9fbff"), panel(91, 94, .18, 146, 8, "#99ceff"),
  ]);
  map.colorSpace = SRGBColorSpace;
  map.needsUpdate = true;
  return map;
}

function texture(width: number, height: number, paint: (ctx: CanvasRenderingContext2D) => void) {
  const canvas = document.createElement("canvas");
  canvas.width = width;
  canvas.height = height;
  paint(canvas.getContext("2d")!);
  const map = new CanvasTexture(canvas);
  map.colorSpace = SRGBColorSpace;
  map.anisotropy = 4;
  return map;
}

export type Finish = "plain" | "called" | "dim" | "gold" | "match" | "response" | "last";

// The printed face is +Z, with its top toward +Y. Tints are applied to
// all three materials so the exposed rim and the back change with the print.
export async function createTileSet() {
  const kinds = [..."ESWNPFC", ...["m", "p", "s"].flatMap(suit =>
    [..."123456789"].map(rank => rank + suit).concat("5" + suit + "r"))];
  const images = new Map(await Promise.all(kinds.map(async kind => {
    const image = new Image();
    image.src = tileArtwork(kind);
    await image.decode();
    return [kind, image] as const;
  })));

  const geometry = new RoundedBoxGeometry(1, HEIGHT, DEPTH, 3, .103);
  const [front, back] = geometry.groups.slice(4);
  const { position, normal, uv } = geometry.attributes;
  // Slightly crown the polished surfaces. Apply the same correction on both
  // sides of every material seam without changing any contact dimensions.
  for (let i = 0; i < normal.count; i++) {
    const crown = Math.abs(normal.getZ(i)) * .17;
    normal.setXYZ(i, normal.getX(i) + crown * position.getX(i),
      normal.getY(i) + crown * position.getY(i), normal.getZ(i));
  }
  geometry.normalizeNormals();
  for (let i = 0; i < front.start; i++) uv.setXY(i, .5, position.getZ(i) / DEPTH + .5);
  geometry.clearGroups();
  geometry.addGroup(0, front.start, 0);
  geometry.addGroup(front.start, front.count, 1);
  geometry.addGroup(back.start, back.count, 2);

  const edge = texture(8, 128, ctx => {
    const stripe = ctx.createLinearGradient(0, 0, 0, 128);
    stripe.addColorStop(0, ivory);
    stripe.addColorStop(.56, "#dfd8ca");
    stripe.addColorStop(.64, "#beb8ad");
    stripe.addColorStop(.65, "#557297");
    stripe.addColorStop(.76, "#40577b");
    stripe.addColorStop(1, indigo);
    ctx.fillStyle = stripe;
    ctx.fillRect(0, 0, 8, 128);
  });
  const reverse = texture(192, 260, ctx => {
    const glaze = ctx.createLinearGradient(0, 0, 105, 260);
    glaze.addColorStop(0, "#455f88");
    glaze.addColorStop(1, indigo);
    ctx.fillStyle = glaze;
    ctx.fillRect(0, 0, 192, 260);
    ctx.strokeStyle = "#a08b60";
    ctx.lineWidth = 2.5;
    ctx.beginPath();
    ctx.roundRect(11, 11, 170, 238, 12);
    ctx.stroke();
    ctx.fillStyle = ctx.strokeStyle = "#f9dca1";
    ctx.lineWidth = 4;
    ctx.beginPath();
    ctx.arc(96, 130, 27, 0, Math.PI * 2);
    ctx.stroke();
    ctx.beginPath();
    ctx.arc(96, 130, 10, 0, Math.PI * 2);
    ctx.fill();
  });
  const lights = studioLights();
  const prints = new Map<string, CanvasTexture>();
  const engraving = new Map<string, CanvasTexture>();
  function faceMaterial(kind: string, finish: Finish) {
    const matching = finish === "match";
    // Tint the porcelain beneath the ink, preserving the red fives and suits.
    const key = matching ? kind + "-highlight" : kind;
    if (!prints.has(key)) {
      const art = images.get(kind);
      const face = texture(240, 324, ctx => {
        const porcelain = ctx.createLinearGradient(0, 0, 95, 324);
        porcelain.addColorStop(0, matching ? "#a4fff7" : "#fbf6eb");
        porcelain.addColorStop(.55, matching ? "#84fff2" : ivory);
        porcelain.addColorStop(1, matching ? "#70eee9" : "#f6f4ea");
        ctx.fillStyle = porcelain;
        ctx.fillRect(0, 0, 240, 324);
        if (art) ctx.drawImage(art, 13, 19, 214, 286);
      });
      prints.set(key, face);
      // The recessed enamel reflects less of the room. Use the SVG's
      // silhouette, independent of the color of the ink or hover tint.
      if (art && !engraving.has(kind)) {
        const mask = texture(240, 324, ctx => {
          ctx.drawImage(art, 13, 19, 214, 286);
          ctx.globalCompositeOperation = "source-in";
          ctx.fillStyle = "#242424";
          ctx.fillRect(0, 0, 240, 324);
          ctx.globalCompositeOperation = "destination-over";
          ctx.fillStyle = "#ffffff";
          ctx.fillRect(0, 0, 240, 324);
        });
        mask.colorSpace = NoColorSpace;
        engraving.set(kind, mask);
      }
    }
    return surface(prints.get(key)!, matching ? "plain" : finish, engraving.get(kind));
  }

  // A tight contact shadow and a broader penumbra, both projected onto
  // the cloth. Unlike a screen-space drop shadow they follow seat rotation.
  const contact = texture(160, 160, ctx => {
    ctx.fillStyle = "#001019";
    ctx.beginPath();
    ctx.roundRect(34, 34, 92, 92, 9);
    ctx.filter = "blur(12px)";
    ctx.fill();
    ctx.filter = "blur(3px)";
    ctx.fill();
  });
  const ground = new PlaneGeometry();
  const materials = new Map<string, MeshPhongMaterial>();
  const rims = new Map<Finish, MeshBasicMaterial>([["plain", new MeshBasicMaterial({ side: BackSide })]]);
  const tint: Record<Finish, string> = {
    plain: "#ffffff", called: "#e6f1ef", dim: "#aaaaaa", gold: "#fff6dd",
    match: "#88fff6", response: "#ffdda3", last: "#e0fff3",
  };
  const accent = { gold: 0xe7a139, match: 0x24fff1, response: 0xffac38, last: 0x5dfac5 };
  function surface(map: CanvasTexture, finish: Finish, inlay: CanvasTexture | null = null) {
    const key = map.id + finish;
    let material = materials.get(key);
    if (!material) {
      const emissive = new Color(finish in accent ? accent[finish as keyof typeof accent] : 0);
      material = new MeshPhongMaterial({
        map, color: tint[finish], specular: 0x414245, shininess: 98,
        envMap: lights, combine: AddOperation, reflectivity: map === reverse ? .17 : map === edge ? .5 : .31,
        specularMap: inlay, bumpMap: inlay, bumpScale: .11,
        emissive, emissiveIntensity: finish === "match" ? .068 : .025,
        // Keep one silhouette, including the colored base. Blending the
        // neighboring row through this material would expose its hidden edges.
        transparent: finish === "called", opacity: finish === "called" ? .53 : 1,
        premultipliedAlpha: finish === "called",
        blending: finish === "called" ? NoBlending : NormalBlending,
      });
      materials.set(key, material);
    }
    return material;
  }

  return {
    make() {
      const root = new Group();
      const body = new Mesh(geometry, [surface(edge, "plain"), faceMaterial("", "plain"), surface(reverse, "plain")]);
      const shadow = new Mesh(ground, new MeshBasicMaterial({ map: contact, transparent: true, depthWrite: false }));
      shadow.renderOrder = -2;
      root.add(body, shadow);
      const rim = new Mesh(geometry, rims.get("plain")!);
      body.add(rim);
      return {
        root, body, shadow,
        paint(kind: string, finish: Finish) {
          body.material[0] = surface(edge, finish);
          body.material[1] = faceMaterial(kind, finish);
          body.material[2] = surface(reverse, finish);
          rim.visible = finish in accent;
          if (rim.visible) {
            if (!rims.has(finish)) rims.set(finish, new MeshBasicMaterial({ side: BackSide, color: accent[finish as keyof typeof accent] }));
            rim.material = rims.get(finish)!;
            const line = finish === "gold" ? .03 : .065;
            rim.scale.set(1 + line, 1 + line / HEIGHT, 1 + line / DEPTH);
          }
        },
        dispose() { shadow.material.dispose(); },
      };
    },
    dispose() {
      geometry.dispose();
      ground.dispose();
      for (const resource of [lights, edge, reverse, contact, ...prints.values(), ...engraving.values(),
        ...materials.values(), ...rims.values()]) resource.dispose();
    },
  };
}
