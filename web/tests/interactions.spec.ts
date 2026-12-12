import { expect, test, type Locator, type Page } from "@playwright/test";
import { characterNames, lobbyHostIds, randomCast } from "../src/cast";
import type { Candidate, Table } from "../src/types";

const discard: Candidate = {
  id: "discard",
  kind: "A_DISCARD",
  args: ["TILE_5pr", "TEDASHI"],
};
const pass: Candidate = { id: "pass", kind: "A_PASS", args: [] };
const seats = ["SELF", "SHIMOCHA", "TOIMEN", "KAMICHA"];

test("all generated portraits can be drawn and render in every character slot", async ({ page }) => {
  let state = 12345;
  const random = () => ((state = (state * 16807) % 2147483647) - 1) / 2147483646;
  const seenSeats = new Set<number>();
  const seenHosts = new Set<number>();
  for (let i = 0; i < 200; i++) {
    const cast = randomCast(undefined, random);
    expect(new Set([cast.host, ...cast.seats]).size).toBe(5);
    cast.seats.forEach((seat) => seenSeats.add(seat));
    seenHosts.add(cast.host);
  }
  expect(seenSeats.size).toBe(characterNames.length);
  expect(seenHosts.size).toBe(lobbyHostIds.length);
  expect([...seenHosts].every((id) => lobbyHostIds.includes(id))).toBe(true);
  expect(characterNames.length).toBe(13);

  await page.route("**/api/**", async (route) => {
    const path = new URL(route.request().url()).pathname;
    await route.fulfill({ json: path === "/api/bootstrap"
      ? { token: "fixture", generation: 1, device: "cpu" }
      : path === "/api/catalog" ? { runs: [], errors: [] } : {} });
  });
  await page.goto("/");
  const portraits = await page.evaluate(async (count) => {
    const contexts = ["bot-icon", "welcome-character", "compact-seat-score", "seat-2", "self-info"];
    const result: string[][] = [];
    const urls = new Set<string>();
    for (let id = 0; id < count; id++) {
      const styles: string[] = [];
      for (const context of contexts) {
        const parent = document.createElement("div");
        const element = document.createElement("span");
        parent.className = context;
        element.className = `${context.startsWith("seat-") || context.endsWith("score") || context === "self-info" ? "seat-avatar" : context} portrait-${id}`;
        parent.append(element);
        document.body.append(parent);
        const style = getComputedStyle(element);
        const url = style.backgroundImage.match(/url\("?([^"\)]+)"?\)/)?.[1];
        if (!url) throw new Error(`Portrait ${id} has no image in ${context}`);
        urls.add(url);
        styles.push(`${style.backgroundImage}|${style.backgroundSize}|${style.backgroundPosition}`);
        parent.remove();
      }
      result.push(styles);
    }
    await Promise.all([...urls].map(async (url) => {
      if (!(await fetch(url)).ok) throw new Error(`Portrait failed to load: ${url}`);
    }));
    return result;
  }, characterNames.length);
  for (const contexts of portraits) expect(new Set(contexts).size).toBe(1);
  expect(new Set(portraits.map((contexts) => contexts[0])).size).toBe(characterNames.length);

  // Kanon holds a lantern at the far edge of the widest pose.
  await page.locator(".lobby-guide-name").click();
  await page.locator(".picker-grid .portrait-7").click();
  await page.getByRole("button", { name: "确认选择" }).click();
  const art = page.locator('.lobby-host-standee[data-character="7"]');
  await art.evaluate((image: HTMLImageElement) => image.decode());
  for (const [width, height] of [[1440, 900], [1024, 768], [390, 844], [320, 690]]) {
    await page.setViewportSize({ width, height });
    const stage = (await page.locator(".lobby-host-stage").boundingBox())!;
    const image = (await art.boundingBox())!;
    expect(image.x).toBeGreaterThanOrEqual(stage.x - 1);
    expect(image.x + image.width).toBeLessThanOrEqual(stage.x + stage.width + 1);
  }
});

function snapshot(candidates = [discard]): Table {
  return {
    table_id: "fixture",
    page_id: "fixture",
    view_version: 1,
    state: "playing",
    mode: "single",
    busy: false,
    round_id: 0,
    revision: 1,
    round_wind: "E",
    round_number: 1,
    honba: 0,
    kyotaku: 0,
    live_remaining: 40,
    dora_indicators: ["3s"],
    active_seats: [0],
    response_window: false,
    response_trigger: null,
    window: { window_id: 1 },
    candidates,
    thinking: null,
    result: null,
    cross_mode: false,
    players: [0, 1, 2, 3].map((seat) => ({
      seat,
      wind: "ESWN"[seat],
      score: 25000,
      dealer: seat === 0,
      riichi: false,
      hand:
        seat === 0
          ? [
              "5pr",
              "1m",
              "2m",
              "3m",
              "4m",
              "5m",
              "6m",
              "7m",
              "8m",
              "9m",
              "1s",
              "2s",
              "3s",
            ]
          : null,
      drawn: seat === 0 ? "9s" : null,
      hand_count: 13,
      melds: [],
      river: [
        { tile: "5p", tsumogiri: false, riichi: false, called: false },
        { tile: "5pr", tsumogiri: false, riichi: false, called: true },
        { tile: "5p", tsumogiri: true, riichi: false, called: false },
      ],
    })),
  };
}

async function tableCharacter(page: Page, seat: number) {
  const avatar = page.locator(`[data-seat="${seat}"] .seat-avatar`);
  return (await avatar.getAttribute("class"))!.match(/portrait-(\d+)/)![1];
}

async function openFixture(page: Page, table: Table) {
  const actions: string[] = [];
  let failure = false;
  await page.route("**/api/**", async (route) => {
    const path = new URL(route.request().url()).pathname;
    let body: unknown = {};
    let status = 200;
    if (path === "/api/bootstrap")
      body = { token: "fixture", generation: 1, device: "cpu" };
    if (path === "/api/catalog") body = { runs: [], errors: [] };
    if (path === "/api/table")
      body =
        route.request().method() === "POST"
          ? { table_id: table.table_id }
          : table;
    if (path === "/api/table/action") {
      actions.push(route.request().postDataJSON().candidate);
      if (failure) {
        failure = false;
        status = 409;
        body = { error: "请重试" };
      }
    }
    await route.fulfill({ status, json: body });
  });
  await page.goto("/");
  if (table.spectator) await page.getByRole("button", { name: "纯 AI 观战" }).click();
  await page.locator(".start-button").click();
  await expect(page.locator(".self-hand")).toBeVisible();
  return {
    actions,
    failNext: () => {
      failure = true;
    },
  };
}

test("lobby keeps configuration and launch summary usable on desktop and mobile", async ({ page }) => {
  await page.route("**/api/**", async (route) => {
    const path = new URL(route.request().url()).pathname;
    await route.fulfill({ json: path === "/api/bootstrap"
      ? { token: "fixture", generation: 1, device: "cpu" }
      : path === "/api/catalog" ? { runs: [], errors: [] } : {} });
  });
  for (const width of [1280, 390]) {
    await page.setViewportSize({ width, height: 800 });
    await page.goto("/");
    await expect(page.locator(".start-button")).toBeEnabled();
    await expect.poll(() => page.locator(".welcome-character").evaluate(async (el) => {
      const url = getComputedStyle(el).backgroundImage.match(/url\("?([^"\)]+)"?\)/)?.[1];
      return url ? (await fetch(url)).ok : false;
    })).toBe(true);
    await page.getByRole("button", { name: /单局练习/ }).click();
    await page.getByRole("button", { name: "纯 AI 观战" }).click();
    await expect(page.getByLabel("牌局配置摘要")).toContainText("单局练习");
    await expect(page.getByLabel("牌局配置摘要")).toContainText("4 席");
    await expect(page.locator(".opponent-card")).toHaveCount(4);
    expect(await page.locator("body").evaluate((e) => e.scrollWidth)).toBeLessThanOrEqual(width);
    const button = (await page.locator(".start-button").boundingBox())!;
    expect(button.x).toBeGreaterThanOrEqual(0);
    expect(button.x + button.width).toBeLessThanOrEqual(width);
    if (width === 1280) {
      expect(button.y + button.height).toBeLessThanOrEqual(800);
      const scene = (await page.locator(".lobby-scene").boundingBox())!;
      const launch = (await page.locator(".launch-panel").boundingBox())!;
      expect(scene.x + scene.width).toBeLessThanOrEqual(launch.x + 1);
      const modes = (await page.locator(".mode-grid").boundingBox())!;
      const seats = (await page.locator(".opponent-grid").boundingBox())!;
      expect(modes.y + modes.height).toBeLessThanOrEqual(seats.y);
    }
  }
  for (const [width, height] of [[1280, 720], [1440, 900], [1920, 1080]] as const) {
    await page.setViewportSize({ width, height });
    await page.goto("/");
    await expect(page.locator(".start-button")).toBeEnabled();
    const metrics = await page.evaluate(() => {
      const root = document.documentElement;
      const start = document.querySelector(".start-button")!.getBoundingClientRect();
      let minFont = Infinity;
      document.querySelectorAll(".topbar *, .play-lobby *").forEach((el) => {
        if (el.classList.contains("sr-only")) return;
        const rect = el.getBoundingClientRect();
        if (rect.width === 0 || rect.height === 0) return;
        const hasText = [...el.childNodes].some((n) => n.nodeType === Node.TEXT_NODE && n.textContent?.trim());
        if (!hasText) return;
        const size = parseFloat(getComputedStyle(el).fontSize);
        if (Number.isFinite(size)) minFont = Math.min(minFont, size);
      });
      return {
        scrollW: root.scrollWidth,
        scrollH: root.scrollHeight,
        startBottom: start.bottom,
        minFont,
      };
    });
    expect(metrics.scrollW, `${width}x${height} horizontal overflow`).toBeLessThanOrEqual(width);
    expect(metrics.scrollH, `${width}x${height} vertical overflow`).toBeLessThanOrEqual(height);
    expect(metrics.startBottom, `${width}x${height} start button above fold`).toBeLessThanOrEqual(height);
    expect(metrics.minFont, `${width}x${height} min font size`).toBeGreaterThanOrEqual(12);
  }
});

test("character previews swap occupied slots without changing the configured policies", async ({ page }) => {
  await page.route("**/api/**", (route) => {
    const path = new URL(route.request().url()).pathname;
    return route.fulfill({ json: path === "/api/bootstrap"
      ? { token: "fixture", generation: 1, device: "cpu" }
      : path === "/api/catalog"
        ? { runs: [], errors: [], llms: [{ id: "llm:1", name: "示例", model: "example" }] } : {} });
  });
  await page.goto("/");
  await page.locator("#opponent-0").selectOption("llm:1");
  const avatar = (seat: number) => page.locator(`.opponent-grid [data-seat="${seat}"] .bot-icon`);
  const id = async (element: Locator) => Number((await element.getAttribute("class"))!.match(/portrait-(\d+)/)![1]);
  const host = await id(page.locator(".welcome-character"));
  const south = await id(avatar(1));
  await page.locator(".lobby-guide-name").click();
  const picker = page.getByRole("dialog");
  await expect(picker.locator(".picker-grid button")).toHaveCount(characterNames.length);
  await picker.getByRole("button", { name: characterNames[south], exact: true }).click();
  const art = picker.locator("img");
  await expect(art).toHaveAttribute("src", new RegExp(`victory-${south}-`));
  await picker.getByRole("button", { name: "半身" }).click();
  await expect(art).toHaveAttribute("src", new RegExp(`bust-${south}-`));
  await expect(art).toHaveAttribute("alt", characterNames[south]);
  await picker.getByRole("button", { name: "确认选择" }).click();
  await expect(page.locator(".lobby-host-standee")).toHaveAttribute("src", new RegExp(`victory-${south}-`));
  expect(await id(avatar(1))).toBe(host);
  await expect(page.locator("#opponent-0")).toHaveValue("llm:1");

  await page.setViewportSize({ width: 390, height: 844 });
  await page.getByRole("button", { name: "纯 AI 观战" }).click();
  const east = await id(avatar(0));
  const seat = page.locator('.opponent-card[data-seat="1"] button');
  await seat.click();
  await picker.locator(`.portrait-${east}`).click();
  await page.keyboard.press("Escape");
  expect(await id(avatar(1))).toBe(host);
  await seat.click();
  await picker.locator(`.portrait-${east}`).click();
  await picker.getByRole("button", { name: "确认选择" }).click();
  expect(await id(avatar(0))).toBe(host);
  expect(await id(avatar(1))).toBe(east);
  await expect(page.locator("#opponent-0")).toHaveValue("random");
  await expect(page.locator("#opponent-1")).toHaveValue("llm:1");
});

test("mobile spectator scores do not obscure the opposite hand", async ({ page }) => {
  await page.setViewportSize({ width: 390, height: 844 });
  const table = snapshot();
  table.spectator = true;
  table.viewer = 0;
  table.paused = true;
  table.playback_interval = 0.75;
  await openFixture(page, table);
  const opposite = (await page.locator(".seat-2").boundingBox())!;
  const avatars = await page.locator(".seat-2 .seat-avatar, .self-info .seat-avatar, .compact-portrait").evaluateAll((elements) =>
    elements.map((el) => el.className.match(/portrait-(\d+)/)?.[1]),
  );
  expect(new Set(avatars).size).toBe(4);
  await expect(page.locator(".compact-seat-score .seat-avatar")).toHaveCount(2);
  for (const score of await page.locator(".compact-seat-score").all()) {
    const box = (await score.boundingBox())!;
    expect(box.y).toBeGreaterThanOrEqual(opposite.y + opposite.height);
  }
  await expect(page.getByRole("combobox", { name: "观战视角" })).toBeVisible();
  const notes = page.getByRole("button", { name: "AI决策说明" });
  for (const [width, height] of [[390, 844], [844, 390], [1440, 900]]) {
    await page.setViewportSize({ width, height });
    await notes.click();
    await expect(page.locator(".decision-panel")).toBeInViewport({ ratio: 1 });
    await expect(page.locator(".self-hand .drawn-tile")).toBeInViewport({ ratio: 1 });
    await notes.click();
  }
  for (const width of [900, 1280]) {
    await page.setViewportSize({ width, height: 900 });
    const controls = (await page.locator(".spectator-controls").boundingBox())!;
    const seat = (await page.locator(".seat-2").boundingBox())!;
    const overlap = controls.x < seat.x + seat.width && controls.x + controls.width > seat.x && controls.y < seat.y + seat.height && controls.y + controls.height > seat.y;
    expect(overlap).toBe(false);
  }
});

test("desktop spectator notes stay beside the table without covering the play area", async ({ page }) => {
  const table = snapshot([]);
  table.spectator = true;
  table.viewer = 0;
  table.paused = true;
  table.players!.forEach((player) => {
    player.river = Array.from({ length: 24 }, () => ({ tile: "5p", tsumogiri: false, riichi: false, called: false }));
  });
  table.players![0].hand = table.players![0].hand!.slice(0, 10);
  table.players![0].melds = [{ name: "MELD_PON", tiles: ["5m", "5m", "5mr"], base_tile: "5m", from: 3 }];
  await openFixture(page, table);
  await page.getByRole("button", { name: "AI决策说明" }).click();
  for (const [width, height] of [[1280, 800], [1280, 900], [1440, 800], [1920, 900]]) {
    await page.setViewportSize({ width, height });
    const felt = (await page.locator(".felt-table").boundingBox())!;
    const notes = (await page.locator(".decision-panel").boundingBox())!;
    expect(notes.x).toBeGreaterThanOrEqual(felt.x + felt.width);
    const toolbar = (await page.locator(".spectator-controls").boundingBox())!;
    const topSeat = (await page.locator(".seat-2").boundingBox())!;
    expect(toolbar.x < topSeat.x + topSeat.width && toolbar.x + toolbar.width > topSeat.x && toolbar.y < topSeat.y + topSeat.height && toolbar.y + toolbar.height > topSeat.y, `${width}×${height}: toolbar overlaps the top seat`).toBe(false);
    for (const locator of [".self-hand", ".table-center", ".river-0", ".river-1", ".river-2", ".river-3"]) {
      const box = (await page.locator(locator).boundingBox())!;
      expect(box.x, locator).toBeGreaterThanOrEqual(felt.x);
      expect(box.x + box.width, locator).toBeLessThanOrEqual(felt.x + felt.width);
      expect(box.y, locator).toBeGreaterThanOrEqual(felt.y);
      expect(box.y + box.height, locator).toBeLessThanOrEqual(felt.y + felt.height);
    }
    for (const element of await page.locator(".turn-status, .compact-seat-score, .seat-2, .self-melds, .table-center, .table-hud, .self-hand, .spectator-controls, .table-tools").all()) {
      const a = (await element.boundingBox())!;
      for (const river of await page.locator(".river").all()) {
        const b = (await river.boundingBox())!;
        expect(a.x < b.x + b.width && a.x + a.width > b.x && a.y < b.y + b.height && a.y + a.height > b.y,
          `${width}: ${await element.getAttribute("class")} overlaps ${await river.getAttribute("class")}`).toBe(false);
      }
    }
    expect(await page.locator("body").evaluate((el) => el.scrollWidth)).toBeLessThanOrEqual(width);
  }
  await page.getByRole("button", { name: "AI决策说明" }).click();
  await expect(page.locator(".decision-panel")).toHaveCount(0);
});

test("all four seats show actual model names or random strategy during thinking and after changing view", async ({ page }, testInfo) => {
  const table = snapshot([]);
  table.spectator = true;
  table.viewer = 0;
  table.paused = true;
  table.thinking = 1;
  table.controllers = [
    { kind: "llm", checkpoint_id: null, name: "本地服务", model: "Qwen3-235B-A22B-Instruct" },
    { kind: "model", checkpoint_id: "riichilm-policy-step-450000.pth" },
    { kind: "random", checkpoint_id: null },
    { kind: "llm", checkpoint_id: null, name: "推理服务", model: "deepseek-reasoner" },
  ];
  const expected = ["本地服务 · Qwen3-235B-A22B-Instruct", "riichilm-policy-step-450000.pth", "随机策略", "推理服务 · deepseek-reasoner"];
  await openFixture(page, table);
  const policy = (seat: number) => seat === table.viewer
    ? page.locator(".self-info .seat-policy")
    : (seat - table.viewer! + 4) % 4 === 2
      ? page.locator(".seat-2 .seat-policy")
      : page.locator(`.compact-seat-score[data-seat="${seat}"] .seat-policy`);
  for (const width of [1440, 900, 390, 320]) {
    await page.setViewportSize({ width, height: 900 });
    for (const seat of [0, 1, 2, 3]) {
      await expect(policy(seat)).toBeVisible();
      await expect(policy(seat)).toHaveText(expected[seat]);
      await expect(policy(seat)).toHaveAttribute("title", expected[seat]);
    }
    expect(await page.locator("body").evaluate((element) => element.scrollWidth)).toBeLessThanOrEqual(width);
    // The flex item used to collapse to 0px on a 320px screen even with no open melds.
    expect((await policy(table.viewer!).boundingBox())!.width, `policy at ${width}px`).toBeGreaterThanOrEqual(60);
    await page.screenshot({ path: testInfo.outputPath(`seat-models-${width}.png`) });
  }
  table.viewer = 2;
  table.view_version++;
  await expect(page.locator('.self-info[data-seat="2"]')).toBeVisible();
  for (const seat of [0, 1, 2, 3]) await expect(policy(seat)).toHaveText(expected[seat]);
});

test("characters reshuffle in the lobby and stay with their seats throughout a table", async ({ page }) => {
  const table = snapshot();
  table.spectator = true;
  table.viewer = 0;
  table.paused = true;
  await page.route("**/api/**", async (route) => {
    const path = new URL(route.request().url()).pathname;
    const body = path === "/api/bootstrap" ? { token: "fixture", generation: 1, device: "cpu" }
      : path === "/api/catalog" ? { runs: [], errors: [] }
      : path === "/api/table" ? (route.request().method() === "POST" ? { table_id: table.table_id } : table)
      : {};
    await route.fulfill({ json: body });
  });
  const portrait = (selector: string) => page.locator(selector).getAttribute("class").then((c) => c?.match(/portrait-\d+/)?.[0]);
  const lobbyCast = async () => Promise.all([0, 1, 2, 3].map((seat) => portrait(`.opponent-card[data-seat="${seat}"] .bot-icon`)));
  await page.goto("/");
  await page.getByRole("button", { name: "纯 AI 观战" }).click();
  const before = await lobbyCast();
  const host = await portrait(".welcome-character");
  await page.getByRole("button", { name: "换一批角色" }).click();
  const chosen = await lobbyCast();
  const nextHost = await portrait(".welcome-character");
  expect(new Set(chosen).size).toBe(4);
  expect(chosen).not.toEqual(before);
  expect(nextHost).not.toBe(host);
  await page.getByRole("button", { name: "开始观战" }).click();
  await expect(page.locator(".self-hand")).toBeVisible();
  for (let seat = 0; seat < 4; seat++) {
    expect(`portrait-${await tableCharacter(page, seat)}`).toBe(chosen[seat]);
  }
  table.viewer = 2;
  table.view_version++;
  await expect(page.locator('.self-info[data-seat="2"]')).toBeVisible();
  expect(await portrait(".self-info .seat-avatar")).toBe(chosen[2]);
  expect(`portrait-${await tableCharacter(page, 0)}`).toBe(chosen[0]);
  await page.getByRole("button", { name: "退出牌桌", exact: true }).click();
  await page.getByRole("dialog").getByRole("button", { name: "退出牌桌", exact: true }).click();
  await page.getByRole("button", { name: "纯 AI 观战" }).click();
  expect(await lobbyCast()).not.toEqual(chosen);
  expect(await portrait(".welcome-character")).not.toBe(nextHost);
});

test("connection failure offers a working retry", async ({ page }) => {
  let attempts = 0;
  await page.route("**/api/**", async (route) => {
    const path = new URL(route.request().url()).pathname;
    if (path === "/api/bootstrap" && attempts++ === 0) {
      await route.fulfill({ status: 503, json: { error: "连接暂不可用" } });
      return;
    }
    await route.fulfill({ json: path === "/api/bootstrap"
      ? { token: "fixture", generation: 1, device: "cpu" }
      : path === "/api/catalog" ? { runs: [], errors: [] } : {} });
  });
  await page.goto("/");
  await expect(page.getByRole("alert")).toContainText("连接暂不可用");
  await page.getByRole("button", { name: "重试连接" }).click();
  await expect(page.locator(".start-button")).toBeEnabled();
  await expect(page.getByRole("alert")).toHaveCount(0);
});

test("a lost create response retries the same request and freezes its configuration", async ({ page }) => {
  const table = snapshot();
  const requests: any[] = [];
  await page.route("**/api/**", async (route) => {
    const path = new URL(route.request().url()).pathname;
    if (path === "/api/table" && route.request().method() === "POST") {
      requests.push(route.request().postDataJSON());
      if (requests.length === 1) { await route.abort("failed"); return; }
      await route.fulfill({ json: { table_id: table.table_id } });
      return;
    }
    await route.fulfill({ json: path === "/api/bootstrap" ? { token: "fixture", generation: 1, device: "cpu" }
      : path === "/api/catalog" ? { runs: [], errors: [] }
      : path === "/api/table" ? table : {} });
  });
  await page.goto("/");
  await expect(page.locator(".start-button")).toBeEnabled();
  await page.locator(".start-button").click();
  await expect(page.getByRole("alert")).toContainText("开局结果尚未确认");
  await expect(page.getByRole("button", { name: /东风战/ })).toBeDisabled();
  await expect(page.locator("#opponent-0")).toBeDisabled();
  await page.getByRole("button", { name: "重试确认开局" }).click();
  await expect(page.locator(".self-hand")).toBeVisible();
  expect(requests).toHaveLength(2);
  expect(requests[1]).toEqual(requests[0]);
});

test("configuration cannot change while a create request is in flight", async ({ page }) => {
  let release!: () => void, captured!: () => void;
  const waiting = new Promise<void>((resolve) => { captured = resolve; });
  const hold = new Promise<void>((resolve) => { release = resolve; });
  await page.route("**/api/**", async (route) => {
    const path = new URL(route.request().url()).pathname;
    if (path === "/api/table" && route.request().method() === "POST") {
      captured(); await hold;
      await route.fulfill({ json: { table_id: "fixture" } });
      return;
    }
    await route.fulfill({ json: path === "/api/bootstrap" ? { token: "fixture", generation: 1, device: "cpu" }
      : path === "/api/catalog" ? { runs: [], errors: [] } : path === "/api/table" ? snapshot() : {} });
  });
  await page.goto("/");
  await expect(page.locator(".start-button")).toBeEnabled();
  await page.locator(".start-button").click();
  await waiting;
  await expect(page.getByRole("button", { name: /东风战/ })).toBeDisabled();
  await expect(page.getByRole("button", { name: "纯 AI 观战" })).toBeDisabled();
  await expect(page.locator("#opponent-0")).toBeDisabled();
  await expect(page.getByRole("button", { name: "换一批角色" })).toBeDisabled();
  release();
  await expect(page.locator(".self-hand")).toBeVisible();
});

test("a late empty poll started in the lobby cannot close a newly created table", async ({ page }) => {
  let release!: () => void, captured!: () => void;
  const gotOldPoll = new Promise<void>((resolve) => { captured = resolve; });
  const hold = new Promise<void>((resolve) => { release = resolve; });
  let firstPoll = true;
  await page.route("**/api/**", async (route) => {
    const path = new URL(route.request().url()).pathname;
    if (path === "/api/table" && route.request().method() === "GET" && firstPoll) {
      firstPoll = false; captured(); await hold;
      await route.fulfill({ json: null });
      return;
    }
    await route.fulfill({ json: path === "/api/bootstrap" ? { token: "fixture", generation: 1, device: "cpu" }
      : path === "/api/catalog" ? { runs: [], errors: [] }
      : path === "/api/table" ? (route.request().method() === "POST" ? { table_id: "fixture" } : snapshot()) : {} });
  });
  await page.goto("/");
  await expect(page.locator(".start-button")).toBeEnabled();
  await gotOldPoll;
  await page.locator(".start-button").click();
  await expect(page.locator(".loading-room")).toBeVisible();
  release();
  await expect(page.locator(".self-hand")).toBeVisible();
  await expect(page.locator(".error-banner")).toHaveCount(0);
});

test("a definite configuration rejection permits changing and submitting a new request", async ({ page }) => {
  const requests: any[] = [];
  await page.route("**/api/**", async (route) => {
    const path = new URL(route.request().url()).pathname;
    if (path === "/api/table" && route.request().method() === "POST") {
      requests.push(route.request().postDataJSON());
      if (requests.length === 1) { await route.fulfill({ status: 409, json: { error: "配置无效", code: "CONFIG_INVALID" } }); return; }
      await route.fulfill({ json: { table_id: "fixture" } });
      return;
    }
    await route.fulfill({ json: path === "/api/bootstrap" ? { token: "fixture", generation: 1, device: "cpu" }
      : path === "/api/catalog" ? { runs: [], errors: [] } : path === "/api/table" ? snapshot() : {} });
  });
  await page.goto("/");
  await expect(page.locator(".start-button")).toBeEnabled();
  await page.locator(".start-button").click();
  await expect(page.getByRole("alert")).toContainText("配置无效");
  await page.getByRole("button", { name: /东风战/ }).click();
  await page.locator(".start-button").click();
  await expect(page.locator(".self-hand")).toBeVisible();
  expect(requests[0].request_id).not.toBe(requests[1].request_id);
  expect(requests[1].mode).toBe("tonpuu");
});

test("a first explicit stale-decision validation rejection does not lock configuration", async ({ page }) => {
  await page.route("**/api/**", async (route) => {
    const path = new URL(route.request().url()).pathname;
    if (path === "/api/table" && route.request().method() === "POST") {
      await route.fulfill({ status: 409, json: { error: "请选择有效的玩家策略", code: "STALE_DECISION" } });
      return;
    }
    await route.fulfill({ json: path === "/api/bootstrap" ? { token: "fixture", generation: 1, device: "cpu" }
      : path === "/api/catalog" ? { runs: [], errors: [] } : null });
  });
  await page.goto("/");
  await expect(page.locator(".start-button")).toBeEnabled();
  await page.locator(".start-button").click();
  await expect(page.getByRole("alert")).toContainText("请选择有效的玩家策略");
  await expect(page.getByRole("button", { name: /东风战/ })).toBeEnabled();
  await expect(page.locator("#opponent-0")).toBeEnabled();
});

test("returning to the lobby preserves all selected seats and mode", async ({ page }) => {
  const table = snapshot();
  table.spectator = true;
  table.viewer = 0;
  await page.route("**/api/**", async (route) => {
    const path = new URL(route.request().url()).pathname;
    await route.fulfill({ json: path === "/api/bootstrap" ? { token: "fixture", generation: 1, device: "cpu" }
      : path === "/api/catalog" ? { runs: [], errors: [], llms: [{ id: "llm:one", name: "模型", model: "example" }] }
      : path === "/api/table" ? (route.request().method() === "POST" ? { table_id: table.table_id } : table) : {} });
  });
  await page.goto("/");
  await expect(page.locator(".start-button")).toBeEnabled();
  await page.getByRole("button", { name: /东风战/ }).click();
  await page.getByRole("button", { name: "纯 AI 观战" }).click();
  await page.locator("#opponent-0").selectOption("llm:one");
  await page.locator("#opponent-2").selectOption("llm:one");
  await page.getByRole("button", { name: "开始观战" }).click();
  await expect(page.locator(".self-hand")).toBeVisible();
  await page.getByRole("button", { name: "退出牌桌", exact: true }).click();
  await page.getByRole("dialog").getByRole("button", { name: "退出牌桌", exact: true }).click();
  await expect(page.getByRole("button", { name: "纯 AI 观战" })).toHaveAttribute("aria-pressed", "true");
  await expect(page.getByRole("button", { name: /东风战/ })).toHaveAttribute("aria-pressed", "true");
  await expect(page.locator("#opponent-0")).toHaveValue("llm:one");
  await expect(page.locator("#opponent-2")).toHaveValue("llm:one");
});

test("checkpoint options remain distinguishable even when their visible metadata matches", async ({ page }) => {
  const common = { checkpoint_id: "checkpoint", attempt_id: "attempt", step: 100, created_at: "", selectable: true, status: "ready" };
  await page.route("**/api/**", async (route) => {
    const path = new URL(route.request().url()).pathname;
    await route.fulfill({ json: path === "/api/bootstrap" ? { token: "fixture", generation: 1, device: "cpu" }
      : path === "/api/catalog" ? { runs: [{ run_id: "run", experiment: "experiment", created_at: "", training_type: "NTP", checkpoints: [{ ...common, id: "first-full-id" }, { ...common, id: "second-full-id" }], attempts: [], errors: [] }], errors: [] } : {} });
  });
  await page.goto("/");
  const select = page.locator("#opponent-0");
  await expect(select.locator('option[value="first-full-id"]')).toContainText("first-full-id");
  await expect(select.locator('option[value="second-full-id"]')).toContainText("second-full-id");
  await select.selectOption("second-full-id");
  await expect(select).toHaveValue("second-full-id");
});

test("a removed strategy explains why starting is disabled and can be replaced", async ({ page }) => {
  await page.route("**/api/**", async (route) => {
    const path = new URL(route.request().url()).pathname;
    const body = path === "/api/bootstrap" ? { token: "fixture", generation: 1, device: "cpu" }
      : path === "/api/catalog" ? { runs: [], errors: [], llms: [{ id: "llm:one", name: "模型", model: "example" }] }
      : path === "/api/catalog/refresh" ? { runs: [], errors: [], llms: [] } : {};
    await route.fulfill({ json: body });
  });
  await page.goto("/");
  await expect(page.locator(".start-button")).toBeEnabled();
  await page.locator("#opponent-0").selectOption("llm:one");
  await page.getByRole("button", { name: "刷新列表" }).click();
  await expect(page.locator(".launch-error")).toContainText("下家所选策略已不可用");
  await expect(page.locator(".start-button")).toBeDisabled();
  await expect(page.locator("#opponent-0 option:checked")).toHaveText("已不可用，请重新选择");
  await page.locator("#opponent-0").selectOption("random");
  await expect(page.locator(".start-button")).toBeEnabled();
});

test("model search explains when there are no matches", async ({ page }) => {
  await page.route("**/api/**", async (route) => {
    const path = new URL(route.request().url()).pathname;
    const body = path === "/api/bootstrap" ? { token: "fixture", generation: 1, device: "cpu" }
      : path === "/api/catalog" ? { runs: [{ run_id: "run-one", experiment: "experiment", created_at: "", training_type: "test", checkpoints: [], attempts: [], errors: [] }], errors: [] } : {};
    await route.fulfill({ json: body });
  });
  await page.goto("/");
  await page.getByRole("button", { name: "模型与训练" }).click();
  await page.getByRole("textbox", { name: "搜索模型和训练记录" }).fill("不存在的记录");
  await expect(page.locator(".search-empty")).toContainText("没有找到匹配的训练记录");
  await page.getByRole("textbox", { name: "搜索模型和训练记录" }).fill("");
  await expect(page.locator(".run-card")).toHaveCount(1);
});

test("result can be hidden to inspect the table and reopened", async ({ page }) => {
  const table = snapshot([]);
  table.state = "round_result";
  table.result = { round_id: 0, revision: 1, kind: "draw", reason: null, winners: [], score_delta: [0, 0, 0, 0], scores: [25000, 25000, 25000, 25000], kyotaku: 0, game_over: false };
  await openFixture(page, table);
  await expect(page.locator(".result-modal")).toBeVisible();
  await expect(page.getByRole("button", { name: "查看牌桌" })).toBeFocused();
  await page.keyboard.press("Shift+Tab");
  await expect(page.getByRole("button", { name: "继续下一局" })).toBeFocused();
  await page.keyboard.press("Tab");
  await expect(page.getByRole("button", { name: "查看牌桌" })).toBeFocused();
  await page.getByRole("button", { name: "查看牌桌" }).click();
  await expect(page.locator(".result-modal")).toHaveCount(0);
  await expect(page.locator(".river-0")).toBeVisible();
  await page.getByRole("button", { name: "查看结算" }).click();
  await expect(page.locator(".result-modal")).toBeVisible();
  await page.keyboard.press("Escape");
  await expect(page.getByRole("button", { name: "查看结算" })).toBeVisible();
  await expect(page.getByRole("button", { name: "查看结算" })).toBeFocused();
});

test("exit confirmation is keyboard accessible and returns focus", async ({ page }) => {
  await openFixture(page, snapshot());
  const exit = page.getByRole("button", { name: "退出牌桌", exact: true });
  await exit.click();
  await expect(page.getByRole("button", { name: "继续对局" })).toBeFocused();
  await page.keyboard.press("Escape");
  await expect(page.getByRole("dialog")).toHaveCount(0);
  await expect(exit).toBeFocused();
});

test("settings owns keyboard input until Escape returns focus to its opener", async ({ page }) => {
  const pon: Candidate = { id: "pon", kind: "A_PON", args: ["KAMICHA", "TILE_5p", "TILE_5p", "TILE_5pr"] };
  const { actions } = await openFixture(page, snapshot([discard, pon, pass]));
  const opener = page.getByRole("button", { name: "牌桌设置", exact: true });
  const dialog = page.getByRole("dialog", { name: "牌桌设置" });
  await opener.click();
  const close = dialog.getByRole("button", { name: "关闭", exact: true }).first();
  await expect(close).toBeFocused();
  await page.keyboard.press("ArrowRight");
  await expect(close).toBeFocused();
  const toggle = page.getByRole("button", { name: "不鸣", exact: true });
  await toggle.focus(); // Settings is nonmodal and remains open as focus moves outside.
  await page.keyboard.press("ArrowLeft");
  await page.keyboard.press("p");
  await expect(toggle).toBeFocused();
  await expect(page.locator(".pon-button")).toBeEnabled();
  expect(actions).toEqual([]);
  await page.keyboard.press("Escape");
  await expect(dialog).toHaveCount(0);
  await expect(opener).toBeFocused();
  await page.getByRole("button", { name: "打出 5pr" }).press("p");
  await expect.poll(() => actions).toEqual(["pon"]);
});

test("preview matches red and ordinary tiles; clicking submits once without confirmation", async ({
  page,
}) => {
  const { actions } = await openFixture(page, snapshot());
  await expect(page.locator(".topbar, .game-heading")).toHaveCount(0);
  const tile = page.getByRole("button", { name: "打出 5pr", exact: true });
  await tile.hover();
  await expect(page.locator(".river .matching-tile")).toHaveCount(8);
  await page.locator(".table-mode").hover();
  await expect(page.locator(".matching-tile")).toHaveCount(0);
  await tile.focus();
  await expect(page.locator(".river .matching-tile")).toHaveCount(8);
  await tile.press("Enter");
  await expect.poll(() => actions.length).toBe(1);
  expect(actions).toEqual(["discard"]);
  // Even after HTTP acknowledgement, the old window must remain locked until polling advances it.
  await expect(tile).toBeDisabled();
  await tile.evaluate((e) => {
    e.dispatchEvent(new MouseEvent("click", { bubbles: true }));
  });
  expect(actions).toHaveLength(1);
  await expect(page.locator(".matching-tile")).toHaveCount(0);
  await expect(page.getByRole("button", { name: /确认打出/ })).toHaveCount(0);
});

test("dora and matching tiles stay distinct when the drawn tile lifts at its lower edge", async ({ page }) => {
  const table = snapshot([discard, { id: "draw", kind: "A_DISCARD", args: ["TILE_5p", "TSUMOGIRI"] }]);
  table.dora_indicators = ["4p"];
  for (const player of table.players!) player.river = [];
  table.players![0].drawn = "5p";
  table.players![1].river.push({ tile: "5p", tsumogiri: false, riichi: false, called: true });
  table.players![2].hand_count = 10;
  table.players![2].melds = [{ name: "MELD_CHI", tiles: ["4p", "5p", "6p"], base_tile: "5p", from: 1 }];
  table.players![3].river.push({ tile: "5p", tsumogiri: false, riichi: false, called: false });
  const { actions } = await openFixture(page, table);
  const indicator = page.locator(".dora-tiles .tile").first();
  await indicator.hover();
  await expect(indicator).not.toHaveClass(/dora/);
  await expect(page.locator(".meld .matching-tile")).toHaveAttribute("aria-label", "4p");
  await expect(page.locator(".self-hand .tile.dora")).toHaveCount(2);

  const drawn = page.locator(".self-hand .drawn-tile button");
  await drawn.evaluate((el) => Promise.all(el.getAnimations().map((a) => a.finished)));
  const box = (await drawn.boundingBox())!;
  const x = box.x + box.width / 2, y = box.y + box.height - 2;
  await page.mouse.move(x, y);
  await expect.poll(async () => (await drawn.boundingBox())!.y).toBeLessThan(box.y - 8);
  await expect(page.locator(".self-hand .matching-tile.dora")).toHaveCount(2);
  await expect(page.locator(".meld .matching-tile.dora")).toHaveCount(1);
  await expect(page.locator(".river .matching-tile.dora")).toHaveCount(1);
  await expect(page.locator(".called .matching-tile, .back.matching-tile")).toHaveCount(0);
  await expect(page.locator(".seen-pill")).toContainText("4/4");
  await page.mouse.click(x, y);
  await expect.poll(() => actions).toEqual(["draw"]);
});

test("a failed submission can be retried", async ({ page }) => {
  const { actions, failNext } = await openFixture(page, snapshot());
  failNext();
  const tile = page.getByRole("button", { name: "打出 5pr", exact: true });
  await tile.click();
  await expect(page.getByRole("alert")).toContainText("请重试");
  await expect(tile).toBeEnabled();
  await tile.click();
  await expect.poll(() => actions.length).toBe(2);
});

test("a worker rejection unlocks the same decision window for retry", async ({
  page,
}) => {
  const table = snapshot();
  const { actions } = await openFixture(page, table);
  const tile = page.getByRole("button", { name: "打出 5pr", exact: true });
  await tile.click();
  await expect.poll(() => actions.length).toBe(1);
  await expect(tile).toBeDisabled();
  table.view_version += 1;
  table.command_error = "动作未执行，请重试";
  await expect(tile).toBeEnabled();
  await tile.click();
  await expect.poll(() => actions.length).toBe(2);
});

test("a lost action response retries the same request without duplicate commands", async ({ page }) => {
  const table = snapshot();
  await openFixture(page, table);
  const requests: any[] = [];
  await page.route("**/api/table/action", async (route) => {
    requests.push(route.request().postDataJSON());
    if (requests.length === 1) {
      // The server accepted the action, but its HTTP response was lost.
      table.view_version++;
      table.revision++;
      table.candidates = [];
      await route.abort("failed");
      return;
    }
    await route.fulfill({ json: { status: "processing" } });
  });
  await page.getByRole("button", { name: "打出 5pr", exact: true }).click();
  await expect.poll(() => requests.length, { timeout: 8000 }).toBe(2);
  expect(requests[1]).toEqual(requests[0]);
  await expect(page.getByRole("alert")).toHaveCount(0);
});

test("a late pre-command poll cannot restore an older table snapshot", async ({ page }) => {
  const table = snapshot();
  await openFixture(page, table);
  const old = structuredClone(table);
  let captured!: () => void, release!: () => void;
  const gotOld = new Promise<void>((resolve) => { captured = resolve; });
  const hold = new Promise<void>((resolve) => { release = resolve; });
  let used = false;
  await page.route("**/api/table?*", async (route) => {
    if (used) { await route.fallback(); return; }
    used = true;
    captured();
    await hold;
    await route.fulfill({ json: old });
  });
  await gotOld;
  await page.route("**/api/table/action", async (route) => {
    table.view_version++;
    table.revision++;
    table.live_remaining = 39;
    table.candidates = [];
    await route.fulfill({ json: { status: "processing" } });
  });
  await page.getByRole("button", { name: "打出 5pr", exact: true }).click();
  await expect(page.locator(".remaining strong")).toHaveText("39");
  release();
  await page.waitForTimeout(700);
  await expect(page.locator(".remaining strong")).toHaveText("39");
});

test("an ambiguous command stays locked after a later rejection until the same request resolves", async ({ page }) => {
  const table = snapshot();
  await openFixture(page, table);
  const requests: any[] = [];
  await page.route("**/api/table/action", async (route) => {
    requests.push(route.request().postDataJSON());
    if (requests.length === 1) { await route.abort("failed"); return; }
    if (requests.length === 2) { await route.fulfill({ status: 409, json: { error: "请稍候", code: "STALE_DECISION" } }); return; }
    table.view_version++;
    table.revision++;
    table.candidates = [];
    await route.fulfill({ json: { status: "processing" } });
  });
  const tile = page.getByRole("button", { name: "打出 5pr", exact: true });
  await tile.click();
  await expect.poll(() => requests.length, { timeout: 8000 }).toBeGreaterThanOrEqual(2);
  await expect(tile).toBeDisabled();
  await expect.poll(() => requests.length, { timeout: 8000 }).toBe(3);
  expect(requests[1]).toEqual(requests[0]);
  expect(requests[2]).toEqual(requests[0]);
});

test("a rejected idempotent command reports its recorded reason", async ({ page }) => {
  const table = snapshot();
  await openFixture(page, table);
  let requests = 0;
  await page.route("**/api/table/action", async (route) => {
    requests++;
    if (requests === 1) { await route.abort("failed"); return; }
    table.view_version++;
    await route.fulfill({ json: { status: "rejected", error: "动作已失效" } });
  });
  await page.getByRole("button", { name: "打出 5pr", exact: true }).click();
  await expect(page.getByRole("alert")).toContainText("动作已失效", { timeout: 8000 });
  await expect(page.getByRole("button", { name: "打出 5pr", exact: true })).toBeEnabled();
});

test("an ambiguous command stops waiting when the table has ended", async ({ page }) => {
  await openFixture(page, snapshot());
  let requests = 0, ended = false;
  await page.route("**/api/table?*", async (route) => {
    if (ended) await route.fulfill({ json: null }); else await route.fallback();
  });
  await page.route("**/api/table/action", async (route) => {
    requests++;
    if (requests === 1) { await route.abort("failed"); return; }
    ended = true;
    await route.fulfill({ status: 409, json: { error: "牌桌已结束或已更换", code: "STALE_DECISION" } });
  });
  await page.getByRole("button", { name: "打出 5pr", exact: true }).click();
  await expect(page.locator(".start-button")).toBeEnabled({ timeout: 8000 });
  await expect(page.getByRole("alert")).toContainText("当前牌桌已失效");
});

test("an expired page stops retrying and offers a refresh", async ({ page }) => {
  await openFixture(page, snapshot());
  let requests = 0;
  await page.route("**/api/table/action", async (route) => {
    requests++;
    if (requests === 1) { await route.abort("failed"); return; }
    await route.fulfill({ status: 403, json: { error: "会话令牌无效，请刷新" } });
  });
  await page.getByRole("button", { name: "打出 5pr", exact: true }).click();
  await expect(page.getByRole("alert")).toContainText("页面连接已失效", { timeout: 8000 });
  await expect(page.getByRole("button", { name: "刷新页面" })).toBeVisible();
  await expect(page.getByRole("button", { name: "打出 5pr", exact: true })).toBeDisabled();
  expect(requests).toBe(2);
});

test("an expired page exposes refresh even when a result dialog was open", async ({ page }) => {
  const table = snapshot([]);
  table.state = "round_result";
  table.result = { round_id: 0, revision: 1, kind: "draw", reason: null, winners: [], score_delta: [0, 0, 0, 0], scores: [25000, 25000, 25000, 25000], kyotaku: 0, game_over: false };
  await openFixture(page, table);
  await page.route("**/api/table/continue", (route) => route.fulfill({ status: 403, json: { error: "会话令牌无效，请刷新" } }));
  await page.getByRole("button", { name: "继续下一局" }).click();
  await expect(page.locator(".result-modal")).toHaveCount(0);
  await expect(page.getByRole("button", { name: "刷新页面" })).toBeFocused();
});

test("spectator controls remain locked until a newer post-command snapshot", async ({ page }) => {
  const table = snapshot([]);
  table.spectator = true;
  table.viewer = 0;
  table.paused = false;
  await openFixture(page, table);
  let requests = 0;
  await page.route("**/api/table/control", async (route) => {
    requests++;
    await route.fulfill({ json: { status: "processing" } });
  });
  const pause = page.getByRole("button", { name: "暂停播放" });
  await pause.click();
  await expect(pause).toBeDisabled();
  await expect(page.getByRole("button", { name: "退出牌桌", exact: true })).toBeDisabled();
  await page.waitForTimeout(700);
  await expect(pause).toBeDisabled();
  expect(requests).toBe(1);
  table.paused = true;
  table.view_version++;
  await expect(page.getByRole("button", { name: "继续播放" })).toBeEnabled();
  expect(requests).toBe(1);
});

test("a lost view-control response keeps the old projection until the same request resolves", async ({ page }) => {
  const table = snapshot([]);
  table.spectator = true;
  table.viewer = 0;
  table.paused = true;
  await openFixture(page, table);
  const requests: any[] = [];
  await page.route("**/api/table/control", async (route) => {
    requests.push(route.request().postDataJSON());
    if (requests.length === 1) { await route.abort("failed"); return; }
    table.viewer = 2;
    table.view_version++;
    table.players!.forEach((p) => { p.hand = p.seat === 2 ? ["1m"] : null; p.drawn = null; });
    await route.fulfill({ json: { status: "processing" } });
  });
  await page.getByRole("combobox", { name: "观战视角" }).selectOption("2");
  await expect(page.locator('.self-info[data-seat="0"]')).toBeVisible();
  await expect(page.locator('.self-info[data-seat="2"]')).toBeVisible({ timeout: 8000 });
  expect(requests).toHaveLength(2);
  expect(requests[1]).toEqual(requests[0]);
  await expect(page.locator(".self-hand [aria-label='1m']")).toBeVisible();
});

test("spectator can repeatedly switch seats while inference and a pause command are pending", async ({ page }) => {
  const table = snapshot([]);
  table.spectator = true;
  table.viewer = 0;
  table.thinking = 1;
  table.paused = false;
  await openFixture(page, table);
  const views: number[] = [];
  await page.route("**/api/table/control", async (route) => {
    const body = route.request().postDataJSON();
    if (body.control === "view") {
      views.push(body.value);
      table.viewer = body.value;
      table.players!.forEach((p) => { p.hand = p.seat === body.value ? ["1m"] : null; p.drawn = null; });
      table.view_version++;
      await route.fulfill({ json: { status: "done", request_id: body.request_id } });
    } else {
      // Hold the HTTP response too: a view must bypass App's command lock.
      table.busy = true;
      table.view_version++;
      await new Promise((resolve) => setTimeout(resolve, 5000));
      await route.fulfill({ json: { status: "processing", request_id: body.request_id } });
    }
  });
  await page.getByRole("button", { name: "暂停播放" }).click();
  await expect(page.getByRole("button", { name: "暂停播放" })).toBeDisabled();
  const selector = page.getByRole("combobox", { name: "观战视角" });
  for (const seat of [2, 3, 0]) {
    await expect(selector).toBeEnabled();
    await selector.selectOption(String(seat));
    await expect(page.locator(`.self-info[data-seat="${seat}"]`)).toBeVisible();
    await expect(page.locator(".self-hand [aria-label='1m']")).toBeVisible();
    await expect(page.locator(".turn-status")).toContainText("南席正在思考");
  }
  expect(views).toEqual([2, 3, 0]);
  await expect(page.getByRole("button", { name: "暂停播放" })).toBeDisabled();
});

test("a lost continue response retries the same round command", async ({ page }) => {
  const table = snapshot([]);
  table.state = "round_result";
  table.result = { round_id: 0, revision: 1, kind: "draw", reason: null, winners: [], score_delta: [0, 0, 0, 0], scores: [25000, 25000, 25000, 25000], kyotaku: 0, game_over: false };
  await openFixture(page, table);
  const requests: any[] = [];
  await page.route("**/api/table/continue", async (route) => {
    requests.push(route.request().postDataJSON());
    if (requests.length === 1) { await route.abort("failed"); return; }
    table.state = "playing";
    table.round_id++;
    table.view_version++;
    table.result = null;
    await route.fulfill({ json: { status: "processing" } });
  });
  await page.getByRole("button", { name: "继续下一局" }).click();
  await expect(page.locator(".result-modal")).toHaveCount(0, { timeout: 8000 });
  expect(requests).toHaveLength(2);
  expect(requests[1]).toEqual(requests[0]);
});

test("failed exit remains open and can be retried", async ({ page }) => {
  await openFixture(page, snapshot());
  let attempts = 0;
  await page.route("**/api/table/close", async (route) => {
    attempts++;
    if (attempts === 1) await route.fulfill({ status: 503, json: { error: "退出失败" } });
    else await route.fulfill({ json: { status: "closed" } });
  });
  await page.getByRole("button", { name: "退出牌桌", exact: true }).click();
  const dialog = page.getByRole("dialog");
  await dialog.getByRole("button", { name: "退出牌桌", exact: true }).click();
  await expect(dialog.getByRole("alert")).toContainText("退出未确认");
  await dialog.getByRole("button", { name: "退出牌桌", exact: true }).click();
  await expect(page.locator(".start-button")).toBeEnabled();
});

test("riichi selects a legal discard and drawn tiles keep their execution identity", async ({
  page,
}) => {
  const table = snapshot([
    discard,
    { id: "riichi", kind: "A_RIICHI_DISCARD", args: ["TILE_9s", "TSUMOGIRI"] },
  ]);
  const { actions } = await openFixture(page, table);
  await page.getByRole("button", { name: "立直", exact: true }).click();
  await expect(
    page.getByRole("button", { name: "打出 5pr", exact: true }),
  ).toBeDisabled();
  await expect(page.getByRole("button", { name: "打出 5pr", exact: true })).toHaveClass(/dim/);
  await expect(page.getByRole("button", { name: "打出 9s", exact: true })).not.toHaveClass(/dim/);
  expect(actions).toHaveLength(0);
  await page.getByRole("button", { name: "取消立直", exact: true }).click();
  await expect(
    page.getByRole("button", { name: "打出 5pr", exact: true }),
  ).toBeEnabled();
  await page.getByRole("button", { name: "立直", exact: true }).click();
  await page.getByRole("button", { name: "打出 9s", exact: true }).click();
  await expect.poll(() => actions).toEqual(["riichi"]);
});

for (const [label, candidates, handAllowed, drawAllowed, selected] of [
  ["draw only", [{ id: "draw", kind: "A_DISCARD", args: ["TILE_5pr", "TSUMOGIRI"] }], false, true, "draw"],
  ["hand only", [{ id: "hand", kind: "A_DISCARD", args: ["TILE_5pr", "TEDASHI"] }], true, false, "hand"],
  ["both, choose drawn", [{ id: "hand", kind: "A_DISCARD", args: ["TILE_5pr", "TEDASHI"] }, { id: "draw", kind: "A_DISCARD", args: ["TILE_5pr", "TSUMOGIRI"] }], true, true, "draw"],
  ["both, choose hand", [{ id: "hand", kind: "A_DISCARD", args: ["TILE_5pr", "TEDASHI"] }, { id: "draw", kind: "A_DISCARD", args: ["TILE_5pr", "TSUMOGIRI"] }], true, true, "hand"],
] as [string, Candidate[], boolean, boolean, string][]) {
  test(`identical hand and drawn tiles retain their action identity: ${label}`, async ({ page }) => {
    const table = snapshot(candidates);
    table.players![0].drawn = "5pr";
    const { actions } = await openFixture(page, table);
    const hand = page.locator(".self-hand > button").first();
    const drawn = page.locator(".self-hand .drawn-tile button");
    if (handAllowed) await expect(hand).toBeEnabled(); else await expect(hand).toBeDisabled();
    if (drawAllowed) await expect(drawn).toBeEnabled(); else await expect(drawn).toBeDisabled();
    await (selected === "draw" ? drawn : hand).click();
    await expect.poll(() => actions).toEqual([selected]);
  });
}

test("touch discards ignore cancellation and a window change mid-drag", async ({ page }) => {
  const draw: Candidate = { id: "draw", kind: "A_DISCARD", args: ["TILE_5pr", "TSUMOGIRI"] };
  const table = snapshot([discard, draw]);
  table.players![0].drawn = "5pr";
  const { actions } = await openFixture(page, table);
  const hand = page.locator(".self-hand > button").first();
  const drawn = page.locator(".drawn-tile button");
  const lifted = { pointerType: "touch", pointerId: 7, clientY: 50 };
  const lift = async (tile: Locator) => {
    await tile.dispatchEvent("pointerdown", { ...lifted, clientY: 100, button: 0 });
    await tile.dispatchEvent("pointermove", lifted);
    await expect(tile).toHaveClass(/dragging/);
  };

  await lift(hand);
  await hand.dispatchEvent("pointercancel", lifted);
  await expect(hand).not.toHaveClass(/dragging/);
  await expect(hand).toBeEnabled();
  expect(actions).toEqual([]);

  await lift(drawn);
  table.window = { window_id: 2 }; // The same tiles and candidate IDs can recur.
  table.view_version++;
  await expect(drawn).not.toHaveClass(/dragging/);
  await drawn.dispatchEvent("pointerup", lifted);
  await drawn.dispatchEvent("click", { detail: 1 });
  await expect(drawn).toBeEnabled();
  expect(actions).toEqual([]);

  await lift(drawn);
  await drawn.dispatchEvent("pointerup", lifted);
  await expect.poll(() => actions).toEqual(["draw"]);
  await drawn.dispatchEvent("click", { detail: 1 });
  expect(actions).toEqual(["draw"]);
});

test("compass follows actual winds and spectator position", async ({ page }) => {
  const table = snapshot([]);
  table.spectator = true;
  table.viewer = 0;
  table.paused = true;
  table.players!.forEach((player, i) => {
    player.wind = "SWNE"[i];
    player.score = [103400, -4300, 900, 0][i];
  });
  await openFixture(page, table);
  for (let viewer = 0; viewer < 4; viewer++) {
    table.viewer = viewer;
    table.view_version++;
    table.players!.forEach((p) => { p.hand = p.seat === viewer ? ["1m"] : null; });
    await expect(page.locator(`.self-info[data-seat="${viewer}"]`)).toBeVisible();
    const labels: Record<string, string> = { E: "东", S: "南", W: "西", N: "北" };
    const expected = [2, 3, 1, 0].map((position) => labels[table.players![(viewer + position) % 4].wind]);
    await expect(page.locator(".center-edge .center-wind")).toHaveText(expected);
    await page.locator(".table-center").click();
    for (const [width, height] of [[1440, 900], [390, 844], [844, 390]]) {
      await page.setViewportSize({ width, height });
      const overlaps = await page.locator(".center-wind, .center-points, .center-core").evaluateAll(nodes => {
        const boxes = nodes.map(n => n.getBoundingClientRect());
        return boxes.some((a, i) => boxes.slice(i + 1).some(b =>
          a.left < b.right && b.left < a.right && a.top < b.bottom && b.top < a.bottom));
      });
      expect(overlaps, `score and wind overlap at ${width}, viewer ${viewer}`).toBe(false);
    }
  }
});

for (const [kind, label, source] of [
  ["A_CHI", "吃", 3],
  ["A_PON", "碰", 1],
  ["A_RON", "荣和", 2],
  ["A_DAIMINKAN", "明杠", 3],
] as const) {
  test(`${label} identifies the source and target tile before direct submission`, async ({
    page,
  }) => {
    const tiles =
      kind === "A_RON"
        ? []
        : kind === "A_CHI"
          ? ["TILE_4p", "TILE_6p"]
          : kind === "A_PON"
            ? ["TILE_5p", "TILE_5pr"]
            : ["TILE_5p", "TILE_5p", "TILE_5pr"];
    const table = snapshot([
      { id: "claim", kind, args: [seats[source], "TILE_5p", ...tiles] },
      pass,
    ]);
    table.response_window = true;
    table.response_trigger = { source, tile: "5p", kind: "discard" };
    const { actions } = await openFixture(page, table);
    const name = ["你", "下家", "对家", "上家"][source];
    await expect(page.locator(".response-context")).toContainText(name);
    await expect(
      page.locator(".response-context [aria-label='5p']"),
    ).toBeVisible();
    await expect(page.locator(`.river-${source} .response-tile`)).toHaveCount(
      1,
    );
    await expect(page.locator(".response-tile")).toHaveCount(1);
    await page
      .getByRole("button", { name: `${label}${name}的 5p`, exact: true })
      .click();
    await expect.poll(() => actions).toEqual(["claim"]);
  });
}

test("multiple chi combinations expose consumed tiles and submit the chosen candidate", async ({
  page,
}) => {
  const table = snapshot([
    {
      id: "chi-one",
      kind: "A_CHI",
      args: ["KAMICHA", "TILE_5p", "TILE_3p", "TILE_4p"],
    },
    {
      id: "chi-two",
      kind: "A_CHI",
      args: ["KAMICHA", "TILE_5p", "TILE_4p", "TILE_6p"],
    },
    pass,
  ]);
  table.response_window = true;
  table.response_trigger = { source: 3, tile: "5p", kind: "discard" };
  const { actions } = await openFixture(page, table);
  await page.getByRole("button", { name: "吃上家的 5p", exact: true }).click();
  expect(actions).toHaveLength(0);
  await expect(page.locator(".choice")).toHaveCount(2);
  for (const [width, height] of [[390, 844], [844, 390], [1440, 900]]) {
    await page.setViewportSize({ width, height });
    await expect(page.locator(".self-hand .drawn-tile")).toBeInViewport({ ratio: 1 });
    for (const button of await page.locator(".action-buttons button").all()) {
      await expect(button).toBeInViewport({ ratio: 1 });
      await button.click({ trial: true });
    }
    await page.locator(".choice").last().click({ trial: true });
  }
  await page.keyboard.press("Escape");
  await expect(page.locator(".choice")).toHaveCount(0);
  await page.getByRole("button", { name: "吃上家的 5p", exact: true }).click();
  await expect(
    page.locator(".choice").nth(1).locator("[aria-label='6p']"),
  ).toBeVisible();
  await page.locator(".choice").nth(1).click();
  await expect.poll(() => actions).toEqual(["chi-two"]);
});

test("robbed kan identifies the player without highlighting an old discard", async ({
  page,
}) => {
  const table = snapshot([
    { id: "ron", kind: "A_RON", args: ["SHIMOCHA", "TILE_5p"] },
    pass,
  ]);
  table.response_window = true;
  table.response_trigger = { source: 1, tile: "5p", kind: "kan" };
  await openFixture(page, table);
  await expect(page.locator(".response-context")).toContainText(
    "杠牌 · 可抢杠",
  );
  await expect(page.locator(".response-tile")).toHaveCount(0);
  await expect(
    page.getByRole("button", { name: "荣和下家的 5p", exact: true }),
  ).toBeVisible();
});

test("floating controls fit desktop and mobile without covering hand, rivers or melds", async ({
  page,
}) => {
  const table = snapshot([
    {
      id: "pon",
      kind: "A_PON",
      args: ["KAMICHA", "TILE_5p", "TILE_5p", "TILE_5pr"],
    },
    {
      id: "chi",
      kind: "A_CHI",
      args: ["KAMICHA", "TILE_5p", "TILE_4p", "TILE_6p"],
    },
    {
      id: "kan",
      kind: "A_DAIMINKAN",
      args: ["KAMICHA", "TILE_5p", "TILE_5p", "TILE_5p", "TILE_5pr"],
    },
    { id: "ron", kind: "A_RON", args: ["KAMICHA", "TILE_5p"] },
    pass,
  ]);
  table.response_window = true;
  table.response_trigger = { source: 3, tile: "5p", kind: "discard" };
  for (const player of table.players!) {
    player.river = Array.from({ length: 24 }, () => ({
      tile: "5p",
      tsumogiri: false,
      riichi: false,
      called: false,
    }));
  }
  table.players![0].hand = table.players![0].hand!.slice(0, 10);
  table.players![0].drawn = null;
  table.players![0].melds = [
    { name: "MELD_PON", tiles: ["5m", "5m", "5mr"], base_tile: "5m", from: 3 },
  ];
  await openFixture(page, table);
  await expect(page.locator(".meld-source")).toHaveText("上家 · 碰");
  for (const [width, height] of [[1440, 900], [900, 900], [390, 900], [320, 690], [360, 640]]) {
    await page.setViewportSize({ width, height });
    await page.screenshot({ path: `/tmp/majang-table-${width}.png` });
    const hand = await page.locator(".self-hand").boundingBox();
    const controls = await page.locator(".table-controls").boundingBox();
    const felt = await page.locator(".felt-table").boundingBox();
    expect(controls!.x).toBeGreaterThanOrEqual(felt!.x);
    expect(controls!.x + controls!.width).toBeLessThanOrEqual(
      felt!.x + felt!.width,
    );
    expect(controls!.y + controls!.height).toBeLessThan(hand!.y);
    if (width <= 390) {
      const rail = (await page.locator(".felt-rail").boundingBox())!;
      expect(rail.y + rail.height).toBeGreaterThan(hand!.y + hand!.height);
      await page.locator(".tenpai-badge").click({ trial: true });
    }
    for (const control of await page
      .locator(
        ".response-context, .turn-status, .action-buttons .button, .choice-panel",
      )
      .all()) {
      const active = (await control.boundingBox())!;
      for (const river of await page
        .locator(".river, .self-melds, .self-melds .meld-source")
        .all()) {
        const box = (await river.boundingBox())!;
        const overlaps =
          active.x < box.x + box.width &&
          active.x + active.width > box.x &&
          active.y < box.y + box.height &&
          active.y + active.height > box.y;
        expect(
          overlaps,
          `${width}px: ${await control.getAttribute("class")} over ${await river.getAttribute("class")}`,
        ).toBe(false);
      }
    }
    expect(
      await page.locator("body").evaluate((e) => e.scrollWidth),
    ).toBeLessThanOrEqual(width);
  }
});

test("table anchors stay fixed as hands and rivers change size", async ({ page }) => {
  await openFixture(page, snapshot());
  for (const width of [1280, 390]) {
    await page.setViewportSize({ width, height: 1000 });
    const positions = await page.evaluate(() => {
      const hand = document.querySelector(".self-hand")!;
      const info = document.querySelector(".self-info")!;
      const rivers = [...document.querySelectorAll(".river")];
      const rect = (element: Element) => {
        const { x, y, width, height } = element.getBoundingClientRect();
        return { x, y, width, height };
      };
      const handChildren = [...hand.childNodes];
      const riverChildren = rivers.map((river) => [...river.childNodes]);
      const beforeHand = rect(info);
      while (hand.children.length > 2) hand.lastElementChild!.remove();
      const afterHand = rect(info);
      const snapshots = [0, 6, 18, 30].map((count) => {
        rivers.forEach((river) => {
          river.replaceChildren(...Array.from({ length: count }, () => document.createElement("span")));
        });
        return rivers.map(rect);
      });
      hand.replaceChildren(...handChildren);
      rivers.forEach((river, i) => river.replaceChildren(...riverChildren[i]));
      return { beforeHand, afterHand, snapshots };
    });
    expect(positions.afterHand).toEqual(positions.beforeHand);
    for (const snapshot of positions.snapshots.slice(1)) {
      expect(snapshot).toEqual(positions.snapshots[0]);
    }
    await expect(page.locator(".round-label")).toBeVisible();
    await expect(page.locator(".remaining strong")).toBeVisible();
  }
});

test("round information stays readable and clear of the rivers in each language", async ({ page }) => {
  const table = snapshot();
  table.honba = 12;
  table.kyotaku = 10;
  await openFixture(page, table);
  for (const width of [900, 390]) {
    await page.setViewportSize({ width, height: 900 });
    for (const locale of ["en", "ja", "zh-CN"]) {
      await page.locator(".table-tools .language-switcher select").selectOption(locale);
      await expect(page.locator("html")).toHaveAttribute("lang", locale);
      const dimensions = await page.evaluate(() => {
        const hud = document.querySelector(".table-hud")!.getBoundingClientRect();
        const center = document.querySelector(".table-center")!.getBoundingClientRect();
        const checkInside = (container: DOMRect, selector: string) =>
          [...document.querySelectorAll(selector)].map((element) => {
            const box = element.getBoundingClientRect();
            return { left: box.left - container.left, right: container.right - box.right, top: box.top - container.top, bottom: container.bottom - box.bottom, scroll: element.scrollWidth - element.clientWidth };
          });
        return [
          ...checkInside(hud, ".table-hud .round-label, .table-hud .round-counters, .table-hud .dora-label, .table-hud .dora-tiles"),
          ...checkInside(center, ".table-center .remaining"),
        ];
      });
      for (const box of dimensions) {
        expect(Math.min(box.left, box.right, box.top, box.bottom), `${width}px ${locale}`).toBeGreaterThanOrEqual(0);
        expect(box.scroll, `${width}px ${locale}`).toBeLessThanOrEqual(0);
      }
      for (const panel of await page.locator(".table-hud, .table-center").all()) {
        const pBox = (await panel.boundingBox())!;
        for (const river of await page.locator(".river").all()) {
          const box = (await river.boundingBox())!;
          const overlaps = pBox.x < box.x + box.width && pBox.x + pBox.width > box.x && pBox.y < box.y + box.height && pBox.y + pBox.height > box.y;
          expect(overlaps, `${width}px ${locale}: ${await panel.getAttribute("class")} overlaps ${await river.getAttribute("class")}`).toBe(false);
        }
      }
    }
  }
});

test("model library reports catalog failures instead of an empty library", async ({ page }) => {
  await page.route("**/api/**", async (route) => {
    const path = new URL(route.request().url()).pathname;
    await route.fulfill({ json: path === "/api/bootstrap" ? { token: "fixture", generation: 1, device: "cpu" }
      : path === "/api/catalog" ? { runs: [], errors: ["catalog unavailable"] } : {} });
  });
  await page.goto("/");
  await page.getByRole("button", { name: "模型与训练" }).click();
  await expect(page.locator(".library-panel [role=alert]")).toHaveText("catalog unavailable");
  await expect(page.locator(".empty-library")).toHaveCount(0);
});

test("model assignments and search remain usable on a narrow screen", async ({ page }) => {
  await page.setViewportSize({ width: 390, height: 844 });
  const cp = { id: "cp", checkpoint_id: "checkpoint-" + "a".repeat(80), attempt_id: "attempt-" + "b".repeat(80), step: 100, created_at: "", selectable: true, status: "ready" };
  await page.route("**/api/**", async (route) => {
    const path = new URL(route.request().url()).pathname;
    await route.fulfill({ json: path === "/api/bootstrap" ? { token: "fixture", generation: 1, device: "cpu" }
      : path === "/api/catalog" ? { runs: [{ run_id: "run-" + "c".repeat(80), experiment: "experiment", created_at: "", training_type: "NTP", checkpoints: [cp], attempts: [], errors: [] }], errors: [] } : {} });
  });
  await page.goto("/");
  await page.getByRole("button", { name: "模型与训练" }).click();
  const search = page.getByRole("textbox", { name: "搜索模型和训练记录" });
  await search.focus();
  await expect(page.locator(".search")).toHaveCSS("border-color", "rgb(37, 142, 131)");
  const assign = page.getByRole("button", { name: "选为下家" });
  await expect(assign).toHaveAttribute("aria-pressed", "false");
  await assign.click();
  await expect(assign).toHaveAttribute("aria-pressed", "true");
  const toggle = page.getByRole("button", { name: "展开训练记录" });
  await expect(toggle).toHaveAttribute("aria-expanded", "false");
  await toggle.click();
  await expect(page.getByRole("button", { name: "收起训练记录" })).toHaveAttribute("aria-expanded", "true");
  expect(await page.locator("body").evaluate((element) => element.scrollWidth)).toBeLessThanOrEqual(390);
  await page.getByRole("button", { name: "返回对局配置" }).click();
  await expect(page.locator("#opponent-0")).toHaveValue("cp");
});

test("sound is opt-in, adjustable and persists across reloads", async ({ page }) => {
  await openFixture(page, snapshot());
  await expect(page.getByRole("button", { name: "开启音效", exact: true })).toHaveAttribute("aria-pressed", "false");
  await page.getByRole("button", { name: "开启音效", exact: true }).click();
  await expect(page.getByRole("button", { name: "关闭音效", exact: true })).toHaveAttribute("aria-pressed", "true");
  await page.getByRole("button", { name: "音量设置", exact: true }).click();
  await page.getByRole("slider", { name: "音效音量", exact: true }).fill("0.2");
  await page.reload();
  await expect(page.getByRole("button", { name: "关闭音效", exact: true })).toBeVisible();
  await page.getByRole("button", { name: "音量设置", exact: true }).click();
  await expect(page.getByRole("slider", { name: "音效音量", exact: true })).toHaveValue("0.2");
  await page.getByRole("button", { name: "关闭音效", exact: true }).click();
  await expect(page.getByRole("button", { name: "开启音效", exact: true })).toBeVisible();
});

test("illustrated result keeps scores and actions reachable at desktop and phone sizes", async ({ page }) => {
  const table = snapshot([]);
  table.state = "round_result";
  table.result = { round_id: 0, revision: 1, kind: "win", reason: null, winners: [{ actor: 0, target: 1, tsumo: false,
    hand: ["1m", "2m", "3m", "4m", "5m", "6m", "2p", "3p", "4p", "3s", "4s", "5s", "E"], winning_tile: "E", melds: [], ura_indicators: [], han: 1, fu: 30, yakuman_units: 0, yaku: ["RIICHI"], dora: 0, aka: 0, ura: 0 }],
    score_delta: [1000, -1000, 0, 0], scores: [26000, 24000, 25000, 25000], kyotaku: 0, game_over: false };
  await openFixture(page, table);
  for (const width of [1440, 390]) {
    await page.setViewportSize({ width, height: 844 });
    const modal = page.getByRole("dialog");
    await expect(modal).toContainText("荣和");
    expect(await modal.locator(".result-art img").evaluate((img: HTMLImageElement) => img.complete && img.naturalWidth > 0)).toBe(true);
    await modal.getByRole("button", { name: "继续下一局" }).scrollIntoViewIfNeeded();
    await expect(modal.getByRole("button", { name: "继续下一局" })).toBeInViewport();
    expect(await page.locator("body").evaluate((element) => element.scrollWidth)).toBeLessThanOrEqual(width);
    await page.screenshot({ path: `/tmp/riichilm-result-${width}.png` });
  }
});

test("round arrival never blocks a legal discard and respects reduced motion", async ({ page }) => {
  await page.emulateMedia({ reducedMotion: "reduce" });
  const start = Date.now();
  await page.clock.install({ time: start });
  await page.clock.pauseAt(start + 60_000);
  // Let the first table poll through, then hold the intro until the click.
  const [{ actions }] = await Promise.all([
    openFixture(page, snapshot()),
    expect.poll(async () => {
      if (await page.locator(".self-hand").isVisible()) return true;
      await page.clock.fastForward(500);
      return false;
    }).toBe(true),
  ]);
  const intro = page.locator(".round-intro");
  await expect(intro).toHaveCSS("pointer-events", "none");
  expect(await intro.evaluate(el => parseFloat(getComputedStyle(el).animationDuration))).toBeLessThan(0.001);
  await page.getByRole("button", { name: "打出 5pr", exact: true }).click();
  await expect.poll(() => actions.length).toBe(1);
});

test("loading artwork and copy stay centered with cancel visible on desktop and phones", async ({ page }, testInfo) => {
  const table = snapshot();
  await openFixture(page, table);
  table.state = "loading";
  table.view_version++;
  const room = page.locator(".illustrated-loading");
  await expect(room).toBeVisible();
  await page.getByRole("button", { name: "暂停立绘轮播" }).click();
  for (const viewport of [{ width: 1440, height: 1100 }, { width: 390, height: 844 }, { width: 320, height: 640 }, { width: 844, height: 390 }]) {
    await page.setViewportSize(viewport);
    const card = (await room.boundingBox())!;
    expect(Math.abs(card.x + card.width / 2 - viewport.width / 2)).toBeLessThan(2);
    if (card.height <= viewport.height) {
      expect(Math.abs(card.y + card.height / 2 - viewport.height / 2)).toBeLessThan(2);
      await expect(page.getByRole("button", { name: "取消并返回" })).toBeInViewport();
    }
    const copy = (await page.locator(".loading-copy").boundingBox())!;
    const heading = (await room.getByRole("heading").boundingBox())!;
    expect(Math.abs(heading.x + heading.width / 2 - copy.x - copy.width / 2)).toBeLessThan(2);
    expect(await page.locator("body").evaluate((element) => element.scrollWidth)).toBeLessThanOrEqual(viewport.width);
    const image = page.locator(".loading-character-art img.is-active");
    await expect(image).toBeVisible();
    expect(await image.evaluate((element: HTMLImageElement) => element.complete && element.naturalWidth > 0)).toBe(true);
    await page.screenshot({ path: testInfo.outputPath(`loading-${viewport.width}.png`) });
  }
});

test("loading cycles only this table's characters, supports selection and pause, and keeps the cast on entry", async ({ page }) => {
  const table = snapshot([]);
  table.spectator = true;
  await openFixture(page, table);
  const characters = await Promise.all([0, 1, 2, 3].map(seat => tableCharacter(page, seat)));
  table.state = "loading";
  table.view_version++;
  const artwork = page.locator(".loading-character-art img.is-active");
  await expect(artwork).toHaveAttribute("src", new RegExp(`victory-${characters[0]}-`));
  const buttons = page.getByRole("group", { name: "本局角色" }).locator("button[aria-pressed]");
  await expect(buttons).toHaveCount(4);
  for (let step = 1; step <= 5; step++) {
    await expect(artwork).toHaveAttribute("src", new RegExp(`victory-${characters[step % 4]}-`), { timeout: 6500 });
  }
  await page.getByRole("button", { name: "暂停立绘轮播" }).click();
  for (const seat of [3, 0, 2, 1]) {
    await buttons.nth(seat).click();
    await expect(artwork).toHaveAttribute("src", new RegExp(`victory-${characters[seat]}-`));
    await expect(buttons.nth(seat)).toHaveAttribute("aria-pressed", "true");
  }
  await page.waitForTimeout(4500);
  await expect(artwork).toHaveAttribute("src", new RegExp(`victory-${characters[1]}-`));
  await page.getByRole("button", { name: "继续立绘轮播" }).click();
  await expect(artwork).toHaveAttribute("src", new RegExp(`victory-${characters[2]}-`), { timeout: 6500 });
  table.state = "playing";
  table.view_version++;
  await expect(page.locator(".loading-screen")).toHaveCount(0);
  for (const seat of [0, 1, 2, 3]) {
    expect(await tableCharacter(page, seat)).toBe(characters[seat]);
  }
});

async function observeSound(page: Page) {
  await page.addInitScript(() => {
    localStorage.setItem("riichilm.music", "off");
    const state = window as unknown as { soundNodes: number };
    state.soundNodes = 0;
    const original = AudioContext.prototype.createOscillator;
    AudioContext.prototype.createOscillator = function () {
      state.soundNodes++;
      return original.call(this);
    };
  });
  return () => page.evaluate(() => (window as unknown as { soundNodes: number }).soundNodes);
}

test("committed discards sound once while repeated polls and mute stay silent", async ({ page }) => {
  const nodes = await observeSound(page);
  const table = snapshot();
  await openFixture(page, table);
  expect(await nodes()).toBe(0);
  await page.getByRole("button", { name: "开启音效", exact: true }).click();
  await expect.poll(nodes).toBe(2);
  table.players![1].river.push({ tile: "C", tsumogiri: false, riichi: false, called: false });
  table.view_version++;
  await expect.poll(nodes).toBe(4);
  table.view_version++;
  await page.waitForTimeout(1100); // More than two polling intervals, with no new action.
  expect(await nodes()).toBe(4);
  await page.getByRole("button", { name: "关闭音效", exact: true }).click();
  table.players![1].river.push({ tile: "E", tsumogiri: false, riichi: false, called: false });
  table.view_version++;
  await expect(page.locator(".river-1 > span")).toHaveCount(5);
  expect(await nodes()).toBe(4);
});

test("result illustration follows winning seats, multi-ron selection and final ranks", async ({ page }) => {
  const table = snapshot([]);
  table.state = "round_result";
  const winner = (actor: number) => ({ actor, target: 3, tsumo: false, hand: ["E"], winning_tile: "E", melds: [], ura_indicators: [], han: 1, fu: 30, yakuman_units: 0, yaku: [], dora: 0, aka: 0, ura: 0 });
  table.result = { round_id: 0, revision: 1, kind: "win", reason: null, winners: [winner(0), winner(2)], score_delta: [1000, 0, 1000, -2000], scores: [26000, 25000, 26000, 23000], kyotaku: 0, game_over: false };
  await openFixture(page, table);
  const characterAt = (seat: number) => tableCharacter(page, seat);
  const art = page.locator(".result-art");
  await expect(art).toHaveAttribute("data-character", await characterAt(0));
  await page.locator(".result-character-tabs button").nth(1).click();
  await expect(art).toHaveAttribute("data-seat", "2");
  await expect(art).toHaveAttribute("data-character", await characterAt(2));
  await expect(art.locator("img")).toHaveAttribute("src", new RegExp(`bust-${await characterAt(2)}-`));
  table.view_version++;
  await expect(page.locator(".result-character-tabs button").nth(1)).toHaveAttribute("aria-pressed", "true");
  table.state = "finished";
  table.final = { scores: [25000, 30000, 26000, 19000], ranks: [3, 1, 2, 4] };
  table.view_version++;
  await expect(art).toHaveAttribute("data-seat", "1");
  await expect(art).toHaveAttribute("data-character", await characterAt(1));
  await expect(page.locator(".result-character-tabs")).toHaveCount(0);
  table.state = "round_result";
  delete table.final;
  table.result.winners = [];
  table.result.kind = "draw";
  table.view_version++;
  await expect(art.locator("img")).toHaveCount(0);
});

test("all thirteen character result illustrations are bundled and load locally", async ({ page }) => {
  await openFixture(page, snapshot());
  const scripts = await page.locator('script[type="module"][src]').evaluateAll((elements) => elements.map((element) => (element as HTMLScriptElement).src));
  const fullAssets = new Set<string>();
  const bustAssets = new Set<string>();
  for (const source of scripts) {
    const code = await (await page.request.get(source)).text();
    for (const match of code.matchAll(/\/assets\/victory-\d+-[^"\s]+?\.webp/g)) fullAssets.add(match[0]);
    for (const match of code.matchAll(/\/assets\/bust-\d+-[^"\s]+?\.webp/g)) bustAssets.add(match[0]);
  }
  expect(fullAssets.size).toBe(characterNames.length);
  expect(bustAssets.size).toBe(characterNames.length);
  for (let id = 0; id < characterNames.length; id++) {
    const fullUrl = [...fullAssets].find((asset) => asset.startsWith(`/assets/victory-${id}-`));
    const bustUrl = [...bustAssets].find((asset) => asset.startsWith(`/assets/bust-${id}-`));
    expect(fullUrl, `missing full-body illustration for ${characterNames[id]}`).toBeTruthy();
    expect(bustUrl, `missing half-body illustration for ${characterNames[id]}`).toBeTruthy();
    expect((await page.request.get(fullUrl!)).ok()).toBe(true);
    expect((await page.request.get(bustUrl!)).ok()).toBe(true);
  }
});

test("fullscreen table fills desktop viewports without overflow and keeps HUD clear", async ({ page }) => {
  await openFixture(page, snapshot());
  await expect(page.getByRole("button", { name: "全屏显示" })).toBeVisible();
  for (const [width, height] of [[1920, 1080], [1440, 900], [1280, 800]]) {
    await page.setViewportSize({ width, height });
    const felt = (await page.locator(".felt-table").boundingBox())!;
    expect(felt.width).toBeGreaterThanOrEqual(width - 20);
    expect(felt.height).toBeGreaterThanOrEqual(height - 20);
    expect(await page.locator("body").evaluate((el) => el.scrollWidth)).toBeLessThanOrEqual(width);
    expect(await page.locator("html").evaluate((el) => el.scrollHeight)).toBeLessThanOrEqual(height);
  }
});

test("double-click discard mode selects first, submits on second click, and persists", async ({ page }) => {
  const { actions } = await openFixture(page, snapshot());
  await page.getByRole("button", { name: "牌桌设置" }).click();
  await page.getByRole("button", { name: "双击确认" }).click();
  await page.getByRole("button", { name: "牌桌设置" }).click();
  const tile = page.getByRole("button", { name: "打出 5pr", exact: true });
  await tile.click();
  expect(actions).toHaveLength(0);
  await expect(tile).toHaveClass(/selected/);
  await tile.click();
  await expect.poll(() => actions).toEqual(["discard"]);
  await page.reload();
  await page.locator(".start-button").click();
  await expect(page.locator(".self-hand")).toBeVisible();
  await page.getByRole("button", { name: "牌桌设置" }).click();
  await expect(page.getByRole("button", { name: "双击确认" })).toHaveAttribute("aria-pressed", "true");
});

test("tenpai wait and furiten preview computes legal waits and remaining tile counts", async ({ page }) => {
  const table = snapshot([
    { id: "cut-e", kind: "A_DISCARD", args: ["TILE_E", "TSUMOGIRI"] },
    { id: "cut-1m", kind: "A_DISCARD", args: ["TILE_1m", "TEDASHI"] },
  ]);
  table.players![0].hand = ["1m", "2m", "3m", "4m", "5m", "6m", "2p", "3p", "4p", "6s", "7s", "8s", "8s"];
  table.players![0].drawn = "E";
  table.players![0].river = [{ tile: "5s", tsumogiri: false, riichi: false, called: false }];
  table.players![1].river = [{ tile: "8s", tsumogiri: false, riichi: false, called: false }];
  await openFixture(page, table);
  const cutE = page.getByRole("button", { name: "打出 E", exact: true });
  await expect(cutE).toHaveClass(/tenpai-candidate/);
  await page.locator(".table-center").hover();
  await cutE.hover();
  const preview = page.locator(".wait-preview");
  await expect(preview).toBeVisible();
  await expect(preview).toContainText("振听");
  await expect(preview.locator("[aria-label='5s']")).toBeVisible();
  await expect(preview.locator("[aria-label='8s']")).toBeVisible();
  await expect(preview).toContainText("剩 1");

  // Also verify seven pairs (chiitoitsu) wait calculation
  table.players![0].hand = ["1m", "1m", "2m", "2m", "3m", "3m", "4p", "4p", "5p", "5p", "6s", "6s", "9p"];
  table.players![0].drawn = "E";
  table.players![0].river = [];
  table.revision++;
  table.view_version++;
  await expect(preview).toHaveCount(0);
  await expect(cutE).toHaveClass(/tenpai-candidate/);
  await page.locator(".table-center").hover();
  await cutE.hover();
  await expect(preview).not.toContainText("振听");
  await expect(preview.locator("[aria-label='9p']")).toBeVisible();
  await expect(preview).toContainText("剩 3");

  await page.getByRole("button", { name: "牌桌设置" }).click();
  await page.getByRole("group", { name: "听牌与待牌提示" }).getByRole("button", { name: "关闭" }).click();
  await expect(cutE).not.toHaveClass(/tenpai-candidate/);
  await expect(preview).toHaveCount(0);
});

test("quick auto-toggles respect no-call, auto-win and auto-tsumogiri safely", async ({ page }) => {
  const table = snapshot([
    { id: "pon", kind: "A_PON", args: ["SHIMOCHA", "TILE_5p", "TILE_5p", "TILE_5pr"] },
    pass,
  ]);
  table.response_window = true;
  table.response_trigger = { source: 1, tile: "5p", kind: "discard" };
  const { actions } = await openFixture(page, table);
  await page.getByRole("button", { name: "不鸣", exact: true }).click();
  await expect.poll(() => actions).toEqual(["pass"]);

  // Auto-win overrides no-call when Ron is available
  table.candidates = [
    { id: "ron", kind: "A_RON", args: ["SHIMOCHA", "TILE_5p"] },
    pass,
  ];
  table.revision++;
  table.view_version++;
  await expect(page.getByRole("button", { name: "荣和下家的 5p" })).toBeVisible();
  expect(actions).toEqual(["pass"]);
  await page.getByRole("button", { name: "自动和牌", exact: true }).click();
  await expect.poll(() => actions).toEqual(["pass", "ron"]);

  // Auto-tsumogiri submits TSUMOGIRI when no win/riichi/kan exists
  table.response_window = false;
  table.response_trigger = null;
  table.candidates = [
    { id: "tedashi", kind: "A_DISCARD", args: ["TILE_5pr", "TEDASHI"] },
    { id: "tsumo-cut", kind: "A_DISCARD", args: ["TILE_9s", "TSUMOGIRI"] },
  ];
  table.revision++;
  table.view_version++;
  await expect(page.getByRole("button", { name: "打出 9s", exact: true })).toBeEnabled();
  await page.getByRole("button", { name: "自动摸切", exact: true }).click();
  await expect.poll(() => actions).toEqual(["pass", "ron", "tsumo-cut"]);
});

test("two-tab help drawer switches between shortcuts and table info", async ({ page }) => {
  const table = snapshot();
  table.temperature = 0.7;
  table.top_p = 0.9;
  table.timings = { load_seconds: 1.23, last_decision_seconds: 0.45, peak_rss_mib: 512 };
  await openFixture(page, table);
  await page.getByRole("button", { name: "操作说明" }).click();
  await expect(page.locator(".shortcut-grid")).toBeVisible();
  await page.getByRole("tab", { name: "牌桌与模型" }).click();
  await expect(page.locator(".table-info-list")).toContainText("T=0.7 · Top-P=0.9");
  await expect(page.locator(".table-info-list")).toContainText("512 MiB");
});

test("fullscreen targets documentElement so result modals stay inside fullscreen", async ({ page }) => {
  await page.addInitScript(() => {
    const state = window as unknown as { fsTarget?: Element | null };
    state.fsTarget = null;
    Element.prototype.requestFullscreen = function () {
      state.fsTarget = this;
      Object.defineProperty(document, "fullscreenElement", { configurable: true, value: this });
      document.dispatchEvent(new Event("fullscreenchange"));
      return Promise.resolve();
    };
  });
  const table = snapshot([]);
  await openFixture(page, table);
  await page.getByRole("button", { name: "全屏显示" }).click();
  const isDocRoot = await page.evaluate(() => (window as unknown as { fsTarget?: Element | null }).fsTarget === document.documentElement);
  expect(isDocRoot).toBe(true);
  table.state = "round_result";
  table.result = {
    round_id: 0, revision: 1, kind: "draw", reason: "EXHAUSTIVE", winners: [],
    score_delta: [0, 0, 0, 0], scores: [25000, 25000, 25000, 25000], kyotaku: 0, game_over: false,
  };
  table.view_version++;
  await expect(page.locator(".result-modal")).toBeVisible();
  const modalInsideFullscreen = await page.evaluate(() =>
    Boolean(document.fullscreenElement?.contains(document.querySelector(".result-modal"))),
  );
  expect(modalInsideFullscreen).toBe(true);
});

test("avatars and controls leave both side hands and their open sets unobstructed", async ({ page }) => {
  const table = snapshot();
  for (const seat of [1, 3]) {
    const left = (seat + 3) % 4;
    table.players![seat].hand_count = 1;
    table.players![seat].melds = [
      { name: "MELD_PON", tiles: ["1m", "1m", "1m"], base_tile: "1m", from: 0 },
      { name: "MELD_CHI", tiles: ["2p", "3p", "4p"], base_tile: "2p", from: left },
      { name: "MELD_DAIMINKAN", tiles: ["E", "E", "E", "E"], base_tile: "E", from: 2 },
      { name: "MELD_PON", tiles: ["6s", "6s", "6s"], base_tile: "6s", from: 2 },
    ];
  }
  await openFixture(page, table);
  for (const spectator of [false, true]) {
    if (spectator) {
      table.spectator = true;
      table.candidates = [];
      table.view_version++;
      await expect(page.locator(".spectator-controls")).toBeVisible();
    }
    for (const [width, height] of [[1152, 648], [1280, 720], [1440, 900], [390, 844], [320, 690], [844, 390]]) {
      await page.setViewportSize({ width, height });
      const overlaps = await page.evaluate(async () => {
        await new Promise(requestAnimationFrame);
        const panels = [...document.querySelectorAll(
          ".compact-seat-score, .self-info, .quick-toggles, .spectator-controls, .table-hud, .table-tools, .table-controls",
        )];
        const collisions = [];
        for (const tile of document.querySelectorAll(".seat-1 .tile, .seat-3 .tile")) {
          const a = tile.getBoundingClientRect();
          for (const panel of panels) {
            const b = panel.getBoundingClientRect();
            if (a.left < b.right && a.right > b.left && a.top < b.bottom && a.bottom > b.top) {
              collisions.push([tile.closest(".opponent-seat")?.className, panel.className]);
            }
          }
        }
        return collisions;
      });
      expect(overlaps, `${width}×${height} spectator=${spectator}`).toEqual([]);
    }
  }
});

test("right-seat multiple melds stay clear of top-right table tools", async ({ page }) => {
  const table = snapshot([]);
  table.players![1].hand_count = 1;
  table.players![1].melds = [
    { name: "MELD_PON", tiles: ["1m", "1m", "1m"], base_tile: "1m", from: 0 },
    { name: "MELD_CHI", tiles: ["2p", "3p", "4p"], base_tile: "2p", from: 0 },
    { name: "MELD_PON", tiles: ["5s", "5s", "5sr"], base_tile: "5s", from: 2 },
    { name: "MELD_DAIMINKAN", tiles: ["E", "E", "E", "E"], base_tile: "E", from: 3 },
  ];
  await openFixture(page, table);
  for (const [width, height] of [[1280, 720], [1440, 900]] as const) {
    await page.setViewportSize({ width, height });
    const tools = (await page.locator(".table-tools").boundingBox())!;
    const melds = (await page.locator(".opponent-seat.seat-1 .melds").boundingBox())!;
    const felt = (await page.locator(".felt-table").boundingBox())!;
    const overlapsTools =
      melds.x < tools.x + tools.width &&
      melds.x + melds.width > tools.x &&
      melds.y < tools.y + tools.height &&
      melds.y + melds.height > tools.y;
    expect(overlapsTools, `${width}x${height}: seat-1 melds overlap top-right tools`).toBe(false);
    expect(melds.y, `${width}x${height}: seat-1 melds clipped at top`).toBeGreaterThanOrEqual(felt.y);
    expect(melds.y + melds.height, `${width}x${height}: seat-1 melds clipped at bottom`).toBeLessThanOrEqual(felt.y + felt.height);
  }
});

test("top-seat meld sideways tile aligns visually with source seat label", async ({ page }) => {
  const table = snapshot([]);
  table.players![2].hand_count = 4;
  table.players![2].melds = [
    { name: "MELD_PON", tiles: ["1p", "1p", "1p"], base_tile: "1p", from: 3 }, // from Left (上家) -> leftmost sideways
    { name: "MELD_PON", tiles: ["5m", "5m", "5m"], base_tile: "5m", from: 1 }, // from Right (下家) -> rightmost sideways
    { name: "MELD_PON", tiles: ["9s", "9s", "9s"], base_tile: "9s", from: 0 }, // from Bottom (你) -> middle sideways
  ];
  await openFixture(page, table);
  const melds = page.locator(".opponent-seat.seat-2 .meld");
  await expect(melds).toHaveCount(3);

  await expect(melds.nth(0).locator(".meld-source")).toHaveText("上家 · 碰");
  await expect(melds.nth(0).locator(".tile").nth(0)).toHaveClass(/sideways/);
  await expect(melds.nth(0).locator(".tile").nth(2)).not.toHaveClass(/sideways/);

  await expect(melds.nth(1).locator(".meld-source")).toHaveText("下家 · 碰");
  await expect(melds.nth(1).locator(".tile").nth(2)).toHaveClass(/sideways/);
  await expect(melds.nth(1).locator(".tile").nth(0)).not.toHaveClass(/sideways/);

  await expect(melds.nth(2).locator(".meld-source")).toHaveText("你 · 碰");
  await expect(melds.nth(2).locator(".tile").nth(1)).toHaveClass(/sideways/);

  for (const width of [1440, 1024, 900, 768, 390, 320]) {
    await page.setViewportSize({ width, height: 900 });
    const row = (await page.locator(".opponent-seat.seat-2 .melds").boundingBox())!;
    const hud = (await page.locator(".table-hud").boundingBox())!;
    expect(row.x >= hud.x + hud.width || row.y >= hud.y + hud.height, `melds under HUD at ${width}px`).toBeTruthy();
    expect(row.x).toBeGreaterThanOrEqual(0);
    expect(row.x + row.width).toBeLessThanOrEqual(width);
  }
});

test("burst AI discards pace step-by-step with tsumogiri/tedashi cues and respect instant pace", async ({ page }) => {
  const table = snapshot();
  table.players![1].river = [];
  table.players![2].river = [];
  table.players![3].river = [];
  const start = Date.now();
  await page.clock.install({ time: start });
  await page.clock.pauseAt(start + 60_000);
  const pollMs = 500, stepMs = 1050;
  // The first table snapshot also needs the polling clock to advance.
  await Promise.all([
    openFixture(page, table),
    expect.poll(async () => {
      if (await page.locator(".self-hand").isVisible()) return true;
      await page.clock.fastForward(pollMs);
      return false;
    }).toBe(true),
  ]);

  // Simulate all three AIs discarding in a single backend snapshot burst
  table.players![1].river.push({ tile: "4p", tsumogiri: false, riichi: false, called: false, seq: 1 });
  table.players![2].river.push({ tile: "E", tsumogiri: true, riichi: false, called: false, seq: 2 });
  table.players![3].river.push({ tile: "9m", tsumogiri: true, riichi: false, called: false, seq: 3 });
  table.live_remaining = 61;
  table.revision = 2;
  table.view_version++;
  await page.clock.fastForward(pollMs);

  // Step 1 (seat 1 tedashi) reveals first while seat 3 is still queued
  await expect(page.locator(".river-1 > span")).toHaveCount(1);
  await expect(page.locator(".seat-1 .separated-draw.closing-gap")).toHaveCount(1);
  await expect(page.locator(".discard-type-badge")).toHaveCount(0);
  await expect(page.locator(".opponent-seat.seat-1 .opponent-hand-slot.is-tedashi-out")).toHaveCount(1);
  await expect(page.locator(".river-3 > span")).toHaveCount(0);

  // Polling the same turn again must not flush the queue.
  table.view_version++;
  const [repeat] = await Promise.all([
    page.waitForResponse("**/api/table?*"),
    page.clock.fastForward(pollMs),
  ]);
  expect((await repeat.json()).view_version).toBe(table.view_version);
  // Check both sides of the original deadline, even after the repeated poll.
  await page.clock.runFor(stepMs - pollMs - 1);
  await expect(page.locator(".river-2 > span")).toHaveCount(0);
  await expect(page.locator(".self-hand button:enabled")).toHaveCount(0);
  // Only the separated tile moves for a draw discard.
  await page.clock.runFor(1);
  await expect(page.locator(".river-2 > span")).toHaveCount(1);
  await expect(page.locator(".seat-2 .separated-draw.is-tsumogiri-out")).toHaveCount(1);
  await expect(page.locator(".seat-2 .closing-gap")).toHaveCount(0);
  await expect(page.locator(".river-3 > span")).toHaveCount(0);
  await page.clock.fastForward(stepMs);
  await expect(page.locator(".river-3 > span")).toHaveCount(1);
  await expect(page.locator(".remaining strong")).toHaveText("61");

  await expect(page.locator(".self-hand button:enabled")).toHaveCount(0);
  await page.clock.fastForward(stepMs);
  await expect(page.locator(".self-hand button:enabled")).toHaveCount(1);
  await expect(page.locator(".river .tsumogiri, .river [data-discard], .river .arriving")).toHaveCount(0);
  // Switch AI discard pace to Instant in Table settings; next burst reveals all seats immediately
  await page.getByRole("button", { name: "牌桌设置" }).click();
  await page.getByRole("group", { name: "AI 出牌节奏" }).getByRole("button", { name: "极速" }).click();
  table.players![1].river.push({ tile: "5p", tsumogiri: true, riichi: false, called: false, seq: 4 });
  table.players![2].river.push({ tile: "S", tsumogiri: false, riichi: false, called: false, seq: 5 });
  table.players![3].river.push({ tile: "8m", tsumogiri: true, riichi: false, called: false, seq: 6 });
  table.revision = 3;
  table.view_version++;
  await page.clock.fastForward(pollMs);
  for (const seat of [1, 2, 3]) await expect(page.locator(`.river-${seat} > span`)).toHaveCount(2);
  await expect(page.locator(".river .arriving")).toHaveCount(0);
});

test("music switches between the lobby and table without leaving a second track playing", async ({ page }) => {
  await page.addInitScript(() => {
    // Silence effects so a click or round-start cue cannot count as music.
    localStorage.setItem("riichilm.volume", "0");
    const taps: AnalyserNode[] = [];
    AudioNode.prototype.connect = new Proxy(AudioNode.prototype.connect, {
      apply(connect, node: AudioNode, args) {
        if (args[0] === node.context.destination) {
          const tap = node.context.createAnalyser();
          Reflect.apply(connect, node, [tap]);
          taps.push(tap);
        }
        return Reflect.apply(connect, node, args);
      },
    });
    Object.assign(window, {
      audibleOutputs: () => taps.flatMap((tap, index) => {
        const samples = new Float32Array(tap.fftSize);
        tap.getFloatTimeDomainData(samples);
        return samples.some((v) => Math.abs(v) > 0.001) ? [index] : [];
      }),
    });
  });
  const audible = () => page.evaluate(() => (window as unknown as { audibleOutputs(): number[] }).audibleOutputs());
  await openFixture(page, snapshot());
  await page.reload();
  await expect(page.locator(".start-button")).toBeEnabled();
  expect(await audible()).toEqual([]);
  await page.locator(".sound-toggle").click();
  await expect.poll(audible).toHaveLength(1);
  const lobby = await audible();
  await page.locator(".start-button").click();
  await expect(page.locator(".self-hand")).toBeVisible();
  await expect(page.locator(".table-music")).toHaveCount(0);
  await expect(page.getByText("月映川", { exact: true })).toHaveCount(0);
  await expect.poll(async () => (await audible()).filter((id) => !lobby.includes(id))).toHaveLength(1);
  await expect.poll(audible).toHaveLength(1);
  const table = await audible();
  await page.getByRole("button", { name: "退出牌桌", exact: true }).click();
  await page.getByRole("dialog").getByRole("button", { name: "退出牌桌", exact: true }).click();
  await expect(page.locator(".start-button")).toBeEnabled();
  await expect.poll(async () => (await audible()).filter((id) => !table.includes(id))).toHaveLength(1);
  await expect.poll(audible).toHaveLength(1);
  await page.locator(".sound-toggle").click();
  await expect.poll(audible).toEqual([]);
});

test("music uses the launch gesture, follows spectator pause and stops when muted", async ({ page }) => {
  await page.addInitScript(() => {
    localStorage.setItem("riichilm.sound", "on");
    const state = window as unknown as { notes: number };
    state.notes = 0;
    const original = AudioBufferSourceNode.prototype.start;
    AudioBufferSourceNode.prototype.start = function (...args: Parameters<typeof original>) {
      if ((this.buffer?.duration ?? 0) >= 1) state.notes++;
      return original.apply(this, args);
    };
  });
  const table = snapshot([]);
  table.spectator = true;
  const notes = () => page.evaluate(() => (window as unknown as { notes: number }).notes);
  await openFixture(page, table);
  await expect.poll(notes).toBeGreaterThan(0);
  await page.getByRole("button", { name: "音量设置" }).click();
  await page.getByRole("slider", { name: "音乐音量" }).fill("0.45");
  await expect(page.getByRole("slider", { name: "音效音量" })).toHaveValue("0.35");
  await page.keyboard.press("Escape");
  await expect(page.locator(".sound-popover")).toHaveCount(0);
  table.paused = true;
  table.view_version++;
  await expect(page.getByRole("button", { name: "继续播放" })).toBeVisible();
  const paused = await notes();
  await page.waitForTimeout(3400); // More than one bar.
  expect(await notes()).toBe(paused);
  table.paused = false;
  table.view_version++;
  await expect.poll(notes).toBeGreaterThan(paused);
  await page.getByRole("button", { name: "音量设置" }).click();
  await expect(page.locator(".sound-popover")).not.toContainText("月映川");
  await page.getByRole("button", { name: "关闭音乐", exact: true }).click();
  const muted = await notes();
  await page.waitForTimeout(3400);
  expect(await notes()).toBe(muted);
  await expect(page.locator(".sound-toggle")).toHaveAttribute("aria-pressed", "true");
  await page.reload();
  await page.getByRole("button", { name: "音量设置" }).click();
  await expect(page.locator(".track-toggle")).toHaveAttribute("aria-pressed", "false");
  await expect(page.getByRole("slider", { name: "音乐音量" })).toHaveValue("0.45");
});

test("table perspective converges toward the far seat and keeps the player's hand readable", async ({ page }) => {
  await page.setViewportSize({ width: 1440, height: 900 });
  const { actions } = await openFixture(page, snapshot());
  const near = (await page.locator(".river-0 .tile").first().boundingBox())!;
  const far = (await page.locator(".river-2 .tile").first().boundingBox())!;
  expect(near.width).toBeGreaterThan(far.width);
  for (const seat of [1, 3]) {
    const offsets = await page.locator(`.seat-${seat} .opponent-hand .tile.back`).evaluateAll(tiles =>
      tiles.map(tile => tile.getBoundingClientRect())
        .sort((a, b) => a.top - b.top)
        .map(box => Math.abs(box.left + box.width / 2 - innerWidth / 2)),
    );
    expect(offsets[0], `seat ${seat} converges toward the far end`).toBeLessThan(offsets.at(-1)!);
  }
  const red = page.getByRole("button", { name: "打出 5pr", exact: true });
  const face = (await red.locator(".tile-face").boundingBox())!;
  expect(face.height).toBeGreaterThan(face.width);
  await red.click();
  await expect.poll(() => actions).toEqual(["discard"]);
});

test("large hands stay on one line and four full rivers fit around the scores", async ({ page }) => {
  const table = snapshot();
  for (const player of table.players!) {
    player.river = Array.from({ length: 24 }, (_, i) => ({
      tile: "4p", tsumogiri: false, riichi: i === 8, called: false,
    }));
  }
  await openFixture(page, table);
  for (const [width, height, minHand, minRiver] of [[1440, 900, 70, 32], [1280, 720, 56, 24], [390, 844, 24, 16]]) {
    await page.setViewportSize({ width, height });
    const hand = page.locator(".self-hand .tile");
    const first = (await hand.first().boundingBox())!;
    const drawn = (await hand.last().boundingBox())!;
    expect(first.width).toBeGreaterThanOrEqual(minHand);
    expect(first.x).toBeGreaterThanOrEqual(0);
    expect(drawn.x + drawn.width).toBeLessThanOrEqual(width);
    expect(first.y).toBeCloseTo(drawn.y, 0);
    const river = (await page.locator(".river-0 .tile").first().boundingBox())!;
    expect(river.width).toBeGreaterThanOrEqual(minRiver);
    for (const pile of await page.locator(".river").all()) {
      const box = (await pile.boundingBox())!;
      for (const control of await page.locator(".table-center, .self-hand, .seat-2, .compact-seat-score, .table-controls").all()) {
        const r = (await control.boundingBox())!;
        expect(r.x + r.width <= box.x || box.x + box.width <= r.x || r.y + r.height <= box.y || box.y + box.height <= r.y,
          `${width}: ${await control.getAttribute("class")} covers ${await pile.getAttribute("class")}`).toBeTruthy();
      }
    }
  }
});

test("hovering a locked hand tracks visible tiles through AI thinking and queued discards", async ({ page }) => {
  const start = Date.now();
  await page.clock.install({ time: start });
  const pollMs = 500, stepMs = 1050;
  const table = snapshot([]);
  table.busy = true;
  table.active_seats = [2];
  table.thinking = 2;
  table.window = null;
  for (const p of table.players!) p.river = [];
  table.players![0].drawn = null;
  table.players![1].river.push({ tile: "5p", tsumogiri: true, riichi: false, called: false, seq: 1 });
  const { actions } = await openFixture(page, table);
  await page.clock.pauseAt(start + 60_000);
  const red = page.getByRole("button", { name: "打出 5pr", exact: true });
  await expect(red).toBeDisabled();
  await red.hover();
  await expect(page.locator(".river .matching-tile")).toHaveCount(1);
  await expect(page.locator(".seen-pill")).toContainText("2/4");
  await page.mouse.down();
  await page.mouse.up();

  table.players![2].river.push({ tile: "E", tsumogiri: false, riichi: false, called: false, seq: 2 });
  table.players![3].river.push({ tile: "5p", tsumogiri: true, riichi: false, called: false, seq: 3 });
  table.players![0].drawn = "5p";
  table.busy = false;
  table.thinking = null;
  table.active_seats = [0];
  table.window = { window_id: 2 };
  table.candidates = [discard];
  table.revision++;
  table.view_version++;

  await page.clock.fastForward(pollMs);
  await expect(page.locator(".river-2 .tile")).toHaveCount(1);
  await expect(red).toBeDisabled();
  await expect(page.locator(".seen-pill")).toContainText("2/4");
  await page.locator(".table-mode").hover();
  await expect(page.locator(".matching-tile")).toHaveCount(0);
  await red.hover();
  await page.clock.fastForward(stepMs);
  await expect(page.locator(".river-3 .matching-tile")).toHaveCount(1);
  await expect(page.locator(".seen-pill")).toContainText("3/4");
  // A press that began during playback must not discard when the turn unlocks.
  await expect(red).toBeDisabled();
  await page.mouse.down();
  await page.clock.fastForward(stepMs);
  await expect(red).toBeEnabled();
  await page.mouse.up();
  expect(actions).toEqual([]);
});

test("the enlarged wait panel fits all thirteen orphans on desktop and mobile", async ({ page }) => {
  const table = snapshot([{ id: "cut", kind: "A_DISCARD", args: ["TILE_2p", "TSUMOGIRI"] }]);
  table.players![0].hand = ["1m", "9m", "1p", "9p", "1s", "9s", "E", "S", "W", "N", "P", "F", "C"];
  table.players![0].drawn = "2p";
  await openFixture(page, table);
  for (const [width, height, minSize] of [[1440, 900, 40], [1024, 768, 35], [390, 844, 30]]) {
    await page.setViewportSize({ width, height });
    await page.locator(".drawn-tile button").hover();
    await expect(page.locator(".self-hand .tile").first()).toBeInViewport({ ratio: 1 });
    const waits = page.locator(".wait-item .tile");
    await expect(waits).toHaveCount(13);
    await expect(page.locator(".wait-preview")).toBeInViewport({ ratio: 1 });
    await expect.poll(async () => (await waits.first().boundingBox())!.width).toBeGreaterThanOrEqual(minSize);
    const panel = (await page.locator(".wait-preview").boundingBox())!;
    expect(panel.y + panel.height).toBeLessThan((await page.locator(".table-controls").boundingBox())!.y);
  }
});

test("a terminal snapshot drains queued and new discards before showing who dealt in", async ({ page }) => {
  const nodes = await observeSound(page);
  const table = snapshot([]);
  table.players!.forEach(p => { p.river = []; p.drawn = null; });
  await openFixture(page, table);
  await page.getByRole("button", { name: "开启音效", exact: true }).click();
  await expect.poll(nodes).toBe(2);
  const discard = (seat: number, tile: string, seq: number) =>
    table.players![seat].river.push({ tile, seq, tsumogiri: true, riichi: false, called: false });
  discard(1, "1s", 1);
  discard(3, "2s", 2);
  table.view_version++;
  await expect(page.locator(".river-1 .arriving")).toHaveCount(1);

  discard(2, "E", 3);
  table.state = "finished";
  table.result = {
    round_id: 0, revision: 3, kind: "win", reason: null,
    winners: [{ actor: 3, target: 2, tsumo: false, hand: ["1m", "2m", "3m", "4m", "5m", "6m", "2p", "3p", "4p", "3s", "4s", "5s", "E"],
      winning_tile: "E", melds: [], ura_indicators: [], han: 2, fu: 40, yakuman_units: 0,
      yaku: ["Y_RIICHI", "Y_IPPATSU"], dora: 0, aka: 0, ura: 0 }],
    score_delta: [0, 0, -2600, 2600], scores: [25000, 25000, 22400, 27600], kyotaku: 0, game_over: true,
  };
  table.players!.forEach(p => { p.score = table.result!.scores[p.seat]; });
  table.view_version++;
  await expect(page.locator(".river-3 .arriving")).toHaveCount(1);
  await expect(page.locator(".river-2 .tile")).toHaveCount(0);
  await expect(page.locator(".center-edge.pos-2 .center-points")).toHaveText("25,000");
  table.view_version++;
  await expect(page.locator(".river-2 .arriving [aria-label=E]")).toBeVisible();
  await expect(page.locator(".round-announcement, .result-modal")).toHaveCount(0);
  await expect.poll(nodes).toBe(8); // Three tile sounds, no result yet.
  const call = page.locator(".round-announcement.ron");
  await expect(call).toContainText("上家荣和对家放铳");
  await expect(page.locator(".river-2 .response-tile [aria-label=E]")).toBeVisible();
  await expect(page.locator(".result-modal")).toHaveCount(0);
  await expect.poll(nodes).toBe(12); // Ron.
  const total = page.locator(".score-results strong").last();
  await expect(total).toHaveText("25,000");
  await expect.poll(nodes, { intervals: [30, 50, 80] }).toBe(14); // Two yaku.
  await expect(total).toHaveText("27,600");
  await expect.poll(nodes).toBe(20); // Score roll and landing.
  await expect(page.locator(".score-results .negative")).toHaveText("-2,600");
  await page.getByRole("button", { name: "查看牌桌" }).click();
  await page.getByRole("button", { name: "查看结算" }).click();
  await expect(page.locator(".result-modal")).toHaveAttribute("data-animate", "false");
  await expect(total).toHaveText("27,600");
  expect(await nodes()).toBe(20);
});

test("an opponent's winning draw appears at their hand, then the result scales even four kans", async ({ page }) => {
  const table = snapshot([]);
  table.players![0].drawn = null;
  table.players![2].melds = ["1m", "9p", "P", "F"].map(tile =>
    ({ name: "MELD_ANKAN", tiles: Array(4).fill(tile), base_tile: tile }));
  table.players![2].hand_count = 1;
  await openFixture(page, table);
  table.state = "round_result";
  table.result = {
    round_id: 0, revision: 3, kind: "win", reason: null,
    winners: [{ actor: 2, target: 2, tsumo: true, hand: ["E"], winning_tile: "E", melds: table.players![2].melds,
      ura_indicators: [], han: null, fu: null, yakuman_units: 1, yaku: ["Y_SUUKANTSU"], dora: 0, aka: 0, ura: 0 }],
    score_delta: [-16000, -8000, 32000, -8000], scores: [9000, 17000, 57000, 17000], kyotaku: 0, game_over: false,
  };
  table.view_version++;
  await expect(page.locator(".round-announcement.tsumo")).toContainText("对家自摸");
  await expect(page.locator(".seat-2 .tsumo-draw [aria-label=E]")).toBeVisible();
  await page.locator(".round-announcement").click();
  const hand = page.locator(".winner-hand");
  await expect(hand.locator(".tile")).toHaveCount(18);
  for (const width of [1440, 1024, 740, 390, 320]) {
    await page.setViewportSize({ width, height: 844 });
    await expect.poll(() => hand.evaluate(row => {
      const tiles = [...row.querySelectorAll(".tile")].map(t => t.getBoundingClientRect());
      return row.scrollWidth <= row.clientWidth + 1 && tiles.every(t => Math.abs(t.y - tiles[0].y) < 1);
    })).toBe(true);
  }
});

for (const motion of ["standard", "reduced", "no WebGL"] as const) {
  test(`winning tiles stay public after skipping the ${motion} reveal`, async ({ page }) => {
    if (motion === "reduced") await page.emulateMedia({ reducedMotion: "reduce" });
    if (motion === "no WebGL") {
      await page.addInitScript(() => {
        HTMLCanvasElement.prototype.getContext = new Proxy(HTMLCanvasElement.prototype.getContext, {
          apply: (target, canvas, args) => args[0] === "webgl2" ? null : Reflect.apply(target, canvas, args),
        });
      });
    }
    const table = snapshot([]);
    table.players!.forEach(p => { p.river = []; p.drawn = null; });
    await openFixture(page, table);
    const hasWebGL = await page.evaluate(() => !!document.createElement("canvas").getContext("webgl2"));
    table.state = "round_result";
    table.result = {
      round_id: 0, revision: 3, kind: "win", reason: null,
      winners: [{ actor: 2, target: 2, tsumo: true,
        hand: ["1m", "2m", "3m", "3p", "4p", "5p", "6s", "7s", "8s", "E", "E", "E", "5p"],
        winning_tile: "5p", melds: [], ura_indicators: [], han: 1, fu: 40, yakuman_units: 0,
        yaku: ["Y_MENZEN_TSUMO"], dora: 0, aka: 0, ura: 0 }],
      score_delta: [-700, -400, 1500, -400], scores: [24300, 24600, 26500, 24600], kyotaku: 0, game_over: false,
    };
    table.view_version++;
    await expect(page.locator(".round-announcement.tsumo")).toBeVisible();
    const canvas = page.locator(".table-effects");
    if (motion === "reduced") await expect(canvas).toHaveCount(0);
    else if (!hasWebGL) await expect(canvas).toHaveAttribute("hidden", "");
    else await expect(canvas).toHaveAttribute("data-active", "true");
    await page.keyboard.press("Escape");
    await page.getByRole("button", { name: "查看牌桌" }).click();
    await expect(page.locator(".table-effects, [data-revealing]")).toHaveCount(0);
    await expect(page.locator(".seat-1 .back, .seat-3 .back")).toHaveCount(26);
    await page.locator(".seat-2 .tsumo-draw .tile").hover();
    await expect(page.locator(".seen-pill")).toContainText("4/4");
    await expect(page.locator(".seat-2 .matching-tile")).toHaveCount(3);
  });
}

test("only tenpai seats reveal on an exhaustive draw, including an all-zero settlement", async ({ page }) => {
  const table = snapshot([]);
  const hand = ["1m", "2m", "3m", "4m", "5mr", "6m", "2p", "3p", "4p", "6s", "7s", "E", "E"];
  table.players![0].hand = hand;
  table.players![0].drawn = null;
  await openFixture(page, table);
  table.state = "finished";
  table.result = {
    round_id: 0, revision: 1, kind: "exhaustive", reason: "exhaustive_draw", winners: [],
    tenpai: [0, 1].map(seat => ({ seat, hand, waits: ["5s", "8s"] })),
    score_delta: [1500, 1500, -1500, -1500], scores: [26500, 26500, 23500, 23500], kyotaku: 0, game_over: true,
  };
  table.view_version++;
  await expect(page.locator(".round-announcement.draw")).toContainText("荒牌流局");
  await expect(page.locator(".announcement-waits [aria-label='5s']")).toHaveCount(2);
  await expect(page.locator(".seat-1 .revealed-hand .tile-face")).toHaveCount(13);
  await expect(page.locator(".seat-2 .opponent-hand .back, .seat-3 .opponent-hand .back")).toHaveCount(26);
  await expect(page.locator(".self-hand")).toHaveAttribute("data-tenpai", "true");
  await expect(page.locator(".tenpai-result")).toHaveCount(2);
  await expect(page.locator(".tenpai-result").last().locator(".result-waits [aria-label='8s']")).toBeVisible();
  await page.getByRole("button", { name: "查看牌桌" }).click();
  await page.locator(".seat-1 .revealed-hand [aria-label='5mr']").hover();
  await expect(page.locator(".seen-pill")).toContainText("2/4");
  await expect(page.locator(".self-hand .matching-tile")).toHaveCount(1);

  await page.emulateMedia({ reducedMotion: "reduce" });
  table.result.tenpai = [];
  table.result.score_delta = [0, 0, 0, 0];
  table.result.scores = [25000, 25000, 25000, 25000];
  table.round_id++;
  table.view_version++;
  await expect(page.locator(".result-modal")).toContainText("无人听牌");
  await expect(page.locator(".result-modal")).toHaveAttribute("data-animate", "false");
  await expect(page.locator(".revealed-hand, .round-announcement, .tenpai-result")).toHaveCount(0);
});

test("a failed review close keeps the error and retry action inside the results dialog", async ({ page }) => {
  const table = snapshot([]);
  table.state = "finished";
  table.result = { round_id: 0, revision: 1, kind: "exhaustive", reason: "exhaustive_draw", winners: [],
    tenpai: [], score_delta: [0, 0, 0, 0], scores: [25000, 25000, 25000, 25000], kyotaku: 0, game_over: true };
  await openFixture(page, table);
  const record = '{"type":"start_game","id":0}\n{"type":"end_game"}';
  await page.route("**/api/table/mjai?*", route => route.fulfill({ json: { mjai_jsonl: record, mode: "single", finished: true } }));
  let attempts = 0;
  await page.route("**/api/table/close", route => ++attempts === 1
    ? route.fulfill({ status: 503, json: { error: "close failed" } })
    : route.fulfill({ json: { status: "closed" } }));
  const results = page.getByRole("dialog");
  const review = results.getByRole("button", { name: "一键复盘" });
  await review.click();
  await expect(results.getByRole("alert")).toContainText("close failed");
  await expect(results.getByRole("alert")).toBeInViewport();
  await expect(review).toBeEnabled();
  await review.click();
  await expect(page.locator("#review-mjai-textarea")).toHaveValue(record);
  expect(attempts).toBe(2);
});

test("a rejected automatic discard waits for a manual retry in the same window", async ({ page }) => {
  const table = snapshot([discard, { id: "draw", kind: "A_DISCARD", args: ["TILE_9s", "TSUMOGIRI"] }]);
  const { actions, failNext } = await openFixture(page, table);
  failNext();
  await page.getByRole("button", { name: "自动摸切", exact: true }).click();
  await expect(page.getByRole("alert")).toContainText("请重试");
  const tile = page.getByRole("button", { name: "打出 9s", exact: true });
  await expect(tile).toBeEnabled();
  table.live_remaining--;
  table.view_version++;
  await expect(page.locator(".remaining strong")).toHaveText("39");
  expect(actions).toEqual(["draw"]);
  await tile.click();
  await expect.poll(() => actions).toEqual(["draw", "draw"]);
});

test("auto-pass stays paused on worker rejection and resumes in a new decision window", async ({ page }) => {
  const table = snapshot([pass, { id: "pon", kind: "A_PON", args: ["SHIMOCHA", "TILE_5p", "TILE_5p", "TILE_5pr"] }]);
  table.response_window = true;
  table.response_trigger = { source: 1, tile: "5p", kind: "discard" };
  const { actions } = await openFixture(page, table);
  await page.getByRole("button", { name: "不鸣", exact: true }).click();
  await expect.poll(() => actions).toEqual(["pass"]);
  table.command_error = "动作未执行，请重试";
  table.view_version++;
  await expect(page.getByRole("button", { name: "跳过", exact: true })).toBeEnabled();
  await expect(page.getByRole("alert")).toContainText("动作未执行");
  expect(actions).toEqual(["pass"]);
  table.command_error = null;
  table.window = { window_id: 2 };
  table.view_version++;
  await expect.poll(() => actions).toEqual(["pass", "pass"]);
});

test("switching riichi mode resets double-click confirmation on the same tile", async ({ page }) => {
  await page.addInitScript(() => localStorage.setItem("riichilm.discardMode", "double"));
  const { actions } = await openFixture(page, snapshot([discard, {
    id: "riichi", kind: "A_RIICHI_DISCARD", args: discard.args,
  }]));
  const tile = page.getByRole("button", { name: "打出 5pr", exact: true });
  await tile.click();
  await expect(tile).toHaveClass(/selected/);
  await page.keyboard.press("r");
  await expect(tile).not.toHaveClass(/selected/);
  await tile.click();
  await expect(tile).toHaveClass(/selected/);
  await page.getByRole("button", { name: "取消立直", exact: true }).click();
  await expect(tile).not.toHaveClass(/selected/);
  expect(actions).toEqual([]);
  await page.getByRole("button", { name: "立直", exact: true }).click();
  await tile.click();
  await expect(tile).toHaveClass(/selected/);
  await tile.click();
  await expect.poll(() => actions).toEqual(["riichi"]);
});

test("Escape and window blur cancel a lifted tile before release", async ({ page }) => {
  const { actions } = await openFixture(page, snapshot());
  const tile = page.getByRole("button", { name: "打出 5pr", exact: true });
  for (const cancel of ["escape", "blur"]) {
    await tile.hover();
    const box = (await tile.boundingBox())!;
    await page.mouse.down();
    await page.mouse.move(box.x + box.width / 2, box.y - 40);
    await expect(tile).toHaveClass(/dragging/);
    if (cancel === "escape") await page.keyboard.press("Escape");
    else await page.evaluate(() => window.dispatchEvent(new Event("blur")));
    await expect(tile).not.toHaveClass(/dragging/);
    await page.mouse.up();
    await tile.dispatchEvent("click", { detail: 1 });
    await expect(tile).toBeEnabled();
    expect(actions).toEqual([]);
  }
  await tile.click();
  await expect.poll(() => actions).toEqual(["discard"]);
});

test("the sideways meld tile is the exact discard, including red fives and upgraded pons", async ({ page }) => {
  const table = snapshot();
  const [self, right, top, left] = table.players!;
  self.hand = self.hand!.slice(0, 10);
  for (const player of table.players!) player.hand_count = 10;
  self.melds = [{ name: "MELD_PON", tiles: ["5mr", "5m", "5m"], base_tile: "5m", from: 2, called_tile: "5mr" }];
  right.melds = [{ name: "MELD_KAKAN", tiles: ["5p", "5p", "5pr", "5p"], base_tile: "5p", from: 3, called_tile: "5p" }];
  top.melds = [{ name: "MELD_DAIMINKAN", tiles: ["5sr", "5s", "5s", "5s"], base_tile: "5s", from: 0, called_tile: "5sr" }];
  left.melds = [{ name: "MELD_CHI", tiles: ["6m", "7m", "8m"], base_tile: "6m", from: 2, called_tile: "7m" }];
  await openFixture(page, table);
  const meld = (seat: string) => page.locator(seat + " .meld .tile").evaluateAll(tiles =>
    tiles.map(tile => [tile.getAttribute("aria-label"), tile.classList.contains("sideways")]),
  );
  expect(await meld(".self-melds")).toEqual([["5m", false], ["5mr", true], ["5m", false]]);
  expect(await meld(".seat-1")).toEqual([["5p", false], ["5pr", false], ["5p", true], ["5p", false]]);
  expect(await meld(".seat-2")).toEqual([["5s", false], ["5sr", true], ["5s", false], ["5s", false]]);
  expect(await meld(".seat-3")).toEqual([["7m", true], ["6m", false], ["8m", false]]);
});

test("instant playback marks the latest public discard across seats and never a predecessor after a call", async ({ page }) => {
  await page.addInitScript(() => localStorage.setItem("riichilm.aiPace", "instant"));
  const table = snapshot();
  for (const player of table.players!) player.river = [];
  await openFixture(page, table);
  const add = (seat: number, seq: number, tile: string, called = false) =>
    table.players![seat].river.push({ tile, seq, called, tsumogiri: false, riichi: false });
  add(2, 1, "4m");
  add(3, 2, "9p");
  add(0, 3, "8m");
  table.view_version++;
  await expect(page.locator(".river-0 .last-discard .tile")).toHaveAttribute("aria-label", "8m");
  await expect(page.locator(".last-discard-marker")).toHaveCount(1);

  add(3, 4, "N");
  add(1, 5, "4s", true);
  table.view_version++;
  await expect(page.locator(".river-1 .called .tile")).toHaveAttribute("aria-label", "4s");
  await expect(page.locator(".last-discard-marker")).toHaveCount(0);
});

test("a called discard retains translucent sides and only live copies highlight from face to base", async ({ page }) => {
  await page.setViewportSize({ width: 1440, height: 900 });
  await page.emulateMedia({ reducedMotion: "reduce" });
  // Inspect actual rendered pixels without keeping the drawing buffer in normal games.
  await page.addInitScript(() => {
    HTMLCanvasElement.prototype.getContext = new Proxy(HTMLCanvasElement.prototype.getContext, {
      apply(target, canvas, args) {
        if (args[0] === "webgl2") args[1] = { ...args[1], preserveDrawingBuffer: true };
        return Reflect.apply(target, canvas, args);
      },
    });
  });
  const table = snapshot();
  const self = table.players![0];
  self.hand = self.hand!.slice(0, 10);
  self.melds = [{ name: "MELD_CHI", tiles: ["3p", "4p", "5p"], base_tile: "3p", from: 3, called_tile: "5p" }];
  await openFixture(page, table);
  await expect(page.locator(".river-0 .called")).toHaveCount(1);
  const canvas = page.locator(".table-tiles");
  await expect(page.locator(".table-tiles:is([hidden], [data-active])")).toHaveCount(1);
  if (await canvas.isHidden()) {
    await expect(page.locator(".river-0 .called .tile-depth")).toBeVisible();
    await expect(page.locator(".self-melds .tile-depth").first()).toBeVisible();
    return;
  }
  const samples = () => canvas.evaluate((layer: HTMLCanvasElement) => {
    const board = layer.getBoundingClientRect();
    const buffer = document.createElement("canvas");
    buffer.width = layer.width;
    buffer.height = layer.height;
    const ctx = buffer.getContext("2d")!;
    ctx.drawImage(layer, 0, 0);
    function sample(selector: string, offset: number) {
      const box = document.querySelector(selector)!.getBoundingClientRect();
      const x = (box.left + box.width / 2 - board.left) * layer.width / board.width;
      const y = (box.bottom + offset - board.top) * layer.height / board.height;
      const [r, g, b, a] = ctx.getImageData(x, y, 1, 1).data;
      return { cyan: g - r, blue: b - r, a };
    }
    return {
      face: sample(".river-0 .called .tile", -3),
      side: sample(".river-0 .called .tile", 4),
      base: sample(".river-0 .called .tile", 13),
      river: sample(".river-0 .tile", 4),
      meld: sample(".self-melds .tile.sideways", 3),
    };
  });
  const idle = await samples();
  expect(idle.face.a).toBeGreaterThan(60);
  expect(idle.face.a).toBeLessThan(200);
  expect(idle.side.a).toBe(idle.face.a);
  expect(idle.base.a).toBe(idle.face.a);
  expect(idle.base.blue).toBeGreaterThan(20);
  await page.locator(".self-hand .tile").first().hover();
  await expect.poll(async () => (await samples()).river.cyan).toBeGreaterThan(idle.river.cyan + 35);
  const lit = await samples();
  expect(lit.meld.cyan).toBeGreaterThan(idle.meld.cyan + 35);
  expect(lit.side).toEqual(idle.side);
});

test("a batched pon plays between the claimed discard and the caller's hand discard", async ({ page }) => {
  const start = Date.now();
  await page.clock.install({ time: start });
  const table = snapshot([]);
  const [self, , caller, source] = table.players!;
  for (const player of table.players!) player.river = [];
  self.drawn = null;
  table.busy = true;
  table.active_seats = [3];
  table.thinking = 3;
  table.window = null;
  await openFixture(page, table);
  await page.clock.pauseAt(start + 60_000);

  // All four events and the next human decision arrive in a single poll.
  source.river.push(
    { tile: "7p", seq: 1, called: true, riichi: false, tsumogiri: false },
    { tile: "9s", seq: 3, called: false, riichi: false, tsumogiri: true },
  );
  caller.melds.push({ name: "MELD_PON", tiles: ["7p", "7p", "7p"], base_tile: "7p", from: 3, called_tile: "7p" });
  caller.hand_count = 10;
  caller.river.push({ tile: "W", seq: 2, called: false, riichi: false, tsumogiri: false });
  self.drawn = "8p";
  table.busy = false;
  table.active_seats = [0];
  table.thinking = null;
  table.window = { window_id: 2 };
  table.candidates = [discard];
  table.revision++;
  table.view_version++;

  const advanceTo = (selector: string) => expect.poll(async () => {
    await page.clock.fastForward(200);
    return page.locator(selector).count();
  }, { intervals: [25], message: selector }).toBe(1);
  const unlocked = ".self-hand button:enabled";
  await advanceTo(".river-3 [aria-label='7p']");
  await expect(page.locator(".river-3 .called, .seat-2 .meld, .action-banner, .river-2 .tile")).toHaveCount(0);
  await expect(page.locator(".seat-2 .opponent-hand-slot")).toHaveCount(13);
  await expect(page.locator(unlocked)).toHaveCount(0);

  await advanceTo(".seat-2 .meld");
  await expect(page.locator(".action-banner.from-pos-2")).toContainText("碰");
  await expect(page.locator(".river-3 .called [aria-label='7p']")).toHaveCount(1);
  await expect(page.locator(".river-2 .tile, .seat-2 .separated-draw")).toHaveCount(0);
  await expect(page.locator(unlocked)).toHaveCount(0);

  await advanceTo(".river-2 [aria-label='W']");
  await expect(page.locator(".seat-2 .is-tedashi-out")).toHaveCount(1);
  await expect(page.locator(".seat-2 .separated-draw, .river-3 [aria-label='9s']")).toHaveCount(0);
  await expect(page.locator(unlocked)).toHaveCount(0);
  await advanceTo(".river-3 [aria-label='9s']");
  await expect(page.locator(".seat-3 .is-tsumogiri-out")).toHaveCount(1);
  await expect(page.locator(unlocked)).toHaveCount(0);
  await advanceTo(unlocked);
  await expect(page.locator(".self-hand .drawn-tile .tile")).toHaveAttribute("data-tile", "8p");
});

test("batched riichi auto-discards draw and land only on the viewer's turns", async ({ page }) => {
  const start = Date.now();
  await page.clock.install({ time: start });
  const table = snapshot([]);
  const players = table.players!;
  for (const player of players) player.river = [];
  players[0].drawn = null;
  players[0].riichi = true;
  players[0].score = 24000;
  players[0].river.push({ tile: "P", seq: 1, riichi: true, tsumogiri: false, called: false });
  table.kyotaku = 1;
  table.busy = true;
  table.window = null;
  table.thinking = 1;
  table.active_seats = [1];
  const { actions } = await openFixture(page, table);
  await page.clock.pauseAt(start + 60_000);

  // Both automatic discards are already public in the next snapshot.
  const burst = ["4p", "S", "N", "8p", "9s", "4m", "3p", "F"];
  burst.forEach((tile, i) => players[(i + 1) % 4].river.push({
    tile, seq: i + 2, riichi: false, tsumogiri: true, called: false,
  }));
  table.live_remaining -= burst.length;
  table.revision += burst.length;
  table.view_version++;
  await page.clock.fastForward(500);

  const draw = page.locator(".self-hand .drawn-tile .tile");
  const landed = page.locator(".river-0 > span:not(.arriving) .tile");
  const stepMs = 1050;
  for (const [round, tile] of ["8p", "F"].entries()) {
    for (const seat of [1, 2, 3]) {
      await expect(page.locator(`.river-${seat} .arriving`)).toHaveCount(1);
      await expect(page.locator(".river-0 > span")).toHaveCount(round + 1);
      await expect(draw).toHaveCount(0);
      await page.clock.fastForward(stepMs);
    }
    await expect(page.locator(".river-0 .arriving")).toHaveCount(1);
    await expect(draw).toHaveAttribute("data-tile", tile);
    await expect(landed).toHaveCount(round + 1);
    await expect(page.locator(".self-hand button:enabled")).toHaveCount(0);
    await page.clock.fastForward(stepMs);
    await expect(landed).toHaveCount(round + 2);
    await expect(landed.last()).toHaveAttribute("data-tile", tile);
    await expect(draw).toHaveCount(0);
  }
  expect(actions).toEqual([]);
});

test("the first playing snapshot deals before replaying three opening discards", async ({ page }) => {
  const start = Date.now();
  await page.clock.install({ time: start });
  await page.clock.pauseAt(start + 60_000);
  const table = snapshot();
  table.live_remaining = 66;
  table.players!.forEach((p, seat) => {
    p.dealer = seat === 1;
    p.wind = "NESW"[seat];
    p.river = seat ? [{ tile: ["", "E", "9m", "4s"][seat], seq: seat - 1,
      called: false, riichi: false, tsumogiri: false }] : [];
  });
  table.players![0].hand_count = 14;
  const advanceTo = (selector: string) => expect.poll(async () => {
    await page.clock.fastForward(200);
    return page.locator(selector).count();
  }, { intervals: [25], message: selector }).toBe(1);
  const opening = openFixture(page, table);
  await expect(page.locator(".illustrated-loading")).toBeVisible();
  await advanceTo(".self-hand");
  await opening;
  const earlyTurn = page.locator(".self-hand .drawn-tile, .self-hand button:enabled");
  await expect(page.locator(".river > span")).toHaveCount(0);
  await expect(earlyTurn).toHaveCount(0);
  for (const seat of [1, 2, 3]) {
    await advanceTo(`.river-${seat} .arriving`);
    await expect(page.locator(".river > span")).toHaveCount(seat);
    await expect(earlyTurn).toHaveCount(0);
  }
  await advanceTo(".self-hand button:enabled");
  await expect(page.locator(".self-hand .drawn-tile .tile")).toHaveAttribute("data-tile", "9s");
});
