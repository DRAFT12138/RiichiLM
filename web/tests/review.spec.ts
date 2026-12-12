import { expect, test, type Page, type Route } from "@playwright/test";

const SAMPLE_MJAI = [
  '{"type":"start_game","names":["0","1","2","3"],"id":0}',
  '{"type":"start_kyoku","bakaze":"E","kyoku":1,"honba":0,"kyotaku":0,"oya":0,"dora_marker":"5m","scores":[25000,25000,25000,25000],"tehais":[["1m","2m","3m","4m","5m","6m","7m","8m","9m","1p","2p","3p","E"],["?","?","?","?","?","?","?","?","?","?","?","?","?"],["?","?","?","?","?","?","?","?","?","?","?","?","?"],["?","?","?","?","?","?","?","?","?","?","?","?","?"]]}',
  '{"type":"end_game"}',
].join("\n");

const MOCK_REPORT = {
  schema: "riichilm.review.v1",
  mode: "hanchan",
  seats: [0, 1, 2, 3],
  total_rounds: 2,
  final_scores: [32000, 24000, 22000, 22000],
  final_ranks: [1, 2, 3, 4],
  overall_summary: {
    decisions_analyzed: 3,
    top1_agreement: 2 / 3,
    top3_agreement: 1,
    mean_nll: 0.42,
    mean_entropy: 0.85,
    key_decision_count: 2,
    mistake_count: 1,
    notable_count: 0,
  },
  seat_summaries: {
    "0": {
      seat: 0,
      decisions_analyzed: 2,
      top1_agreement: 0.5,
      top3_agreement: 1,
      mean_nll: 0.5,
      mean_entropy: 0.9,
      key_decision_count: 2,
      mistake_count: 1,
      notable_count: 0,
      final_score: 32000,
      final_rank: 1,
      wins: 1,
      deal_ins: 0,
      riichi_rounds: 1,
      meld_rounds: 0,
    },
    "1": {
      seat: 1,
      decisions_analyzed: 1,
      top1_agreement: 1,
      top3_agreement: 1,
      mean_nll: 0.2,
      mean_entropy: 0.7,
      key_decision_count: 0,
      mistake_count: 0,
      notable_count: 0,
      final_score: 24000,
      final_rank: 2,
      wins: 0,
      deal_ins: 0,
      riichi_rounds: 0,
      meld_rounds: 0,
    },
  },
  decisions: [
    {
      decision_index: 0,
      round_id: 0,
      round_label: "东1局",
      step_in_round: 1,
      viewer: 0,
      slot: 0,
      num_legal: 3,
      entropy: 1.02,
      normalized_entropy: 0.93,
      is_key_decision: true,
      key_reasons: ["high_entropy"],
      actual: {
        action: { kind: "discard", args: ["E", false] },
        label: "打 E",
        mjai_type: "dahai",
        rank: 2,
        prob: 0.08,
        logprob: -2.52,
        best_prob: 0.72,
        prob_ratio: 0.11,
        nll: 2.52,
        nll_gap: 2.19,
        severity: "mistake",
      },
      top_k: [
        { rank: 1, action: { kind: "discard", args: ["1m", false] }, label: "打 1m", prob: 0.72, logprob: -0.33, is_actual: false },
        { rank: 2, action: { kind: "discard", args: ["E", false] }, label: "打 E", prob: 0.08, logprob: -2.52, is_actual: true },
      ],
      table_snapshot: {
        round_wind: "E",
        round_number: 1,
        honba: 0,
        kyotaku: 0,
        live_remaining: 69,
        dora_indicators: ["5m"],
        viewer: 0,
        response_window: false,
        response_trigger: null,
        players: [0, 1, 2, 3].map((seat) => ({
          seat,
          wind: ["E", "S", "W", "N"][seat],
          score: 25000,
          dealer: seat === 0,
          riichi: false,
          hand: seat === 0 ? ["1m", "2m", "3m", "4m", "5m", "6m", "7m", "8m", "9m", "1p", "2p", "3p", "E"] : null,
          drawn: seat === 0 ? "5p" : null,
          hand_count: 13,
          melds: [],
          river: [],
        })),
      },
    },
    {
      decision_index: 1,
      round_id: 0,
      round_label: "东1局",
      step_in_round: 2,
      viewer: 0,
      slot: 0,
      num_legal: 2,
      entropy: 0.52,
      normalized_entropy: 0.75,
      is_key_decision: true,
      key_reasons: ["riichi_available"],
      actual: {
        action: { kind: "riichi", args: ["9m"] },
        label: "立直",
        mjai_type: "reach",
        rank: 1,
        prob: 0.85,
        logprob: -0.16,
        best_prob: 0.85,
        prob_ratio: 1,
        nll: 0.16,
        nll_gap: 0,
        severity: "match",
      },
      top_k: [
        { rank: 1, action: { kind: "riichi", args: ["9m"] }, label: "立直", prob: 0.85, logprob: -0.16, is_actual: true },
        { rank: 2, action: { kind: "discard", args: ["9m", false] }, label: "打 9m", prob: 0.15, logprob: -1.89, is_actual: false },
      ],
      table_snapshot: {
        round_wind: "E",
        round_number: 1,
        honba: 0,
        kyotaku: 0,
        live_remaining: 65,
        dora_indicators: ["5m"],
        viewer: 0,
        response_window: false,
        response_trigger: null,
        players: [0, 1, 2, 3].map((seat) => ({
          seat,
          wind: ["E", "S", "W", "N"][seat],
          score: 25000,
          dealer: seat === 0,
          riichi: false,
          hand: seat === 0 ? ["1m", "2m", "3m", "4m", "5m", "6m", "7m", "8m", "9m", "1p", "2p", "3p", "5p"] : null,
          drawn: seat === 0 ? "5s" : null,
          hand_count: 13,
          melds: [],
          river: seat === 0 ? [{ tile: "E", tsumogiri: false, riichi: false, called: false }] : [],
        })),
      },
    },
    {
      decision_index: 2,
      round_id: 1,
      round_label: "东2局",
      step_in_round: 1,
      viewer: 1,
      slot: 1,
      num_legal: 2,
      entropy: 0.31,
      normalized_entropy: 0.45,
      is_key_decision: false,
      key_reasons: [],
      actual: {
        action: { kind: "discard", args: ["N", true] },
        label: "打 N",
        mjai_type: "dahai",
        rank: 1,
        prob: 0.91,
        logprob: -0.09,
        best_prob: 0.91,
        prob_ratio: 1,
        nll: 0.09,
        nll_gap: 0,
        severity: "match",
      },
      top_k: [
        { rank: 1, action: { kind: "discard", args: ["N", true] }, label: "打 N", prob: 0.91, logprob: -0.09, is_actual: true },
        { rank: 2, action: { kind: "discard", args: ["1s", false] }, label: "打 1s", prob: 0.09, logprob: -2.4, is_actual: false },
      ],
      table_snapshot: {
        round_wind: "E",
        round_number: 2,
        honba: 0,
        kyotaku: 0,
        live_remaining: 69,
        dora_indicators: ["2p"],
        viewer: 1,
        response_window: false,
        response_trigger: null,
        players: [0, 1, 2, 3].map((seat) => ({
          seat,
          wind: ["E", "S", "W", "N"][seat],
          score: [33000, 23000, 22000, 22000][seat],
          dealer: seat === 1,
          riichi: false,
          hand: seat === 1 ? ["1s", "2s", "3s", "4s", "5s", "6s", "7s", "8s", "9s", "1p", "2p", "3p", "5p"] : null,
          drawn: seat === 1 ? "N" : null,
          hand_count: 13,
          melds: [],
          river: [],
        })),
      },
    },
  ],
};

test("MJAI bot option group renders and can be selected in setup", async ({ page }) => {
  await page.route("**/api/catalog", (route) =>
    route.fulfill({
      json: {
        runs: [],
        errors: [],
        llms: [],
        mjai_bots: [{ id: "mjai:mortal", name: "Mortal v4", protocol: "mjai" }],
      },
    }),
  );
  await page.goto("/");
  await expect(page.locator(".start-button")).toBeEnabled();
  await page.locator("#opponent-0").selectOption("mjai:mortal");
  await expect(page.locator("#opponent-0")).toHaveValue("mjai:mortal");
  await expect(page.locator(".opponent-note").first()).toContainText("外部麻将 AI · Mortal v4");
});

async function startReviewFromLobby(page: Page) {
  await page.route("**/api/catalog", (route) =>
    route.fulfill({
      json: {
        runs: [
          {
            run_id: "weights",
            experiment: "自定义权重",
            created_at: "",
            training_type: "Weights",
            attempts: [],
            errors: [],
            checkpoints: [
              {
                id: "weights:demo.pt",
                checkpoint_id: "demo.pt",
                attempt_id: "weights",
                step: 0,
                created_at: "",
                selectable: true,
                status: "weights",
              },
            ],
          },
        ],
        errors: [],
        llms: [],
        mjai_bots: [],
      },
    }),
  );
  await page.goto("/");
  await page.getByRole("button", { name: "牌谱复盘" }).click();
  await expect(page.locator(".review-page")).toBeVisible();
  await page.locator("#review-mjai-textarea").fill(SAMPLE_MJAI);
  await page.getByRole("button", { name: "开始复盘分析" }).click();
}

test("review page imports MJAI, polls report, and filters decisions by round", async ({ page }) => {
  const errors: string[] = [];
  page.on("pageerror", (error) => errors.push(error.message));

  let statusCalls = 0;
  await page.route("**/api/review/start", (route) =>
    route.fulfill({ json: { job_id: "job-mock-1", status: "running" } }),
  );
  await page.route("**/api/review/status**", (route) => {
    statusCalls++;
    if (statusCalls === 1) {
      return route.fulfill({
        json: {
          job_id: "job-mock-1",
          status: "running",
          progress_done: 1,
          progress_total: 3,
          error: null,
          report: null,
        },
      });
    }
    return route.fulfill({
      json: {
        job_id: "job-mock-1",
        status: "done",
        progress_done: 3,
        progress_total: 3,
        error: null,
        report: MOCK_REPORT,
      },
    });
  });

  await startReviewFromLobby(page);

  await expect(page.locator(".review-summary-strip")).toBeVisible({ timeout: 10000 });
  await expect(page.locator(".review-kpi")).toHaveCount(7);
  await expect(page.locator(".review-decision-item")).toHaveCount(3);

  await page.getByRole("button", { name: "疑问手/偏差" }).click();
  await expect(page.locator(".review-decision-item")).toHaveCount(1);
  await expect(page.locator(".review-hand-slot .review-tile-meter")).toHaveCount(14);
  await expect(page.locator(".review-snapshot-dora .tile")).toHaveAttribute("aria-label", "5m");
  await expect(page.locator(".review-snapshot-dora .tile")).not.toHaveClass(/dora/);
  await expect(page.locator(".review-hand-slot .tile.dora")).toHaveAttribute("aria-label", "6m");
  await expect(page.locator(".review-topk-row .tile")).toHaveCount(2);

  await page.getByRole("button", { name: "全部", exact: true }).click();
  await expect(page.locator(".review-decision-item")).toHaveCount(3);
  await page.keyboard.press("ArrowRight");
  await expect(page.locator(".review-policy-head")).toContainText("立直");

  await page.locator(".review-round-chip").nth(1).click();
  await expect(page.locator(".review-decision-item")).toHaveCount(1);
  expect(errors).toEqual([]);
});

test("a late status from a cancelled review cannot replace its successor", async ({ page }) => {
  let starts = 0;
  const cancelled: string[] = [];
  await page.route("**/api/review/start", (route) =>
    route.fulfill({ json: { job_id: ++starts === 1 ? "job-A" : "job-B", status: "running" } }),
  );
  await page.route("**/api/review/cancel", (route) => {
    const { job_id } = route.request().postDataJSON();
    cancelled.push(job_id);
    return route.fulfill({ json: { job_id, status: "cancelled" } });
  });
  let holdA: (route: Route) => void;
  const pendingA = new Promise<Route>((resolve) => { holdA = resolve; });
  await page.route("**/api/review/status**", (route) => {
    const job_id = new URL(route.request().url()).searchParams.get("job_id");
    if (job_id === "job-A") {
      holdA(route);
      return;
    }
    return route.fulfill({
      json: { job_id, status: "running", progress_done: 7, progress_total: 10, report: null, error: null },
    });
  });

  await startReviewFromLobby(page);
  const oldStatus = await pendingA;
  const cancel = page.getByRole("button", { name: "取消分析" });
  await cancel.click();
  await page.getByRole("button", { name: "开始复盘分析" }).click();
  await expect(page.locator(".review-progress")).toContainText("7 / 10");

  const delivered = page.waitForEvent("requestfinished", (req) => req.url() === oldStatus.request().url());
  await oldStatus.fulfill({
    json: { job_id: "job-A", status: "done", report: MOCK_REPORT, progress_done: 3, progress_total: 3, error: null },
  });
  await delivered;
  await cancel.click();
  await expect(page.getByRole("button", { name: "开始复盘分析" })).toBeEnabled();
  expect(cancelled).toEqual(["job-A", "job-B"]);
  await expect(page.locator(".review-report")).toHaveCount(0);
});

test("keyboard navigation keeps the selected decision in view in a long replay", async ({ page }) => {
  const decisions = Array.from({ length: 32 }, (_, index) => ({
    ...MOCK_REPORT.decisions[0], decision_index: index, step_in_round: index + 1,
  }));
  await page.route("**/api/review/start", (route) =>
    route.fulfill({ json: { job_id: "long-review", status: "running" } }),
  );
  await page.route("**/api/review/status**", (route) =>
    route.fulfill({ json: {
      job_id: "long-review", status: "done", report: { ...MOCK_REPORT, decisions },
      progress_done: decisions.length, progress_total: decisions.length, error: null,
    } }),
  );
  await startReviewFromLobby(page);
  const rows = page.getByRole("listbox").getByRole("option");
  await expect(rows).toHaveCount(decisions.length);

  for (let i = 0; i < 20; i++) await page.keyboard.press("j");
  await expect(rows.nth(20)).toHaveAttribute("aria-selected", "true");
  await expect(rows.nth(20)).toBeInViewport({ ratio: 0.99 });
  await page.setViewportSize({ width: 390, height: 844 });
  await expect(rows.nth(20)).toBeInViewport({ ratio: 0.99 });
  await page.setViewportSize({ width: 1440, height: 900 });
  await expect(rows.nth(20)).toBeInViewport({ ratio: 0.99 });
  for (let i = 0; i < 19; i++) await page.keyboard.press("k");
  await expect(rows.nth(1)).toHaveAttribute("aria-selected", "true");
  await expect(rows.nth(1)).toBeInViewport({ ratio: 0.99 });
  for (const modifier of ["ctrlKey", "metaKey", "altKey"]) {
    await page.locator("body").dispatchEvent("keydown", { key: "j", [modifier]: true });
  }
  await expect(rows.nth(1)).toHaveAttribute("aria-selected", "true");
});

test("finished single game shows Export MJAI and Review Match actions and transitions to review", async ({ page }) => {
  const errors: string[] = [];
  page.on("pageerror", (error) => errors.push(error.message));
  // Keep interception stable during polling and the post-error table check.
  // Only the first close fails. The retry must reach the real server.
  let closeCalls = 0;
  await page.route("**/api/table/close", route => ++closeCalls === 1
    ? route.fulfill({ status: 503, json: { error: "close failed" } })
    : route.continue());
  await page.addInitScript(() => localStorage.setItem("riichilm.aiPace", "instant"));
  await page.goto("/");
  await expect(page.locator(".start-button")).toBeEnabled();
  await page.getByRole("button", { name: /单局练习/ }).click();
  await page.locator(".start-button").click();
  await expect(page.locator(".self-hand")).toBeVisible({ timeout: 30000 });

  // Follow the actual decision windows instead of sleeping through a
  // random number of turns and racing the end-of-round animation.
  const results = page.locator(".result-modal");
  const action = page.locator(".self-hand button:enabled, .pass-button:enabled").first();
  for (let i = 0; i < 180; i++) {
    await action.or(results).first().waitFor({ state: "visible" });
    if (await results.isVisible()) break;
    const [response] = await Promise.all([page.waitForResponse("**/api/table/action"), action.click()]);
    expect(response.ok()).toBeTruthy();
  }

  await expect(results.getByRole("button", { name: "导出 MJAI" })).toBeVisible();
  const reviewMatch = results.getByRole("button", { name: "一键复盘" });
  await expect(reviewMatch).toBeEnabled();
  const close = async () => {
    const [response] = await Promise.all([page.waitForResponse("**/api/table/close"), reviewMatch.click()]);
    return response.status();
  };
  expect(await close()).toBe(503);
  await expect(results.getByRole("alert")).toContainText("close failed");
  await expect(reviewMatch).toBeEnabled();
  expect(await close()).toBe(200);
  await expect(page.locator(".review-page")).toBeVisible();
  const content = await page.locator("#review-mjai-textarea").inputValue();
  expect(content).toContain('"type":"start_game"');
  expect(errors).toEqual([]);
});

test("review keeps a played draw outside top K distinct from the same tile in hand", async ({ page }) => {
  const report = structuredClone(MOCK_REPORT);
  const decision = report.decisions[0];
  decision.table_snapshot.players[0].drawn = "1m";
  decision.actual.action = { kind: "A_DISCARD", args: ["TILE_1m", "TSUMOGIRI"] };
  decision.top_k = [decision.top_k[0]];
  await page.route("**/api/review/start", (route) =>
    route.fulfill({ json: { job_id: "review-identity", status: "running" } }),
  );
  await page.route("**/api/review/status**", (route) =>
    route.fulfill({ json: { job_id: "review-identity", status: "done", report } }),
  );
  await startReviewFromLobby(page);
  const hand = page.locator(".review-viewer-hand");
  await expect(hand.locator(".is-actual-played")).toHaveCount(1);
  await expect(hand.locator(".is-actual-played")).toHaveClass(/drawn-tile/);
  await expect(hand.locator(".is-ai-best")).toHaveCount(1);
  await expect(hand.locator(".is-ai-best")).not.toHaveClass(/drawn-tile/);
  await expect(hand.locator(".is-actual-played small")).toHaveText("8%");
  await expect(hand.locator(".is-ai-best small")).toHaveText("72%");

  for (const width of [1440, 970, 390, 320]) {
    await page.setViewportSize({ width, height: 900 });
    const boxes = await hand.locator(".review-hand-slot .tile").evaluateAll((tiles) =>
      tiles.map((tile) => tile.getBoundingClientRect()));
    expect(boxes).toHaveLength(14);
    expect(boxes[13].right).toBeLessThan(width);
    expect(boxes[0].top).toBeCloseTo(boxes[13].top, 0);
    for (let i = 1; i < boxes.length; i++) expect(boxes[i].left).toBeGreaterThanOrEqual(boxes[i - 1].right);
  }
  await page.locator(".review-scrub").fill("3");
  await expect(page.getByRole("listbox").getByRole("option", { selected: true })).toContainText("#3");
  await page.locator(".review-round-pills select").selectOption("0");
  await expect(page.locator(".review-decision-item")).toHaveCount(2);
  await expect(page.locator(".review-decision-item").first()).toHaveAttribute("aria-selected", "true");
});
