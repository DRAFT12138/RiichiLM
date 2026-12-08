import { expect, test } from "@playwright/test";

const OFFLINE_REPORT = {
  schema: "mahjong-bench-offline/1",
  models: [
    {
      identity: { label: "RiichiLM-1M" },
      metrics: {
        overall: { top1: 0.642, top3: 0.915, nll: 1.04 },
        scenarios: {
          free_discard: { top1: 0.61 },
          riichi_decision: { f1: 0.74 },
          call_decision: { f1: 0.69 },
          defense_vs_riichi: { top1: 0.72 },
          orasu_all_last: { top1: 0.63 },
          key_decisions: { top1: 0.59 },
        },
        style_fingerprint: {
          aggression_push: { model_push_rate: 0.42, expert_push_rate: 0.4, delta_vs_expert: 0.02 },
          call_speed: { model_expected_call_rate: 0.24, expert_call_rate: 0.22, delta_vs_expert: 0.02 },
          riichi_tendency: { model_expected_riichi_rate: 0.19, expert_riichi_rate: 0.2, delta_vs_expert: -0.01 },
          defense_caution: { model_expected_genbutsu_rate: 0.58, expert_genbutsu_rate: 0.6, delta_vs_expert: -0.02 },
          tile_efficiency: { max_ukeire_rate: 0.86 },
          decisiveness: { decisiveness_index: 0.71 },
          archetype_tags: ["高牌效 (High-Efficiency)"],
        },
      },
    },
  ],
};

const PAIRED_REPORT = {
  schema: "mahjong-bench-paired/1",
  candidate: { label: "Cand-RL" },
  baseline: { label: "Base-1M" },
  opponent: { label: "Base-1M" },
  target_groups: 250,
  completed_groups: 250,
  strength_claim: true,
  paired_statistics: {
    rank_utility_delta: { mean: 0.21, ci_low: 0.08, ci_high: 0.34, status: "ok" },
    rank_utility_pvalue: 0.002,
    mean_rank_delta: { mean: -0.1, ci_low: -0.16, ci_high: -0.04, status: "ok" },
    mean_rank_pvalue: 0.003,
    avoid_fourth_delta: { mean: 0.04, ci_low: 0.01, ci_high: 0.07, status: "ok" },
    avoid_fourth_pvalue: 0.012,
    net_points_delta: { mean: 1400, ci_low: 500, ci_high: 2300, status: "ok" },
    net_points_pvalue: 0.004,
  },
  sides: {
    candidate: { style: { rates: { win_rate: 0.24, deal_in_rate: 0.11 } } },
    baseline: { style: { rates: { win_rate: 0.21, deal_in_rate: 0.13 } } },
  },
};

const LADDER_REPORT = {
  schema: "mahjong-bench-ladder/1",
  counted_matches: 64,
  leaderboard: [
    {
      label: "Cand-RL",
      appearances: 64,
      pl_elo: 1568.5,
      pl_elo_ci_low: 1532,
      pl_elo_ci_high: 1605,
      mean_rank: 2.28,
      avoid_fourth_rate: 0.82,
      style: { rates: { win_rate: 0.24, deal_in_rate: 0.11, riichi_rate: 0.2, meld_rate: 0.28 } },
    },
    {
      label: "Base-1M",
      appearances: 64,
      pl_elo: 1500,
      pl_elo_ci_low: 1465,
      pl_elo_ci_high: 1535,
      mean_rank: 2.5,
      avoid_fourth_rate: 0.75,
      style: { rates: { win_rate: 0.21, deal_in_rate: 0.13, riichi_rate: 0.19, meld_rate: 0.26 } },
    },
  ],
};

test("bench workbench lists reports, switches views, and renders radar/CI/Elo charts", async ({ page }) => {
  const errors: string[] = [];
  page.on("pageerror", (e) => errors.push(e.message));

  await page.route("**/api/bench/runs", (route) =>
    route.fulfill({
      json: {
        bench_root: "outputs/bench",
        exists: true,
        errors: [],
        runs: [
          {
            run_id: "offline-run",
            kind: "offline",
            schema: "mahjong-bench-offline/1",
            title: "offline-run",
            mtime: 1700000300,
            models: ["RiichiLM-1M"],
            strength_claim: null,
            highlights: {},
            has_markdown: false,
          },
          {
            run_id: "paired-run",
            kind: "paired",
            schema: "mahjong-bench-paired/1",
            title: "paired-run",
            mtime: 1700000200,
            models: ["Cand-RL", "Base-1M"],
            strength_claim: true,
            highlights: {},
            has_markdown: false,
          },
          {
            run_id: "ladder-run",
            kind: "ladder",
            schema: "mahjong-bench-ladder/1",
            title: "ladder-run",
            mtime: 1700000100,
            models: ["Cand-RL", "Base-1M"],
            strength_claim: null,
            highlights: {},
            has_markdown: false,
          },
        ],
      },
    }),
  );

  await page.route("**/api/bench/runs/*", (route) => {
    const url = route.request().url();
    if (url.endsWith("offline-run")) {
      return route.fulfill({
        json: { run_id: "offline-run", kind: "offline", schema: "mahjong-bench-offline/1", mtime: 1700000300, report: OFFLINE_REPORT, markdown: null },
      });
    }
    if (url.endsWith("paired-run")) {
      return route.fulfill({
        json: { run_id: "paired-run", kind: "paired", schema: "mahjong-bench-paired/1", mtime: 1700000200, report: PAIRED_REPORT, markdown: null },
      });
    }
    return route.fulfill({
      json: { run_id: "ladder-run", kind: "ladder", schema: "mahjong-bench-ladder/1", mtime: 1700000100, report: LADDER_REPORT, markdown: null },
    });
  });

  await page.goto("/");
  await page.getByRole("button", { name: "评测基准" }).click();
  await expect(page.locator(".bench-page")).toBeVisible();
  await expect(page.locator(".bench-radar-svg")).toBeVisible();
  await expect(page.locator(".bench-tag-pill")).toContainText("High-Efficiency");

  await page.getByRole("button", { name: /paired-run/ }).click();
  await expect(page.locator(".bench-claim-badge.is-claim")).toBeVisible();
  await expect(page.locator(".bench-ci-svg")).toBeVisible();

  await page.getByRole("button", { name: /ladder-run/ }).click();
  await expect(page.locator(".bench-elo-svg")).toBeVisible();
  await expect(page.locator(".bench-table")).toContainText("1568.5");
  expect(errors).toEqual([]);
});

test("bench workbench handles empty report directory gracefully", async ({ page }) => {
  await page.route("**/api/bench/runs", (route) =>
    route.fulfill({ json: { bench_root: "outputs/bench", exists: false, runs: [], errors: [] } }),
  );
  await page.goto("/");
  await page.getByRole("button", { name: "评测基准" }).click();
  await expect(page.locator(".bench-empty")).toBeVisible();
  await expect(page.locator(".bench-cli-hint")).toContainText("python -m mahjong bench");
});

test("review workbench renders side-by-side multi-model comparison and divergence filter", async ({ page }) => {
  const errors: string[] = [];
  page.on("pageerror", (e) => errors.push(e.message));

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
              { id: "weights:a.pt", checkpoint_id: "a.pt", attempt_id: "weights", step: 0, created_at: "", selectable: true, status: "weights" },
              { id: "weights:b.pt", checkpoint_id: "b.pt", attempt_id: "weights", step: 0, created_at: "", selectable: true, status: "weights" },
            ],
          },
        ],
        errors: [],
        llms: [],
        mjai_bots: [],
      },
    }),
  );

  const cmpReport = {
    schema: "mahjong-review/1",
    mode: "hanchan",
    seats: [0],
    total_rounds: 1,
    final_scores: [25000, 25000, 25000, 25000],
    final_ranks: [1, 2, 3, 4],
    overall_summary: {
      decisions_analyzed: 1,
      top1_agreement: 1,
      top3_agreement: 1,
      mean_nll: 0.2,
      mean_entropy: 0.5,
      key_decision_count: 1,
      mistake_count: 0,
      notable_count: 0,
    },
    seat_summaries: {
      "0": {
        seat: 0,
        decisions_analyzed: 1,
        top1_agreement: 1,
        top3_agreement: 1,
        mean_nll: 0.2,
        mean_entropy: 0.5,
        key_decision_count: 1,
        mistake_count: 0,
        notable_count: 0,
        final_score: 25000,
        final_rank: 1,
        wins: 0,
        deal_ins: 0,
        riichi_rounds: 0,
        meld_rounds: 0,
      },
    },
    comparison_enabled: true,
    comparison_models: { a: { label: "a.pt" }, b: { label: "b.pt" } },
    comparison_summary: {
      decisions_compared: 1,
      top1_agreement_ab: 0,
      top1_disagreement_count: 1,
      mean_tv_distance: 0.45,
      max_tv_distance: 0.45,
      mean_js_divergence: 0.16,
      model_a: { decisions_analyzed: 1, top1_agreement: 1, top3_agreement: 1, mean_nll: 0.2, mean_entropy: 0.5, key_decision_count: 1, mistake_count: 0, notable_count: 0 },
      model_b: { decisions_analyzed: 1, top1_agreement: 0, top3_agreement: 1, mean_nll: 1.2, mean_entropy: 0.6, key_decision_count: 1, mistake_count: 1, notable_count: 0 },
      top_divergences: [],
    },
    decisions: [
      {
        decision_index: 0,
        round_id: 0,
        round_label: "东1局",
        step_in_round: 1,
        viewer: 0,
        slot: 0,
        num_legal: 2,
        entropy: 0.5,
        normalized_entropy: 0.72,
        is_key_decision: true,
        key_reasons: ["high_entropy"],
        actual: {
          action: { kind: "discard", args: ["E", false] },
          label: "打 E",
          mjai_type: "dahai",
          rank: 1,
          prob: 0.8,
          logprob: -0.22,
          best_prob: 0.8,
          prob_ratio: 1,
          nll: 0.22,
          nll_gap: 0,
          severity: "match",
        },
        top_k: [
          { rank: 1, action: { kind: "discard", args: ["E", false] }, label: "打 E", prob: 0.8, logprob: -0.22, is_actual: true },
          { rank: 2, action: { kind: "discard", args: ["1m", false] }, label: "打 1m", prob: 0.2, logprob: -1.61, is_actual: false },
        ],
        comparison: {
          tv_distance: 0.45,
          js_divergence: 0.16,
          top1_agree: false,
          top1_a_label: "打 E",
          top1_b_label: "打 1m",
          entropy_b: 0.6,
          normalized_entropy_b: 0.86,
          actual_b: {
            action: { kind: "discard", args: ["E", false] },
            label: "打 E",
            mjai_type: "dahai",
            rank: 2,
            prob: 0.35,
            logprob: -1.05,
            best_prob: 0.65,
            prob_ratio: 0.54,
            nll: 1.05,
            nll_gap: 0.62,
            severity: "notable",
          },
          top_k_b: [
            { rank: 1, action: { kind: "discard", args: ["1m", false] }, label: "打 1m", prob: 0.65, logprob: -0.43, is_actual: false },
            { rank: 2, action: { kind: "discard", args: ["E", false] }, label: "打 E", prob: 0.35, logprob: -1.05, is_actual: true },
          ],
        },
        table_snapshot: {
          round_wind: "E",
          round_number: 1,
          honba: 0,
          kyotaku: 0,
          live_remaining: 70,
          dora_indicators: ["5m"],
          viewer: 0,
          response_window: false,
          response_trigger: null,
          players: [0, 1, 2, 3].map((s) => ({
            seat: s,
            wind: ["E", "S", "W", "N"][s],
            score: 25000,
            dealer: s === 0,
            riichi: false,
            hand: s === 0 ? ["1m", "2m", "3m", "4m", "5m", "6m", "7m", "8m", "9m", "1p", "2p", "3p", "1s"] : null,
            drawn: s === 0 ? "E" : null,
            hand_count: 13,
            melds: [],
            river: [],
          })),
        },
      },
    ],
  };

  let sentCompare = "";
  await page.route("**/api/review/start", async (route) => {
    const body = route.request().postDataJSON();
    sentCompare = body.compare_model_id || "";
    return route.fulfill({ json: { job_id: "job-cmp", status: "running" } });
  });
  await page.route("**/api/review/status**", (route) =>
    route.fulfill({ json: { job_id: "job-cmp", status: "done", progress_done: 2, progress_total: 2, error: null, report: cmpReport } }),
  );

  await page.goto("/");
  await page.getByRole("button", { name: "牌谱复盘" }).click();
  await page.locator("#review-mjai-textarea").fill('{"type":"start_game"}\n{"type":"end_game"}\n');
  await page.getByLabel("对比模型（可选）").selectOption("weights:b.pt");
  await page.getByRole("button", { name: "开始复盘分析" }).click();

  await expect(page.locator(".review-compare-banner")).toBeVisible();
  expect(sentCompare).toBe("weights:b.pt");
  await expect(page.getByRole("button", { name: "模型分歧" })).toBeVisible();
  await expect(page.locator(".review-compare-cols .review-compare-col")).toHaveCount(2);
  await page.getByRole("button", { name: "模型分歧" }).click();
  await expect(page.locator(".review-decision-item")).toHaveCount(1);
  expect(errors).toEqual([]);
});
