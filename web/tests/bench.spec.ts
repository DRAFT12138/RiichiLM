import { readFile } from "node:fs/promises";
import { expect, test, type Page, type Route } from "@playwright/test";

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
      pl_elo_ci_low: null,
      pl_elo_ci_high: null,
      mean_rank: 2.5,
      avoid_fourth_rate: 0.75,
      style: { rates: { win_rate: 0.21, deal_in_rate: 0.13, riichi_rate: 0.19, meld_rate: 0.26 } },
    },
    { label: "Unrated", appearances: 0, pl_elo: null, pl_elo_ci_low: null, pl_elo_ci_high: null },
  ],
};

const DEMO_RUNS = {
  "offline-run": { kind: "offline", models: ["RiichiLM-1M"], report: OFFLINE_REPORT },
  "paired-run": { kind: "paired", models: ["Cand-RL", "Base-1M"], report: PAIRED_REPORT },
  "ladder-run": { kind: "ladder", models: ["Cand-RL", "Base-1M"], report: LADDER_REPORT },
};

async function mockRuns(page: Page, runs: Record<string, {
  kind: string; models: string[]; report: Record<string, unknown>;
}> = DEMO_RUNS) {
  const mtime = 1700000300;
  await page.route("**/api/bench/runs", (route) => route.fulfill({ json: {
    bench_root: "outputs/bench", exists: true, errors: [],
    runs: Object.entries(runs).map(([id, { kind, models, report }]) => ({
      run_id: id, title: id, kind, schema: report.schema, mtime, models,
      strength_claim: report.strength_claim ?? null, highlights: {}, has_markdown: false,
    })),
  } }));
  await page.route("**/api/bench/runs/*", (route) => {
    const id = new URL(route.request().url()).pathname.split("/").pop()!;
    const { kind, report } = runs[id];
    return route.fulfill({ json: { run_id: id, kind, schema: report.schema, mtime, report, markdown: null } });
  });
}

async function openBench(page: Page) {
  await page.goto("/");
  await page.getByRole("button", { name: "评测基准" }).click();
}

test("bench workbench lists reports, switches views, and renders radar/CI/Elo charts", async ({ page }) => {
  const errors: string[] = [];
  page.on("pageerror", (e) => errors.push(e.message));
  await mockRuns(page);
  await openBench(page);
  await expect(page.locator(".bench-page")).toBeVisible();
  await expect(page.locator(".bench-radar-svg")).toBeVisible();
  await expect(page.locator(".bench-tag-pill")).toContainText("High-Efficiency");

  await page.getByRole("button", { name: /paired-run/ }).click();
  await expect(page.locator(".bench-claim-badge.is-claim")).toBeVisible();
  await expect(page.locator(".bench-ci-svg")).toBeVisible();
  const interval = page.getByRole("img", { name: /顺位效用 ΔU.*95% 置信区间 \[0\.08, 0\.34\]/ });
  await expect(interval.locator("circle")).toBeVisible();
  await expect(interval.locator("line")).toHaveCount(3);

  await page.getByRole("button", { name: /ladder-run/ }).click();
  await expect(page.locator(".bench-elo-svg")).toBeVisible();
  await expect(page.locator(".bench-table")).toContainText("1568.5");
  const eloChart = page.getByRole("group", { name: "Plackett-Luce Elo 95% 置信区间图" });
  const eloInterval = eloChart.getByRole("img", { name: /Cand-RL.*95% 置信区间 \[1532, 1605\]/ });
  await expect(eloInterval.locator("circle")).toBeVisible();
  await expect(eloInterval.locator("line")).toHaveCount(3);
  const eloPoint = eloChart.getByRole("img", { name: /Base-1M.*1500\.0.*95% 置信区间不可用/ });
  await expect(eloPoint.locator("circle")).toBeVisible();
  await expect(eloPoint.locator("line")).toHaveCount(0);
  const missingElo = eloChart.getByRole("img", { name: /Unrated.*无可用估计值/ });
  await expect(missingElo.getByText("无可用估计值", { exact: true })).toBeVisible();
  await expect(missingElo.locator("circle, line")).toHaveCount(0);
  expect(errors).toEqual([]);
});

for (const [groups, mean] of [[0, null], [1, 0.0]] as const) {
  test(`paired chart with ${groups} complete groups`, async ({ page }) => {
    const report = {
      ...PAIRED_REPORT, completed_groups: groups, strength_claim: false,
      paired_statistics: { rank_utility_delta: { mean, ci_low: null, ci_high: null } },
    };
    await mockRuns(page, { "paired-run": { ...DEMO_RUNS["paired-run"], report } });
    await openBench(page);
    const row = page.getByRole("img", { name: /顺位效用 ΔU/ });
    if (mean === null) {
      await expect(row.getByText("无可用估计值", { exact: true })).toBeVisible();
      await expect(row.locator("circle")).toHaveCount(0);
    } else {
      await expect(row.getByText("+0.000", { exact: true })).toBeVisible();
      await expect(row).toHaveAccessibleName(/95% 置信区间不可用/);
      await expect(row.locator("circle")).toBeVisible();
    }
    await expect(row.locator("line")).toHaveCount(0);
  });
}

test("a late response cannot replace a newer detail or its JSON export", async ({ page }) => {
  await mockRuns(page);
  let hold!: (route: Route) => void;
  const firstRequest = new Promise<Route>((resolve) => { hold = resolve; });
  await page.route("**/api/bench/runs/paired-run", hold, { times: 1 });
  await openBench(page);
  await expect(page.getByRole("heading", { name: "offline-run" })).toBeVisible();
  const exportButton = page.getByRole("button", { name: "导出报告 JSON" });
  const paired = page.getByRole("button", { name: /paired-run/ });
  await paired.click();
  const delayed = await firstRequest;
  await expect(exportButton).toHaveCount(0);
  await expect(page.locator(".bench-main h2, .bench-main svg")).toHaveCount(0);

  await page.getByRole("button", { name: /ladder-run/ }).click();
  await expect(page.getByRole("heading", { name: "ladder-run" })).toBeVisible();
  await paired.click();
  await expect(page.getByRole("heading", { name: "paired-run" })).toBeVisible();
  const finished = page.waitForEvent("requestfinished", (req) => req === delayed.request());
  await delayed.fulfill({ json: {
    run_id: "paired-run", kind: "paired", schema: PAIRED_REPORT.schema, mtime: 0, markdown: null,
    report: { ...PAIRED_REPORT, candidate: { label: "Superseded" }, paired_statistics: {} },
  } });
  await finished;
  const downloadEvent = page.waitForEvent("download");
  await exportButton.click();
  const download = await downloadEvent;
  expect(download.suggestedFilename()).toBe("paired-run.json");
  expect(JSON.parse(await readFile((await download.path())!, "utf8"))).toEqual(PAIRED_REPORT);
  await expect(page.getByRole("heading", { name: /Cand-RL vs Base-1M/ })).toBeVisible();
  await expect(page.getByRole("img", { name: /顺位效用 ΔU/ }).locator("circle")).toBeVisible();
});

test("filter changes select a visible run and clear detail on failure or an empty category", async ({ page }) => {
  await mockRuns(page);
  await page.route("**/api/bench/runs/paired-run", (route) =>
    route.fulfill({ status: 500, json: { error: "Report read failed" } }));
  await openBench(page);
  await expect(page.getByRole("heading", { name: "offline-run" })).toBeVisible();
  await page.getByRole("button", { name: "天梯排行", exact: true }).click();
  await expect(page.getByRole("heading", { name: "ladder-run" })).toBeVisible();

  await page.getByRole("button", { name: "复式配对", exact: true }).click();
  await expect(page.getByRole("alert")).toHaveText("Report read failed");
  await expect(page.locator(".bench-main h2, .bench-main svg")).toHaveCount(0);
  await expect(page.getByRole("button", { name: "导出报告 JSON" })).toHaveCount(0);

  await page.getByRole("button", { name: "离线风格", exact: true }).click();
  await expect(page.getByRole("heading", { name: "offline-run" })).toBeVisible();
  await page.getByRole("button", { name: "牌效基准", exact: true }).click();
  await expect(page.getByText("当前类别暂无报告。")).toBeVisible();
  await expect(page.locator(".bench-run-card, .bench-main h2, .bench-main svg")).toHaveCount(0);
  await expect(page.getByRole("button", { name: "导出报告 JSON" })).toHaveCount(0);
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
