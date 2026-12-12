export type Mode = "hanchan" | "tonpuu" | "single";
export interface SetupConfig {
  mode: Mode;
  opponents: string[];
  spectator: boolean;
  primary: string;
  temperature: number;
  top_p: number;
}
export type SpectatorControl = "pause" | "resume" | "step" | "view" | "speed";
export interface Controller {
  kind: string;
  checkpoint_id: string | null;
  name?: string | null;
  model?: string | null;
  sampling?: string | null;
  temperature?: number | null;
  top_p?: number | null;
}
export interface DecisionNote {
  seat: number;
  round_id: number;
  revision: number;
  action: { kind: string; args: (string | number)[] };
  candidate_count: number;
  summary: string | null;
  summary_source: string | null;
  sampling: string;
  selected_probability: number | null;
  seconds: number;
}
export interface Checkpoint {
  id: string;
  checkpoint_id: string;
  attempt_id: string;
  step: number;
  created_at: string;
  selectable: boolean;
  status: string;
}
export interface Attempt {
  attempt_id: string;
  started_at: string;
  source_checkpoint: {
    checkpoint_id: string;
    run_id: string;
    attempt_id: string;
    global_step: number;
  } | null;
  progress: { global_step?: number } | null;
  outcome: string;
}
export interface Run {
  run_id: string;
  experiment: string;
  created_at: string;
  training_type: string;
  attempts: Attempt[];
  checkpoints: Checkpoint[];
  errors: string[];
}
export interface Catalog {
  runs: Run[];
  errors: string[];
  llms?: { id: string; name: string; model: string }[];
  mjai_bots?: { id: string; name: string; protocol: string }[];
}
export interface ReviewActionCandidate {
  rank: number;
  action: { kind: string; args: (string | number)[] };
  label: string;
  prob: number;
  logprob: number;
  is_actual: boolean;
}
export interface ReviewComparisonDetail {
  tv_distance: number;
  js_divergence: number;
  top1_agree: boolean;
  top1_a_label: string;
  top1_b_label: string;
  entropy_b: number;
  normalized_entropy_b: number;
  actual_b: ReviewDecision["actual"];
  top_k_b: ReviewActionCandidate[];
}
export interface ReviewComparisonSummary {
  decisions_compared: number;
  top1_agreement_ab: number | null;
  top1_disagreement_count: number;
  mean_tv_distance: number | null;
  max_tv_distance: number | null;
  mean_js_divergence: number | null;
  model_a: ReviewReport["overall_summary"];
  model_b: ReviewReport["overall_summary"];
  top_divergences: {
    decision_index: number;
    round_label: string;
    step_in_round: number;
    viewer: number;
    tv_distance: number;
    js_divergence: number;
    top1_agree: boolean;
    top1_a_label: string;
    top1_b_label: string;
    actual_label: string;
  }[];
}
export interface ReviewDecision {
  decision_index: number;
  round_id: number;
  round_label: string;
  step_in_round: number;
  viewer: number;
  slot: number;
  num_legal: number;
  entropy: number;
  normalized_entropy: number;
  is_key_decision: boolean;
  key_reasons: string[];
  actual: {
    action: { kind: string; args: (string | number)[] };
    label: string;
    mjai_type: string;
    rank: number;
    prob: number;
    logprob: number;
    best_prob: number;
    prob_ratio: number;
    nll: number;
    nll_gap: number;
    severity: "match" | "minor" | "notable" | "mistake";
  };
  top_k: ReviewActionCandidate[];
  comparison?: ReviewComparisonDetail;
  table_snapshot: {
    round_wind: string;
    round_number: number;
    honba: number;
    kyotaku: number;
    live_remaining: number;
    dora_indicators: string[];
    players: Player[];
    viewer: number;
    response_window: boolean;
    response_trigger: {
      source: number;
      tile: string;
      kind: "discard" | "kan";
    } | null;
  };
}
export interface ReviewSeatSummary {
  seat: number;
  decisions_analyzed: number;
  top1_agreement: number | null;
  top3_agreement: number | null;
  mean_nll: number | null;
  mean_entropy: number | null;
  key_decision_count: number;
  mistake_count: number;
  notable_count: number;
  final_score: number;
  final_rank: number;
  wins: number;
  deal_ins: number;
  riichi_rounds: number;
  meld_rounds: number;
}
export interface ReviewReport {
  schema: string;
  mode: Mode;
  seats: number[];
  total_rounds: number;
  final_scores: number[];
  final_ranks: number[];
  overall_summary: {
    decisions_analyzed: number;
    top1_agreement: number | null;
    top3_agreement: number | null;
    mean_nll: number | null;
    mean_entropy: number | null;
    key_decision_count: number;
    mistake_count: number;
    notable_count: number;
  };
  seat_summaries: Record<string, ReviewSeatSummary>;
  decisions: ReviewDecision[];
  comparison_enabled?: boolean;
  comparison_models?: {
    a: { label: string };
    b: { label: string };
  };
  comparison_summary?: ReviewComparisonSummary;
}
export type BenchKind = "card" | "nanikiru" | "efficiency" | "offline" | "paired" | "ladder";
export interface BenchRunSummary {
  run_id: string;
  kind: BenchKind;
  schema: string;
  title: string;
  mtime: number;
  models: string[];
  strength_claim: boolean | null;
  highlights: Record<string, unknown>;
  has_markdown: boolean;
}
export interface BenchRunsResponse {
  bench_root: string;
  exists: boolean;
  runs: BenchRunSummary[];
  errors: string[];
}
export interface BenchRunDetail {
  run_id: string;
  kind: BenchKind;
  schema: string;
  mtime: number;
  report: Record<string, unknown>;
  markdown: string | null;
}
export interface ReviewJobStatus {
  job_id: string;
  status: "running" | "done" | "failed" | "cancelled";
  progress_done: number;
  progress_total: number;
  error: string | null;
  report: ReviewReport | null;
}
export interface Candidate {
  id: string;
  kind: string;
  args: (string | number)[];
}
export interface Meld {
  name: string;
  tiles: string[];
  base_tile: string;
  from?: number | null;
  called_tile?: string | null;
  created_event?: number;
  updated_event?: number | null;
}
export interface Player {
  seat: number;
  wind: string;
  score: number;
  dealer: boolean;
  riichi: boolean;
  hand: string[] | null;
  drawn: string | null;
  hand_count: number;
  melds: Meld[];
  river: {
    tile: string;
    tsumogiri: boolean;
    riichi: boolean;
    called: boolean;
    seq?: number;
  }[];
}
export interface Winner {
  actor: number;
  target: number;
  tsumo: boolean;
  hand: string[];
  winning_tile: string;
  melds: Meld[];
  ura_indicators: string[];
  han: number | null;
  fu: number | null;
  yakuman_units: number;
  yaku: string[];
  dora: number;
  aka: number;
  ura: number;
}
export interface RoundResult {
  round_id: number;
  revision: number;
  kind: string;
  reason: string | null;
  winners: Winner[];
  tenpai?: { seat: number; hand: string[]; waits: string[] }[];
  score_delta: number[];
  scores: number[];
  kyotaku: number;
  game_over: boolean;
}
export interface Table {
  table_id: string;
  page_id: string;
  view_version: number;
  state: "loading" | "playing" | "round_result" | "finished" | "failed";
  mode: Mode;
  spectator?: boolean;
  viewer?: number;
  paused?: boolean;
  playback_interval?: number;
  decision_notes?: DecisionNote[];
  controllers?: Controller[];
  temperature?: number | null;
  top_p?: number | null;
  busy: boolean;
  error?: string;
  command_error?: string;
  round_id: number;
  revision: number;
  round_wind: string;
  round_number: number;
  honba: number;
  kyotaku: number;
  live_remaining: number;
  dora_indicators: string[];
  players?: Player[];
  active_seats: number[];
  response_window: boolean;
  response_trigger: {
    source: number;
    tile: string;
    kind: "discard" | "kan";
  } | null;
  window: Record<string, string | number> | null;
  candidates: Candidate[];
  thinking: number | null;
  result: RoundResult | null;
  final?: { scores: number[]; ranks: number[] };
  cross_mode: boolean;
  timings?: {
    load_seconds: number;
    last_decision_seconds: number | null;
    peak_rss_mib: number;
  };
  opponents?: Controller[];
}
