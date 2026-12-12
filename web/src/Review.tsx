import {
  AlertTriangle,
  ArrowLeft,
  ChevronLeft,
  ChevronRight,
  Download,
  FileUp,
  FileCheck2,
  SlidersHorizontal,
  Layers3,
  LoaderCircle,
  Play,
  RefreshCw,
  RotateCcw,
  Tag,
  X,
} from "lucide-react";
import { useEffect, useLayoutEffect, useMemo, useRef, useState } from "react";
import * as api from "./api";
import { useI18n, type Translator } from "./i18n";
import { useLabels } from "./labels";
import { Tile } from "./Tile";
import { doraFromIndicator, isDoraTile } from "./mahjong";
import type { Catalog, Mode, ReviewDecision, ReviewJobStatus, ReviewReport } from "./types";

type DecisionFilter = "all" | "key" | "mistake" | "meld_riichi" | "divergent";

const SEAT_COLORS = ["#eccb82", "#4fd1bc", "#7fb7ff", "#e87e7e"] as const;
const TILE_RE = /^([1-9][mps]r?|[ESWNPFC])$/;

function downloadBlob(filename: string, content: string, mime: string) {
  const blob = new Blob([content], { type: mime });
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = filename;
  document.body.appendChild(a);
  a.click();
  document.body.removeChild(a);
  URL.revokeObjectURL(url);
}

function pct(value: number | null | undefined, digits = 1): string {
  if (value === null || value === undefined || Number.isNaN(value)) return "—";
  return `${(value * 100).toFixed(digits)}%`;
}

function fitScorePct(meanNll: number | null | undefined): string {
  if (meanNll === null || meanNll === undefined || Number.isNaN(meanNll)) return "—";
  return `${(Math.exp(-Math.max(0, meanNll)) * 100).toFixed(1)}%`;
}

function spreadLabel(entropy: number | null | undefined, t: Translator): string {
  if (entropy === null || entropy === undefined || Number.isNaN(entropy)) return "—";
  if (entropy < 0.45) return t("清晰明确");
  if (entropy < 1.0) return t("略有分歧");
  return t("高度分歧");
}

function isMeldOrRiichi(d: ReviewDecision): boolean {
  const kind = d.actual.action.kind;
  return ["A_RIICHI_DISCARD", "A_CHI", "A_PON", "A_DAIMINKAN", "A_KAKAN", "A_ANKAN", "A_RON", "A_TSUMO_WIN", "riichi", "chi", "pon", "daiminkan", "kakan", "ankan", "ron", "tsumo"].includes(kind)
    || d.key_reasons.some((r) => ["riichi_available", "meld_available", "win_available"].includes(r));
}

interface ParsedActionVisual {
  verb: string;
  tiles: string[];
  tag?: string;
  isDiscardLike: boolean;
  primaryTile?: string;
  tsumogiri?: boolean;
}

function parseActionVisual(
  action: { kind: string; args: (string | number)[] },
  t: Translator,
): ParsedActionVisual {
  const kind = action.kind;
  const args = action.args || [];
  const tiles = args
    .map((a) => (typeof a === "string" ? a.replace(/^TILE_/, "") : ""))
    .filter((s) => TILE_RE.test(s));

  if (kind === "A_DISCARD" || kind === "discard") {
    const isTsumogiri = args[1] === "TSUMOGIRI" || (args[1] as unknown) === true;
    return {
      verb: t("打出"),
      tiles: tiles.slice(0, 1),
      tag: isTsumogiri ? t("摸切") : t("手切"),
      isDiscardLike: true,
      primaryTile: tiles[0],
      tsumogiri: isTsumogiri,
    };
  }
  if (kind === "A_RIICHI_DISCARD" || kind === "riichi") {
    const isTsumogiri = args[1] === "TSUMOGIRI" || (args[1] as unknown) === true;
    return {
      verb: t("立直"),
      tiles: tiles.slice(0, 1),
      tag: args.length > 1 ? (isTsumogiri ? t("摸切") : t("手切")) : undefined,
      isDiscardLike: true,
      primaryTile: tiles[0],
      tsumogiri: isTsumogiri,
    };
  }
  if (kind === "A_CHI" || kind === "chi") return { verb: t("吃"), tiles, isDiscardLike: false };
  if (kind === "A_PON" || kind === "pon") return { verb: t("碰"), tiles, isDiscardLike: false };
  if (kind === "A_DAIMINKAN" || kind === "daiminkan") return { verb: t("明杠"), tiles, isDiscardLike: false };
  if (kind === "A_ANKAN" || kind === "ankan") return { verb: t("暗杠"), tiles, isDiscardLike: false };
  if (kind === "A_KAKAN" || kind === "kakan") return { verb: t("加杠"), tiles, isDiscardLike: false };
  if (kind === "A_RON" || kind === "ron") return { verb: t("荣和"), tiles, isDiscardLike: false };
  if (kind === "A_TSUMO_WIN" || kind === "tsumo") return { verb: t("自摸"), tiles, isDiscardLike: false };
  if (kind === "A_ABORT_KYUUSHU") return { verb: t("九种九牌"), tiles: [], isDiscardLike: false };
  if (kind === "A_PASS" || kind === "pass") return { verb: t("跳过"), tiles: [], isDiscardLike: false };
  return { verb: kind, tiles, isDiscardLike: false };
}

function ActionTilesChip({
  action,
  fallback,
  small = true,
  t,
}: {
  action: { kind: string; args: (string | number)[] };
  fallback: string;
  small?: boolean;
  t: Translator;
}) {
  const parsed = parseActionVisual(action, t);
  return (
    <span className="review-action-chip">
      <strong className="review-action-verb">{parsed.verb || fallback}</strong>
      {parsed.tiles.map((tile, i) => (
        <Tile key={`${tile}-${i}`} tile={tile} small={small} />
      ))}
      {parsed.tag && <em className="review-action-subtag">{parsed.tag}</em>}
    </span>
  );
}

export function Review({
  catalog,
  initialMjai = "",
  initialMode = "hanchan",
  onBack,
  onRefreshCatalog,
}: {
  catalog: Catalog;
  initialMjai?: string;
  initialMode?: Mode;
  onBack: () => void;
  onRefreshCatalog: () => void;
}) {
  const { t, locale } = useI18n();
  const { names } = useLabels();
  const seatWinds = [t("东"), t("南"), t("西"), t("北")];

  const selectableModels = useMemo(() => {
    const out: { id: string; label: string }[] = [];
    for (const r of catalog.runs) {
      for (const cp of r.checkpoints) {
        if (!cp.selectable) continue;
        const custom = r.training_type === "Weights";
        const label = custom
          ? `${t("自定义权重")} · ${cp.checkpoint_id}`
          : `${r.experiment} · ${t("{step} 步", { step: cp.step.toLocaleString(locale) })} · ${cp.checkpoint_id}`;
        out.push({ id: cp.id, label });
      }
    }
    return out;
  }, [catalog.runs, t, locale]);

  const [mjaiText, setMjaiText] = useState(initialMjai);
  const [fileName, setFileName] = useState("");
  const [dragging, setDragging] = useState(false);
  const lastRead = useRef(0);
  const [importing, setImporting] = useState(false);
  const [modelId, setModelId] = useState(() => selectableModels[0]?.id || "");
  const [compareModelId, setCompareModelId] = useState<string>("");
  const [seat, setSeat] = useState<string>("all");
  const [mode, setMode] = useState<Mode>(initialMode);
  const [job, setJob] = useState<ReviewJobStatus | null>(null);
  const [report, setReport] = useState<ReviewReport | null>(null);
  const [submitting, setSubmitting] = useState(false);
  const [error, setError] = useState("");
  const [filter, setFilter] = useState<DecisionFilter>("all");
  const [roundFilter, setRoundFilter] = useState<number | null>(null);
  const [selectedIndex, setSelectedIndex] = useState<number>(0);
  const [focusSeat, setFocusSeat] = useState<number | null>(null);
  const [configOpen, setConfigOpen] = useState<boolean>(true);
  const activeJobId = useRef<string | null>(null);
  const decisionList = useRef<HTMLDivElement>(null);
  const pollingJobId = submitting && job?.status === "running" ? job.job_id : null;

  useEffect(() => {
    if (initialMjai) {
      setMjaiText(initialMjai);
      setMode(initialMode);
      setReport(null);
      setConfigOpen(true);
    }
  }, [initialMjai, initialMode]);

  useEffect(() => {
    if (!selectableModels.some((m) => m.id === modelId)) {
      setModelId(selectableModels[0]?.id ?? "");
    }
    if (compareModelId && !selectableModels.some((m) => m.id === compareModelId)) {
      setCompareModelId("");
    }
  }, [selectableModels, modelId, compareModelId]);


  useEffect(() => {
    if (!pollingJobId) return;
    let active = true;
    let timer: number;
    const isCurrentJob = () => active && activeJobId.current === pollingJobId;
    const tick = async () => {
      try {
        if (!isCurrentJob()) return;
        const status = await api.reviewStatus(pollingJobId);
        if (!isCurrentJob()) return;
        setJob(status);
        if (status.status === "running") {
          timer = window.setTimeout(() => void tick(), 400);
          return;
        }
        setSubmitting(false);
        if (status.status === "done" && status.report) {
          setReport(status.report);
          setSelectedIndex(0);
          setFilter("all");
          setRoundFilter(null);
          setFocusSeat(null);
          setConfigOpen(false);
        } else if (status.status === "failed") {
          setError(status.error || t("复盘分析失败"));
        }
      } catch (e) {
        if (!isCurrentJob()) return;
        setSubmitting(false);
        setError((e as Error).message);
      }
    };
    void tick();
    return () => {
      active = false;
      window.clearTimeout(timer);
    };
  }, [pollingJobId, t]);

  async function importLog(file?: File) {
    if (!file || submitting) return;
    const id = ++lastRead.current;
    setImporting(true);
    try {
      const text = await file.text();
      if (lastRead.current !== id) return;
      setMjaiText(text);
      setFileName(file.name);
      setError("");
    } catch (err) {
      if (lastRead.current === id) setError((err as Error).message);
    } finally {
      if (lastRead.current === id) setImporting(false);
    }
  }

  function selectRound(id: number | null) {
    setRoundFilter(id === roundFilter ? null : id);
    setSelectedIndex(0);
  }

  async function handleStart() {
    if (!mjaiText.trim()) {
      setError(t("请先上传或粘贴 MJAI 牌谱"));
      return;
    }
    if (!modelId) {
      setError(t("请先选择一个可用模型"));
      return;
    }
    setError("");
    setSubmitting(true);
    setJob(null);
    setReport(null);
    try {
      const started = await api.startReview({
        mjai_jsonl: mjaiText,
        model_id: modelId,
        compare_model_id: compareModelId || undefined,
        seat,
        mode,
        top_k: 5,
      });
      activeJobId.current = started.job_id;
      setJob({
        job_id: started.job_id,
        status: "running",
        progress_done: 0,
        progress_total: 0,
        error: null,
        report: null,
      });
    } catch (e) {
      setSubmitting(false);
      setError((e as Error).message);
    }
  }

  async function handleCancel() {
    if (!job || activeJobId.current !== job.job_id) return;
    activeJobId.current = null;
    try {
      const res = await api.cancelReview(job.job_id);
      setJob((old) => old ? { ...old, status: res.status as ReviewJobStatus["status"] } : null);
    } catch (e) {
      setError((e as Error).message);
    } finally {
      setSubmitting(false);
    }
  }

  const filteredDecisions = useMemo(() => {
    if (!report) return [];
    return report.decisions.filter((d) => {
      if (focusSeat !== null && d.viewer !== focusSeat) return false;
      if (roundFilter !== null && d.round_id !== roundFilter) return false;
      if (filter === "key") return d.is_key_decision;
      if (filter === "mistake") return d.actual.severity === "mistake" || d.actual.severity === "notable";
      if (filter === "meld_riichi") return isMeldOrRiichi(d);
      if (filter === "divergent") return Boolean(d.comparison && !d.comparison.top1_agree);
      return true;
    });
  }, [report, filter, roundFilter, focusSeat]);

  const currentDecision = filteredDecisions[selectedIndex] ?? filteredDecisions[0] ?? null;
  const doraSet = new Set(currentDecision?.table_snapshot.dora_indicators.map(doraFromIndicator));

  useEffect(() => {
    if (selectedIndex >= filteredDecisions.length && filteredDecisions.length > 0) {
      setSelectedIndex(0);
    }
  }, [filteredDecisions.length, selectedIndex]);

  useLayoutEffect(() => {
    const list = decisionList.current;
    const row = list?.children[selectedIndex];
    if (!list || !row || !currentDecision) return;
    // Keep the selected row in the list when it switches from vertical to
    // horizontal. Scrolling the document would move the hand off screen.
    const reveal = () => {
      const box = list.getBoundingClientRect();
      const item = row.getBoundingClientRect();
      if (item.top < box.top) list.scrollTop += item.top - box.top;
      if (item.bottom > box.bottom) list.scrollTop += item.bottom - box.bottom;
      if (item.left < box.left) list.scrollLeft += item.left - box.left;
      if (item.right > box.right) list.scrollLeft += item.right - box.right;
    };
    reveal();
    const observer = new ResizeObserver(reveal);
    observer.observe(list);
    return () => observer.disconnect();
  }, [currentDecision, selectedIndex]);

  useLayoutEffect(() => {
    if (!report || filteredDecisions.length === 0) return;
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.ctrlKey || e.metaKey || e.altKey) return;
      const tag = (e.target as HTMLElement | null)?.tagName;
      if (tag === "INPUT" || tag === "TEXTAREA" || tag === "SELECT") return;
      let delta = 0;
      if (e.key === "ArrowLeft" || e.key === "k" || e.key === "K") {
        delta = -1;
      } else if (e.key === "ArrowRight" || e.key === "j" || e.key === "J") {
        delta = 1;
      } else {
        return;
      }
      e.preventDefault();
      setSelectedIndex((prev) => Math.max(0, Math.min(filteredDecisions.length - 1, prev + delta)));
    };
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, [report, filteredDecisions.length]);

  const handTileProbMap = useMemo(() => {
    const map = new Map<string, { prob: number; isBest: boolean; isActual: boolean }>();
    if (!currentDecision) return map;
    // The same face can be both in hand and freshly drawn. Also keep the
    // actual choice visible when it falls outside the returned top K.
    const candidates = [...currentDecision.top_k, { ...currentDecision.actual, is_actual: true }];
    for (const cand of candidates) {
      const parsed = parseActionVisual(cand.action, t);
      if (!parsed.isDiscardLike || !parsed.primaryTile) continue;
      const source = cand.action.args.length < 2 ? "?" : parsed.tsumogiri ? "D" : "H";
      const key = parsed.primaryTile + ":" + source;
      const prev = map.get(key);
      map.set(key, {
        prob: Math.max(prev?.prob ?? 0, cand.prob),
        isBest: cand.rank === 1 || Boolean(prev?.isBest),
        isActual: cand.is_actual || Boolean(prev?.isActual),
      });
    }
    return map;
  }, [currentDecision, t]);

  const roundChips = useMemo(() => {
    if (!report) return [];
    const seen = new Map<number, string>();
    for (const d of report.decisions) {
      if (!seen.has(d.round_id)) seen.set(d.round_id, d.round_label);
    }
    return Array.from(seen.entries()).map(([round_id, label]) => ({ round_id, label }));
  }, [report]);

  const reasonLabel = (r: string) => {
    const map: Record<string, string> = {
      high_entropy: t("多选分歧"),
      close_top2: t("前二接近"),
      riichi_available: t("立直抉择"),
      meld_available: t("吃碰杠抉择"),
      win_available: t("和牌抉择"),
      against_riichi: t("防立直"),
      discard_dora_candidate: t("涉及宝牌"),
    };
    return map[r] || r;
  };

  const severityLabel = (s: ReviewDecision["actual"]["severity"]) => {
    const map: Record<ReviewDecision["actual"]["severity"], string> = {
      match: t("最佳选择"),
      minor: t("可接受"),
      notable: t("有更好的打法"),
      mistake: t("明显失误"),
    };
    return map[s];
  };

  return (
    <div className={`review-page ${report ? "has-report" : "is-importing"}`}>
      <div className="review-header">
        <div className="review-header-left">
          <button type="button" className="button light" onClick={onBack}>
            <ArrowLeft size={16} />
            {t("返回大厅")}
          </button>
          <div>
            <h1>{t("牌谱复盘")}</h1>
            {!report && <p>{t("逐手对照实战与 AI 的选择，找出值得回看的局面。")}</p>}
          </div>
        </div>
        <div className="review-header-actions">
          {report && (
            <>
              <button
                type="button"
                className="button subtle"
                onClick={() => downloadBlob("review-report.json", JSON.stringify(report, null, 2), "application/json")}
              >
                <Download size={14} /> {t("导出报告 JSON")}
              </button>
              <button
                type="button"
                className="button subtle"
                onClick={() => downloadBlob("paipu.jsonl", mjaiText, "application/x-ndjson")}
              >
                <Download size={14} /> {t("导出 MJAI")}
              </button>
              <button type="button" className="button subtle" onClick={() => setConfigOpen((v) => !v)}>
                <RotateCcw size={14} /> {configOpen ? t("收起配置") : t("重新配置")}
              </button>
            </>
          )}
          <button type="button" className="button subtle" onClick={onRefreshCatalog}>
            <RefreshCw size={14} /> {t("刷新模型")}
          </button>
        </div>
      </div>

      {error && (
        <div className="error-banner" role="alert">
          <span>{error}</span>
          <button type="button" aria-label={t("关闭提示")} onClick={() => setError("")}>
            <X size={16} />
          </button>
        </div>
      )}

      {configOpen && (
        <section className="review-config panel">
          <div className="review-config-grid">
            <div className="review-mjai-input">
              <h2><Layers3 size={21} />{t("牌谱文件 / 文本")}</h2>
              <label className={`review-upload-btn ${dragging ? "dragging" : ""}`}
                onDragOver={(event) => { event.preventDefault(); setDragging(true); }}
                onDragLeave={() => setDragging(false)}
                onDrop={(event) => {
                  event.preventDefault();
                  setDragging(false);
                  void importLog(event.dataTransfer.files[0]);
                }}>
                {mjaiText.trim() ? <FileCheck2 size={30} /> : <FileUp size={30} />}
                <strong>{fileName || (mjaiText.trim() ? t("已载入牌谱") : t("导入牌谱文件"))}</strong>
                <small>{t("点击选择或拖入文件")}</small>
                <input
                  type="file"
                  accept=".jsonl,.txt,.json"
                  className="sr-only"
                  aria-label={t("导入牌谱文件")}
                  disabled={submitting}
                  onChange={(e) => { void importLog(e.target.files?.[0]); e.target.value = ""; }}
                />
              </label>
              <div className="review-field-head">
                <label htmlFor="review-mjai-textarea">{t("粘贴牌谱")}</label>
                <small>MJAI JSONL · JSON · {t("天凤")}</small>
              </div>
              <textarea
                id="review-mjai-textarea"
                rows={5}
                disabled={submitting || importing}
                placeholder={t("粘贴或导入对局记录（支持 MJAI JSONL / JSON 数组 / 公开天凤 JSON）")}
                value={mjaiText}
                onChange={(e) => { setMjaiText(e.target.value); setFileName(""); }}
              />
            </div>

            <div className="review-settings-col">
              <h2><SlidersHorizontal size={21} />{t("分析设置")}</h2>
              <label>
                <span>{t("分析用 AI")}</span>
                <select value={modelId} onChange={(e) => setModelId(e.target.value)} disabled={submitting}>
                  {selectableModels.length === 0 && (
                    <option value="">{t("暂无可用模型，请检查模型目录")}</option>
                  )}
                  {selectableModels.map((m) => (
                    <option key={m.id} value={m.id}>{m.label}</option>
                  ))}
                </select>
              </label>

              <label>
                <span>{t("对比模型（可选）")}</span>
                <select value={compareModelId} onChange={(e) => setCompareModelId(e.target.value)} disabled={submitting}>
                  <option value="">{t("不开启模型对比")}</option>
                  {selectableModels.map((m) => (
                    <option key={m.id} value={m.id}>{m.label}</option>
                  ))}
                </select>
              </label>

              <div className="review-inline-fields">
                <label>
                  <span>{t("复盘玩家")}</span>
                  <select value={seat} onChange={(e) => setSeat(e.target.value)} disabled={submitting}>
                    <option value="all">{t("全部四席")}</option>
                    {[0, 1, 2, 3].map((s) => (
                      <option key={s} value={String(s)}>{names[s]} ({seatWinds[s]})</option>
                    ))}
                  </select>
                </label>

                <label>
                  <span>{t("对局模式")}</span>
                  <select value={mode} onChange={(e) => setMode(e.target.value as Mode)} disabled={submitting}>
                    <option value="hanchan">{t("半庄战")}</option>
                    <option value="tonpuu">{t("东风战")}</option>
                    <option value="single">{t("单局练习")}</option>
                  </select>
                </label>
              </div>


              <div className="review-start-row">
                <button
                  type="button"
                  className="button primary"
                  disabled={submitting || importing || !mjaiText.trim() || !modelId}
                  onClick={() => void handleStart()}
                >
                  {submitting ? <LoaderCircle size={16} className="spin" /> : <Play size={16} />}
                  {submitting ? t("正在分析决策...") : t("开始复盘分析")}
                </button>
                {submitting && job?.status === "running" && (
                  <button type="button" className="button light" onClick={() => void handleCancel()}>
                    {t("取消分析")}
                  </button>
                )}
              </div>

              {job && job.status === "running" && (
                <div className="review-progress" role="status">
                  <div className="review-progress-bar">
                    <span
                      style={{
                        width: job.progress_total > 0
                          ? `${Math.min(100, Math.round((job.progress_done / job.progress_total) * 100))}%`
                          : "12%",
                      }}
                    />
                  </div>
                  <small>
                    {job.progress_total > 0
                      ? t("已分析 {done} / {total} 步", { done: job.progress_done, total: job.progress_total })
                      : t("正在读取牌谱并启动 AI...")}
                  </small>
                </div>
              )}
            </div>
          </div>
        </section>
      )}

      {report && (
        <div className="review-report">
          <section className="review-summary-strip">
            <div className="review-kpi">
              <small>{t("分析步数")}</small>
              <strong>{report.overall_summary.decisions_analyzed}</strong>
            </div>
            <div className="review-kpi">
              <small>{t("首选一致率")}</small>
              <strong>{pct(report.overall_summary.top1_agreement)}</strong>
            </div>
            <div className="review-kpi">
              <small>{t("前三一致率")}</small>
              <strong>{pct(report.overall_summary.top3_agreement)}</strong>
            </div>
            <div className="review-kpi">
              <small>{t("AI 契合度")}</small>
              <strong>{fitScorePct(report.overall_summary.mean_nll)}</strong>
            </div>
            <div className="review-kpi">
              <small>{t("局面分歧度")}</small>
              <strong>{spreadLabel(report.overall_summary.mean_entropy, t)}</strong>
            </div>
            <div className="review-kpi is-warn">
              <small>{t("疑问手")}</small>
              <strong>{report.overall_summary.mistake_count}</strong>
            </div>
            <div className="review-kpi">
              <small>{t("胜负手")}</small>
              <strong>{report.overall_summary.key_decision_count}</strong>
            </div>
          </section>

          <div className="review-round-pills">
            <select value={focusSeat ?? ""} aria-label={t("复盘玩家")} onChange={(e) => {
              setFocusSeat(e.target.value === "" ? null : Number(e.target.value));
              setSelectedIndex(0);
            }}>
              <option value="">{t("全部四席")}</option>
              {report.seats.map((s) => <option key={s} value={s}>{names[s]}</option>)}
            </select>
            <button type="button" aria-pressed={roundFilter === null} onClick={() => selectRound(null)}>
              {t("显示全部局")}
            </button>
            {roundChips.map((p) => (
              <button key={p.round_id} type="button" className="review-round-chip"
                aria-pressed={roundFilter === p.round_id} onClick={() => selectRound(p.round_id)}>
                {p.label}
              </button>
            ))}
          </div>

          <div className="review-workspace">
            <aside className="review-list-panel panel">
              <div className="review-filter-bar">
                {([
                  ["all", t("全部")],
                  ["key", t("重要局面")],
                  ["mistake", t("疑问手/偏差")],
                  ["meld_riichi", t("立直/副露")],
                  ...(report.comparison_enabled ? [["divergent", t("模型分歧")] as const] : []),
                ] as const).map(([key, label]) => (
                  <button
                    key={key}
                    type="button"
                    aria-pressed={filter === key}
                    className={`review-filter-btn ${filter === key ? "is-active" : ""}`}
                    onClick={() => {
                      setFilter(key);
                      setSelectedIndex(0);
                    }}
                  >
                    {label}
                  </button>
                ))}
              </div>

              <div className="review-nav-bar">
                <span>{t("出牌记录")} <b>{currentDecision ? selectedIndex + 1 : 0}</b> / {filteredDecisions.length}</span>
                <div>
                  <button
                    type="button"
                    aria-label={t("上一手")}
                    disabled={selectedIndex <= 0}
                    onClick={() => setSelectedIndex((i) => Math.max(0, i - 1))}
                  >
                    <ChevronLeft size={16} />
                  </button>
                  <button
                    type="button"
                    aria-label={t("下一手")}
                    disabled={selectedIndex >= filteredDecisions.length - 1}
                    onClick={() => setSelectedIndex((i) => Math.min(filteredDecisions.length - 1, i + 1))}
                  >
                    <ChevronRight size={16} />
                  </button>
                </div>
              </div>

              {filteredDecisions.length > 1 && (
                <input type="range" className="review-scrub" aria-label={t("跳转到第几手")}
                  min={1} max={filteredDecisions.length} value={selectedIndex + 1}
                  onChange={(e) => setSelectedIndex(Number(e.target.value) - 1)} />
              )}

              <div ref={decisionList} className="review-decision-list" role="listbox" aria-label={t("出牌记录")}>
                {filteredDecisions.length === 0 ? (
                  <p className="muted">{t("当前筛选条件下没有决策。")}</p>
                ) : (
                  filteredDecisions.map((d, idx) => (
                    <button
                      key={d.decision_index}
                      type="button"
                      role="option"
                      aria-selected={idx === selectedIndex}
                      className={`review-decision-item severity-${d.actual.severity} ${idx === selectedIndex ? "is-selected" : ""}`}
                      onClick={() => setSelectedIndex(idx)}
                    >
                      <div className="review-decision-item-top">
                        <span>#{d.decision_index + 1} · {d.round_label} · {names[d.viewer]}</span>
                        <span className={`review-sev-tag severity-${d.actual.severity}`}>
                          {severityLabel(d.actual.severity)}
                        </span>
                      </div>
                      <div className="review-decision-item-visual">
                        <span className="review-item-pair">
                          <small>{t("实战")}</small>
                          <ActionTilesChip action={d.actual.action} fallback={d.actual.label} t={t} />
                        </span>
                        {d.top_k[0] && (
                          <span className="review-item-pair">
                            <small>{t("AI 推荐")}</small>
                            <ActionTilesChip action={d.top_k[0].action} fallback={d.top_k[0].label} t={t} />
                            <em>{pct(d.top_k[0].prob, 0)}</em>
                          </span>
                        )}
                      </div>
                    </button>
                  ))
                )}
              </div>
            </aside>

            <section className="review-detail-panel panel">
              {currentDecision ? (
                <>
                  <div className="review-snapshot-card">
                    <div className="review-snapshot-meta">
                      <div>
                        <strong>{currentDecision.round_label}</strong>
                        <span>#{currentDecision.decision_index + 1} · {names[currentDecision.viewer]}</span>
                        <span>{t("{count} 本场", { count: currentDecision.table_snapshot.honba })}</span>
                        <span>{t("供托")} {currentDecision.table_snapshot.kyotaku}</span>
                        <span>{t("余牌")} {currentDecision.table_snapshot.live_remaining}</span>
                      </div>
                      <div className="review-snapshot-dora">
                        <small>{t("宝牌指示")}</small>
                        {currentDecision.table_snapshot.dora_indicators.map((tile, i) => (
                          <Tile key={i} tile={tile} small />
                        ))}
                      </div>
                    </div>

                    {currentDecision.table_snapshot.response_window && currentDecision.table_snapshot.response_trigger && (
                      <div className="review-trigger-banner">
                        <AlertTriangle size={14} />
                        <span>
                          {t("响应窗口：{seat} 切/杠 {tile}", {
                            seat: names[currentDecision.table_snapshot.response_trigger.source],
                            tile: currentDecision.table_snapshot.response_trigger.tile,
                          })}
                        </span>
                      </div>
                    )}

                    {(() => {
                      const viewerPlayer = currentDecision.table_snapshot.players.find(
                        (p) => p.seat === currentDecision.viewer,
                      );
                      if (!viewerPlayer?.hand) return null;
                      const renderHandTile = (tile: string, ti: number, isDrawn: boolean) => {
                        const info = handTileProbMap.get(`${tile}:${isDrawn ? "D" : "H"}`) ?? handTileProbMap.get(tile + ":?");
                        const barH = info ? Math.max(4, Math.round(info.prob * 28)) : 0;
                        return (
                          <span
                            key={`${isDrawn ? "drawn" : "hand"}-${ti}-${tile}`}
                            className={`review-hand-slot ${isDrawn ? "drawn-tile" : ""} ${info?.isBest ? "is-ai-best" : ""} ${info?.isActual ? "is-actual-played" : ""}`}
                          >
                            {info ? (
                              <span className="review-tile-meter" aria-hidden="true">
                                <small>{Math.round(info.prob * 100)}%</small>
                                <i style={{ height: `${barH}px` }} />
                              </span>
                            ) : (
                              <span className="review-tile-meter is-empty" aria-hidden="true" />
                            )}
                            <Tile tile={tile} dora={isDoraTile(tile, doraSet)} />
                          </span>
                        );
                      };
                      return (
                        <div className="review-viewer-hand">
                          <div className="review-viewer-hand-head">
                            <small>{t("{seat}手牌（附带 AI 推荐概率）", { seat: names[currentDecision.viewer] })}</small>
                            <div className="review-hand-legend">
                              <span className="legend-best"><i />{t("AI 首选")}</span>
                              <span className="legend-actual"><i />{t("实战选择")}</span>
                            </div>
                          </div>
                          <div className="review-hand-tiles">
                            {viewerPlayer.hand.map((tile, ti) => renderHandTile(tile, ti, false))}
                            {viewerPlayer.drawn && renderHandTile(viewerPlayer.drawn, 0, true)}
                          </div>
                        </div>
                      );
                    })()}
                  </div>

                  <div className="review-policy-card">
                    <div className="review-policy-head">
                      <div className="review-policy-actual">
                        <h3>
                          <span>{t("实战选择")}</span>
                          <ActionTilesChip action={currentDecision.actual.action} fallback={currentDecision.actual.label} t={t} />
                          <em className="review-actual-prob">{pct(currentDecision.actual.prob)}</em>
                        </h3>
                      </div>
                      {currentDecision.top_k[0] && (
                        <div className="review-policy-actual is-recommended">
                          <h3>
                            <span>{t("AI 首选")}</span>
                            <ActionTilesChip action={currentDecision.top_k[0].action} fallback={currentDecision.top_k[0].label} t={t} />
                            <em className="review-actual-prob">{pct(currentDecision.top_k[0].prob)}</em>
                          </h3>
                        </div>
                      )}
                      <div className="review-policy-stats">
                        <span className={`review-sev-tag severity-${currentDecision.actual.severity}`}>
                          {severityLabel(currentDecision.actual.severity)}
                        </span>
                        <span>{t("AI 第 {rank} 选 / 共 {total} 项", { rank: currentDecision.actual.rank, total: currentDecision.num_legal })}</span>
                        <span>{t("局面分歧度")}: {spreadLabel(currentDecision.entropy, t)}</span>
                        {currentDecision.actual.rank > 1 && currentDecision.top_k[0] && (
                          <span className="review-gap-badge">
                            {t("支持率差距 {gap}%", {
                              gap: Math.max(0, (currentDecision.top_k[0].prob - currentDecision.actual.prob) * 100).toFixed(1),
                            })}
                          </span>
                        )}
                      </div>
                    </div>

                    {currentDecision.key_reasons.length > 0 && (
                      <div className="review-reason-tags">
                        <Tag size={13} />
                        {currentDecision.key_reasons.map((r) => (
                          <span key={r}>{reasonLabel(r)}</span>
                        ))}
                      </div>
                    )}

                    <div className="review-topk-header">
                      <small>{t("AI 推荐分布（越长代表 AI 越支持）")}</small>
                      {currentDecision.comparison && (
                        <span className="review-compare-metrics">
                          <em className={`review-agree-pill ${currentDecision.comparison.top1_agree ? "is-agree" : "is-diff"}`}>
                            {currentDecision.comparison.top1_agree ? t("首选一致") : t("首选分歧")}
                          </em>
                          <span>TV {currentDecision.comparison.tv_distance.toFixed(3)}</span>
                          <span>JS {currentDecision.comparison.js_divergence.toFixed(3)}</span>
                        </span>
                      )}
                    </div>
                    {currentDecision.comparison ? (
                      <div className="review-compare-cols">
                        <div className="review-compare-col">
                          <div className="review-compare-col-title">
                            <strong>A · {report.comparison_models?.a.label || "Model A"}</strong>
                            <small>Rank #{currentDecision.actual.rank}</small>
                          </div>
                          <div className="review-topk-bars">
                            {currentDecision.top_k.map((cand) => (
                              <div
                                key={`a-${cand.rank}-${cand.label}`}
                                className={`review-topk-row ${cand.rank === 1 ? "is-top1" : ""} ${cand.is_actual ? "is-actual" : ""}`}
                              >
                                <div className="review-topk-label">
                                  <span className="review-topk-rank">#{cand.rank}</span>
                                  <ActionTilesChip action={cand.action} fallback={cand.label} t={t} />
                                  {cand.rank === 1 && <em className="review-pill-best">{t("AI 首选")}</em>}
                                  {cand.is_actual && <small className="review-pill-actual">{t("实战")}</small>}
                                </div>
                                <div className="review-topk-track">
                                  <span style={{ width: `${Math.max(3, Math.round(cand.prob * 100))}%` }} />
                                </div>
                                <strong className="review-topk-prob">{pct(cand.prob)}</strong>
                              </div>
                            ))}
                          </div>
                        </div>

                        <div className="review-compare-col">
                          <div className="review-compare-col-title">
                            <strong>B · {report.comparison_models?.b.label || "Model B"}</strong>
                            <small>Rank #{currentDecision.comparison.actual_b.rank}</small>
                          </div>
                          <div className="review-topk-bars">
                            {currentDecision.comparison.top_k_b.map((cand) => (
                              <div
                                key={`b-${cand.rank}-${cand.label}`}
                                className={`review-topk-row ${cand.rank === 1 ? "is-top1" : ""} ${cand.is_actual ? "is-actual" : ""}`}
                              >
                                <div className="review-topk-label">
                                  <span className="review-topk-rank">#{cand.rank}</span>
                                  <ActionTilesChip action={cand.action} fallback={cand.label} t={t} />
                                  {cand.rank === 1 && <em className="review-pill-best">{t("AI 首选")}</em>}
                                  {cand.is_actual && <small className="review-pill-actual">{t("实战")}</small>}
                                </div>
                                <div className="review-topk-track">
                                  <span style={{ width: `${Math.max(3, Math.round(cand.prob * 100))}%` }} />
                                </div>
                                <strong className="review-topk-prob">{pct(cand.prob)}</strong>
                              </div>
                            ))}
                          </div>
                        </div>
                      </div>
                    ) : (
                      <div className="review-topk-bars">
                        {currentDecision.top_k.map((cand) => (
                          <div
                            key={`${cand.rank}-${cand.label}`}
                            className={`review-topk-row ${cand.rank === 1 ? "is-top1" : ""} ${cand.is_actual ? "is-actual" : ""}`}
                          >
                            <div className="review-topk-label">
                              <span className="review-topk-rank">#{cand.rank}</span>
                              <ActionTilesChip action={cand.action} fallback={cand.label} t={t} />
                              {cand.rank === 1 && <em className="review-pill-best">{t("AI 首选")}</em>}
                              {cand.is_actual && <small className="review-pill-actual">{t("实战")}</small>}
                            </div>
                            <div className="review-topk-track">
                              <span style={{ width: `${Math.max(3, Math.round(cand.prob * 100))}%` }} />
                            </div>
                            <strong className="review-topk-prob">{pct(cand.prob)}</strong>
                          </div>
                        ))}
                      </div>
                    )}
                  </div>

                  <div className="review-mini-players">
                    {currentDecision.table_snapshot.players.map((p) => (
                      <div
                        key={p.seat}
                        className={`review-mini-seat ${p.seat === currentDecision.viewer ? "is-viewer" : ""}`}
                      >
                        <div className="review-mini-seat-head">
                          <span>
                            <b>{seatWinds[(p.seat - (currentDecision.table_snapshot.players.findIndex((x) => x.dealer)) + 4) % 4]}</b>
                            {names[p.seat]}
                            {p.dealer && <em className="review-badge-gold">{t("庄")}</em>}
                            {p.riichi && <em className="review-badge-crimson">{t("立直")}</em>}
                          </span>
                          <strong>{p.score.toLocaleString(locale)}</strong>
                        </div>
                        <div className="review-mini-river">
                          {p.river.map((r, ri) => (
                            <Tile key={ri} tile={r.tile} small dora={!r.called && isDoraTile(r.tile, doraSet)} sideways={r.riichi} dim={r.called} />
                          ))}
                        </div>
                        {p.melds.length > 0 && (
                          <div className="review-mini-melds">
                            {p.melds.map((m, mi) => (
                              <span key={mi} className="review-meld-group">
                                {m.tiles.map((mt, mti) => (
                                  <Tile key={mti} tile={mt} small dora={isDoraTile(mt, doraSet)} />
                                ))}
                              </span>
                            ))}
                          </div>
                        )}
                      </div>
                    ))}
                  </div>
                </>
              ) : (
                <p className="muted">{t("当前筛选条件下没有决策。")}</p>
              )}
            </section>
          </div>
          <section className="review-seats-row">
            {[0, 1, 2, 3].map((s) => {
              const ss = report.seat_summaries[String(s)];
              if (!ss) return null;
              return (
                <button type="button" aria-pressed={focusSeat === s}
                  key={s}
                  className={`review-seat-card ${focusSeat === s ? "is-active" : ""}`}
                  onClick={() => { setFocusSeat(focusSeat === s ? null : s); setSelectedIndex(0); }}
                >
                  <div className="review-seat-head">
                    <span className="review-seat-dot" style={{ background: SEAT_COLORS[s] }} />
                    <strong>{names[s]}</strong>
                    <span className="review-rank-pill">#{ss.final_rank}</span>
                  </div>
                  <div className="review-seat-metrics">
                    <span>{ss.final_score.toLocaleString(locale)}</span>
                    <span>{t("首选一致率")} {pct(ss.top1_agreement)}</span>
                    <span>{t("疑问手")} {ss.mistake_count}</span>
                  </div>
                </button>
              );
            })}
          </section>

          {report.comparison_enabled && report.comparison_summary && (
            <section className="review-compare-banner panel" aria-label={t("双模型复盘对比摘要")}>
              <div className="review-compare-head">
                <strong>
                  {t("双模型对比")}: {report.comparison_models?.a.label || "Model A"} vs {report.comparison_models?.b.label || "Model B"}
                </strong>
                <span>
                  {t("B 模型首选一致率")} {pct(report.comparison_summary.model_b.top1_agreement)} ·{" "}
                  {t("B 模型 AI 契合度")} {fitScorePct(report.comparison_summary.model_b.mean_nll)}
                </span>
              </div>
              <div className="review-summary-strip">
                <div className="review-kpi">
                  <small>{t("模型间首选一致")}</small>
                  <strong>{pct(report.comparison_summary.top1_agreement_ab)}</strong>
                </div>
                <div className="review-kpi is-warn">
                  <small>{t("首选分歧手数")}</small>
                  <strong>{report.comparison_summary.top1_disagreement_count}</strong>
                </div>
                <div className="review-kpi">
                  <small>{t("平均 TV 距离")}</small>
                  <strong>{(report.comparison_summary.mean_tv_distance ?? 0).toFixed(3)}</strong>
                </div>
                <div className="review-kpi">
                  <small>{t("平均 JS 散度")}</small>
                  <strong>{(report.comparison_summary.mean_js_divergence ?? 0).toFixed(3)}</strong>
                </div>
              </div>
            </section>
          )}
        </div>
      )}
    </div>
  );
}
