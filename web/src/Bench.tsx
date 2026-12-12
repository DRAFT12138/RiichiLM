import { ArrowLeft, Award, BarChart3, Download, FileText, RefreshCw, ShieldAlert, ShieldCheck, X } from "lucide-react";
import { useCallback, useEffect, useRef, useState } from "react";
import * as api from "./api";
import { useI18n } from "./i18n";
import type { BenchKind, BenchRunDetail, BenchRunSummary } from "./types";

type KindFilter = "all" | BenchKind;

const MODEL_COLORS = ["#28d18c", "#eccb82", "#5fa8ff", "#ef6b6b", "#b695ff", "#f59e6c"] as const;

function num(v: unknown): number | null {
  return typeof v === "number" && Number.isFinite(v) ? v : null;
}

function fmtPct(v: unknown, digits = 2): string {
  const n = num(v);
  return n === null ? "—" : `${(n * 100).toFixed(digits)}%`;
}

function fmtNum(v: unknown, digits = 3): string {
  const n = num(v);
  return n === null ? "—" : n.toFixed(digits);
}

function fmtSignedPct(v: unknown, digits = 2): string {
  const n = num(v);
  if (n === null) return "—";
  const s = (n * 100).toFixed(digits);
  return n >= 0 ? `+${s}%` : `${s}%`;
}

function downloadJson(filename: string, obj: unknown) {
  const blob = new Blob([JSON.stringify(obj, null, 2)], { type: "application/json" });
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = filename;
  document.body.appendChild(a);
  a.click();
  document.body.removeChild(a);
  URL.revokeObjectURL(url);
}

function StyleRadarSvg({ models }: { models: Record<string, any>[] }) {
  const { t } = useI18n();
  const axes = [
    { key: "aggression_push", label: t("对攻押注") },
    { key: "call_speed", label: t("副露速度") },
    { key: "riichi_tendency", label: t("立直倾向") },
    { key: "defense_caution", label: t("守备谨慎") },
    { key: "tile_efficiency", label: t("最大进张") },
    { key: "decisiveness", label: t("果断度") },
  ] as const;

  const normalize = (fp: Record<string, any> | undefined, key: string, useExpert = false): number => {
    if (!fp) return 0;
    if (key === "aggression_push") {
      const r = num(useExpert ? fp.aggression_push?.expert_push_rate : fp.aggression_push?.model_push_rate);
      return r === null ? 0.5 : Math.max(0, Math.min(1, r));
    }
    if (key === "call_speed") {
      const r = num(useExpert ? fp.call_speed?.expert_call_rate : fp.call_speed?.model_expected_call_rate);
      return r === null ? 0.5 : Math.max(0, Math.min(1, r * 2));
    }
    if (key === "riichi_tendency") {
      const r = num(useExpert ? fp.riichi_tendency?.expert_riichi_rate : fp.riichi_tendency?.model_expected_riichi_rate);
      return r === null ? 0.5 : Math.max(0, Math.min(1, r * 2));
    }
    if (key === "defense_caution") {
      const r = num(useExpert ? fp.defense_caution?.expert_genbutsu_rate : fp.defense_caution?.model_expected_genbutsu_rate);
      return r === null ? 0.5 : Math.max(0, Math.min(1, r));
    }
    if (key === "tile_efficiency") {
      const r = num(fp.tile_efficiency?.max_ukeire_rate);
      return r === null ? 0.5 : Math.max(0, Math.min(1, r));
    }
    const r = num(fp.decisiveness?.decisiveness_index ?? fp.decisiveness?.mean_decisiveness);
    return r === null ? 0.5 : Math.max(0, Math.min(1, r));
  };

  const cx = 190;
  const cy = 165;
  const maxR = 108;
  const ptAt = (axisIdx: number, val: number) => {
    const angle = -Math.PI / 2 + (axisIdx * 2 * Math.PI) / 6;
    const r = 14 + val * (maxR - 14);
    return [cx + r * Math.cos(angle), cy + r * Math.sin(angle)] as const;
  };
  const polygonPoints = (vals: number[]) =>
    vals.map((v, i) => {
      const [x, y] = ptAt(i, v);
      return `${x.toFixed(1)},${y.toFixed(1)}`;
    }).join(" ");

  const firstFp = models[0]?.metrics?.style_fingerprint;
  const expertVals = axes.map((a) => normalize(firstFp, a.key, true));

  return (
    <div className="bench-radar-wrap">
      <svg viewBox="0 0 380 330" className="bench-radar-svg" role="img" aria-label={t("六维客观风格指纹雷达图")}>
        {[0.25, 0.5, 0.75, 1].map((ring) => (
          <polygon
            key={ring}
            points={polygonPoints(axes.map(() => ring))}
            fill="none"
            stroke="rgba(168,206,198,0.16)"
            strokeWidth={1}
          />
        ))}
        {axes.map((a, i) => {
          const [x, y] = ptAt(i, 1);
          const angle = -Math.PI / 2 + (i * 2 * Math.PI) / 6;
          const lx = cx + (maxR + 24) * Math.cos(angle);
          const ly = cy + (maxR + 20) * Math.sin(angle);
          return (
            <g key={a.key}>
              <line x1={cx} y1={cy} x2={x} y2={y} stroke="rgba(168,206,198,0.18)" strokeWidth={1} />
              <text
                x={lx}
                y={ly + 4}
                textAnchor={Math.cos(angle) > 0.25 ? "start" : Math.cos(angle) < -0.25 ? "end" : "middle"}
                fill="#cfe0df"
                fontSize="11"
              >
                {a.label}
              </text>
            </g>
          );
        })}
        {firstFp && (
          <polygon
            points={polygonPoints(expertVals)}
            fill="rgba(236,203,130,0.08)"
            stroke="#eccb82"
            strokeWidth={1.6}
            strokeDasharray="4 3"
          />
        )}
        {models.map((row, idx) => {
          const color = MODEL_COLORS[idx % MODEL_COLORS.length];
          const vals = axes.map((a) => normalize(row?.metrics?.style_fingerprint, a.key, false));
          return (
            <polygon
              key={row.identity?.label || idx}
              points={polygonPoints(vals)}
              fill={color}
              fillOpacity={0.14}
              stroke={color}
              strokeWidth={2.2}
            />
          );
        })}
      </svg>
      <div className="bench-radar-legend">
        <span className="bench-legend-item">
          <i className="is-expert" /> {t("人类专家参照")}
        </span>
        {models.map((row, idx) => (
          <span key={row.identity?.label || idx} className="bench-legend-item">
            <i style={{ background: MODEL_COLORS[idx % MODEL_COLORS.length] }} />
            {row.identity?.label || `Model ${idx + 1}`}
          </span>
        ))}
      </div>
    </div>
  );
}

function EstimateRow({ label, value, low, high, xAt, y, width, color, digits, signed, pvalue }: {
  label: string; value: number | null; low: number | null; high: number | null;
  xAt: (value: number) => number; y: number; width: number; color: string;
  digits: number; signed?: boolean; pvalue?: number | null;
}) {
  const { t } = useI18n();
  const point = value === null ? t("无可用估计值") : (signed && value >= 0 ? "+" : "") + value.toFixed(digits);
  const p = pvalue == null || value === null ? "" : ` p=${pvalue.toFixed(3)}`;
  const interval = low !== null && high !== null
    ? t("95% 置信区间 [{low}, {high}]", { low, high })
    : t("95% 置信区间不可用");
  const description = value === null ? `${label} · ${point}` : `${label} · ${point}${p} · ${interval}`;
  return (
    <g role="img" aria-label={description}>
      <title>{description}</title>
      <text x={10} y={y + 4} fill="#cfe0df" fontSize="11">{label}</text>
      {value !== null && low !== null && high !== null && (
        <>
          <line x1={xAt(low)} y1={y} x2={xAt(high)} y2={y} stroke={color} strokeWidth={2.5} />
          <line x1={xAt(low)} y1={y - 5} x2={xAt(low)} y2={y + 5} stroke={color} strokeWidth={2} />
          <line x1={xAt(high)} y1={y - 5} x2={xAt(high)} y2={y + 5} stroke={color} strokeWidth={2} />
        </>
      )}
      {value !== null && <circle cx={xAt(value)} cy={y} r={4.2} fill={color} />}
      <text x={width - 10} y={y + 4} textAnchor="end" fill="#cfe0df" fontSize="11">{point}{p}</text>
    </g>
  );
}

function PairedCiForestSvg({ stats }: { stats: Record<string, any> }) {
  const { t } = useI18n();
  const rows = [
    { key: "rank_utility_delta", pkey: "rank_utility_pvalue", label: t("顺位效用 ΔU") },
    { key: "mean_rank_delta", pkey: "mean_rank_pvalue", label: t("均顺差 ΔRank") },
    { key: "avoid_fourth_delta", pkey: "avoid_fourth_pvalue", label: t("避四率差 ΔAvoid4") },
    { key: "net_points_delta", pkey: "net_points_pvalue", label: t("净得点差 ΔPts") },
  ].filter((item) => stats[item.key]);

  // Normalize rank metrics into [-1.2, +1.2] scale, displaying net_points on its own row textually.
  const chartRows = rows.filter((r) => r.key !== "net_points_delta");
  const w = 540;
  const rowH = 38;
  const h = Math.max(96, chartRows.length * rowH + 34);
  const padL = 138;
  const padR = 115;
  const plotW = w - padL - padR;

  let maxAbs = 0.2;
  for (const r of chartRows) {
    const ci = stats[r.key];
    for (const v of [ci.mean, ci.ci_low, ci.ci_high]) {
      const nv = num(v);
      if (nv !== null) maxAbs = Math.max(maxAbs, Math.abs(nv) * 1.15);
    }
  }
  const xAt = (v: number) => padL + ((v + maxAbs) / (2 * maxAbs)) * plotW;

  return (
    <svg viewBox={`0 0 ${w} ${h}`} className="bench-ci-svg" role="group" aria-label={t("95% 置信区间森林图")}>
      <line x1={xAt(0)} y1={10} x2={xAt(0)} y2={h - 24} stroke="rgba(236,203,130,0.45)" strokeDasharray="4 4" />
      <text x={xAt(0)} y={h - 6} textAnchor="middle" fill="#eccb82" fontSize="10">0</text>
      {chartRows.map((r, idx) => {
        const ci = stats[r.key];
        const mean = num(ci.mean);
        const positiveGood = mean !== null && (r.key === "mean_rank_delta" ? mean <= 0 : mean >= 0);
        return (
          <EstimateRow key={r.key} label={r.label} value={mean} low={num(ci.ci_low)} high={num(ci.ci_high)}
            xAt={xAt} y={26 + idx * rowH} width={w} color={positiveGood ? "#28d18c" : "#ef6b6b"}
            digits={3} signed pvalue={num(stats[r.pkey])} />
        );
      })}
    </svg>
  );
}

function LadderEloSvg({ leaderboard }: { leaderboard: Record<string, any>[] }) {
  const { t } = useI18n();
  if (leaderboard.length === 0) return <p className="muted">{t("无可用估计值")}</p>;

  let minE = 1400;
  let maxE = 1600;
  for (const r of leaderboard) {
    for (const v of [r.pl_elo, r.pl_elo_ci_low, r.pl_elo_ci_high]) {
      const nv = num(v);
      if (nv !== null) {
        minE = Math.min(minE, nv - 25);
        maxE = Math.max(maxE, nv + 25);
      }
    }
  }
  const w = 560;
  const rowH = 34;
  const h = Math.max(100, leaderboard.length * rowH + 38);
  const padL = 135;
  const padR = 90;
  const plotW = w - padL - padR;
  const xAt = (v: number) => padL + ((v - minE) / Math.max(1, maxE - minE)) * plotW;

  return (
    <svg viewBox={`0 0 ${w} ${h}`} className="bench-elo-svg" role="group" aria-label={t("Plackett-Luce Elo 95% 置信区间图")}>
      {1500 >= minE && 1500 <= maxE && (
        <>
          <line x1={xAt(1500)} y1={10} x2={xAt(1500)} y2={h - 24} stroke="rgba(236,203,130,0.45)" strokeDasharray="4 4" />
          <text x={xAt(1500)} y={h - 6} textAnchor="middle" fill="#eccb82" fontSize="10">1500</text>
        </>
      )}
      {leaderboard.map((r, idx) => (
        <EstimateRow key={r.label || idx} label={r.label} value={num(r.pl_elo)}
          low={num(r.pl_elo_ci_low)} high={num(r.pl_elo_ci_high)} xAt={xAt} y={24 + idx * rowH}
          width={w} color={MODEL_COLORS[idx % MODEL_COLORS.length]} digits={1} />
      ))}
    </svg>
  );
}

function NanikiruSection({ report }: { report: Record<string, any> }) {
  const { t } = useI18n();
  const models: Record<string, any>[] = report.models || [];
  return (
    <section className="bench-section panel">
      <div className="bench-section-head">
        <h3>{t("何切牌理基准")}</h3>
        <small>{t("题目数")}: {report.total_questions ?? "—"}</small>
      </div>
      <div className="bench-table-wrap">
        <table className="bench-table">
          <thead>
            <tr>
              <th>{t("模型")}</th>
              <th>Top-1↑</th>
              <th>Top-2↑</th>
              <th>Top-3↑</th>
              <th>NLL↓</th>
              <th>ECE↓</th>
              <th>Brier↓</th>
              <th>{t("最大进张率")}↑</th>
              <th>{t("向听倒退率")}↓</th>
              <th>{t("漏听率")}↓</th>
            </tr>
          </thead>
          <tbody>
            {models.map((row, idx) => {
              const ov = row.metrics?.overall || {};
              const eff = row.metrics?.efficiency?.overall || {};
              return (
                <tr key={row.identity?.label || idx}>
                  <td><strong>{row.identity?.label || `Model ${idx + 1}`}</strong></td>
                  <td>{fmtPct(ov.top1)}</td>
                  <td>{fmtPct(ov.top2)}</td>
                  <td>{fmtPct(ov.top3)}</td>
                  <td>{fmtNum(ov.nll, 4)}</td>
                  <td>{fmtNum(ov.ece, 4)}</td>
                  <td>{fmtNum(ov.brier, 4)}</td>
                  <td>{fmtPct(eff.max_ukeire_rate)}</td>
                  <td>{fmtPct(eff.shanten_regression_rate)}</td>
                  <td>{fmtPct(eff.missed_tenpai_rate)}</td>
                </tr>
              );
            })}
          </tbody>
        </table>
      </div>
    </section>
  );
}

function EfficiencySection({ report }: { report: Record<string, any> }) {
  const { t } = useI18n();
  const models: Record<string, any>[] = report.models || [];
  return (
    <section className="bench-section panel">
      <div className="bench-section-head">
        <h3>{t("纯规则引擎客观牌效 (Shanten & Ukeire)")}</h3>
      </div>
      <div className="bench-table-wrap">
        <table className="bench-table">
          <thead>
            <tr>
              <th>{t("模型")}</th>
              <th>{t("决策数")}</th>
              <th>{t("最大进张率")}↑</th>
              <th>{t("最小向听率")}↑</th>
              <th>{t("向听倒退率")}↓</th>
              <th>{t("均进张损失")}↓</th>
              <th>{t("漏听率")}↓</th>
              <th>0{t("向听")}</th>
              <th>1{t("向听")}</th>
              <th>2{t("向听")}</th>
              <th>3+{t("向听")}</th>
            </tr>
          </thead>
          <tbody>
            {models.map((row, idx) => {
              const eff = row.efficiency?.overall || {};
              const bs = row.efficiency?.by_shanten || {};
              return (
                <tr key={row.identity?.label || idx}>
                  <td><strong>{row.identity?.label || `Model ${idx + 1}`}</strong></td>
                  <td>{eff.decisions ?? "—"}</td>
                  <td>{fmtPct(eff.max_ukeire_rate)}</td>
                  <td>{fmtPct(eff.min_shanten_rate)}</td>
                  <td>{fmtPct(eff.shanten_regression_rate)}</td>
                  <td>{fmtNum(eff.mean_ukeire_loss, 3)}</td>
                  <td>{fmtPct(eff.missed_tenpai_rate)}</td>
                  <td>{fmtPct(bs["0"]?.max_ukeire_rate)}</td>
                  <td>{fmtPct(bs["1"]?.max_ukeire_rate)}</td>
                  <td>{fmtPct(bs["2"]?.max_ukeire_rate)}</td>
                  <td>{fmtPct(bs["3+"]?.max_ukeire_rate)}</td>
                </tr>
              );
            })}
          </tbody>
        </table>
      </div>
    </section>
  );
}

function OfflineSection({ report }: { report: Record<string, any> }) {
  const { t } = useI18n();
  const models: Record<string, any>[] = report.models || [];
  return (
    <section className="bench-section panel">
      <div className="bench-section-head">
        <h3>{t("离线专家多场景对齐与六维风格指纹")}</h3>
      </div>
      <div className="bench-offline-grid">
        <div className="bench-card-box">
          <h4>{t("六维客观风格指纹雷达")}</h4>
          <StyleRadarSvg models={models} />
          <div className="bench-archetypes">
            {models.map((row, idx) => {
              const tags: string[] = row.metrics?.style_fingerprint?.archetype_tags || [];
              return (
                <div key={row.identity?.label || idx} className="bench-archetype-row">
                  <strong>{row.identity?.label}</strong>
                  <div className="bench-tag-list">
                    {tags.map((tag) => (
                      <span key={tag} className="bench-tag-pill">{tag}</span>
                    ))}
                  </div>
                </div>
              );
            })}
          </div>
        </div>
        <div className="bench-card-box">
          <h4>{t("六大关键决策场景分布对齐")}</h4>
          <div className="bench-table-wrap">
            <table className="bench-table">
              <thead>
                <tr>
                  <th>{t("模型")}</th>
                  <th>Top-1</th>
                  <th>NLL</th>
                  <th>{t("自由切")}</th>
                  <th>{t("立直 F1")}</th>
                  <th>{t("鸣牌 F1")}</th>
                  <th>{t("防立直")}</th>
                  <th>{t("末局")}</th>
                  <th>{t("关键手")}</th>
                </tr>
              </thead>
              <tbody>
                {models.map((row, idx) => {
                  const m = row.metrics || {};
                  const ov = m.overall || {};
                  const sc = m.scenarios || {};
                  return (
                    <tr key={row.identity?.label || idx}>
                      <td><strong>{row.identity?.label}</strong></td>
                      <td>{fmtPct(ov.top1)}</td>
                      <td>{fmtNum(ov.nll, 3)}</td>
                      <td>{fmtPct(sc.free_discard?.top1)}</td>
                      <td>{fmtNum(sc.riichi_decision?.f1, 3)}</td>
                      <td>{fmtNum(sc.call_decision?.f1, 3)}</td>
                      <td>{fmtPct(sc.defense_vs_riichi?.top1)}</td>
                      <td>{fmtPct(sc.orasu_all_last?.top1)}</td>
                      <td>{fmtPct(sc.key_decisions?.top1)}</td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
          <h4>{t("行为频率偏差 vs 人类专家")}</h4>
          <div className="bench-table-wrap">
            <table className="bench-table">
              <thead>
                <tr>
                  <th>{t("模型")}</th>
                  <th>{t("硬冲")} Δ</th>
                  <th>{t("副露")} Δ</th>
                  <th>{t("立直")} Δ</th>
                  <th>{t("现物防守")} Δ</th>
                  <th>{t("最大进张")}</th>
                </tr>
              </thead>
              <tbody>
                {models.map((row, idx) => {
                  const fp = row.metrics?.style_fingerprint || {};
                  return (
                    <tr key={row.identity?.label || idx}>
                      <td><strong>{row.identity?.label}</strong></td>
                      <td>{fmtSignedPct(fp.aggression_push?.delta_vs_expert)}</td>
                      <td>{fmtSignedPct(fp.call_speed?.delta_vs_expert)}</td>
                      <td>{fmtSignedPct(fp.riichi_tendency?.delta_vs_expert)}</td>
                      <td>{fmtSignedPct(fp.defense_caution?.delta_vs_expert)}</td>
                      <td>{fmtPct(fp.tile_efficiency?.max_ukeire_rate)}</td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        </div>
      </div>
    </section>
  );
}

function PairedSection({ report }: { report: Record<string, any> }) {
  const { t } = useI18n();
  const isClaim = Boolean(report.strength_claim);
  const stats = report.paired_statistics || {};
  const sides = report.sides || {};
  const candStyle = (sides.candidate?.style?.rates || {}) as Record<string, unknown>;
  const baseStyle = (sides.baseline?.style?.rates || {}) as Record<string, unknown>;
  const rateKeys = Array.from(new Set([...Object.keys(candStyle), ...Object.keys(baseStyle)])).slice(0, 18);

  return (
    <section className="bench-section panel">
      <div className="bench-section-head">
        <div>
          <h3>
            {t("1v3 复式配对评测")}: {report.candidate?.label} vs {report.baseline?.label}
          </h3>
          <small>
            {t("完成复式组")}: {report.completed_groups ?? 0} / {report.target_groups ?? 0} · {t("对手席")}: {report.opponent?.label}
          </small>
        </div>
        <span className={`bench-claim-badge ${isClaim ? "is-claim" : "is-exploratory"}`}>
          {isClaim ? <ShieldCheck size={14} /> : <ShieldAlert size={14} />}
          {isClaim ? t("正式棋力声明 (Strength Claim)") : t("探索性评测 (Exploratory)")}
        </span>
      </div>
      <div className="bench-offline-grid">
        <div className="bench-card-box">
          <h4>{t("95% Bootstrap 置信区间与显著性")}</h4>
          <PairedCiForestSvg stats={stats} />
          {stats.net_points_delta && (
            <p className="muted bench-pts-note">
              {t("净得点差 ΔPts")}: {num(stats.net_points_delta.mean)?.toFixed(1) ?? "—"} [
              {num(stats.net_points_delta.ci_low)?.toFixed(1) ?? "—"}, {num(stats.net_points_delta.ci_high)?.toFixed(1) ?? "—"}]
              {num(stats.net_points_pvalue) !== null ? ` (p=${num(stats.net_points_pvalue)!.toFixed(4)})` : ""}
            </p>
          )}
        </div>
        {rateKeys.length > 0 && (
          <div className="bench-card-box">
            <h4>{t("对局风格统计对比（Candidate vs Baseline）")}</h4>
            <div className="bench-table-wrap">
              <table className="bench-table">
                <thead>
                  <tr>
                    <th>{t("指标")}</th>
                    <th>{report.candidate?.label}</th>
                    <th>{report.baseline?.label}</th>
                    <th>Δ</th>
                  </tr>
                </thead>
                <tbody>
                  {rateKeys.map((k) => {
                    const ca = num(candStyle[k]);
                    const ba = num(baseStyle[k]);
                    const diff = ca !== null && ba !== null ? ca - ba : null;
                    const isPct = (ca ?? 0) <= 1.0 && (ba ?? 0) <= 1.0 && !k.includes("score") && !k.includes("turn");
                    return (
                      <tr key={k}>
                        <td><code>{k}</code></td>
                        <td>{isPct ? fmtPct(ca) : fmtNum(ca, 2)}</td>
                        <td>{isPct ? fmtPct(ba) : fmtNum(ba, 2)}</td>
                        <td>{diff === null ? "—" : isPct ? fmtSignedPct(diff) : (diff >= 0 ? `+${diff.toFixed(2)}` : diff.toFixed(2))}</td>
                      </tr>
                    );
                  })}
                </tbody>
              </table>
            </div>
          </div>
        )}
      </div>
    </section>
  );
}

function LadderSection({ report }: { report: Record<string, any> }) {
  const { t } = useI18n();
  const board: Record<string, any>[] = report.leaderboard || [];
  return (
    <section className="bench-section panel">
      <div className="bench-section-head">
        <h3>{t("4 人 Plackett-Luce 天梯排行")}</h3>
        <small>{t("计入对局数")}: {report.counted_matches ?? 0}</small>
      </div>
      <div className="bench-offline-grid">
        <div className="bench-card-box">
          <h4>{t("Plackett-Luce Elo (95% 置信区间)")}</h4>
          <LadderEloSvg leaderboard={board} />
        </div>
        <div className="bench-card-box">
          <h4>{t("天梯榜单")}</h4>
          <div className="bench-table-wrap">
            <table className="bench-table">
              <thead>
                <tr>
                  <th>#</th>
                  <th>{t("模型")}</th>
                  <th>{t("场数")}</th>
                  <th>PL Elo</th>
                  <th>{t("均顺")}↓</th>
                  <th>{t("避四率")}↑</th>
                  <th>{t("和牌率")}</th>
                  <th>{t("放铳率")}</th>
                  <th>{t("立直率")}</th>
                  <th>{t("副露率")}</th>
                </tr>
              </thead>
              <tbody>
                {board.map((row, idx) => {
                  const rates = row.style?.rates || {};
                  return (
                    <tr key={row.label || idx}>
                      <td>{idx + 1}</td>
                      <td><strong>{row.label}</strong></td>
                      <td>{row.appearances ?? "—"}</td>
                      <td>{fmtNum(row.pl_elo, 1)}</td>
                      <td>{fmtNum(row.mean_rank, 3)}</td>
                      <td>{fmtPct(row.avoid_fourth_rate)}</td>
                      <td>{fmtPct(rates.win_rate)}</td>
                      <td>{fmtPct(rates.deal_in_rate)}</td>
                      <td>{fmtPct(rates.riichi_rate)}</td>
                      <td>{fmtPct(rates.meld_rate)}</td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        </div>
      </div>
    </section>
  );
}

export function Bench({ onBack }: { onBack: () => void }) {
  const { t, locale } = useI18n();
  const [runs, setRuns] = useState<BenchRunSummary[]>([]);
  const [preferredId, setPreferredId] = useState("");
  const [response, setResponse] = useState<BenchRunDetail | null>(null);
  const detailRequest = useRef(0);
  const [kindFilter, setKindFilter] = useState<KindFilter>("all");
  const [loadingList, setLoadingList] = useState(false);
  const [loadingDetail, setLoadingDetail] = useState(false);
  const [showMarkdown, setShowMarkdown] = useState(false);
  const [error, setError] = useState("");
  const filteredRuns = kindFilter === "all" ? runs : runs.filter((run) => run.kind === kindFilter);
  const activeRun = filteredRuns.find((run) => run.run_id === preferredId) ?? filteredRuns[0];
  const detail = activeRun && response?.run_id === activeRun.run_id ? response : null;

  const loadList = useCallback(async () => {
    setLoadingList(true);
    setError("");
    try {
      const res = await api.benchRuns();
      setRuns(res.runs || []);
    } catch (e) {
      setError((e as Error).message);
    } finally {
      setLoadingList(false);
    }
  }, []);

  useEffect(() => {
    void loadList();
  }, [loadList]);

  useEffect(() => {
    const requestId = detailRequest.current;
    setResponse(null);
    setLoadingDetail(Boolean(activeRun));
    setError("");
    if (!activeRun) return;
    void api
      .benchRun(activeRun.run_id)
      .then((res) => {
        if (requestId === detailRequest.current) {
          setResponse(res);
          setShowMarkdown(false);
        }
      })
      .catch((e) => {
        if (requestId === detailRequest.current) setError((e as Error).message);
      })
      .finally(() => {
        if (requestId === detailRequest.current) setLoadingDetail(false);
      });
    return () => {
      detailRequest.current++;
    };
  }, [activeRun]);

  const kindLabel = (k: BenchKind): string => {
    const map: Record<BenchKind, string> = {
      card: t("综合评估卡"),
      nanikiru: t("何切基准"),
      efficiency: t("牌效基准"),
      offline: t("离线风格"),
      paired: t("复式配对"),
      ladder: t("天梯排行"),
    };
    return map[k];
  };

  return (
    <div className="bench-page">
      <div className="review-header">
        <div className="review-header-left">
          <button type="button" className="button light" onClick={onBack}>
            <ArrowLeft size={16} />
            {t("返回大厅")}
          </button>
          <div>
            <span className="review-kicker">{t("多维度评估工作台")}</span>
            <h1>{t("评测基准与风格指纹")}</h1>
          </div>
        </div>
        <div className="review-header-actions">
          {detail && (
            <>
              {detail.markdown && (
                <button
                  type="button"
                  className="button subtle"
                  onClick={() => setShowMarkdown((v) => !v)}
                >
                  <FileText size={14} />
                  {showMarkdown ? t("查看可视化视图") : t("查看 Markdown 原文")}
                </button>
              )}
              <button
                type="button"
                className="button subtle"
                onClick={() => downloadJson(`${detail.run_id.replace(/\//g, "_")}.json`, detail.report)}
              >
                <Download size={14} /> {t("导出报告 JSON")}
              </button>
            </>
          )}
          <button type="button" className="button subtle" disabled={loadingList} onClick={() => void loadList()}>
            <RefreshCw size={14} /> {t("刷新评测")}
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

      <div className="bench-filter-strip">
        {([
          ["all", t("全部")],
          ["card", t("综合评估卡")],
          ["nanikiru", t("何切基准")],
          ["efficiency", t("牌效基准")],
          ["offline", t("离线风格")],
          ["paired", t("复式配对")],
          ["ladder", t("天梯排行")],
        ] as const).map(([k, label]) => (
          <button
            key={k}
            type="button"
            className={`review-filter-btn ${kindFilter === k ? "is-active" : ""}`}
            onClick={() => setKindFilter(k)}
          >
            {label}
          </button>
        ))}
      </div>

      {runs.length === 0 && !loadingList ? (
        <section className="bench-empty panel">
          <BarChart3 size={32} />
          <h2>{t("暂未发现 mahjong bench 评估报告")}</h2>
          <p className="muted">
            {t("在终端运行评估套件并将结果保存到 outputs/bench/ 后，此处将自动展示交互式报表与六维风格雷达图。")}
          </p>
          <pre className="bench-cli-hint">
            {"python -m mahjong bench nanikiru --models weights:riichilm.pt --output outputs/bench/nanikiru\n"}
            {"python -m mahjong bench suite --candidate weights:new.pt --baseline weights:base.pt --profile fast --output outputs/bench/suite"}
          </pre>
        </section>
      ) : (
        <div className="bench-workspace">
          <aside className="bench-sidebar panel" aria-label={t("评估报告列表")}>
            {filteredRuns.length === 0 ? (
              <p className="muted">{t("当前类别暂无报告。")}</p>
            ) : (
              filteredRuns.map((run) => (
                <button
                  key={run.run_id}
                  type="button"
                  className={`bench-run-card ${activeRun === run ? "is-selected" : ""}`}
                  onClick={() => setPreferredId(run.run_id)}
                >
                  <div className="bench-run-card-top">
                    <span className={`bench-kind-pill kind-${run.kind}`}>{kindLabel(run.kind)}</span>
                    {run.strength_claim !== null && (
                      <span className={`bench-claim-mini ${run.strength_claim ? "is-claim" : ""}`}>
                        {run.strength_claim ? <Award size={12} /> : null}
                        {run.strength_claim ? t("正式") : t("探索")}
                      </span>
                    )}
                  </div>
                  <strong className="bench-run-title">{run.title}</strong>
                  <small className="bench-run-meta">
                    {run.models.slice(0, 3).join(" · ")}
                    {run.models.length > 3 ? ` +${run.models.length - 3}` : ""}
                  </small>
                  <small className="bench-run-date">
                    {new Date(run.mtime * 1000).toLocaleString(locale)}
                  </small>
                </button>
              ))
            )}
          </aside>

          <main className="bench-main">
            {loadingDetail && <p className="muted">{t("正在读取评估报告...")}</p>}
            {detail && <h2>{detail.run_id}</h2>}
            {detail && showMarkdown && detail.markdown && (
              <section className="panel bench-markdown-box">
                <pre>{detail.markdown}</pre>
              </section>
            )}
            {detail && !showMarkdown && (
              <>
                {detail.kind === "nanikiru" && <NanikiruSection report={detail.report} />}
                {detail.kind === "efficiency" && <EfficiencySection report={detail.report} />}
                {detail.kind === "offline" && <OfflineSection report={detail.report} />}
                {detail.kind === "paired" && <PairedSection report={detail.report} />}
                {detail.kind === "ladder" && <LadderSection report={detail.report} />}
                {detail.kind === "card" && (
                  <div className="bench-card-sections">
                    {(detail.report.sections as Record<string, any>)?.nanikiru && (
                      <NanikiruSection report={(detail.report.sections as Record<string, any>).nanikiru} />
                    )}
                    {(detail.report.sections as Record<string, any>)?.efficiency && (
                      <EfficiencySection report={(detail.report.sections as Record<string, any>).efficiency} />
                    )}
                    {(detail.report.sections as Record<string, any>)?.offline && (
                      <OfflineSection report={(detail.report.sections as Record<string, any>).offline} />
                    )}
                    {(detail.report.sections as Record<string, any>)?.paired && (
                      <PairedSection report={(detail.report.sections as Record<string, any>).paired} />
                    )}
                    {(detail.report.sections as Record<string, any>)?.ladder && (
                      <LadderSection report={(detail.report.sections as Record<string, any>).ladder} />
                    )}
                  </div>
                )}
              </>
            )}
          </main>
        </div>
      )}
    </div>
  );
}
