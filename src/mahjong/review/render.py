"""Markdown and self-contained interactive HTML renderers for mahjong-review/1."""
from __future__ import annotations

import html
import json
from typing import Any


def _fmt_pct(value: float | None) -> str:
    return '—' if value is None else f'{value * 100:.1f}%'


def _fmt_num(value: float | None, digits: int = 3) -> str:
    return '—' if value is None else f'{value:.{digits}f}'


def render_review_markdown(report: dict[str, Any]) -> str:
    lines: list[str] = [
        '# RiichiLM 牌谱复盘报告',
        '',
        f"- 赛制：`{report['mode']}` · 局数：`{report['total_rounds']}` · 复盘决策数：`{report['overall_summary']['decisions_analyzed']}`",
        f"- 终局点数：`{report['final_scores']}` · 终局顺位：`{report['final_ranks']}`",
        f"- 模型总体一致率：Top-1 `{_fmt_pct(report['overall_summary']['top1_agreement'])}` / "
        f"Top-3 `{_fmt_pct(report['overall_summary']['top3_agreement'])}` · "
        f"平均 NLL `{_fmt_num(report['overall_summary']['mean_nll'])}` · "
        f"平均熵 `{_fmt_num(report['overall_summary']['mean_entropy'])}`",
        f"- 高熵关键点：`{report['overall_summary']['key_decision_count']}` · "
        f"较大偏差：`{report['overall_summary']['mistake_count']}` · "
        f"次级偏差：`{report['overall_summary']['notable_count']}`",
        '',
        '## 各席汇总',
        '',
        '| 席位 | 顺位 | 终局点数 | 分析手数 | Top-1一致 | Top-3一致 | 均值NLL | 关键点 | 较大偏差 |',
        '| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |',
    ]
    for s_key in sorted(report['seat_summaries']):
        row = report['seat_summaries'][s_key]
        lines.append(
            f"| Seat {row['seat']} | {row['final_rank']} | {row['final_score']} | {row['decisions_analyzed']} | "
            f"{_fmt_pct(row['top1_agreement'])} | {_fmt_pct(row['top3_agreement'])} | "
            f"{_fmt_num(row['mean_nll'])} | {row['key_decision_count']} | {row['mistake_count']} |"
        )

    deviations = [
        d for d in report['decisions'] if d['actual']['severity'] in ('mistake', 'notable')
    ][:20]
    if deviations:
        lines.extend([
            '',
            '## 重点偏差决策（Top 20）',
            '',
            '| 局 | 席位 | 实际选择（概率） | 模型首选（概率） | 熵 | 偏差 |',
            '| --- | ---: | --- | --- | ---: | --- |',
        ])
        for d in deviations:
            best = d['top_k'][0]
            act = d['actual']
            lines.append(
                f"| {d['round_label']} #{d['step_in_round']} | {d['viewer']} | "
                f"{act['label']} ({act['prob']*100:.1f}%) | {best['label']} ({best['prob']*100:.1f}%) | "
                f"{d['entropy']:.2f} | {act['severity']} |"
            )

    if report.get('comparison_enabled') and report.get('comparison_summary'):
        comp = report['comparison_summary']
        labels = report.get('comparison_models') or {}
        label_a = (labels.get('a') or {}).get('label', 'Model A')
        label_b = (labels.get('b') or {}).get('label', 'Model B')
        ma = comp.get('model_a') or {}
        mb = comp.get('model_b') or {}
        lines.extend([
            '',
            f'## 模型对比摘要 ({label_a} vs {label_b})',
            '',
            f"- 对比决策数：`{comp.get('decisions_compared')}` · "
            f"A/B Top-1 一致率：`{_fmt_pct(comp.get('top1_agreement_ab'))}` · "
            f"分歧手数：`{comp.get('top1_disagreement_count')}`",
            f"- 分布差异：平均 TV `{_fmt_num(comp.get('mean_tv_distance'), 4)}` · "
            f"最大 TV `{_fmt_num(comp.get('max_tv_distance'), 4)}` · "
            f"平均 JS `{_fmt_num(comp.get('mean_js_divergence'), 4)}`",
            f"- **{label_a}**: Top-1 `{_fmt_pct(ma.get('top1_agreement'))}` · 均值 NLL `{_fmt_num(ma.get('mean_nll'))}` · 较大偏差 `{ma.get('mistake_count')}`",
            f"- **{label_b}**: Top-1 `{_fmt_pct(mb.get('top1_agreement'))}` · 均值 NLL `{_fmt_num(mb.get('mean_nll'))}` · 较大偏差 `{mb.get('mistake_count')}`",
        ])
        top_divs = comp.get('top_divergences') or []
        if top_divs:
            lines.extend([
                '',
                '## 模型分歧最大决策（Top 20）',
                '',
                f'| 局 | 席位 | 实际选择 | {label_a} 首选 | {label_b} 首选 | TV 距离 | JS 散度 |',
                '| --- | ---: | --- | --- | --- | ---: | ---: |',
            ])
            for item in top_divs[:20]:
                lines.append(
                    f"| {item['round_label']} #{item['step_in_round']} | {item['viewer']} | "
                    f"{item['actual_label']} | {item['top1_a_label']} | {item['top1_b_label']} | "
                    f"{item['tv_distance']:.4f} | {item['js_divergence']:.4f} |"
                )

    return '\n'.join(lines) + '\n'


def render_review_html(report: dict[str, Any]) -> str:
    """Render a self-contained single-file dark-lacquer HTML review report."""
    payload_json = json.dumps(report, ensure_ascii=False).replace('</', '<\\/')
    overall = report['overall_summary']
    comp_banner = ''
    comp_filter_btn = ''
    if report.get('comparison_enabled') and report.get('comparison_summary'):
        comp = report['comparison_summary']
        labels = report.get('comparison_models') or {}
        la = html.escape((labels.get('a') or {}).get('label', 'Model A'))
        lb = html.escape((labels.get('b') or {}).get('label', 'Model B'))
        comp_banner = (
            f'<div class="panel"><h2>模型对比 ({la} vs {lb})</h2>'
            f'<div class="muted">A/B Top-1 一致率 {_fmt_pct(comp.get("top1_agreement_ab"))} · '
            f'分歧 {comp.get("top1_disagreement_count", 0)} 手 · '
            f'均值 TV {_fmt_num(comp.get("mean_tv_distance"), 4)} · '
            f'均值 JS {_fmt_num(comp.get("mean_js_divergence"), 4)}</div></div>'
        )
        comp_filter_btn = '<button data-filter="divergent">模型分歧</button>'
    seat_cards = ''.join(
        f'''<div class="card">
          <div class="card-title">Seat {row['seat']} · 第 {row['final_rank']} 位</div>
          <div class="card-val">{row['final_score']:,}</div>
          <div class="card-sub">Top-1 {_fmt_pct(row['top1_agreement'])} · 偏差 {row['mistake_count']} · 关键点 {row['key_decision_count']}</div>
        </div>'''
        for _, row in sorted(report['seat_summaries'].items())
    )
    return f'''<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width,initial-scale=1" />
<title>RiichiLM 牌谱复盘报告</title>
<style>
  :root {{ --bg:#0d1412; --panel:#131f1b; --border:rgba(196,214,205,0.16); --text:#eef4f1; --muted:#95a8a1; --accent:#28d18c; --warn:#e6b84c; --bad:#ef6b6b; }}
  * {{ box-sizing:border-box; }}
  body {{ margin:0; padding:24px; background:var(--bg); color:var(--text); font-family:system-ui,-apple-system,sans-serif; }}
  .wrap {{ max-width:1180px; margin:0 auto; display:grid; gap:18px; }}
  .panel {{ background:var(--panel); border:1px solid var(--border); border-radius:12px; padding:18px; }}
  h1,h2 {{ margin:0 0 12px; font-weight:600; }}
  .grid {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(210px,1fr)); gap:12px; }}
  .card {{ background:rgba(255,255,255,0.03); border:1px solid var(--border); border-radius:10px; padding:12px; }}
  .card-title {{ font-size:12px; color:var(--muted); }}
  .card-val {{ font-size:22px; font-weight:700; margin:4px 0; }}
  .card-sub {{ font-size:12px; color:var(--muted); }}
  .filters {{ display:flex; flex-wrap:wrap; gap:8px; margin-bottom:12px; }}
  button {{ background:rgba(255,255,255,0.06); color:var(--text); border:1px solid var(--border); border-radius:8px; padding:6px 12px; cursor:pointer; }}
  button.active {{ background:rgba(40,209,140,0.2); border-color:var(--accent); }}
  .dec {{ border-top:1px solid var(--border); padding:12px 0; display:grid; gap:8px; }}
  .dec-head {{ display:flex; justify-content:space-between; flex-wrap:wrap; gap:8px; font-size:14px; }}
  .badge {{ font-size:11px; padding:2px 8px; border-radius:999px; border:1px solid var(--border); }}
  .badge.mistake {{ color:var(--bad); border-color:var(--bad); }}
  .badge.notable {{ color:var(--warn); border-color:var(--warn); }}
  .badge.match {{ color:var(--accent); border-color:var(--accent); }}
  .bars {{ display:grid; gap:6px; }}
  .bar-row {{ display:grid; grid-template-columns:220px 1fr 64px; gap:10px; align-items:center; font-size:13px; }}
  .bar-track {{ height:10px; background:rgba(255,255,255,0.07); border-radius:999px; overflow:hidden; }}
  .bar-fill {{ height:100%; background:var(--accent); }}
  .bar-fill.actual {{ background:var(--warn); }}
  .muted {{ color:var(--muted); font-size:13px; }}
</style>
</head>
<body>
<div class="wrap">
  <div class="panel">
    <h1>RiichiLM 牌谱复盘报告</h1>
    <div class="muted">赛制 {html.escape(report['mode'])} · 局数 {report['total_rounds']} · 分析手数 {overall['decisions_analyzed']} · Top-1 {_fmt_pct(overall['top1_agreement'])} · Top-3 {_fmt_pct(overall['top3_agreement'])} · 均值熵 {_fmt_num(overall['mean_entropy'])}</div>
    <div class="grid" style="margin-top:14px;">{seat_cards}</div>
  </div>
  {comp_banner}
  <div class="panel">
    <h2>逐手决策分析</h2>
    <div class="filters">
      <button class="active" data-filter="all">全部</button>
      <button data-filter="key">高熵关键点</button>
      <button data-filter="mistake">较大偏差</button>
      <button data-filter="notable">偏差（含次级）</button>
      {comp_filter_btn}
    </div>
    <div id="dec-list"></div>
  </div>
</div>
<script>
const REPORT = {payload_json};
let filter = 'all';
function render() {{
  const root = document.getElementById('dec-list');
  const rows = REPORT.decisions.filter(d => {{
    if (filter === 'key') return d.is_key_decision;
    if (filter === 'mistake') return d.actual.severity === 'mistake';
    if (filter === 'notable') return d.actual.severity === 'mistake' || d.actual.severity === 'notable';
    if (filter === 'divergent') return Boolean(d.comparison && !d.comparison.top1_agree);
    return true;
  }});
  root.innerHTML = rows.slice(0, 200).map(d => {{
    const bars = d.top_k.map(c => `
      <div class="bar-row">
        <div>#${{c.rank}} ${{c.label}} ${{c.is_actual ? '★实际' : ''}}</div>
        <div class="bar-track"><div class="bar-fill ${{c.is_actual ? 'actual' : ''}}" style="width:${{(c.prob*100).toFixed(1)}}%"></div></div>
        <div>${{(c.prob*100).toFixed(1)}}%</div>
      </div>`).join('');
    const barsB = (d.comparison && d.comparison.top_k_b) ? (`<div class="muted" style="margin-top:8px;">对比模型 (TV=${{d.comparison.tv_distance.toFixed(4)}} / JS=${{d.comparison.js_divergence.toFixed(4)}} · ${{d.comparison.top1_agree ? '首选一致' : '首选分歧'}})</div>` + d.comparison.top_k_b.map(c => `
      <div class="bar-row">
        <div>#${{c.rank}} ${{c.label}} ${{c.is_actual ? '★实际' : ''}}</div>
        <div class="bar-track"><div class="bar-fill ${{c.is_actual ? 'actual' : ''}}" style="width:${{(c.prob*100).toFixed(1)}}%"></div></div>
        <div>${{(c.prob*100).toFixed(1)}}%</div>
      </div>`).join('')) : '';
    return `<div class="dec">
      <div class="dec-head">
        <div><strong>${{d.round_label}} #${{d.step_in_round}}</strong> · Seat ${{d.viewer}} · 合法 ${{d.num_legal}} · 熵 ${{d.entropy.toFixed(2)}}</div>
        <div><span class="badge ${{d.actual.severity}}">${{d.actual.severity}}</span> ${{d.is_key_decision ? '<span class="badge">关键点</span>' : ''}}</div>
      </div>
      <div class="muted">实际：${{d.actual.label}}（Rank #${{d.actual.rank}}，${{(d.actual.prob*100).toFixed(1)}}%）</div>
      <div class="bars">${{bars}}${{barsB}}</div>
    </div>`;
  }}).join('') || '<p class="muted">当前筛选下无决策记录。</p>';
}}
document.querySelectorAll('.filters button').forEach(btn => {{
  btn.addEventListener('click', () => {{
    document.querySelectorAll('.filters button').forEach(b => b.classList.remove('active'));
    btn.classList.add('active');
    filter = btn.dataset.filter;
    render();
  }});
}});
render();
</script>
</body>
</html>
'''
