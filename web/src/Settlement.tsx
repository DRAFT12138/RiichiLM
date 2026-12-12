import { useEffect, useEffectEvent, useState } from "react";
import { useI18n, type Translator } from "./i18n";
import { useLabels } from "./labels";
import { isDoraTile } from "./mahjong";
import { playCue } from "./sound";
import { Tile } from "./Tile";
import type { Meld, RoundResult, Table, Winner } from "./types";

function handTierLabel(w: Winner, t: Translator): string | null {
  if (w.yakuman_units >= 1) return w.yakuman_units > 1 ? null : t("役满");
  const han = w.han ?? 0;
  const fu = w.fu ?? 0;
  if (han >= 13) return t("累计役满");
  if (han >= 11) return t("三倍满");
  if (han >= 8) return t("倍满");
  if (han >= 6) return t("跳满");
  if (han === 5 || (han === 4 && fu >= 40) || (han === 3 && fu >= 70)) return t("满贯");
  return null;
}

export function RoundAnnouncement({ result, labels, onSkip, animate }: {
  animate: boolean;
  result: RoundResult;
  labels: string[];
  onSkip: () => void;
}) {
  const { t } = useI18n();
  const winner = result.winners[0];
  const finish = useEffectEvent(onSkip);
  const duration = animate && winner?.tsumo ? 3200
    : animate && (winner || result.tenpai?.length) ? 2450
    : result.tenpai?.length ? 2300 : 1650;
  useEffect(() => {
    const timer = window.setTimeout(finish, duration);
    return () => clearTimeout(timer);
  }, [duration]);
  const tone = !winner ? "draw" : winner.tsumo ? "tsumo" : "ron";
  return (
    <button type="button" className={`round-announcement ${tone}`} onClick={onSkip} autoFocus>
      <span className="announcement-content" role="status">
        {winner && <span className="announcement-seats">
          {result.winners.map(w => labels[w.actor]).join(" · ")}
        </span>}
        <strong>
          {winner ? t(winner.tsumo ? "自摸" : "荣和") : t("荒牌流局")}
          {winner && <Tile tile={winner.winning_tile} />}
        </strong>
        {winner && !winner.tsumo && <span>{t("{seat}放铳", { seat: labels[winner.target] })}</span>}
        {result.tenpai?.length === 0 && <span>{t("无人听牌")}</span>}
        {result.tenpai?.map(({ seat, waits }) => (
          <span className="announcement-waits" key={seat}>
            <span>{labels[seat]} · {t("听牌")}</span>
            <span>{waits.map(tile => <Tile key={tile} tile={tile} small />)}</span>
          </span>
        ))}
      </span>
      <span className="sr-only">{t("查看结算")}</span>
    </button>
  );
}

function ResultHand({ hand, winningTile, melds, doraSet }: {
  hand: string[];
  winningTile?: string;
  melds: Meld[];
  doraSet: Set<string>;
}) {
  // A kan adds a physical tile. Each group gets one wider gap.
  const count = hand.length + Number(!!winningTile) + melds.reduce((n, m) => n + m.tiles.length, 0);
  const groups = melds.length + Number(!!winningTile);
  const tiles = (values: string[]) => values.map((tile, i) => (
    <Tile key={i} small tile={tile} dora={isDoraTile(tile, doraSet)} />
  ));
  return (
    <div className="winner-hand" style={{ "--tiles": count, "--groups": groups } as React.CSSProperties}>
      {tiles(hand)}
      {winningTile && <span className="winning-tile-glow">{tiles([winningTile])}</span>}
      {melds.map((m, i) => <span className="meld" key={i}>{tiles(m.tiles)}</span>)}
    </div>
  );
}

function Scores({ table, labels, delay, animate }: {
  table: Table;
  labels: string[];
  delay: number;
  animate: boolean;
}) {
  const { locale } = useI18n();
  const rolling = animate && !table.final && !!table.result?.score_delta.some(Boolean);
  const [progress, setProgress] = useState(0);
  useEffect(() => {
    if (!rolling) return;
    let frame: number;
    const timer = window.setTimeout(() => {
      const start = performance.now();
      playCue("count");
      const tick = (now: number) => {
        const fraction = Math.min(1, Math.max(0, (now - start) / 760));
        setProgress(1 - (1 - fraction) ** 3);
        if (fraction < 1) frame = requestAnimationFrame(tick);
        else playCue("settle");
      };
      frame = requestAnimationFrame(tick);
    }, delay + 390);
    return () => {
      clearTimeout(timer);
      cancelAnimationFrame(frame);
    };
  }, [rolling, delay]);

  return (
    <div className="score-results">
      {table.players!.map(({ seat, score }, i) => {
        const total = table.final?.scores[seat] ?? table.result?.scores[seat] ?? score;
        const delta = table.result?.score_delta[seat] ?? 0;
        const points = rolling ? total - Math.round(delta * (1 - progress) / 100) * 100 : total;
        return (
          <div key={seat} className={seat === (table.viewer ?? 0) ? "you" : ""}
            style={{ animationDelay: `${delay + i * 85}ms` }}>
            <span>
              {table.final && <b className={`rank rank-${table.final.ranks[seat]}`}>{table.final.ranks[seat]}</b>}
              {labels[seat]}
            </span>
            <strong aria-label={total.toLocaleString(locale)}>{points.toLocaleString(locale)}</strong>
            <span className={delta > 0 ? "positive" : delta < 0 ? "negative" : "unchanged"}>
              {delta > 0 ? "+" : ""}{delta.toLocaleString(locale)}
            </span>
          </div>
        );
      })}
    </div>
  );
}

export function SettlementDetails({ table, labels, doraSet, animate }: {
  table: Table;
  labels: string[];
  doraSet: Set<string>;
  animate: boolean;
}) {
  const { t } = useI18n();
  const { yakuNames } = useLabels();
  const winners = (table.result?.winners ?? []).map(w => {
    const tags = w.yaku.map(y => yakuNames[y] || y);
    if (!w.yakuman_units) {
      if (w.dora) tags.push(`${t("宝牌")} × ${w.dora}`);
      if (w.aka) tags.push(`${t("赤宝牌")} × ${w.aka}`);
      if (w.ura) tags.push(`${t("里宝牌")} × ${w.ura}`);
    }
    return { w, tags, tier: handTierLabel(w, t) };
  });
  const tenpai = table.result?.tenpai;
  const tagCount = winners.reduce((n, item) => n + item.tags.length, 0);
  const tagInterval = Math.min(135, 1100 / Math.max(1, tagCount));
  let next = 130;
  return (
    <>
      {winners.map(({ w, tier, tags }) => {
        const start = next;
        next += 260 + tags.length * tagInterval;
        return (
          <div className="winner" key={w.actor} style={{ animationDelay: `${start}ms` }}>
            <div className="winner-title">
              <strong>
                {labels[w.actor]}
                {w.tsumo ? t(" 自摸") : t(" 荣和 · {seat}放铳", { seat: labels[w.target] })}
              </strong>
              <b>
                {w.yakuman_units
                  ? t("{count} 倍役满", { count: w.yakuman_units })
                  : t("{han} 番 {fu} 符", { han: w.han ?? "—", fu: w.fu ?? "—" })}
                {tier && <span className="tier-badge">{tier}</span>}
              </b>
            </div>
            <ResultHand hand={w.hand} winningTile={w.winning_tile} melds={w.melds} doraSet={doraSet} />
            <div className="yaku-tags">
              {tags.map((tag, i) => (
                <span key={i} style={{ animationDelay: `${start + 210 + i * tagInterval}ms` }}
                  onAnimationStart={() => playCue("yaku")}>{tag}</span>
              ))}
            </div>
            {w.ura_indicators.length > 0 && (
              <div className="ura">
                <small>{t("里宝牌指示牌")}</small>
                {w.ura_indicators.map((tile, i) => <Tile small tile={tile} key={i} />)}
              </div>
            )}
          </div>
        );
      })}
      {tenpai?.length === 0 && <p className="no-tenpai">{t("无人听牌")}</p>}
      {tenpai?.map(({ seat, hand, waits }, i) => (
        <div key={seat} className="winner tenpai-result" style={{ animationDelay: `${130 + i * 180}ms` }}
          onAnimationStart={event => { if (event.target === event.currentTarget) playCue("yaku"); }}>
          <div className="winner-title">
            <strong>{labels[seat]} · {t("听牌")}</strong>
            <span className="result-waits">
              {t("待牌")}
              {waits.map(tile => <Tile key={tile} small tile={tile} />)}
            </span>
          </div>
          <ResultHand hand={hand} melds={table.players!.find(p => p.seat === seat)!.melds} doraSet={doraSet} />
        </div>
      ))}
      <Scores table={table} labels={labels} delay={next + 100 + (tenpai?.length ?? 0) * 180} animate={animate} />
    </>
  );
}
