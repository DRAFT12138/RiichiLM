import { characterBustArtwork, characterVictoryArtwork } from "./art";
import { useI18n, LanguageSwitcher } from "./i18n";
import {
  ArrowRight,
  Bot,
  CircleHelp,
  DoorOpen,
  Download,
  History,
  LoaderCircle,
  Maximize2,
  Minimize2,
  Pause,
  Play,
  Settings,
  SkipForward,
  Trophy,
  MessageSquareText,
  X,
} from "lucide-react";
import { useCallback, useEffect, useEffectEvent, useLayoutEffect, useMemo, useRef, useState } from "react";
import type { Candidate, Meld, Player, Table, SpectatorControl, RoundResult } from "./types";
import { useLabels } from "./labels";
import { Tile, TilePreview, tileName } from "./Tile";
import { awaitingCut, replayPlayer, replaySteps, stepDelayMs, type AiPace, type CallStep, type DiscardStep, type ReplayStep } from "./tableReplay";
import type { Cast } from "./cast";
import { characterNames } from "./cast";
import { RoundAnnouncement, SettlementDetails } from "./Settlement";
import { SoundControl, playCue, toggleSound, useTableSound } from "./sound";
import {
  computeCurrentWaits,
  computeDiscardWaits,
  countVisibleTile,
  doraFromIndicator,
  isDoraTile,
  isFuriten,
  normalizeTileKind,
} from "./mahjong";

type DiscardMode = "single" | "double";
const paceLabels = { slow: "慢速", standard: "标准", fast: "快速", instant: "极速" } as const;

const spectatorIntervals = [2.5, 1.5, 0.75, 0.25];

/** The source flag is public. The gap within a concealed hand is purely
 * illustrative and stays fixed for this discard, including across polls. */
function ConcealedHand({ count, step, called }: { count: number; step: DiscardStep | null; called: boolean }) {
  const [fraction] = useState(Math.random);
  const hasDraw = step ? !step.afterCall : !called && count % 3 === 2;
  const size = step ? count + 1 : count;
  const cut = step?.tsumogiri ? count : Math.floor(fraction * count);
  return (
    <div className="opponent-hand">
      {Array.from({ length: size }, (_, i) => {
        const drawn = hasDraw && i === size - 1;
        const leaving = step && i === cut;
        const moving = step && i > cut;
        return (
          <span key={i} className={[
            "opponent-hand-slot",
            drawn && "separated-draw",
            drawn && step && "drawing",
            (drawn || (step && i === count)) && "extra-slot",
            leaving && (step.tsumogiri ? "is-tsumogiri-out" : "is-tedashi-out"),
            moving && "closing-gap",
          ].filter(Boolean).join(" ")}>
            <Tile small back />
          </span>
        );
      })}
    </div>
  );
}

function readPref<T extends string>(key: string, fallback: T, valid: readonly T[]): T {
  try {
    const raw = localStorage.getItem(key) as T | null;
    if (raw && valid.includes(raw)) return raw;
  } catch { /* Storage unavailable */ }
  return fallback;
}

function readBoolPref(key: string, fallback: boolean): boolean {
  try {
    const raw = localStorage.getItem(key);
    if (raw === "true") return true;
    if (raw === "false") return false;
  } catch { /* Storage unavailable */ }
  return fallback;
}

function writePref(key: string, value: string) {
  try {
    localStorage.setItem(key, value);
  } catch { /* Ignore storage errors */ }
}

function calledTileSlot(meld: Meld, seat: number): number {
  if (meld.from == null || meld.from === seat || meld.name === "MELD_ANKAN") return -1;
  const rel = (meld.from - seat + 4) % 4;
  if (rel === 3) return 0;
  if (rel === 2) return Math.floor(meld.tiles.length / 2);
  if (rel === 1) return meld.tiles.length - 1;
  return -1;
}

function formatScore(
  score: number,
  viewerScore: number,
  isViewer: boolean,
  showDiff: boolean,
  locale: string,
): string {
  if (!showDiff || isViewer) return score.toLocaleString(locale);
  const diff = score - viewerScore;
  if (diff === 0) return "±0";
  return `${diff > 0 ? "+" : ""}${diff.toLocaleString(locale)}`;
}

function SeatPolicy({ table, seat }: { table: Table; seat: number }) {
  const { t } = useI18n();
  const info = table.controllers?.[seat] || table.opponents?.[seat - 1];
  const label = info?.kind === "llm"
    ? [...new Set([info.name, info.model].filter(Boolean))].join(" · ") || "LLM"
    : info?.kind === "model"
      ? info.name || info.checkpoint_id || t("训练模型")
      : info?.kind === "human" || (!table.spectator && seat === 0)
        ? t("真人")
        : t("随机策略");
  return <small className="seat-policy" title={label}>{label}</small>;
}

function Melds({
  calling,
  player,
  position,
  labels,
  doraSet,
  onPreview,
}: {
  calling?: number;
  player: Player;
  position: number;
  labels: string[];
  doraSet: Set<string>;
  onPreview?: (tile: string | null) => void;
}) {
  const { t } = useI18n();
  const { actionNames } = useLabels();
  if (!player.melds.length) return null;
  return (
    <div className="melds">
      {player.melds.map((m, i) => {
        const slot = calledTileSlot(m, player.seat);
        const tileIndices = m.tiles.map((_, j) => j);
        // Move the exact discard (including red fives) into its source slot.
        // A kakan retains the tile called for the original pon.
        const called = m.called_tile == null ? -1 : m.tiles.indexOf(m.called_tile);
        if (slot >= 0 && called >= 0 && called !== slot) {
          tileIndices.splice(called, 1);
          tileIndices.splice(slot, 0, called);
        }
        const sidewaysIdx = tileIndices[slot];
        // The top row uses screen coordinates. Its first slot is on our right,
        // including when the claimed tile belongs in that slot.
        if (position === 2) tileIndices.reverse();
        return (
          <div className={calling === i ? "meld is-calling" : "meld"} key={i}
            data-added-index={m.name === "MELD_KAKAN" ? tileIndices.indexOf(3) : undefined}>
            {m.from != null && (
              <small className="meld-source">
                {labels[m.from]} ·{" "}
                {actionNames[m.name.replace("MELD_", "A_")] || t("杠")}
              </small>
            )}
            {tileIndices.map((j) => {
              const tile = m.tiles[j];
              return (
                <Tile
                  key={j}
                  tile={tile}
                  small
                  sideways={j === sidewaysIdx}
                  dora={isDoraTile(tile, doraSet)}
                  back={m.name === "MELD_ANKAN" && (j === 0 || j === 3)}
                  onPreview={onPreview}
                />
              );
            })}
          </div>
        );
      })}
    </div>
  );
}

function Opponent({
  player,
  table,
  position,
  portrait,
  doraSet,
  viewerScore,
  showScoreDiff,
  scoreDelta,
  activeDiscard,
  activeCall,
  onPreview,
}: {
  player: Player;
  table: Table;
  position: number;
  portrait: number;
  doraSet: Set<string>;
  viewerScore: number;
  showScoreDiff: boolean;
  scoreDelta?: number;
  activeDiscard: DiscardStep | null;
  activeCall: CallStep | null;
  onPreview: (tile: string | null) => void;
}) {
  const { t, locale } = useI18n();
  const { observerNames, names, winds } = useLabels();
  const labels = table.spectator ? observerNames : names;
  const active = table.thinking === player.seat;
  const discarding = activeDiscard?.seat === player.seat;
  const calling = activeCall?.seat === player.seat;
  const isActing = discarding || calling;
  const sideLabel = locale !== "en" ? labels[player.seat] : table.spectator
    ? winds["ESWN"[player.seat]] : t(position === 1 ? "右侧" : "左侧");
  const reveal = table.result?.tenpai?.find(p => p.seat === player.seat);
  const winner = table.result?.winners.find(w => w.actor === player.seat);
  const openHand = reveal?.hand ?? winner?.hand;
  const formattedScore = formatScore(player.score, viewerScore, false, showScoreDiff, locale);
  const diffClass = showScoreDiff
    ? player.score > viewerScore
      ? "score-ahead"
      : player.score < viewerScore
        ? "score-behind"
        : ""
    : "";

  return (
    <>
      <div
        className={`opponent-seat seat-${position} ${active ? "thinking" : ""} ${isActing ? "is-acting" : ""} ${player.riichi ? "in-riichi" : ""}`}
        data-seat={player.seat}
        data-winner={!!winner}
      >
        {position === 2 && (
          <div className="seat-info">
            <span className={`seat-wind ${player.dealer ? "is-dealer" : ""}`}>{winds[player.wind]}</span>
            <span className={`seat-avatar portrait-${portrait}`} title={t(characterNames[portrait])} aria-hidden="true" />
            <div className="seat-identity">
              <strong>{labels[player.seat]}{active && <span className="seat-thinking"> · {t("思考中")}</span>}</strong>
              <SeatPolicy table={table} seat={player.seat} />
            </div>
            <b className={diffClass}>{formattedScore}</b>
            {player.dealer && <span className="dealer-label">{t("庄家")}</span>}
            {player.riichi && <span className="riichi-badge">{t("立直")}</span>}
            {!!scoreDelta && (
              <span className={`score-delta-pop ${scoreDelta > 0 ? "is-gain" : "is-loss"}`} aria-hidden="true">
                {scoreDelta > 0 ? `+${scoreDelta.toLocaleString(locale)}` : scoreDelta.toLocaleString(locale)}
              </span>
            )}
          </div>
        )}
        <div className="opponent-tiles">
          {openHand ? (
            <div className="opponent-hand revealed-hand" aria-label={`${labels[player.seat]} · ${t(winner ? "和牌" : "听牌")}`}>
              {openHand.map((tile, i) => (
                <span key={i} className="opponent-hand-slot">
                  <Tile small tile={tile} dora={isDoraTile(tile, doraSet)} onPreview={onPreview} />
                </span>
              ))}
              {winner?.tsumo && (
                <span className="opponent-hand-slot extra-slot separated-draw tsumo-draw">
                  <Tile small tile={winner.winning_tile} onPreview={onPreview} />
                </span>
              )}
            </div>
          ) : <ConcealedHand
            key={discarding ? activeDiscard.riverIndex : "rest"}
            count={discarding ? Math.min(player.hand_count, 13 - player.melds.length * 3) : player.hand_count}
            step={discarding ? activeDiscard : null}
            called={calling || awaitingCut(table, player)}
          />}
          <Melds calling={calling ? activeCall.index : undefined} player={player} position={position} labels={labels} doraSet={doraSet} onPreview={onPreview} />
        </div>
      </div>
      {position !== 2 && (
        <div
          className={`compact-seat-score score-${position} ${isActing ? "is-acting" : ""} ${active ? "thinking" : ""} ${player.riichi ? "in-riichi" : ""}`}
          data-seat={player.seat}
          data-winner={!!winner}
        >
          <span className={`seat-avatar compact-portrait portrait-${portrait}`} title={t(characterNames[portrait])} aria-hidden="true" />
          <span className="compact-name" title={labels[player.seat]}>{sideLabel}<span className="seat-divider"> · </span>{locale === "en" ? player.wind : winds[player.wind]}</span>
          <b className={diffClass}>{formattedScore}</b>
          <div className="compact-detail">
            <SeatPolicy table={table} seat={player.seat} />
            {active && <span className="compact-thinking">{t("思考中")}</span>}
            {player.dealer && <span className="dealer-label">{t("庄家")}</span>}
            {player.riichi && <span className="riichi-badge">{t("立直")}</span>}
          </div>
          {!!scoreDelta && (
            <span className={`score-delta-pop ${scoreDelta > 0 ? "is-gain" : "is-loss"}`} aria-hidden="true">
              {scoreDelta > 0 ? `+${scoreDelta.toLocaleString(locale)}` : scoreDelta.toLocaleString(locale)}
            </span>
          )}
        </div>
      )}
    </>
  );
}

function River({
  player,
  doraSet,
  trigger,
  lastDiscardSeat,
  newTileIdx,
  arriving,
  claimed,
  position,
  labels,
  onPreview,
}: {
  player: Player;
  doraSet: Set<string>;
  trigger: Table["response_trigger"];
  lastDiscardSeat: number | null;
  newTileIdx: number | null;
  arriving: number | null;
  claimed?: number;
  position: number;
  labels: string[];
  onPreview: (tile: string | null) => void;
}) {
  const { t } = useI18n();
  return (
    <div
      className={`river river-${position}`}
      aria-label={t("{seat}的牌河", { seat: labels[player.seat] })}
    >
      {player.river.map((r, i) => {
        const isLast = !r.called && i === player.river.length - 1 &&
          ((trigger?.kind === "discard" && trigger.source === player.seat && r.tile === trigger.tile) ||
            lastDiscardSeat === player.seat);
        const isResponse = trigger?.kind === "discard" &&
          trigger.source === player.seat &&
          i === player.river.length - 1 &&
          !r.called &&
          r.tile === trigger.tile;
        const isNew = newTileIdx === i;
        return (
          <span
            className={[
              r.riichi && "sideways",
              r.called && "called",
              claimed === i && "claim-source",
              isLast && "last-discard",
              isResponse && "response-tile",
              arriving === i ? "arriving" : isNew && "is-new-tile",
            ]
              .filter(Boolean)
              .join(" ")}
            key={i}
          >
            <Tile tile={r.tile} small dora={!r.called && isDoraTile(r.tile, doraSet)}
              onPreview={r.called ? undefined : onPreview} isNew={isNew && arriving !== i} />
            {isLast && <span className="last-discard-marker" aria-hidden="true" />}
          </span>
        );
      })}
    </div>
  );
}

function LoadingRoom({ cast, spectator, pending, onExit }: {
  cast: Cast;
  spectator?: boolean;
  pending: boolean;
  onExit: () => Promise<boolean>;
}) {
  const { t } = useI18n();
  const { names, observerNames } = useLabels();
  const [seat, setSeat] = useState(0);
  const [cycling, setCycling] = useState(true);
  const labels = spectator ? observerNames : names;
  useEffect(() => {
    if (!cycling) return;
    const timer = window.setTimeout(() => setSeat((current) => (current + 1) % cast.seats.length), 4000);
    return () => window.clearTimeout(timer);
  }, [cycling, seat, cast.seats.length]);
  return (
    <section className="loading-screen" aria-label={t("入席准备")}>
      <div className="loading-room illustrated-loading">
        <div className="loading-character-art">
          {cast.seats.map((character, index) => (
            <img key={character} className={seat === index ? "is-active" : ""}
              src={characterVictoryArtwork(character)}
              alt={seat === index ? t("{name}的角色立绘", { name: t(characterNames[character]) }) : ""}
              aria-hidden={seat !== index} decoding="async" />
          ))}
        </div>
        <div className="loading-copy">
          <div className="eyebrow">RiichiLM · {t("入席准备")}</div>
          <div className="loading-tiles" aria-hidden="true">
            <Tile tile="E" /><Tile tile="5s" /><Tile tile="7p" />
          </div>
          <LoaderCircle className="spin" size={24} aria-hidden="true" />
          <h2>{t("好牌，值得等一等。")}</h2>
          <p role="status">{t("正在校验并加载你的对手，准备这场对局。")}</p>
          <div className="loading-character-name">{labels[seat]} · {t(characterNames[cast.seats[seat]])}</div>
          <div className="loading-character-controls" role="group" aria-label={t("本局角色")}>
            {cast.seats.map((character, index) => (
              <button key={character} type="button" aria-label={`${labels[index]} · ${t(characterNames[character])}`}
                aria-pressed={seat === index} onClick={() => setSeat(index)}>
                <span className={`loading-character-avatar portrait-${character}`} aria-hidden="true" />
                <span>{labels[index]}</span>
              </button>
            ))}
            <button type="button" className="loading-cycle-toggle"
              aria-label={cycling ? t("暂停立绘轮播") : t("继续立绘轮播")}
              title={cycling ? t("暂停立绘轮播") : t("继续立绘轮播")}
              onClick={() => setCycling((current) => !current)}>
              {cycling ? <Pause size={16} /> : <Play size={16} />}
            </button>
          </div>
          <button className="text-button" disabled={pending} onClick={() => void onExit()}>
            {t("取消并返回")}
          </button>
        </div>
      </div>
    </section>
  );
}

interface CallBanner {
  id: string | number;
  seat: number;
  meld?: Meld;
}

function TableTiles({ result, viewer }: { result: RoundResult | null; viewer: number }) {
  const canvas = useRef<HTMLCanvasElement>(null);
  const sync = useRef<Awaited<ReturnType<typeof import("./tableEffects").mountTable>>>(undefined);
  const applyCurrent = useEffectEvent(() => sync.current?.(result, viewer));
  useLayoutEffect(() => { applyCurrent(); }, [result, viewer]);
  useEffect(() => {
    const controller = new AbortController();
    const element = canvas.current!;
    void import("./tableEffects").then(async ({ mountTable }) => {
      if (controller.signal.aborted) return;
      const notify = await mountTable(element, controller.signal);
      if (controller.signal.aborted) return;
      if (!notify) { element.hidden = true; return; }
      sync.current = notify;
      applyCurrent();
    }).catch(() => {
      element.hidden = true;
      controller.abort();
    });
    return () => { sync.current = undefined; controller.abort(); };
  }, []);
  return <canvas ref={canvas} className={result ? "table-tiles table-effects" : "table-tiles"} aria-hidden="true" />;
}

export function Game({
  table: snapshot,
  notices,
  onAction,
  onContinue,
  onExit,
  onControl,
  onExportMjai,
  onReviewTable,
  pending,
  cast,
  sessionInvalid,
}: {
  table: Table;
  notices: React.ReactNode;
  onAction: (c: Candidate) => Promise<boolean>;
  onContinue: () => void;
  onExit: () => Promise<boolean>;
  onControl: (control: SpectatorControl, value?: number) => void;
  onExportMjai?: () => Promise<void>;
  onReviewTable?: () => Promise<void>;
  pending: boolean;
  cast: Cast;
  sessionInvalid: boolean;
}) {
  const { t, locale } = useI18n();
  const [introHidden, setIntroHidden] = useState(false);
  const [resultSeat, setResultSeat] = useState<number | null>(null);
  const [showScoreDiff, setShowScoreDiff] = useState(false);
  const [instantBanner, setInstantBanner] = useState<CallBanner | null>(null);
  const [riichiFlash, setRiichiFlash] = useState(false);
  const [unsequencedSeat, setUnsequencedSeat] = useState<number | null>(null);
  const [newRiverTiles, setNewRiverTiles] = useState<Record<number, number | null>>({});
  const [scoreDeltas, setScoreDeltas] = useState<Record<number, number>>({});

  // User preferences
  const [discardMode, setDiscardMode] = useState<DiscardMode>(() =>
    readPref("riichilm.discardMode", "single", ["single", "double"] as const),
  );
  const [showWaitHints, setShowWaitHints] = useState<boolean>(() =>
    readBoolPref("riichilm.waitHints", true),
  );
  const [reducedMotion, setReducedMotion] = useState<boolean>(() =>
    readBoolPref("riichilm.reducedMotion", false),
  );
  const [aiPace, setAiPace] = useState<AiPace>(() =>
    readPref("riichilm.aiPace", "standard", ["slow", "standard", "fast", "instant"] as const),
  );

  // Actions may arrive in batches while a previous turn is still playing.
  const [lastSyncedTable, setLastSyncedTable] = useState<Table>(snapshot);
  const [queue, setQueue] = useState<ReplayStep[]>([]);

  // Quick auto-toggles (human play only)
  const [autoNoCall, setAutoNoCall] = useState(false);
  const [autoWin, setAutoWin] = useState(false);
  const [autoTsumogiri, setAutoTsumogiri] = useState(false);

  // Menus & overlays
  const [settingsOpen, setSettingsOpen] = useState(false);
  const [help, setHelp] = useState(false);
  const [helpTab, setHelpTab] = useState<"controls" | "info">("controls");
  const [isFullscreen, setIsFullscreen] = useState(() =>
    typeof document !== "undefined" ? Boolean(document.fullscreenElement) : false,
  );
  const [tenpaiInspect, setTenpaiInspect] = useState(false);
  const [hoveredChoice, setHoveredChoice] = useState<Candidate | null>(null);
  const [selectedHand, setSelectedHand] = useState<{ key: string; tile: string; candidateId: string } | null>(null);
  const [dragState, setDragState] = useState<{ key: string; dy: number } | null>(null);

  const { actionNames, modes, names, observerNames, winds } = useLabels();
  const [group, setGroup] = useState<string | null>(null),
    [preview, setPreview] = useState<string | null>(null),
    [submitted, setSubmitted] = useState(false),
    [exitConfirm, setExitConfirm] = useState(false),
    [exitError, setExitError] = useState(false),
    [resultView, setResultView] = useState<"announce" | "details" | "hidden" | "reopen">("announce");
  const resultHidden = resultView === "hidden";
  const [notesOpen, setNotesOpen] = useState(false);

  const submissionLock = useRef(false),
    autoAttempt = useRef<string | null>(null),
    submittedVersion = useRef(0),
    modalRef = useRef<HTMLElement>(null),
    resultReopenRef = useRef<HTMLButtonElement>(null),
    exitButtonRef = useRef<HTMLButtonElement>(null),
    helpButtonRef = useRef<HTMLButtonElement>(null),
    settingsButtonRef = useRef<HTMLButtonElement>(null),
    settingsRef = useRef<HTMLDivElement>(null),
    exitWasOpen = useRef(false),
    notesRef = useRef<HTMLElement>(null),
    handRef = useRef<HTMLDivElement>(null),
    stageRef = useRef<HTMLDivElement>(null),
    prevTableRef = useRef<Table | null>(null),
    bannerSeq = useRef(0),
    gesture = useRef<{ pointerId: number; startY: number; key: string; candidateId: string } | null>(null),
    allowPointerClick = useRef(false);

  const updateDiscardMode = (mode: DiscardMode) => {
    setDiscardMode(mode);
    setSelectedHand(null);
    writePref("riichilm.discardMode", mode);
  };
  const updateShowWaitHints = (val: boolean) => {
    setShowWaitHints(val);
    writePref("riichilm.waitHints", String(val));
  };
  const updateReducedMotion = (val: boolean) => {
    setReducedMotion(val);
    writePref("riichilm.reducedMotion", String(val));
  };
  const updateAiPace = (pace: AiPace) => {
    setAiPace(pace);
    writePref("riichilm.aiPace", pace);
    if (pace === "instant") setQueue([]);
  };

  const toggleFullscreen = useCallback(async () => {
    try {
      if (!document.fullscreenElement) {
        // Fullscreen the document root so result and confirmation modals stay visible in fullscreen.
        await document.documentElement.requestFullscreen?.();
      } else {
        await document.exitFullscreen?.();
      }
    } catch { /* Fullscreen may be blocked in headless/sandbox environments */ }
  }, []);

  useEffect(() => {
    const onFsChange = () => setIsFullscreen(Boolean(document.fullscreenElement));
    document.addEventListener("fullscreenchange", onFsChange);
    return () => document.removeEventListener("fullscreenchange", onFsChange);
  }, []);

  useEffect(() => {
    setIntroHidden(false);
    const timer = window.setTimeout(() => setIntroHidden(true), 1700);
    return () => window.clearTimeout(timer);
  }, [snapshot.table_id, snapshot.round_id, snapshot.state === "loading"]);

  // Reset auto-tsumogiri on round transition and all auto-toggles on table change.
  useEffect(() => {
    setAutoTsumogiri(false);
  }, [snapshot.round_id]);
  useEffect(() => {
    setAutoNoCall(false);
    setAutoWin(false);
    setAutoTsumogiri(false);
  }, [snapshot.table_id]);

  // Close settings popover on outside click.
  useEffect(() => {
    if (!settingsOpen) return;
    settingsRef.current?.querySelector("button")?.focus();
    const onPointerDown = (event: PointerEvent) => {
      const target = event.target as Node | null;
      if (
        target &&
        !settingsRef.current?.contains(target) &&
        !settingsButtonRef.current?.contains(target)
      ) {
        setSettingsOpen(false);
      }
    };
    window.addEventListener("pointerdown", onPointerDown);
    return () => window.removeEventListener("pointerdown", onPointerDown);
  }, [settingsOpen]);

  const viewer = snapshot.viewer ?? 0;

  const settled = snapshot.state === "finished" || snapshot.state === "round_result";
  const replayPace = aiPace === "instant" && snapshot.result ? "fast" : aiPace;
  if (snapshot !== lastSyncedTable) {
    setLastSyncedTable(snapshot);
    const newRound = snapshot.round_id !== lastSyncedTable.round_id || lastSyncedTable.state === "loading";
    if (snapshot.table_id !== lastSyncedTable.table_id ||
        (!newRound && viewer !== (lastSyncedTable.viewer ?? 0)) ||
        (!snapshot.spectator && replayPace === "instant") || (snapshot.state !== "playing" && !settled)) {
      if (queue.length) setQueue([]);
    } else if (newRound || lastSyncedTable.state === "playing") {
      const steps = replaySteps(lastSyncedTable, snapshot, viewer);
      // Keep the active object's identity so polls cannot restart its timer.
      if (newRound) setQueue(steps);
      else if (steps.length) setQueue([...queue, ...steps]);
    }
  }

  const current = queue[0];
  const activeDiscard = current?.kind === "discard" ? current : null;
  const activeCall = current?.kind === "call" ? current : null;
  const isReplaying = !!current;
  const discardMs = current ? stepDelayMs(current, replayPace,
    snapshot.spectator ? snapshot.playback_interval ?? 1.5 : undefined) : 0;
  const reduceMotion = reducedMotion || window.matchMedia("(prefers-reduced-motion: reduce)").matches;
  const animateDiscard = !!activeDiscard && !reduceMotion;
  useEffect(() => {
    if (!current) return;
    if (current.kind !== "deal") setIntroHidden(true);
    const timer = window.setTimeout(() => {
      setQueue(steps => steps[0] === current ? steps.slice(1) : steps);
    }, discardMs);
    return () => window.clearTimeout(timer);
  }, [current, discardMs]);

  const showResult = settled && !isReplaying && !sessionInvalid;
  const animateResult = !reduceMotion && resultView !== "reopen";
  const announcing = showResult && resultView === "announce" && !snapshot.final &&
    (snapshot.result?.kind === "win" || snapshot.result?.kind === "exhaustive");
  const resultOpen = showResult && !announcing && !resultHidden;
  // Feed both the board and its sound cues the same frame. Hide the result
  // and restore the previous balances until the river catches up.
  const table = useMemo<Table>(() => {
    const result = snapshot.result;
    const beforeResult = isReplaying || snapshot.state === "playing";
    if (!snapshot.players) return snapshot;
    if (!isReplaying && !(result && (beforeResult || announcing))) return snapshot;
    const hiddenSteps = queue.slice(1);
    const paidSticks = result ? result.score_delta.reduce((sum, delta) => sum + delta, 0) / 1000 : 0;
    let kyotaku = snapshot.kyotaku + paidSticks;
    const players = snapshot.players.map((p) => {
      const frame = replayPlayer(p, hiddenSteps, current);
      const hiddenRiichi = p.riichi && frame.hiddenRiichi;
      if (hiddenRiichi) kyotaku--;
      const score = result ? result.scores[p.seat] - result.score_delta[p.seat] : p.score;
      return {
        ...p,
        score: score + (hiddenRiichi ? 1000 : 0),
        drawn: beforeResult && p.seat === viewer ? null : p.drawn,
        hand_count: frame.hand_count,
        river: frame.river,
        melds: frame.melds,
        riichi: !hiddenRiichi && p.riichi,
      };
    });
    const pendingKans = hiddenSteps.filter(s => s.kind === "call" && s.meld.name.endsWith("KAN")).length;
    // The final snapshot may already include the *next* draw. Account
    // for that and replacement draws without charging a draw for chi/pon.
    const nextDraw = isReplaying && !result && snapshot.players.some(p =>
      p.hand_count % 3 === 2 && (p.drawn || snapshot.active_seats.includes(p.seat)) && !awaitingCut(snapshot, p));
    const pendingDraws = hiddenSteps.filter(step => step.kind === "discard" ? !step.afterCall :
      step.kind === "call" && ["MELD_ANKAN", "MELD_KAKAN"].includes(step.meld.name)).length;
    return {
      ...snapshot,
      players,
      kyotaku,
      dora_indicators: snapshot.dora_indicators.slice(0, Math.max(1, snapshot.dora_indicators.length - pendingKans)),
      state: beforeResult ? "playing" : snapshot.state,
      result: beforeResult ? null : result,
      thinking: isReplaying ? null : snapshot.thinking,
      decision_notes: beforeResult && result ? snapshot.decision_notes?.filter(note =>
        note.action.kind !== "A_RON" && note.action.kind !== "A_TSUMO_WIN") : snapshot.decision_notes,
      live_remaining: snapshot.live_remaining + pendingDraws
        + Number(nextDraw)
        + (beforeResult && result?.winners[0]?.tsumo ? 1 : 0),
    };
  }, [isReplaying, queue, snapshot, viewer, announcing, current]);

  // Match the contact frame of settle-discard in style.css.
  const selfDraw = activeDiscard?.seat === viewer && activeDiscard.tsumogiri;
  useTableSound(table, isReplaying, animateDiscard ? discardMs * (selfDraw ? .74 : .52) / 1000 : 0);

  // Track last discard, newly dropped tiles, score deltas, and directional cut-ins.
  useEffect(() => {
    const prev = prevTableRef.current;
    prevTableRef.current = table;
    if (!prev || prev.table_id !== table.table_id || prev.round_id !== table.round_id) {
      setUnsequencedSeat(null);
      setInstantBanner(null);
      setNewRiverTiles({});
      setScoreDeltas({});
      return;
    }
    if (table.state === "playing" && prev.players && table.players) {
      const nextNew: Record<number, number | null> = {};
      const nextDeltas: Record<number, number> = {};
      let sawRiichi = false;
      for (const p of table.players) {
        const oldP = prev.players.find((o) => o.seat === p.seat);
        if (!oldP) continue;
        if (p.river.length > oldP.river.length) {
          if (p.river.at(-1)?.seq == null) setUnsequencedSeat(p.seat);
          nextNew[p.seat] = p.river.length - 1;
        }
        if (p.score !== oldP.score) {
          nextDeltas[p.seat] = p.score - oldP.score;
        }
        const declaration = !oldP.riichi && p.riichi;
        sawRiichi ||= declaration;
        // Instant mode skips the queue, but still acknowledges the last call.
        if (!current) {
          const meld = p.melds.find((m, i) => m.name !== oldP.melds[i]?.name);
          if (declaration || meld) setInstantBanner({ id: ++bannerSeq.current, seat: p.seat, meld });
        }
      }
      if (Object.keys(nextNew).length) {
        setNewRiverTiles(nextNew);
      }
      if (Object.keys(nextDeltas).length) {
        setScoreDeltas(nextDeltas);
      }
      if (sawRiichi) {
        setRiichiFlash(true);
      }
    }
  }, [table, current]);

  useEffect(() => {
    if (!Object.keys(newRiverTiles).length) return;
    const timer = window.setTimeout(() => setNewRiverTiles({}), 500);
    return () => window.clearTimeout(timer);
  }, [newRiverTiles]);

  useEffect(() => {
    if (!Object.keys(scoreDeltas).length) return;
    const timer = window.setTimeout(() => setScoreDeltas({}), 1450);
    return () => window.clearTimeout(timer);
  }, [scoreDeltas]);

  useEffect(() => {
    if (!riichiFlash) return;
    const timer = window.setTimeout(() => setRiichiFlash(false), 650);
    return () => window.clearTimeout(timer);
  }, [riichiFlash]);

  useEffect(() => {
    if (!instantBanner) return;
    const timer = window.setTimeout(() => setInstantBanner(null), 1150);
    return () => window.clearTimeout(timer);
  }, [instantBanner]);

  const decisionWindow = JSON.stringify([table.table_id, table.round_id, table.revision, table.viewer, table.window]);
  useLayoutEffect(() => {
    setGroup(null);
    setHoveredChoice(null);
    setSubmitted(false);
    submissionLock.current = false;
    autoAttempt.current = null;
  }, [decisionWindow]);

  // A normal discard and a riichi declaration can use the same physical tile.
  useLayoutEffect(() => setSelectedHand(null), [decisionWindow, group]);

  useEffect(() => {
    if (
      submissionLock.current &&
      !pending &&
      !table.busy &&
      table.view_version > submittedVersion.current
    ) {
      submissionLock.current = false;
      setSubmitted(false);
    }
  }, [table.view_version, table.busy, pending]);

  useLayoutEffect(() => {
    setResultView("announce");
    setResultSeat(null);
  }, [snapshot.table_id, snapshot.round_id, snapshot.state]);

  useEffect(() => {
    if (resultHidden) resultReopenRef.current?.focus();
  }, [resultHidden]);

  useEffect(() => {
    if (notesOpen && !window.matchMedia("(min-width: 1280px)").matches) {
      notesRef.current?.scrollIntoView({ behavior: "smooth", block: "nearest" });
    }
  }, [notesOpen]);

  useEffect(() => {
    if (exitWasOpen.current && !exitConfirm) exitButtonRef.current?.focus();
    exitWasOpen.current = exitConfirm;
  }, [exitConfirm]);

  useEffect(() => {
    const modal = modalRef.current;
    if (!modal) return;
    const focusable = () => Array.from(modal.querySelectorAll<HTMLButtonElement>("button:not(:disabled)"));
    focusable()[0]?.focus({ preventScroll: true });
    const trapFocus = (event: KeyboardEvent) => {
      if (event.key !== "Tab") return;
      const buttons = focusable();
      if (!buttons.length) return;
      const first = buttons[0], last = buttons[buttons.length - 1];
      if (event.shiftKey && document.activeElement === first) { event.preventDefault(); last.focus(); }
      else if (!event.shiftKey && document.activeElement === last) { event.preventDefault(); first.focus(); }
    };
    modal.addEventListener("keydown", trapFocus);
    return () => modal.removeEventListener("keydown", trapFocus);
  }, [exitConfirm, resultHidden, announcing, showResult, table.state]);

  const doraSet = useMemo(
    () => new Set((table.dora_indicators || []).map(doraFromIndicator)),
    [table.dora_indicators],
  );

  const labels = table.spectator ? observerNames : names;
  const position = (seat: number) => (seat - viewer + 4) % 4;
  const candidates = table.spectator || isReplaying ? [] : table.candidates || [];
  const busy = pending || table.busy || submitted || (isReplaying && (!table.spectator || settled));
  const own = table.players?.find((p) => p.seat === viewer);
  // Opponent decisions change the action window, but leave our hovered hand intact.
  const previewScope = JSON.stringify([table.table_id, table.round_id, table.state, viewer, own?.hand, own?.drawn]);
  useLayoutEffect(() => setPreview(null), [previewScope]);
  const discards = candidates.filter((c) => c.kind === "A_DISCARD");
  const special = Array.from(
    new Set(
      candidates
        .filter((c) => c.kind !== "A_DISCARD" && c.kind !== "A_PASS")
        .map((c) => c.kind),
    ),
  );
  const pass = candidates.find((c) => c.kind === "A_PASS");

  const findDiscard = useCallback(
    (tile: string, drawn: boolean) =>
      candidates.find(
        (c) =>
          c.kind === (group === "A_RIICHI_DISCARD" ? "A_RIICHI_DISCARD" : "A_DISCARD") &&
          c.args[0] === `TILE_${tile}` &&
          c.args[1] === (drawn ? "TSUMOGIRI" : "TEDASHI"),
      ),
    [candidates, group],
  );

  const submit = useCallback(
    async (c: Candidate) => {
      if (busy || submissionLock.current) return;
      setQueue([]);
      submissionLock.current = true;
      submittedVersion.current = table.view_version;
      setSubmitted(true);
      setPreview(null);
      setSelectedHand(null);
      setHoveredChoice(null);
      setGroup(null);
      if (await onAction(c)) {
        if (c.kind === "A_PASS") playCue("pass");
      } else {
        submissionLock.current = false;
        setSubmitted(false);
      }
    },
    [busy, onAction, table.view_version],
  );

  // Client-side Tenpai & Wait calculation strictly from visible own hand & melds
  const discardWaits = useMemo(() => {
    if (!showWaitHints || table.spectator || !own?.hand || (!discards.length && group !== "A_RIICHI_DISCARD")) {
      return new Map<string, string[]>();
    }
    return computeDiscardWaits(own.hand, own.drawn, own.melds.length);
  }, [showWaitHints, table.spectator, own?.hand, own?.drawn, own?.melds.length, discards.length, group]);

  const currentWaits = useMemo(() => {
    if (!showWaitHints || table.spectator || !own?.hand) return [];
    const expected = 13 - own.melds.length * 3;
    if (own.hand.length !== expected || own.drawn) return [];
    return computeCurrentWaits(own.hand, own.melds.length);
  }, [showWaitHints, table.spectator, own?.hand, own?.drawn, own?.melds.length]);

  const ownFuritenCurrent = useMemo(
    () => (own ? isFuriten(currentWaits, own.river) : false),
    [currentWaits, own],
  );

  // Quick auto-toggles execution (human play only)
  useEffect(() => {
    if (
      table.spectator ||
      table.state !== "playing" ||
      busy ||
      submissionLock.current ||
      group ||
      !candidates.length
    ) {
      return;
    }
    const win = candidates.find((c) => c.kind === "A_TSUMO_WIN" || c.kind === "A_RON");
    let action = autoWin ? win : undefined;
    if (!win && table.response_window && autoNoCall) action = pass;
    if (!win && !table.response_window && autoTsumogiri && !candidates.some((c) =>
      c.kind === "A_RIICHI_DISCARD" || c.kind === "A_ANKAN" || c.kind === "A_KAKAN",
    )) {
      action = candidates.find((c) => c.kind === "A_DISCARD" && c.args[1] === "TSUMOGIRI");
    }
    // A rejection unlocks manual input. Only a fresh decision or explicitly
    // turning the assist off and on may send the same action automatically again.
    if (!action) {
      autoAttempt.current = null;
      return;
    }
    if (autoAttempt.current === action.id) return;
    autoAttempt.current = action.id;
    void submit(action);
  }, [
    table.spectator,
    table.state,
    table.revision,
    table.response_window,
    busy,
    group,
    candidates,
    pass,
    autoWin,
    autoNoCall,
    autoTsumogiri,
    submit,
  ]);

  const cancelGesture = useCallback(() => {
    gesture.current = null;
    allowPointerClick.current = false;
    setDragState(null);
  }, []);

  // Keyboard shortcuts
  useEffect(() => {
    const onKeyDown = (event: KeyboardEvent) => {
      if (event.key === "Escape" && !sessionInvalid) {
        cancelGesture();
        if (exitConfirm) setExitConfirm(false);
        else if (announcing) setResultView("details");
        else if (showResult && !resultHidden) setResultView("hidden");
        else if (settingsOpen) { setSettingsOpen(false); settingsButtonRef.current?.focus(); }
        else if (help) { setHelp(false); helpButtonRef.current?.focus(); }
        else if (group) { setGroup(null); setHoveredChoice(null); }
        else if (selectedHand) { setSelectedHand(null); setPreview(null); }
        return;
      }
      if (sessionInvalid || event.defaultPrevented || event.metaKey || event.ctrlKey || event.altKey) return;
      const focused = document.activeElement;
      if (document.querySelector('dialog[open], [role="dialog"], [role="menu"], .sound-popover, .choice-panel') ||
          focused?.closest('input, select, textarea, [contenteditable="true"]')) return;
      if (event.key.toLowerCase() === "m") {
        event.preventDefault();
        if (!event.repeat) toggleSound();
        return;
      }
      if (focused?.closest('[aria-haspopup], .table-tools')) return;

      if (event.key === "h" || event.key === "H" || event.key === "?") {
        event.preventDefault();
        setHelp((v) => !v);
        return;
      }
      if (help) return;

      if (event.key === "d" || event.key === "D") {
        setShowScoreDiff((v) => !v);
        return;
      }
      if (event.key === "f" || event.key === "F") {
        event.preventDefault();
        void toggleFullscreen();
        return;
      }

      if (!table.spectator && (event.key === "ArrowLeft" || event.key === "ArrowRight")) {
        const buttons = Array.from(handRef.current?.querySelectorAll<HTMLButtonElement>("button.tile:not(:disabled)") ?? []);
        if (!buttons.length) return;
        const idx = buttons.indexOf(document.activeElement as HTMLButtonElement);
        event.preventDefault();
        if (idx === -1) buttons[event.key === "ArrowLeft" ? buttons.length - 1 : 0].focus();
        else buttons[(idx + (event.key === "ArrowRight" ? 1 : buttons.length - 1)) % buttons.length].focus();
        return;
      }

      if (!table.spectator && table.state === "playing" && !busy) {
        const key = event.key.toLowerCase();
        const triggerKind = (kind: string) => {
          const cs = candidates.filter((c) => c.kind === kind);
          if (!cs.length) return false;
          if (cs.length === 1 && kind !== "A_RIICHI_DISCARD") void submit(cs[0]);
          else setGroup((curr) => (curr === kind ? null : kind));
          return true;
        };
        if (key === "r" && triggerKind("A_RIICHI_DISCARD")) return;
        if (key === "c" && triggerKind("A_CHI")) return;
        if (key === "p" && triggerKind("A_PON")) return;
        if (key === "k" && (triggerKind("A_DAIMINKAN") || triggerKind("A_ANKAN") || triggerKind("A_KAKAN"))) return;
        if (key === "w" && (triggerKind("A_TSUMO_WIN") || triggerKind("A_RON"))) return;
        if ((key === "s" || event.key === "Backspace") && pass) {
          event.preventDefault();
          void submit(pass);
          return;
        }
      }

      if (table.spectator && table.state === "playing" && !settled) {
        if (event.key === " " && focused?.tagName !== "BUTTON") {
          event.preventDefault();
          if (!pending && !table.busy) onControl(table.paused ? "resume" : "pause");
        } else if (event.key === "." && table.paused && !pending && !table.busy) {
          onControl("step");
        } else if (/^[1-4]$/.test(event.key)) {
          onControl("view", Number(event.key) - 1);
        } else if (event.key === "n" || event.key === "N") {
          setNotesOpen((v) => !v);
        } else if (event.key === "[" || event.key === "]") {
          const speeds = spectatorIntervals;
          const cur = table.playback_interval ?? 1.5;
          const idx = speeds.indexOf(cur);
          const nextIdx = event.key === "[" ? Math.max(0, (idx === -1 ? 1 : idx) - 1) : Math.min(speeds.length - 1, (idx === -1 ? 1 : idx) + 1);
          if (!busy) onControl("speed", speeds[nextIdx]);
        }
      }
    };
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, [
    exitConfirm,
    settingsOpen,
    group,
    selectedHand,
    help,
    resultHidden,
    announcing,
    showResult,
    settled,
    sessionInvalid,
    table.state,
    table.spectator,
    table.paused,
    table.busy,
    table.playback_interval,
    pending,
    busy,
    candidates,
    pass,
    onControl,
    submit,
    toggleFullscreen,
    cancelGesture,
  ]);

  // Compare tile kinds, so red fives and ordinary fives match across all rivers.
  const activePreviewTile = preview ?? selectedHand?.tile ?? null;
  const selectedTile = activePreviewTile ? normalizeTileKind(activePreviewTile) : null;
  const seenCount = selectedTile ? countVisibleTile(table, selectedTile, viewer) : 0;

  // Determine active wait list to show in the wait-preview popover
  const previewCandidateWaits = useMemo(() => {
    if (!showWaitHints || table.spectator || !own) return null;
    if (!busy && selectedTile && discardWaits.has(selectedTile)) {
      const waits = discardWaits.get(selectedTile)!;
      return {
        waits,
        furiten: isFuriten(waits, own.river),
      };
    }
    if (tenpaiInspect && currentWaits.length > 0) {
      return {
        waits: currentWaits,
        furiten: ownFuritenCurrent,
      };
    }
    return null;
  }, [showWaitHints, table.spectator, own, busy, selectedTile, discardWaits, tenpaiInspect, currentWaits, ownFuritenCurrent]);

  // Highlight hand tiles that would be consumed by hovering a multi-choice call option
  const consumedCounts = useMemo(() => {
    const map = new Map<string, number>();
    if (!hoveredChoice) return map;
    const tileArgs = hoveredChoice.args.filter(
      (a): a is string => typeof a === "string" && a.startsWith("TILE_"),
    );
    const fromSelf = hoveredChoice.args[0] === "SELF";
    const consumed = fromSelf ? tileArgs : tileArgs.slice(1);
    for (const arg of consumed) {
      const tStr = arg.slice(5);
      map.set(tStr, (map.get(tStr) ?? 0) + 1);
    }
    return map;
  }, [hoveredChoice]);

  const showIllegal = !busy && (discards.length > 0 || group === "A_RIICHI_DISCARD");
  const trigger = table.response_window && candidates.length ? table.response_trigger : null;
  const playerAt = (relativePosition: number) =>
    table.players?.find((p) => position(p.seat) === relativePosition);

  const handleTileClick = (key: string, tile: string, drawn: boolean) => {
    const c = findDiscard(tile, drawn);
    if (!c) return;
    if (discardMode === "double" && (selectedHand?.key !== key || selectedHand.candidateId !== c.id)) {
      playCue("select");
      setSelectedHand({ key, tile, candidateId: c.id });
      setPreview(tile);
      return;
    }
    void submit(c);
  };

  const canDrag = table.state === "playing" && !!table.window && !table.spectator && !busy;
  const finishGesture = useEffectEvent((id: string, dy: number) => {
    const candidate = candidates.find((c) => c.id === id);
    if (!candidate) return;
    if (dy <= -36) void submit(candidate);
    else allowPointerClick.current = true;
  });

  useLayoutEffect(() => {
    setDragState(null);
    if (!canDrag) return;
    const onMove = (event: PointerEvent) => {
      const drag = gesture.current;
      if (!drag || drag.pointerId !== event.pointerId) return;
      const dy = event.clientY - drag.startY;
      setDragState(dy < -6 ? { key: drag.key, dy: Math.max(-72, dy) } : null);
    };
    const onCancel = (event: PointerEvent) => {
      if (gesture.current?.pointerId === event.pointerId) cancelGesture();
    };
    const onUp = (event: PointerEvent) => {
      const drag = gesture.current;
      if (!drag || drag.pointerId !== event.pointerId) return;
      gesture.current = null;
      setDragState(null);
      finishGesture(drag.candidateId, event.clientY - drag.startY);
    };
    const controller = new AbortController();
    const options = { signal: controller.signal };
    window.addEventListener("pointermove", onMove, options);
    window.addEventListener("pointercancel", onCancel, options);
    window.addEventListener("pointerup", onUp, options);
    window.addEventListener("blur", cancelGesture, options);
    return () => {
      controller.abort();
      gesture.current = null;
      allowPointerClick.current = false;
    };
  }, [decisionWindow, canDrag, group, cancelGesture]);

  const handleTilePointerDown = (event: React.PointerEvent<HTMLButtonElement>, key: string, candidate?: Candidate) => {
    if (event.button !== 0 || !canDrag || !candidate || gesture.current) return;
    allowPointerClick.current = false;
    gesture.current = { pointerId: event.pointerId, startY: event.clientY, key, candidateId: candidate.id };
  };

  const resultSeats = table.final
    ? table.final.ranks.flatMap((rank, seat) => rank === 1 ? [seat] : [])
    : [...new Set(table.result?.winners.map((winner) => winner.actor) ?? [])];
  const featuredSeat = resultSeat != null && resultSeats.includes(resultSeat) ? resultSeat : resultSeats[0];
  const featuredCharacter = featuredSeat == null ? undefined : cast.seats[featuredSeat];
  // The call portrait and status have the same lifetime as their step.
  // In particular a late poll cannot leave a pon over the next discard.
  const banner: CallBanner | null = activeCall
    ? { id: `call-${activeCall.seat}-${activeCall.index}-${activeCall.meld.name}`, seat: activeCall.seat, meld: activeCall.meld }
    : activeDiscard?.riichi ? { id: `riichi-${activeDiscard.seat}`, seat: activeDiscard.seat }
    : current ? null : instantBanner;
  const tone = !banner?.meld ? "riichi" : banner.meld.name === "MELD_CHI" ? "chi" :
    banner.meld.name === "MELD_PON" ? "pon" : "kan";
  const callLabel = banner?.meld ? actionNames[banner.meld.name.replace("MELD_", "A_")] || t("杠")
    : actionNames.A_RIICHI_DISCARD;
  const status = activeCall
    ? [labels[activeCall.seat], callLabel, tileName(activeCall.meld.called_tile ?? activeCall.meld.base_tile, t, locale)].join(" ")
    : activeDiscard
    ? <span className="turn-playback" key={`${activeDiscard.seat}-${activeDiscard.riverIndex}`}>
        {labels[activeDiscard.seat]}
        <span>{selfDraw ? t("摸切") : t("打出")} {tileName(activeDiscard.tile, t, locale)}</span>
      </span>
    : isReplaying
    ? t("牌局进行中")
    : table.thinking !== null && table.thinking !== undefined
      ? t("{seat}正在思考", { seat: labels[table.thinking] })
      : table.spectator
        ? table.paused ? t("观战已暂停") : t("AI 对战进行中")
        : busy
          ? t("正在处理你的选择")
          : candidates.length
            ? t("轮到你了，慢慢想。")
            : t("牌局进行中");

  const actionToneClass = (kind: string) => {
    if (kind.includes("WIN") || kind === "A_RON") return "win-button";
    if (kind === "A_RIICHI_DISCARD") return group === kind ? "riichi-button active-action" : "riichi-button";
    if (group === kind) return "active-action";
    if (kind === "A_CHI") return "light chi-button";
    if (kind === "A_PON") return "light pon-button";
    if (kind.includes("KAN")) return "light kan-button";
    if (kind === "A_ABORT_KYUUSHU") return "light abort-button";
    return "light";
  };

  // Track remaining consume highlights across hand tiles
  const remainingConsume = new Map(consumedCounts);
  const takeConsumeHighlight = (tile: string) => {
    const cnt = remainingConsume.get(tile) ?? 0;
    if (cnt > 0) {
      remainingConsume.set(tile, cnt - 1);
      return true;
    }
    return false;
  };

  const win = table.result?.winners[0];
  const ownWin = table.result?.winners.find(w => w.actor === viewer);
  // A forced draw may never have had a snapshot of its own. Its value
  // is public in the discard. Show it in the slot without counting it twice.
  const ownDraw = selfDraw && animateDiscard ? activeDiscard.tile : ownWin?.tsumo ? ownWin.winning_tile : own?.drawn;
  const tenpaiReveal = table.result?.tenpai?.some(p => p.seat === viewer);
  const winningDiscard = win && !win.tsumo && !win.yaku.includes("Y_CHANKAN")
    ? { source: win.target, tile: win.winning_tile, kind: "discard" as const }
    : null;
  // An instant update can contain several seats' discards. Include called
  // tiles in the comparison so the marker never falls back to an older tile.
  let lastDiscardSeat = unsequencedSeat;
  let latestSeq = -1;
  for (const player of table.players ?? []) {
    const seq = player.river.at(-1)?.seq;
    if (seq != null && seq > latestSeq) {
      latestSeq = seq;
      lastDiscardSeat = player.seat;
    }
  }
  const turnRelPos = announcing && win ? position(win.actor) :
    current != null
      ? position(current.seat)
      : table.thinking != null
        ? position(table.thinking)
        : !table.response_window && candidates.length
          ? 0
          : undefined;
  const roundTitle = t("{wind}{round}局", {
    wind: winds[table.round_wind],
    round: ["", t("一"), t("二"), t("三"), t("四")][table.round_number],
  });

  return (
    <>
      {!resultOpen && notices}
      {table.state === "loading" ? (
        <LoadingRoom key={table.table_id} cast={cast} spectator={table.spectator} pending={pending} onExit={onExit} />
      ) : table.state === "failed" ? (
        <div className="loading-room">
          <span className="error-symbol">!</span>
          <h2>{t("这桌暂时告一段落。")}</h2>
          <p role="alert">{t(table.error || "")}</p>
          <button className="button primary" disabled={pending} onClick={() => void onExit()}>
            {t("返回配置，重新开始")}<ArrowRight size={17} />
          </button>
        </div>
      ) : (
        own && (
          <TilePreview value={selectedTile}>
            <div ref={stageRef} className={`game-stage ${table.spectator && notesOpen ? "with-notes" : ""}`}>
              <div className="felt-frame">
                <div
                  className={`felt-table ${table.spectator ? "spectator-table" : ""} ${riichiFlash ? "riichi-flash" : ""}`}
                  data-motion={reduceMotion ? "reduced" : "standard"}
                  data-step={current?.kind}
                  data-dealing={!introHidden && !reduceMotion && (current?.kind === "deal" || (!current && table.live_remaining >= 69))}
                  style={{ "--discard-time": discardMs + "ms" } as React.CSSProperties}
                  onContextMenu={(event) => {
                    if (group || selectedHand || gesture.current) {
                      event.preventDefault();
                      cancelGesture();
                      setGroup(null);
                      setHoveredChoice(null);
                      setSelectedHand(null);
                      setPreview(null);
                    }
                  }}
                >
                  {/* Top-Left HUD: Round, Honba/Kyotaku & Prominent Dora Indicators */}
                  <div className="table-hud" aria-label={t("对局信息")}>
                    <div className="table-hud-top">
                      <div className="round-label">{roundTitle}</div>
                      <span className="table-mode">{modes[table.mode].name}</span>
                    </div>
                    <div className="round-counters">
                      <span><i className="stick-icon honba-stick" aria-hidden="true" />{table.honba} {t("本场")}</span>
                      <span><i className="stick-icon kyotaku-stick" aria-hidden="true" />{table.kyotaku} {t("供托")}</span>
                    </div>
                    <div className="table-hud-dora">
                      <div className="dora-label">{t("宝牌指示牌")}</div>
                      <div className="dora-tiles">
                        {table.dora_indicators.map((tile, i) => (
                          <Tile tile={tile} small key={i} onPreview={setPreview} />
                        ))}
                        {Array.from(
                          { length: Math.max(0, 5 - table.dora_indicators.length) },
                          (_, i) => (
                            <Tile small back key={`back${i}`} />
                          ),
                        )}
                      </div>
                    </div>
                  </div>

                  {/* Top-Right Unified Table Tools Capsule */}
                  <div className="table-tools">
                    <SoundControl />
                    <LanguageSwitcher />
                    {resultHidden && showResult && (
                      <button ref={resultReopenRef} className="table-tool result-reopen"
                        aria-label={t("查看结算")} title={t("查看结算")} onClick={() => setResultView("reopen")}>
                        <Trophy size={16} /><span>{t("查看结算")}</span>
                      </button>
                    )}
                    <button
                      type="button"
                      className="table-tool"
                      ref={settingsButtonRef}
                      aria-label={t("牌桌设置")}
                      title={t("牌桌设置")}
                      aria-haspopup="dialog"
                      aria-expanded={settingsOpen}
                      aria-controls="table-settings"
                      onClick={() => {
                        setSettingsOpen((v) => !v);
                        setHelp(false);
                      }}
                    >
                      <Settings size={17} />
                    </button>
                    <button
                      type="button"
                      className="table-tool fullscreen-btn"
                      aria-label={isFullscreen ? t("退出全屏") : t("全屏显示")}
                      title={isFullscreen ? t("退出全屏") : t("全屏显示")}
                      aria-pressed={isFullscreen}
                      onClick={() => void toggleFullscreen()}
                    >
                      {isFullscreen ? <Minimize2 size={17} /> : <Maximize2 size={17} />}
                    </button>
                    <button
                      type="button"
                      className="table-tool"
                      ref={helpButtonRef}
                      aria-label={t("操作说明")}
                      title={t("操作说明")}
                      aria-expanded={help}
                      aria-controls="table-help"
                      onClick={() => {
                        setHelp((v) => !v);
                        setSettingsOpen(false);
                      }}
                    >
                      <CircleHelp size={17} />
                    </button>
                    <button
                      type="button"
                      className="table-tool"
                      ref={exitButtonRef}
                      aria-label={t("退出牌桌")}
                      title={pending ? t("正在处理操作，请稍候") : t("退出牌桌")}
                      disabled={pending}
                      onClick={() => { setExitError(false); setExitConfirm(true); }}
                    >
                      <DoorOpen size={17} />
                    </button>
                  </div>

                  {/* Table Settings Popover */}
                  {settingsOpen && (
                    <div
                      id="table-settings"
                      ref={settingsRef}
                      className="table-settings-popover"
                      role="dialog"
                      aria-label={t("牌桌设置")}
                    >
                      <div className="table-help-heading">
                        <strong>{t("牌桌设置")}</strong>
                        <button
                          type="button"
                          className="text-button"
                          onClick={() => {
                            setSettingsOpen(false);
                            settingsButtonRef.current?.focus();
                          }}
                        >
                          {t("关闭")}
                        </button>
                      </div>
                      <div className="setting-row">
                        <span>{t("出牌方式")}</span>
                        <div className="setting-segment" role="group" aria-label={t("出牌方式")}>
                          <button
                            type="button"
                            aria-pressed={discardMode === "single"}
                            onClick={() => updateDiscardMode("single")}
                          >
                            {t("单击出牌")}
                          </button>
                          <button
                            type="button"
                            aria-pressed={discardMode === "double"}
                            onClick={() => updateDiscardMode("double")}
                          >
                            {t("双击确认")}
                          </button>
                        </div>
                      </div>
                      <div className="setting-row">
                        <span>{t("听牌与待牌提示")}</span>
                        <div className="setting-segment" role="group" aria-label={t("听牌与待牌提示")}>
                          <button
                            type="button"
                            aria-pressed={showWaitHints}
                            onClick={() => updateShowWaitHints(true)}
                          >
                            {t("开启")}
                          </button>
                          <button
                            type="button"
                            aria-pressed={!showWaitHints}
                            onClick={() => updateShowWaitHints(false)}
                          >
                            {t("关闭")}
                          </button>
                        </div>
                      </div>
                      {!table.spectator && (
                        <div className="setting-row">
                          <span>{t("AI 出牌节奏")}</span>
                          <div className="setting-segment" role="group" aria-label={t("AI 出牌节奏")}>
                            {(Object.keys(paceLabels) as AiPace[]).map((pace) => (
                              <button key={pace} type="button" aria-pressed={aiPace === pace}
                                onClick={() => updateAiPace(pace)}>
                                {t(paceLabels[pace])}
                              </button>
                            ))}
                          </div>
                        </div>
                      )}
                      <div className="setting-row">
                        <span>{t("动画效果")}</span>
                        <div className="setting-segment" role="group" aria-label={t("动画效果")}>
                          <button
                            type="button"
                            aria-pressed={!reducedMotion}
                            onClick={() => updateReducedMotion(false)}
                          >
                            {t("标准")}
                          </button>
                          <button
                            type="button"
                            aria-pressed={reducedMotion}
                            onClick={() => updateReducedMotion(true)}
                          >
                            {t("精简")}
                          </button>
                        </div>
                      </div>
                      <div className="setting-row">
                        <span>{t("点数显示")}</span>
                        <div className="setting-segment" role="group" aria-label={t("点数显示")}>
                          <button
                            type="button"
                            aria-pressed={!showScoreDiff}
                            onClick={() => setShowScoreDiff(false)}
                          >
                            {t("实际点数")}
                          </button>
                          <button
                            type="button"
                            aria-pressed={showScoreDiff}
                            onClick={() => setShowScoreDiff(true)}
                          >
                            {t("相对点差")}
                          </button>
                        </div>
                      </div>
                    </div>
                  )}

                  {/* Spectator Controls Dock */}
                  {table.spectator && (
                    <div className="spectator-controls" aria-label={t("观战控制")}>
                      <span className="spectator-badge"><Bot size={14} />{t("AI 观战")}</span>
                      <label>
                        <span className="sr-only">{t("观战视角")}</span>
                        <select aria-label={t("观战视角")} title={t("观战视角")} value={viewer}
                          disabled={sessionInvalid || (settled && isReplaying) || !["playing", "round_result"].includes(table.state)}
                          onChange={(e) => onControl("view", Number(e.target.value))}>
                          {observerNames.map((name, seat) => <option key={seat} value={seat}>{t("{seat}视角", { seat: name })}</option>)}
                        </select>
                      </label>
                      <button className="table-tool" disabled={busy || table.state !== "playing"}
                        aria-label={table.paused ? t("继续播放") : t("暂停播放")}
                        title={table.paused ? t("继续播放") : t("暂停播放")}
                        onClick={() => onControl(table.paused ? "resume" : "pause")}>
                        {table.paused ? <Play size={17} /> : <Pause size={17} />}
                      </button>
                      <button className="table-tool" aria-label={t("单步")} title={table.paused ? t("单步") : t("暂停后可单步")} disabled={busy || !table.paused || table.state !== "playing"}
                        onClick={() => onControl("step")}><SkipForward size={17} /></button>
                      <select aria-label={t("播放速度")} title={t("播放速度")} value={table.playback_interval ?? 1.5} disabled={busy}
                        onChange={(e) => onControl("speed", Number(e.target.value))}>
                        {spectatorIntervals.map((seconds, i) => (
                          <option key={seconds} value={seconds}>{t(["慢速", "常速", "快速", "极速"][i])}</option>
                        ))}
                      </select>
                      <button className="table-tool spectator-notes-button" aria-label={t("AI决策说明")} title={t("AI决策说明")} aria-expanded={notesOpen}
                        onClick={() => setNotesOpen(!notesOpen)}><MessageSquareText size={17} /><span>{t("决策说明")}</span></button>
                    </div>
                  )}

                  {/* 2-Tab Help & Info Drawer */}
                  {help && (
                    <div id="table-help" className="table-help" role="region" aria-label={t("操作说明")}>
                      <div className="table-help-heading">
                        <strong>{t("操作说明")}</strong>
                        <div className="help-tabs" role="tablist">
                          <button
                            type="button"
                            role="tab"
                            aria-selected={helpTab === "controls"}
                            onClick={() => setHelpTab("controls")}
                          >
                            {t("操作与快捷键")}
                          </button>
                          <button
                            type="button"
                            role="tab"
                            aria-selected={helpTab === "info"}
                            onClick={() => setHelpTab("info")}
                          >
                            {t("牌桌与模型")}
                          </button>
                        </div>
                        <button className="text-button" onClick={() => { setHelp(false); helpButtonRef.current?.focus(); }}>{t("关闭")}</button>
                      </div>
                      {helpTab === "controls" ? (
                        <>
                          <p>
                            {table.spectator
                              ? t("四席自动对战，可暂停、单步和调整播放速度。切换视角后查看该席手牌与已提交的决策说明。暂停会在当前决策完成后生效；每局结算后点击继续。")
                              : t("点击手牌直接打出；悬停或键盘聚焦可查看四家同种弃牌。立直先点「立直」再点舍牌。吃、碰、杠、荣和会显示来源玩家和目标牌；多个组合展开后点选即提交。真人没有倒计时。")}
                          </p>
                          {!table.spectator && (
                            <p>{t("支持上滑手牌快速出牌、右键取消选择，以及在右上角「牌桌设置」切换双击确认出牌。")}</p>
                          )}
                          <div className="shortcut-grid">
                            {table.spectator ? (
                              <>
                                <span><kbd>Space</kbd>{t("暂停 / 继续")}</span>
                                <span><kbd>.</kbd>{t("单步")}</span>
                                <span><kbd>1-4</kbd>{t("切换视角")}</span>
                                <span><kbd>N</kbd>{t("决策说明")}</span>
                                <span><kbd>[ / ]</kbd>{t("播放速度")}</span>
                              </>
                            ) : (
                              <>
                                <span><kbd>← / →</kbd>{t("选择手牌")}</span>
                                <span><kbd>R</kbd>{t("立直")}</span>
                                <span><kbd>C / P / K</kbd>{t("吃 / 碰 / 杠")}</span>
                                <span><kbd>W</kbd>{t("和牌")}</span>
                                <span><kbd>S</kbd>{t("跳过")}</span>
                              </>
                            )}
                            <span><kbd>D</kbd>{t("点差")}</span>
                            <span><kbd>F</kbd>{t("全屏显示")}</span>
                            <span><kbd>M</kbd>{t("音效")}</span>
                            <span><kbd>H</kbd>{t("操作说明")}</span>
                          </div>
                          <p>{t("刷新或退出后需重新开局。")}</p>
                        </>
                      ) : (
                        <div className="table-info-list">
                          {table.players?.map((p) => (
                            <div className="table-info-seat" key={p.seat}>
                              <span>{winds[p.wind]} · {labels[p.seat]}</span>
                              <SeatPolicy table={table} seat={p.seat} />
                            </div>
                          ))}
                          {(table.temperature != null || table.top_p != null) && (
                            <p>
                              {t("采样参数")} · T={table.temperature ?? "—"} · Top-P={table.top_p ?? "—"}
                            </p>
                          )}
                          {table.cross_mode && (
                            <p>
                              {t("当前模型训练于半庄，本桌采用东风规则，实际棋力以对局体验为准。")}
                            </p>
                          )}
                          {table.timings && (
                            <p>
                              {t("加载")}{table.timings.load_seconds.toFixed(2)}{t("s · 最近决策")}{" "}
                              {table.timings.last_decision_seconds?.toFixed(2) ?? "—"}
                              {t("s · 内存峰值")}{table.timings.peak_rss_mib.toFixed(0)} MiB
                            </p>
                          )}
                        </div>
                      )}
                    </div>
                  )}

                  {!introHidden && (!current || current.kind === "deal") && table.state === "playing" && (
                    <div className="round-intro" key={table.round_id} aria-hidden="true">
                      <span>RiichiLM</span>
                      <strong>{roundTitle}</strong>
                      <small>{table.honba} {t("本场")} · {t("好牌，值得等一等。")}</small>
                    </div>
                  )}

                  {banner && table.state === "playing" && (
                    <div className={`action-banner tone-${tone} from-pos-${position(banner.seat)}`} key={banner.id} aria-hidden="true" style={{ animationDuration: (discardMs || 1150) + "ms" }}>
                      <span className={`action-banner-portrait portrait-${cast.seats[banner.seat]}`} />
                      <div className="action-banner-copy">
                        <small>{labels[banner.seat]} · {t(characterNames[cast.seats[banner.seat]])}</small>
                        <strong>{callLabel}</strong>
                      </div>
                    </div>
                  )}

                  {announcing && table.result && (
                    <RoundAnnouncement key={`${table.table_id}-${table.round_id}-${viewer}`}
                      result={table.result} animate={animateResult} labels={labels}
                      onSkip={() => setResultView("details")} />
                  )}

                  <div className="table-surface" aria-hidden="true">
                    <div className="felt-rail" />
                  </div>

                  <TableTiles viewer={viewer} result={announcing && animateResult &&
                    (win || table.result?.tenpai?.length) ? table.result : null} />

                  {table.players!.filter((p) => p.seat !== viewer).map((p) => (
                    <Opponent
                      key={p.seat}
                      player={p}
                      table={table}
                      position={position(p.seat)}
                      portrait={cast.seats[p.seat]}
                      doraSet={doraSet}
                      viewerScore={own.score}
                      showScoreDiff={showScoreDiff}
                      scoreDelta={scoreDeltas[p.seat]}
                      activeDiscard={animateDiscard ? activeDiscard : null}
                      activeCall={activeCall}
                      onPreview={setPreview}
                    />
                  ))}

                  <div className="table-plane">
                    <button
                      type="button"
                      aria-pressed={showScoreDiff}
                      aria-label={t("点击切换点差")}
                      className={`table-center ${showScoreDiff ? "diff-active" : ""}`}
                      title={t("点击切换点差")}
                      onClick={() => setShowScoreDiff((v) => !v)}
                    >
                      <span className="center-scores" aria-hidden="true">
                        {[2, 3, 1, 0].map((pos) => {
                          const pl = playerAt(pos);
                          if (!pl) return null;
                          const txt = formatScore(pl.score, own.score, pos === 0, showScoreDiff, locale);
                          return (
                            <span
                              key={pos}
                              className={`center-edge pos-${pos} ${turnRelPos === pos ? "is-turn" : ""} ${pl.riichi ? "is-riichi" : ""}`}
                            >
                              <span className="center-wind">{locale === "en" ? pl.wind : winds[pl.wind]}</span>
                              <span className="center-points">{txt}</span>
                            </span>
                          );
                        })}
                      </span>
                      <span className="riichi-sticks-ring" aria-hidden="true">
                        {[2, 3, 1, 0].map((pos) =>
                          playerAt(pos)?.riichi ? <span key={pos} className={`riichi-stick pos-${pos}`} /> : null,
                        )}
                      </span>
                      <span className="center-core">
                        <span className="center-round-mini">{roundTitle}</span>
                        <span className={`remaining ${table.live_remaining <= 10 ? "low" : ""}`}>
                          {t("余牌")}<strong>{table.live_remaining}</strong>
                        </span>
                      </span>
                    </button>

                    {table.players!.map((p) => (
                      <River
                        key={p.seat}
                        player={p}
                        doraSet={doraSet}
                        trigger={isReplaying ? null : winningDiscard ?? trigger}
                        lastDiscardSeat={win || trigger ? null : activeDiscard?.seat ?? lastDiscardSeat}
                        newTileIdx={newRiverTiles[p.seat] ?? null}
                        claimed={activeCall?.source?.seat === p.seat ? activeCall.source.riverIndex : undefined}
                        arriving={animateDiscard && activeDiscard?.seat === p.seat ? activeDiscard.riverIndex : null}
                        position={position(p.seat)}
                        labels={labels}
                        onPreview={setPreview}
                      />
                    ))}
                  </div>

                  {/* Bottom-Left: Self Info & Quick Auto-Toggles */}
                  <div className={`self-info ${turnRelPos === 0 ? "is-turn" : ""} ${own.riichi ? "in-riichi" : ""}`}
                    data-seat={own.seat} data-winner={table.result?.winners.some(w => w.actor === viewer)}>
                    <span className={`seat-wind ${own.dealer ? "is-dealer" : ""}`}>{winds[own.wind]}</span>
                    <span className={`seat-avatar portrait-${cast.seats[own.seat]}`}
                      title={t(characterNames[cast.seats[own.seat]])} aria-hidden="true" />
                    <div className="self-seat-identity">
                      <strong>{labels[own.seat]}{table.spectator ? t(" · 观战视角") : ""}</strong>
                      <SeatPolicy table={table} seat={own.seat} />
                    </div>
                    <b>{own.score.toLocaleString(locale)}</b>
                    {showScoreDiff && <span className="diff-mode-tag">{t("点差")}</span>}
                    {own.dealer && <span className="dealer-label">{t("庄家")}</span>}
                    {own.riichi && <span className="riichi-badge">{t("立直")}</span>}
                    {!table.spectator && showWaitHints && currentWaits.length > 0 && (
                      <button
                        type="button"
                        className={`tenpai-badge ${ownFuritenCurrent ? "is-furiten" : ""}`}
                        onPointerEnter={() => setTenpaiInspect(true)}
                        onPointerLeave={() => setTenpaiInspect(false)}
                        onFocus={() => setTenpaiInspect(true)}
                        onBlur={() => setTenpaiInspect(false)}
                      >
                        {t("听牌")}
                        {ownFuritenCurrent && ` · ${t("振听")}`}
                      </button>
                    )}
                    {!!scoreDeltas[own.seat] && (
                      <span className={`score-delta-pop ${scoreDeltas[own.seat] > 0 ? "is-gain" : "is-loss"}`} aria-hidden="true">
                        {scoreDeltas[own.seat] > 0
                          ? `+${scoreDeltas[own.seat].toLocaleString(locale)}`
                          : scoreDeltas[own.seat].toLocaleString(locale)}
                      </span>
                    )}
                  </div>

                  {!table.spectator && table.state === "playing" && (
                    <div className="quick-toggles" role="group" aria-label={t("自动辅助")}>
                      <button
                        type="button"
                        className="quick-toggle"
                        aria-pressed={autoNoCall}
                        onClick={() => setAutoNoCall((v) => !v)}
                      >
                        {t("不鸣")}
                      </button>
                      <button
                        type="button"
                        className="quick-toggle"
                        aria-pressed={autoWin}
                        onClick={() => setAutoWin((v) => !v)}
                      >
                        {t("自动和牌")}
                      </button>
                      <button
                        type="button"
                        className="quick-toggle"
                        aria-pressed={autoTsumogiri}
                        onClick={() => setAutoTsumogiri((v) => !v)}
                      >
                        {t("自动摸切")}
                      </button>
                    </div>
                  )}

                  {/* Bottom-Center: Self Hand & Floating Tenpai Wait Preview */}
                  <div className="self-seat">
                    {previewCandidateWaits && (
                      <div className={`wait-preview ${previewCandidateWaits.furiten ? "is-furiten" : ""}`} role="status">
                        <span className="wait-preview-tag">
                          {previewCandidateWaits.furiten ? t("振听") : t("听牌")}
                        </span>
                        <div className="wait-preview-tiles">
                          {previewCandidateWaits.waits.map((w) => {
                            const left = Math.max(0, 4 - countVisibleTile(table, w, viewer));
                            return (
                              <span className="wait-item" key={w}>
                                <Tile tile={w} small dora={isDoraTile(w, doraSet)} />
                                <small className={left === 0 ? "is-empty" : ""}>
                                  {t("剩 {count}", { count: left })}
                                </small>
                              </span>
                            );
                          })}
                        </div>
                      </div>
                    )}
                    <div className="self-hand" data-open={!!ownWin || tenpaiReveal} data-tenpai={tenpaiReveal} ref={handRef} onClickCapture={(event) => {
                      // Native pointer clicks follow pointerup. Only a tap completed in this window may activate a tile.
                      if (event.detail > 0 && !allowPointerClick.current) event.stopPropagation();
                      allowPointerClick.current = false;
                    }}>
                      {(ownWin?.hand ?? own.hand ?? []).map((tile, i) => {
                        const key = `hand-${i}-${tile}`;
                        const cand = findDiscard(tile, false);
                        const legal = !busy && Boolean(cand);
                        const hasTenpai = showWaitHints && legal && discardWaits.has(normalizeTileKind(tile));
                        const consume = takeConsumeHighlight(tile);
                        const dy = dragState?.key === key ? dragState.dy : 0;
                        return (
                          <Tile
                            key={`${i}-${tile}`}
                            tile={tile}
                            dora={isDoraTile(tile, doraSet)}
                            tenpai={hasTenpai}
                            consumeHighlight={consume}
                            selected={selectedHand?.key === key}
                            dragOffsetY={dy}
                            onClick={table.spectator ? undefined : () => handleTileClick(key, tile, false)}
                            onPointerDown={table.spectator ? undefined : (e) => handleTilePointerDown(e, key, cand)}
                            onPreview={setPreview}
                            disabled={busy || !cand}
                            dim={showIllegal && !cand}
                          />
                        );
                      })}
                      {ownDraw && (() => {
                        const drawnTile = ownDraw;
                        const key = `drawn-${drawnTile}`;
                        const cand = findDiscard(drawnTile, true);
                        const legal = !busy && Boolean(cand);
                        const hasTenpai = showWaitHints && legal && discardWaits.has(normalizeTileKind(drawnTile));
                        const dy = dragState?.key === key ? dragState.dy : 0;
                        return (
                          <span className={selfDraw ? "drawn-tile replay-draw" : "drawn-tile"} key={selfDraw ? activeDiscard.riverIndex : "draw"}>
                            <Tile
                              tile={drawnTile}
                              dora={isDoraTile(drawnTile, doraSet)}
                              tenpai={hasTenpai}
                              selected={selectedHand?.key === key}
                              dragOffsetY={dy}
                              isNew
                              onClick={table.spectator ? undefined : () => handleTileClick(key, drawnTile, true)}
                              onPointerDown={table.spectator ? undefined : (e) => handleTilePointerDown(e, key, cand)}
                              onPreview={setPreview}
                              disabled={busy || !cand}
                              dim={showIllegal && !cand}
                            />
                          </span>
                        );
                      })()}
                    </div>
                  </div>

                  {/* Bottom-Right: Self Melds */}
                  {own.melds.length > 0 && (
                    <div className="self-melds">
                      <Melds calling={activeCall?.seat === viewer ? activeCall.index : undefined} player={own} position={0} labels={labels} doraSet={doraSet} onPreview={setPreview} />
                    </div>
                  )}

                  {/* Floating Action Dock above Self Melds */}
                  <div className="table-controls" aria-label={t("牌桌操作")}>
                    {trigger && (
                      <div className="response-context" role="status">
                        <span className="source-direction">
                          {["", t("右侧"), t("对面"), t("左侧")][trigger.source]}
                        </span>
                        <strong>{names[trigger.source]}</strong>
                        <span>
                          {trigger.kind === "kan" ? t("杠牌 · 可抢杠") : t("打出")}
                        </span>
                        <Tile tile={trigger.tile} small dora={isDoraTile(trigger.tile, doraSet)} onPreview={setPreview} />
                        <span className="response-hint">{t("请选择响应")}</span>
                      </div>
                    )}
                    {group && group !== "A_RIICHI_DISCARD" && (
                      <div
                        className="choice-panel"
                        aria-label={t("选择{action}的组合", { action: actionNames[group] })}
                      >
                        <span>{t("选择{action}的组合 · 点选即提交", { action: actionNames[group] })}</span>
                        <div className="choice-options">
                          {candidates
                            .filter((c) => c.kind === group)
                            .map((c) => {
                              const tiles = c.args.filter(
                                (a): a is string =>
                                  typeof a === "string" && a.startsWith("TILE_"),
                              );
                              const source = [
                                "SELF",
                                "SHIMOCHA",
                                "TOIMEN",
                                "KAMICHA",
                              ].indexOf(String(c.args[0]));
                              return (
                                <button
                                  key={c.id}
                                  className="choice"
                                  disabled={busy}
                                  onMouseEnter={() => setHoveredChoice(c)}
                                  onMouseLeave={() => setHoveredChoice(null)}
                                  onFocus={() => setHoveredChoice(c)}
                                  onBlur={() => setHoveredChoice(null)}
                                  onClick={() => void submit(c)}
                                >
                                  <strong>
                                    {actionNames[c.kind]}
                                    {source > 0 ? names[source] : ""}
                                  </strong>
                                  {tiles.map((a, i) => (
                                    <span
                                      key={i}
                                      className={
                                        source > 0 && i === 0
                                          ? "called-preview"
                                          : ""
                                      }
                                    >
                                      <Tile small tile={a.slice(5)} />
                                    </span>
                                  ))}
                                </button>
                              );
                            })}
                        </div>
                        <button
                          className="text-button"
                          onClick={() => {
                            setGroup(null);
                            setHoveredChoice(null);
                          }}
                        >
                          <X size={14} />
                          {t("取消选择")}
                        </button>
                      </div>
                    )}
                    <div className="action-dock">
                      {!trigger && (
                        <div className="turn-status" role="status">
                          <span
                            className={`turn-dot ${candidates.length && !busy ? "your-turn" : ""}`}
                          />
                          <span>
                            {group === "A_RIICHI_DISCARD"
                              ? t("请选择立直舍牌")
                              : table.state === "playing"
                                ? discards.length && !busy
                                  ? discardMode === "double"
                                    ? t("轮到你 · 双击手牌打出")
                                    : t("轮到你 · 点击手牌直接打出")
                                  : status
                                : t("本局已结算")}
                          </span>
                          {selectedTile && (
                            <span className="seen-pill">
                              {tileName(selectedTile, t, locale)} · {t("已见 {count}/4", { count: seenCount })}
                            </span>
                          )}
                        </div>
                      )}
                      <div className="action-buttons">
                        {special.map((kind) => {
                          const cs = candidates.filter((c) => c.kind === kind);
                          const source = [
                            "SELF",
                            "SHIMOCHA",
                            "TOIMEN",
                            "KAMICHA",
                          ].indexOf(String(cs[0].args[0]));
                          const tile =
                            source > 0
                              ? String(cs[0].args[1]).replace(/^TILE_/, "")
                              : null;
                          return (
                            <button
                              key={kind}
                              className={`button ${actionToneClass(kind)}`}
                              aria-label={source > 0 ? t("{action}{seat}的 {tile}", { action: actionNames[kind], seat: names[source], tile: tile || "" }) : actionNames[kind]}
                              aria-expanded={
                                cs.length > 1 || kind === "A_RIICHI_DISCARD"
                                  ? group === kind
                                  : undefined
                              }
                              disabled={busy}
                              onClick={() => {
                                if (
                                  cs.length === 1 &&
                                  kind !== "A_RIICHI_DISCARD"
                                )
                                  void submit(cs[0]);
                                else {
                                  setGroup(group === kind ? null : kind);
                                  setHoveredChoice(null);
                                }
                              }}
                            >
                              <span>
                                {actionNames[kind]}
                                {source > 0 && <small>{names[source]}</small>}
                              </span>
                            </button>
                          );
                        })}
                        {pass && (
                          <button
                            className="button light pass-button"
                            disabled={busy}
                            onClick={() => void submit(pass)}
                          >
                            {t("跳过")}
                          </button>
                        )}
                        {group === "A_RIICHI_DISCARD" && (
                          <button
                            className="button light pass-button"
                            disabled={busy}
                            onClick={() => setGroup(null)}
                          >
                            {t("取消立直")}
                          </button>
                        )}
                      </div>
                    </div>
                  </div>
                </div>
              </div>

              {table.spectator && notesOpen && (
                <section ref={notesRef} className="decision-panel" aria-label={t("AI决策说明")}>
                  <div className="decision-panel-heading">
                    <div><MessageSquareText size={19} /><h2>{labels[viewer]} {t(" · 决策说明")}</h2></div>
                    <span>{t("显示该席已完成的决策")}</span>
                  </div>
                  {!(table.decision_notes?.length) ? (
                    <p className="decision-empty">{t("等待该席完成决策。可切换视角查看其他 AI。")}</p>
                  ) : (
                    <div className="decision-notes">
                      {[...(table.decision_notes || [])].reverse().slice(0, 8).map((note) => (
                        <article className="decision-note" key={`${note.round_id}:${note.revision}:${note.seat}`}>
                          <div className="decision-note-action">
                            <strong>{actionNames[note.action.kind] || note.action.kind}</strong>
                            {note.action.args.filter((a): a is string => typeof a === "string" && a.startsWith("TILE_")).map((tile, i) => <Tile small tile={tile.slice(5)} key={i} />)}
                            <span>{note.sampling === "categorical" ? t("AI 出牌") : note.sampling === "uniform" ? t("随机出牌") : t("LLM 决策")}</span>
                            <small>{note.seconds.toFixed(2)}s · {note.candidate_count} {t("个可选项")}</small>
                          </div>
                          <p>{(note.sampling === "uniform" ? t("从 {count} 个可选动作中随机选择。", { count: note.candidate_count }) : note.summary) || (note.sampling === "categorical" ? t("本地模型直接给出推荐动作，不含文字解说。") : t("该模型未提供简短决策说明。"))}</p>
                          {note.selected_probability != null && (
                            <div className="prob-row">
                              <small>{t("AI 对该手的支持度 ")}{(note.selected_probability * 100).toFixed(1)}%</small>
                              <div className="prob-meter" aria-hidden="true">
                                <span style={{ width: `${Math.max(2, Math.min(100, note.selected_probability * 100))}%` }} />
                              </div>
                            </div>
                          )}
                        </article>
                      ))}
                    </div>
                  )}
                </section>
              )}
            </div>

            {resultOpen && (
              <div className="modal-backdrop">
                <section
                  key={`${table.round_id}-${table.state}`}
                  data-animate={animateResult}
                  className={`result-modal cinematic-result ${featuredCharacter != null ? "has-winner" : "draw-result"}`}
                  ref={exitConfirm ? undefined : modalRef}
                  role="dialog"
                  aria-modal="true"
                  aria-labelledby="result-heading"
                >
                  <div className="result-art" data-character={featuredCharacter} data-seat={featuredSeat}>
                    {featuredCharacter != null ? <>
                      <img
                        key={featuredCharacter}
                        src={characterBustArtwork(featuredCharacter)}
                        alt={t("{name}的结算立绘", { name: t(characterNames[featuredCharacter]) })}
                        onError={(event) => {
                          const fallback = characterVictoryArtwork(featuredCharacter);
                          if (fallback && event.currentTarget.getAttribute("src") !== fallback) {
                            event.currentTarget.src = fallback;
                          }
                        }}
                      />
                      <span>{t(characterNames[featuredCharacter])}<small>{labels[featuredSeat]}</small></span>
                    </> : <span>RiichiLM</span>}
                  </div>
                  <div className="result-content">
                    <div className="eyebrow">
                      {table.state === "finished" ? t("感谢对局") : t("回顾这一局")}
                    </div>
                    <h2 id="result-heading">
                      {table.final
                        ? t("本场终了")
                        : table.result?.kind === "win"
                          ? table.result.winners
                              .map((w) => (w.tsumo ? t("自摸和牌") : t("荣和")))
                              .join(" · ")
                          : table.result?.kind === "abort"
                            ? t("途中流局")
                            : table.result?.kind === "nagashi"
                              ? t("流局满贯")
                              : t("荒牌流局")}
                    </h2>
                    <p className="result-subtitle">
                      {table.mode === "single"
                        ? t("单局练习已结束")
                        : t("{wind}{round}局 · {honba}本场", { wind: winds[table.round_wind], round: ["", t("一"), t("二"), t("三"), t("四")][table.round_number], honba: table.honba })}
                      {table.final ? t(" · 最终点数与排名") : t(" · 本局结算")}
                    </p>
                    {resultSeats.length > 1 && <div className="result-character-tabs" aria-label={t("和牌角色")}>
                      {resultSeats.map((seat) => <button key={seat} type="button" aria-pressed={seat === featuredSeat}
                        onClick={() => setResultSeat(seat)}>{labels[seat]} · {t(characterNames[cast.seats[seat]])}</button>)}
                    </div>}
                    <SettlementDetails table={table} labels={labels} doraSet={doraSet} animate={animateResult} />
                    {table.mode === "single" && (
                      <p className="result-footnote">
                        {t("未领取供托：{count} 根（{points} 点），保留在池中，不额外分配。", { count: table.kyotaku, points: table.kyotaku * 1000 })}
                      </p>
                    )}
                    {notices}
                    <div className="result-actions">
                      <span>{t("结果仅展示于当前页面")}</span>
                      {(table.state === "finished" || (table.spectator && table.state === "round_result")) && (
                        <>
                          {onExportMjai && (
                            <button
                              type="button"
                              className="button light"
                              disabled={busy}
                              onClick={() => void onExportMjai()}
                            >
                              <Download size={15} /> {t("导出 MJAI")}
                            </button>
                          )}
                          {onReviewTable && (
                            <button
                              type="button"
                              className="button light"
                              disabled={busy}
                              onClick={() => void onReviewTable()}
                            >
                              <History size={15} /> {t("一键复盘")}
                            </button>
                          )}
                        </>
                      )}
                      <button className="button light" onClick={() => setResultView("hidden")}>{t("查看牌桌")}</button>
                      <button
                        className="button primary"
                        disabled={busy}
                        onClick={table.state === "finished" ? onExit : onContinue}
                      >
                        {table.state === "finished"
                          ? t("返回配置")
                          : table.result?.game_over
                            ? t("查看终场")
                            : t("继续下一局")}
                        <ArrowRight size={17} />
                      </button>
                    </div>
                  </div>
                </section>
              </div>
            )}
          </TilePreview>
        )
      )}
      {exitConfirm && !sessionInvalid && (
        <div className="modal-backdrop">
          <section
            className="confirm-modal"
            ref={modalRef}
            role="dialog"
            aria-modal="true"
            aria-labelledby="exit-heading"
          >
            <DoorOpen size={28} />
            <h2 id="exit-heading">{t("要离开这张牌桌吗？")}</h2>
            <p>{t("当前对局不会保存，再次开局将从头开始。")}</p>
            {exitError && <p role="alert">{t("退出未确认，请重试。")}</p>}
            <div>
              <button
                className="button light"
                autoFocus
                disabled={pending}
                onClick={() => setExitConfirm(false)}
              >
                {t("继续对局")}
              </button>
              <button
                className="button primary"
                disabled={pending}
                onClick={async () => {
                  setExitError(false);
                  if (!(await onExit())) setExitError(true);
                }}
              >
                {t("退出牌桌")}
              </button>
            </div>
          </section>
        </div>
      )}
    </>
  );
}
