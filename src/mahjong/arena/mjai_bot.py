"""Generic non-clairvoyant MJAI subprocess bot adapter (supports Mortal can_act & standard MJAI)."""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import json
import math
import os
from pathlib import Path
import queue
import re
import signal
import subprocess
import threading
import time
from typing import Any

from mahjong.contracts import MahjongError
from mahjong.envs.projection import seat as rel_seat
from mahjong.tokenizer import Atom
from .players import PlayerChoice, check_deadline

_VALID_PROTOCOLS = frozenset(('mjai-can-act', 'mjai-standard'))
_Z_TO_HONOR = {'1z': 'E', '2z': 'S', '3z': 'W', '4z': 'N', '5z': 'P', '6z': 'F', '7z': 'C'}
_AKA_TO_MJAI = {'0m': '5mr', '0p': '5pr', '0s': '5sr'}


def _norm_tile(tile: str) -> str:
    if not isinstance(tile, str) or not tile:
        raise MahjongError('CONTRACT_MISMATCH', f'invalid MJAI tile: {tile!r}')
    if tile in _AKA_TO_MJAI:
        return _AKA_TO_MJAI[tile]
    if tile in _Z_TO_HONOR:
        return _Z_TO_HONOR[tile]
    return tile


def _tile_atom(tile: str) -> Atom:
    return Atom('TILE_' + _norm_tile(tile))


@dataclass(frozen=True)
class MjaiBotConfig:
    """Validated subprocess MJAI bot configuration."""

    id: str
    name: str
    command: tuple[str, ...]
    cwd: str | None = None
    env: dict[str, str] | None = None
    protocol: str = 'mjai-can-act'
    startup_timeout: float = 30.0
    request_timeout: float = 15.0
    include_meta: bool = True

    def __post_init__(self) -> None:
        if not isinstance(self.id, str) or re.fullmatch(r'[a-zA-Z0-9][a-zA-Z0-9_-]{0,63}', self.id) is None:
            raise MahjongError('CONFIG_INVALID', 'MJAI Bot id 仅支持字母、数字、下划线和连字符')
        if not isinstance(self.name, str) or not self.name.strip():
            raise MahjongError('CONFIG_INVALID', 'MJAI Bot name 不能为空')
        cmd = tuple(self.command) if isinstance(self.command, (list, tuple)) else ()
        if not cmd or any(not isinstance(part, str) for part in cmd) or not cmd[0].strip():
            raise MahjongError('CONFIG_INVALID', 'MJAI Bot command 必须为非空字符串数组且可执行程序名非空')
        object.__setattr__(self, 'command', cmd)
        if self.cwd is not None and (not isinstance(self.cwd, str) or not self.cwd.strip()):
            raise MahjongError('CONFIG_INVALID', 'MJAI Bot cwd 必须为非空路径字符串或 null')
        if self.env is not None:
            if not isinstance(self.env, dict) or any(
                not isinstance(k, str) or not k or not isinstance(v, str)
                for k, v in self.env.items()
            ):
                raise MahjongError('CONFIG_INVALID', 'MJAI Bot env 必须为字符串键值字典')
            object.__setattr__(self, 'env', dict(self.env))
        if self.protocol not in _VALID_PROTOCOLS:
            raise MahjongError('CONFIG_INVALID', f'不支持的 MJAI 协议类型: {self.protocol!r}')
        for name in ('startup_timeout', 'request_timeout'):
            val = getattr(self, name)
            if isinstance(val, bool) or not isinstance(val, (int, float)) or not math.isfinite(val) or val <= 0:
                raise MahjongError('CONFIG_INVALID', f'MJAI Bot {name} 必须为有限正数')
        if type(self.include_meta) is not bool:
            raise MahjongError('CONFIG_INVALID', 'MJAI Bot include_meta 必须为布尔值')

    def public(self) -> dict[str, str]:
        """Return browser-safe metadata without exposing server command, cwd, or env."""
        return dict(id='mjai:' + self.id, name=self.name, protocol=self.protocol)


def load_mjai_bot_configs(path: str | Path | None = None) -> dict[str, MjaiBotConfig]:
    """Load and validate an array of MjaiBotConfig objects keyed by `mjai:<id>`."""
    if path is None:
        return {}
    try:
        entries = json.loads(Path(path).read_text())
        if not isinstance(entries, list):
            raise ValueError('expected list')
        configs = [MjaiBotConfig(**item) for item in entries]
        result = {'mjai:' + c.id: c for c in configs}
        if len(result) != len(configs):
            raise ValueError('duplicate id')
        return result
    except MahjongError:
        raise
    except (OSError, ValueError, TypeError) as exc:
        raise MahjongError('CONFIG_INVALID', 'MJAI Bot 配置必须为字段有效、id 唯一的 JSON 数组') from exc


def mjai_response_to_legal_move(
    response: dict[str, Any],
    view: Any,
    *,
    seat: int,
    riichi: bool = False,
) -> Any:
    """Strictly match a bot's MJAI JSON response against `view.legal_moves`."""
    if not isinstance(response, dict):
        raise MahjongError('CONTRACT_MISMATCH', 'MJAI Bot 响应必须为 JSON 对象')
    rtype = response.get('type')
    moves = list(view.legal_moves)

    if rtype == 'none':
        for move in moves:
            if move.action.kind == 'A_PASS':
                return move
        raise MahjongError('CONTRACT_MISMATCH', 'MJAI Bot 返回 none 但当前不可跳过')

    if rtype == 'dahai':
        pai = response.get('pai')
        target_tile = _tile_atom(pai)
        target_kind = 'A_RIICHI_DISCARD' if riichi else 'A_DISCARD'
        tsumogiri = response.get('tsumogiri')
        tile_matches = [m for m in moves if m.action.kind == target_kind and m.action.args[0] == target_tile]
        if not tile_matches:
            raise MahjongError('CONTRACT_MISMATCH', f'MJAI Bot 非法舍牌: {response!r}')
        if isinstance(tsumogiri, bool):
            flag_atom = Atom('TSUMOGIRI' if tsumogiri else 'TEDASHI')
            exact = [m for m in tile_matches if m.action.args[1] == flag_atom]
            if len(exact) == 1:
                return exact[0]
            if len(tile_matches) == 1 and not riichi:
                # Some MJAI bots may differ on tsumogiri metadata after call when only one copy exists.
                return tile_matches[0]
            raise MahjongError('CONTRACT_MISMATCH', f'MJAI Bot 舍牌摸切/手切不合法: {response!r}')
        if len(tile_matches) == 1:
            return tile_matches[0]
        raise MahjongError('CONTRACT_MISMATCH', f'MJAI Bot 舍牌缺少 tsumogiri 区分字段: {response!r}')

    if rtype == 'hora':
        target = response.get('target')
        if target is None or target == seat:
            for move in moves:
                if move.action.kind == 'A_TSUMO_WIN':
                    return move
        pai = response.get('pai')
        want_tile = None if pai is None else _tile_atom(pai)
        want_rel = None if not isinstance(target, int) else rel_seat(target, seat)
        for move in moves:
            if move.action.kind != 'A_RON':
                continue
            if want_rel is not None and move.action.args[0] != want_rel:
                continue
            if want_tile is not None and move.action.args[1] != want_tile:
                continue
            return move
        raise MahjongError('CONTRACT_MISMATCH', f'MJAI Bot 非法荣和/自摸: {response!r}')

    if rtype == 'ryukyoku':
        for move in moves:
            if move.action.kind == 'A_ABORT_KYUUSHU':
                return move
        raise MahjongError('CONTRACT_MISMATCH', f'MJAI Bot 非法流局宣言: {response!r}')

    if rtype in ('chi', 'pon', 'daiminkan'):
        kind_map = {'chi': 'A_CHI', 'pon': 'A_PON', 'daiminkan': 'A_DAIMINKAN'}
        want_kind = kind_map[rtype]
        want_tile = _tile_atom(response.get('pai'))
        target = response.get('target')
        want_rel = None if not isinstance(target, int) else rel_seat(target, seat)
        consumed_raw = response.get('consumed')
        want_consumed = None if not isinstance(consumed_raw, list) else sorted((_tile_atom(t) for t in consumed_raw), key=lambda a: a.name)
        for move in moves:
            if move.action.kind != want_kind:
                continue
            if move.action.args[1] != want_tile:
                continue
            if want_rel is not None and move.action.args[0] != want_rel:
                continue
            if want_consumed is not None:
                got_consumed = sorted(move.action.args[2:], key=lambda a: a.name)
                if got_consumed != want_consumed:
                    continue
            return move
        raise MahjongError('CONTRACT_MISMATCH', f'MJAI Bot 非法副露响应: {response!r}')

    if rtype == 'ankan':
        consumed_raw = response.get('consumed')
        if not isinstance(consumed_raw, list):
            raise MahjongError('CONTRACT_MISMATCH', f'MJAI Bot 暗杠缺少 consumed: {response!r}')
        want_consumed = sorted((_tile_atom(t) for t in consumed_raw), key=lambda a: a.name)
        for move in moves:
            if move.action.kind == 'A_ANKAN' and sorted(move.action.args, key=lambda a: a.name) == want_consumed:
                return move
        raise MahjongError('CONTRACT_MISMATCH', f'MJAI Bot 非法暗杠: {response!r}')

    if rtype == 'kakan':
        want_tile = _tile_atom(response.get('pai'))
        for move in moves:
            if move.action.kind == 'A_KAKAN' and move.action.args[1] == want_tile:
                return move
        raise MahjongError('CONTRACT_MISMATCH', f'MJAI Bot 非法加杠: {response!r}')

    raise MahjongError('CONTRACT_MISMATCH', f'MJAI Bot 返回未知动作类型: {response!r}')


def _format_bot_summary(response: dict[str, Any]) -> str | None:
    meta = response.get('meta')
    if not isinstance(meta, dict):
        return None
    parts: list[str] = []
    shanten = meta.get('shanten')
    if isinstance(shanten, int):
        parts.append('听牌' if shanten == 0 else f'{shanten}向听')
    q_values = meta.get('q_values')
    if isinstance(q_values, list) and len(q_values) >= 2:
        nums = sorted((float(v) for v in q_values if isinstance(v, (int, float)) and math.isfinite(v)), reverse=True)
        if len(nums) >= 2:
            parts.append(f'Q差 {nums[0] - nums[1]:.3f}')
    eval_ns = meta.get('eval_time_ns')
    if isinstance(eval_ns, (int, float)) and math.isfinite(eval_ns) and eval_ns >= 0:
        parts.append(f'{float(eval_ns) / 1e6:.1f}ms')
    return ' · '.join(parts) if parts else None


class MjaiBotPlayer:
    """Non-clairvoyant subprocess MJAI player compatible with Arena and Web DecisionLoop."""

    def __init__(
        self,
        config: MjaiBotConfig,
        *,
        bridge: Any,
        seat: int,
        explain: bool = False,
    ) -> None:
        self.config = config
        self.bridge = bridge
        self.seat = int(seat)
        self.explain = bool(explain)
        self._cursor = 0
        self._started = False
        self._closed = False
        self._suppress_next_reach = False
        self._proc: subprocess.Popen[str] | None = None
        self._stdout_queue: queue.Queue[str | None] = queue.Queue()
        self._stderr_tail: deque[str] = deque(maxlen=64)
        self._stdout_thread: threading.Thread | None = None
        self._stderr_thread: threading.Thread | None = None
        self.stats: dict[str, Any] = dict(
            requests=0,
            total_seconds=0.0,
            max_seconds=0.0,
            riichi_handshakes=0,
            meta_count=0,
        )

    def _start_process(self) -> None:
        if self._proc is not None:
            return
        env = os.environ.copy()
        if self.config.env:
            env.update(self.config.env)
        try:
            proc = subprocess.Popen(
                list(self.config.command),
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                cwd=self.config.cwd,
                env=env,
                text=True,
                encoding='utf-8',
                bufsize=1,
                start_new_session=True,
            )
        except OSError as exc:
            raise MahjongError(
                'BOT_EXECUTION_FAILED',
                f'无法启动 MJAI Bot 进程 ({self.config.id}): {exc}',
            ) from exc
        self._proc = proc

        def _read_stdout() -> None:
            assert proc.stdout is not None
            try:
                for line in proc.stdout:
                    stripped = line.strip()
                    if stripped:
                        self._stdout_queue.put(stripped)
            finally:
                self._stdout_queue.put(None)

        def _read_stderr() -> None:
            assert proc.stderr is not None
            for line in proc.stderr:
                stripped = line.rstrip()
                if stripped:
                    self._stderr_tail.append(stripped)

        self._stdout_thread = threading.Thread(
            target=_read_stdout, name=f'mjai-bot-out-{self.config.id}-{self.seat}', daemon=True
        )
        self._stderr_thread = threading.Thread(
            target=_read_stderr, name=f'mjai-bot-err-{self.config.id}-{self.seat}', daemon=True
        )
        self._stdout_thread.start()
        self._stderr_thread.start()

    def _send_events(self, events: list[dict[str, Any]]) -> None:
        if self._proc is None or self._proc.stdin is None:
            raise MahjongError('BOT_EXECUTION_FAILED', f'MJAI Bot ({self.config.id}) stdin 不可用')
        try:
            payload = ''.join(json.dumps(ev, ensure_ascii=False, separators=(',', ':')) + '\n' for ev in events)
            self._proc.stdin.write(payload)
            self._proc.stdin.flush()
        except OSError as exc:
            stderr_msg = ' | '.join(list(self._stderr_tail)[-5:])
            raise MahjongError(
                'BOT_EXECUTION_FAILED',
                f'向 MJAI Bot ({self.config.id}) 写入事件失败: {exc}' + (f' ({stderr_msg})' if stderr_msg else ''),
            ) from exc

    def _read_response(self, *, deadline: float, cancel: Any = None) -> dict[str, Any]:
        while True:
            check_deadline(deadline, cancel)
            remaining = max(0.0, min(0.02, deadline - time.monotonic()))
            try:
                line = self._stdout_queue.get(timeout=remaining)
            except queue.Empty:
                if self._proc is not None and self._proc.poll() is not None and self._stdout_queue.empty():
                    stderr_msg = ' | '.join(list(self._stderr_tail)[-5:])
                    raise MahjongError(
                        'BOT_EXECUTION_FAILED',
                        f'MJAI Bot ({self.config.id}) 进程意外退出 (code={self._proc.returncode})'
                        + (f': {stderr_msg}' if stderr_msg else ''),
                    )
                continue
            if line is None:
                stderr_msg = ' | '.join(list(self._stderr_tail)[-5:])
                code = None if self._proc is None else self._proc.poll()
                raise MahjongError(
                    'BOT_EXECUTION_FAILED',
                    f'MJAI Bot ({self.config.id}) 输出流提前结束 (code={code})'
                    + (f': {stderr_msg}' if stderr_msg else ''),
                )
            try:
                parsed = json.loads(line)
            except ValueError as exc:
                raise MahjongError(
                    'CONTRACT_MISMATCH',
                    f'MJAI Bot ({self.config.id}) 返回非 JSON 响应: {line[:160]!r}',
                ) from exc
            if not isinstance(parsed, dict):
                raise MahjongError('CONTRACT_MISMATCH', f'MJAI Bot ({self.config.id}) 响应必须为 JSON 对象')
            return parsed

    def choose(self, view: Any, *, deadline: float, cancel: Any = None) -> PlayerChoice:
        if self._closed:
            raise MahjongError('CANCELLED', 'MJAI Bot 已关闭')
        check_deadline(deadline, cancel)

        t0 = time.monotonic()
        first_boot = not self._started
        if first_boot:
            self._start_process()
            self._started = True

        events, new_cursor = self.bridge.viewer_mjai_events(self.seat, self._cursor)
        self._cursor = new_cursor

        filtered: list[dict[str, Any]] = []
        for ev in events:
            if ev.get('type') == 'start_game':
                continue
            if self._suppress_next_reach and ev.get('type') == 'reach' and ev.get('actor') == self.seat:
                self._suppress_next_reach = False
                continue
            filtered.append(ev)

        if not filtered:
            raise MahjongError('CONTRACT_MISMATCH', 'MJAI Bot 决策窗口缺少新增可见事件')

        outbound: list[dict[str, Any]] = []
        if first_boot:
            start_ev: dict[str, Any] = {'type': 'start_game', 'id': self.seat, 'names': ['0', '1', '2', '3']}
            if self.config.protocol == 'mjai-can-act':
                start_ev['can_act'] = False
            outbound.append(start_ev)

        if self.config.protocol == 'mjai-can-act':
            for idx, ev in enumerate(filtered):
                tagged = dict(ev)
                tagged['can_act'] = idx == len(filtered) - 1
                outbound.append(tagged)
        else:
            outbound.extend(filtered)

        req_timeout = self.config.startup_timeout if first_boot else self.config.request_timeout
        effective_deadline = min(deadline, time.monotonic() + req_timeout)
        self._send_events(outbound)
        response = self._read_response(deadline=effective_deadline, cancel=cancel)

        riichi = False
        if response.get('type') == 'reach':
            if response.get('actor', self.seat) != self.seat:
                raise MahjongError('CONTRACT_MISMATCH', f'MJAI Bot 立直 actor 不匹配: {response!r}')
            if not any(m.action.kind == 'A_RIICHI_DISCARD' for m in view.legal_moves):
                raise MahjongError('CONTRACT_MISMATCH', 'MJAI Bot 返回 reach 但当前不可立直')
            self.stats['riichi_handshakes'] += 1
            echo: dict[str, Any] = {'type': 'reach', 'actor': self.seat}
            if self.config.protocol == 'mjai-can-act':
                echo['can_act'] = True
            self._send_events([echo])
            self._suppress_next_reach = True
            response = self._read_response(deadline=effective_deadline, cancel=cancel)
            if response.get('type') != 'dahai':
                raise MahjongError('CONTRACT_MISMATCH', f'MJAI Bot 立直后必须返回 dahai，实际为: {response!r}')
            riichi = True

        move = mjai_response_to_legal_move(response, view, seat=self.seat, riichi=riichi)
        elapsed = time.monotonic() - t0
        self.stats['requests'] += 1
        self.stats['total_seconds'] += elapsed
        self.stats['max_seconds'] = max(self.stats['max_seconds'], elapsed)
        summary = None
        if self.config.include_meta and isinstance(response.get('meta'), dict):
            self.stats['meta_count'] += 1
            if self.explain:
                summary = _format_bot_summary(response)
        return PlayerChoice(view.key, move.execution_ref, summary=summary)

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        proc = self._proc
        self._proc = None
        if proc is None:
            return
        try:
            if proc.poll() is None and proc.stdin is not None:
                try:
                    proc.stdin.write('{"type":"end_game"}\n')
                    proc.stdin.flush()
                except OSError:
                    pass
            if proc.stdin is not None:
                try:
                    proc.stdin.close()
                except OSError:
                    pass
            if proc.poll() is None:
                try:
                    proc.wait(timeout=0.5)
                except subprocess.TimeoutExpired:
                    try:
                        os.killpg(proc.pid, signal.SIGTERM)
                    except OSError:
                        proc.terminate()
                    try:
                        proc.wait(timeout=1.0)
                    except subprocess.TimeoutExpired:
                        try:
                            os.killpg(proc.pid, signal.SIGKILL)
                        except OSError:
                            proc.kill()
                        proc.wait(timeout=1.0)
        finally:
            for stream in (proc.stdout, proc.stderr):
                if stream is not None:
                    try:
                        stream.close()
                    except OSError:
                        pass
            for thread in (self._stdout_thread, self._stderr_thread):
                if thread is not None and thread.is_alive():
                    thread.join(timeout=0.5)
