"""Offline paipu format detection and normalization/conversion to MJAI JSONL."""
from __future__ import annotations

from copy import deepcopy
import json
from pathlib import Path
import re
from typing import Any, Sequence

from mahjong.contracts import MahjongError

_AKA_TO_MJAI = {'0m': '5mr', '0p': '5pr', '0s': '5sr'}
_Z_TO_HONOR = {'1z': 'E', '2z': 'S', '3z': 'W', '4z': 'N', '5z': 'P', '6z': 'F', '7z': 'C'}
_TENHOU_SUIT = {1: 'm', 2: 'p', 3: 's'}
_TENHOU_HONORS = {41: 'E', 42: 'S', 43: 'W', 44: 'N', 45: 'P', 46: 'F', 47: 'C'}
_TENHOU_AKA = {51: '5mr', 52: '5pr', 53: '5sr'}
_CALL_TOKEN_RE = re.compile(r'[cpmak]')


def _norm_tile(tile: Any) -> str:
    if not isinstance(tile, str) or not tile:
        raise MahjongError('CONTRACT_MISMATCH', f'无效的牌面标识: {tile!r}')
    if tile in _AKA_TO_MJAI:
        return _AKA_TO_MJAI[tile]
    if tile in _Z_TO_HONOR:
        return _Z_TO_HONOR[tile]
    return tile


def normalize_mjai_event(raw: dict[str, Any]) -> dict[str, Any]:
    """Normalize shorthand MJAI tiles (`0m`/`1z`..) to canonical `5mr`/`E`.. notation."""
    ev = deepcopy(raw)
    for key in ('pai', 'dora_marker'):
        if isinstance(ev.get(key), str):
            ev[key] = _norm_tile(ev[key])
    if isinstance(ev.get('consumed'), list):
        ev['consumed'] = [_norm_tile(t) for t in ev['consumed']]
    if isinstance(ev.get('tehais'), list):
        ev['tehais'] = [[_norm_tile(t) for t in hand] for hand in ev['tehais']]
    if isinstance(ev.get('ura_markers'), list):
        ev['ura_markers'] = [_norm_tile(t) for t in ev['ura_markers']]
    return ev


def _tenhou_code_to_mjai(code: int) -> str:
    if code in _TENHOU_AKA:
        return _TENHOU_AKA[code]
    if code in _TENHOU_HONORS:
        return _TENHOU_HONORS[code]
    suit_id = code // 10
    rank = code % 10
    suit = _TENHOU_SUIT.get(suit_id)
    if suit is not None and 1 <= rank <= 9:
        return f'{rank}{suit}'
    raise MahjongError('CONTRACT_MISMATCH', f'无法识别的天凤 JSON 牌代码: {code!r}')


def _base_tile(tile: str) -> str:
    return tile.removesuffix('r')


def detect_paipu_format(text: str) -> str:
    """Detect whether text is `mjai-jsonl`, `mjai-array`, or `tenhou-json`."""
    stripped = text.lstrip('\ufeff \t\r\n')
    if not stripped:
        raise MahjongError('CONTRACT_MISMATCH', '牌谱内容为空')
    if stripped.startswith('['):
        return 'mjai-array'
    if stripped.startswith('{'):
        try:
            obj = json.loads(stripped)
        except ValueError:
            return 'mjai-jsonl'
        if isinstance(obj, dict):
            if isinstance(obj.get('type'), str):
                return 'mjai-jsonl'
            if isinstance(obj.get('log'), list):
                return 'tenhou-json'
            raise MahjongError('CONTRACT_MISMATCH', '无法识别的 JSON 牌谱对象格式')
    return 'mjai-jsonl'


def _parse_call_string(token: str) -> tuple[str, int, str, list[str]]:
    """Parse Tenhou JSON call string into (kind_char, char_pos_tiles, called_tile, all_tiles).

    In Tenhou JSON:
    - marker index in tile pairs encodes source direction for pon/daiminkan/kakan:
      `pos=0` -> kamicha `(actor-1)%4`, `pos=1` -> toimen `(actor-2)%4`,
      `pos>=2` -> shimocha `(actor-3)%4` (or `pos==len-1`).
    - for chi (`cAABBCC`), `c` is at index 0 and `AA` is always the called tile from kamicha.
    """
    m = _CALL_TOKEN_RE.search(token)
    if m is None:
        raise MahjongError('CONTRACT_MISMATCH', f'无效的天凤副露编码: {token!r}')
    kind_ch = m.group(0)
    idx = m.start()
    digits = _CALL_TOKEN_RE.sub('', token)
    if len(digits) % 2 != 0 or len(digits) < 6:
        raise MahjongError('CONTRACT_MISMATCH', f'无效的天凤副露长度: {token!r}')
    tiles = [_tenhou_code_to_mjai(int(digits[i : i + 2])) for i in range(0, len(digits), 2)]
    tile_pos = min(len(tiles) - 1, idx // 2)
    called = tiles[tile_pos]
    return kind_ch, tile_pos, called, tiles


def _caller_target_for_pon_kan(actor: int, tile_pos: int, total_tiles: int) -> int:
    # Tenhou JSON encodes relative offset by marker slot:
    # slot 0 = kamicha (3), slot 1 = toimen (2), last slot = shimocha (1).
    if tile_pos == 0:
        rel = 3
    elif tile_pos == 1:
        rel = 2
    else:
        rel = 1
    return (actor + rel) % 4


def _translate_tenhou_round(round_entry: Sequence[Any]) -> list[dict[str, Any]]:
    if not isinstance(round_entry, (list, tuple)) or len(round_entry) < 17:
        raise MahjongError('CONTRACT_MISMATCH', '天凤 JSON 局记录长度不足 17')

    header_info = round_entry[0]
    scores = [int(x) for x in round_entry[1]]
    doras = [_tenhou_code_to_mjai(int(x)) for x in round_entry[2]]
    uras = [_tenhou_code_to_mjai(int(x)) for x in round_entry[3]]
    if len(header_info) < 3 or len(scores) != 4 or not doras:
        raise MahjongError('CONTRACT_MISMATCH', '天凤 JSON 局头数据不完整')

    kyoku_idx, honba, kyotaku = int(header_info[0]), int(header_info[1]), int(header_info[2])
    bakaze = 'ESWN'[kyoku_idx // 4]
    kyoku = (kyoku_idx % 4) + 1
    oya = kyoku_idx % 4

    tehais = [[_tenhou_code_to_mjai(int(c)) for c in round_entry[4 + 3 * p]] for p in range(4)]
    draws = [list(round_entry[5 + 3 * p]) for p in range(4)]
    discards = [list(round_entry[6 + 3 * p]) for p in range(4)]
    result_raw = list(round_entry[16])

    events: list[dict[str, Any]] = [
        {
            'type': 'start_kyoku',
            'bakaze': bakaze,
            'kyoku': kyoku,
            'honba': honba,
            'kyotaku': kyotaku,
            'oya': oya,
            'dora_marker': doras[0],
            'scores': scores,
            'tehais': tehais,
        }
    ]

    draw_idx = [0, 0, 0, 0]
    disc_idx = [0, 0, 0, 0]
    last_drawn: str | None = None
    last_discard: tuple[int, str] | None = None
    pending_reach_accept: int | None = None
    melds_by_seat: list[list[list[str]]] = [[] for _ in range(4)]
    dora_idx = 1
    pending_kan_dora = False
    cur = oya

    def _flush_reach_accept() -> None:
        nonlocal pending_reach_accept
        if pending_reach_accept is not None:
            events.append({'type': 'reach_accepted', 'actor': pending_reach_accept})
            pending_reach_accept = None

    def _emit_dora_if_due() -> None:
        nonlocal dora_idx
        if dora_idx < len(doras):
            events.append({'type': 'dora', 'dora_marker': doras[dora_idx]})
            dora_idx += 1

    def _find_caller(source: int, pai: str) -> tuple[int, str, str, list[str]] | None:
        for offset in (1, 2, 3):
            q = (source + offset) % 4
            di = draw_idx[q]
            if di >= len(draws[q]):
                continue
            item = draws[q][di]
            if not isinstance(item, str):
                continue
            kch, pos, called, tiles = _parse_call_string(item)
            if kch == 'c' and offset == 1 and called == pai:
                consumed = list(tiles)
                consumed.remove(called)
                return q, 'chi', called, consumed
            if kch == 'p' and called == pai and _caller_target_for_pon_kan(q, pos, len(tiles)) == source:
                consumed = list(tiles)
                consumed.remove(called)
                return q, 'pon', called, consumed
            if kch == 'm' and called == pai and _caller_target_for_pon_kan(q, pos, len(tiles)) == source:
                consumed = list(tiles)
                consumed.remove(called)
                return q, 'daiminkan', called, consumed
        return None

    for _ in range(512):
        # Step 1: check draw (either regular draw, rinshan draw, or call on previous discard).
        if draw_idx[cur] >= len(draws[cur]):
            break
        d_item = draws[cur][draw_idx[cur]]
        if isinstance(d_item, str):
            kch, _, called, tiles = _parse_call_string(d_item)
            if kch not in ('c', 'p', 'm') or last_discard is None:
                break
            _flush_reach_accept()
            source, _ = last_discard
            consumed = list(tiles)
            consumed.remove(called)
            kind_name = {'c': 'chi', 'p': 'pon', 'm': 'daiminkan'}[kch]
            events.append({
                'type': kind_name,
                'actor': cur,
                'target': source,
                'pai': called,
                'consumed': consumed,
            })
            draw_idx[cur] += 1
            if kind_name == 'pon':
                melds_by_seat[cur].append([called, *consumed])
            if kind_name == 'daiminkan':
                pending_kan_dora = True
                last_discard = None
                continue
            last_drawn = None
        else:
            _flush_reach_accept()
            pai = _tenhou_code_to_mjai(int(d_item))
            events.append({'type': 'tsumo', 'actor': cur, 'pai': pai})
            draw_idx[cur] += 1
            last_drawn = pai
            if pending_kan_dora:
                _emit_dora_if_due()
                pending_kan_dora = False

        # Step 2: check discard or self-kan at cur.
        if disc_idx[cur] >= len(discards[cur]):
            break
        x_item = discards[cur][disc_idx[cur]]
        disc_idx[cur] += 1

        if isinstance(x_item, str):
            if x_item.startswith('r'):
                code_val = int(x_item[1:])
                tsumogiri = code_val == 60
                pai = last_drawn if tsumogiri else _tenhou_code_to_mjai(code_val)
                if pai is None:
                    raise MahjongError('CONTRACT_MISMATCH', '立直摸切缺少摸牌记录')
                events.append({'type': 'reach', 'actor': cur})
                events.append({'type': 'dahai', 'actor': cur, 'pai': pai, 'tsumogiri': tsumogiri})
                pending_reach_accept = cur
                last_discard = (cur, pai)
            else:
                kch, _, called, tiles = _parse_call_string(x_item)
                if kch == 'a':
                    events.append({'type': 'ankan', 'actor': cur, 'consumed': tiles})
                    _emit_dora_if_due()
                    last_discard = None
                    continue
                if kch == 'k':
                    target_base = _base_tile(tiles[0])
                    pon_tiles = next(
                        (m for m in melds_by_seat[cur] if all(_base_tile(t) == target_base for t in m)),
                        None,
                    )
                    if pon_tiles is not None:
                        remaining = list(tiles)
                        for pt in pon_tiles:
                            if pt in remaining:
                                remaining.remove(pt)
                        added_tile = remaining[0] if remaining else called
                        consumed = list(pon_tiles)
                    else:
                        added_tile = called
                        consumed = list(tiles)
                        consumed.remove(added_tile)
                    events.append({'type': 'kakan', 'actor': cur, 'pai': added_tile, 'consumed': consumed})
                    pending_kan_dora = True
                    last_discard = None
                    continue
                raise MahjongError('CONTRACT_MISMATCH', f'未知的天凤舍牌编码: {x_item!r}')
        else:
            code_val = int(x_item)
            tsumogiri = code_val == 60
            pai = last_drawn if tsumogiri else _tenhou_code_to_mjai(code_val)
            if pai is None:
                raise MahjongError('CONTRACT_MISMATCH', '摸切舍牌缺少摸牌记录')
            events.append({'type': 'dahai', 'actor': cur, 'pai': pai, 'tsumogiri': tsumogiri})
            last_discard = (cur, pai)

        caller_match = _find_caller(cur, pai)
        if caller_match is not None:
            cur = caller_match[0]
        else:
            cur = (cur + 1) % 4

    # Step 3: parse round settlement into hora / ryukyoku + end_kyoku.
    if result_raw:
        r_kind = str(result_raw[0])
        if r_kind == '和了':
            idx = 1
            while idx < len(result_raw):
                deltas = [int(x) for x in result_raw[idx]]
                info = list(result_raw[idx + 1]) if idx + 1 < len(result_raw) else []
                actor = int(info[0]) if len(info) > 0 else cur
                target = int(info[1]) if len(info) > 1 else actor
                hora_ev: dict[str, Any] = {
                    'type': 'hora',
                    'actor': actor,
                    'target': target,
                    'deltas': deltas,
                }
                if last_discard is not None and actor != target:
                    hora_ev['pai'] = last_discard[1]
                elif actor == target and last_drawn is not None:
                    hora_ev['pai'] = last_drawn
                if uras:
                    # Only include ura markers if actor had riichi or reached in round.
                    if any(e.get('type') == 'reach_accepted' and e.get('actor') == actor for e in events):
                        hora_ev['ura_markers'] = uras
                events.append(hora_ev)
                idx += 2
        else:
            reason_map = {
                '流局': 'exhaustive_draw',
                '全員聴牌': 'exhaustive_draw',
                '全員不聴': 'exhaustive_draw',
                '流し満貫': 'nagashimangan',
                '九種九牌': 'kyushu_kyuhai',
                '四風連打': 'sufuurenta',
                '四槓散了': 'suukansansen',
                '四家立直': 'suucha_riichi',
                '三家和了': 'sanchaho',
            }
            _flush_reach_accept()
            reason = reason_map.get(r_kind, 'exhaustive_draw')
            deltas = [int(x) for x in result_raw[1]] if len(result_raw) > 1 and isinstance(result_raw[1], list) else [0, 0, 0, 0]
            events.append({'type': 'ryukyoku', 'reason': reason, 'deltas': deltas})

    events.append({'type': 'end_kyoku'})
    return events


def convert_tenhou_json_to_mjai(data: dict[str, Any]) -> list[dict[str, Any]]:
    """Convert an open Tenhou JSON dict (single or multi-round) to normalized MJAI events."""
    if not isinstance(data, dict) or not isinstance(data.get('log'), list) or not data['log']:
        raise MahjongError('CONTRACT_MISMATCH', '天凤 JSON 缺少非空 log 数组')
    names = [str(n) for n in data.get('name', ['0', '1', '2', '3'])[:4]]
    while len(names) < 4:
        names.append(str(len(names)))
    events: list[dict[str, Any]] = [{'type': 'start_game', 'names': names}]
    for round_entry in data['log']:
        events.extend(_translate_tenhou_round(round_entry))
    events.append({'type': 'end_game'})
    return [normalize_mjai_event(e) for e in events]


def convert_paipu_to_mjai_events(
    source: str | Path,
    *,
    fmt: str = 'auto',
    max_bytes: int = 4 * 1024 * 1024,
    max_lines: int = 20000,
) -> list[dict[str, Any]]:
    """Load and convert MJAI JSONL, MJAI JSON array, or open Tenhou JSON into MJAI events."""
    if fmt not in ('auto', 'mjai-jsonl', 'mjai-array', 'tenhou-json'):
        raise MahjongError('CONFIG_INVALID', f'不支持的牌谱输入格式: {fmt!r}')

    if isinstance(source, Path) or (isinstance(source, str) and '\n' not in source and Path(source).is_file()):
        path = Path(source)
        size = path.stat().st_size
        if size > max_bytes:
            raise MahjongError('CONFIG_INVALID', f'MJAI 牌谱体积超过限制 ({size} > {max_bytes} bytes)')
        text = path.read_text(encoding='utf-8')
    elif isinstance(source, str):
        raw_bytes = len(source.encode('utf-8'))
        if raw_bytes > max_bytes:
            raise MahjongError('CONFIG_INVALID', f'MJAI 牌谱体积超过限制 ({raw_bytes} > {max_bytes} bytes)')
        text = source
    else:
        raise MahjongError('CONFIG_INVALID', '牌谱输入必须为文件路径或文本内容')

    resolved_fmt = detect_paipu_format(text) if fmt == 'auto' else fmt
    if resolved_fmt == 'mjai-array':
        try:
            arr = json.loads(text)
        except ValueError as exc:
            raise MahjongError('CONTRACT_MISMATCH', f'MJAI JSON 数组解析失败: {exc}') from exc
        if not isinstance(arr, list) or not arr:
            raise MahjongError('CONTRACT_MISMATCH', 'MJAI JSON 数组必须为非空列表')
        if len(arr) > max_lines:
            raise MahjongError('CONFIG_INVALID', f'MJAI 事件数超过上限 {max_lines}')
        out: list[dict[str, Any]] = []
        for idx, item in enumerate(arr, 1):
            if not isinstance(item, dict) or not isinstance(item.get('type'), str):
                raise MahjongError('CONTRACT_MISMATCH', f'MJAI 数组第 {idx} 项缺少 type 字段')
            out.append(normalize_mjai_event(item))
        return out

    if resolved_fmt == 'tenhou-json':
        try:
            obj = json.loads(text)
        except ValueError as exc:
            raise MahjongError('CONTRACT_MISMATCH', f'天凤 JSON 解析失败: {exc}') from exc
        events = convert_tenhou_json_to_mjai(obj)
        if len(events) > max_lines:
            raise MahjongError('CONFIG_INVALID', f'转换后的 MJAI 事件数超过上限 {max_lines}')
        return events

    # mjai-jsonl
    events = []
    for idx, line in enumerate(text.splitlines(), 1):
        stripped = line.strip()
        if not stripped:
            continue
        if len(events) >= max_lines:
            raise MahjongError('CONFIG_INVALID', f'MJAI 牌谱行数超过上限 {max_lines}')
        try:
            obj = json.loads(stripped)
        except ValueError as exc:
            raise MahjongError('CONTRACT_MISMATCH', f'MJAI 第 {idx} 行不是有效 JSON: {exc}') from exc
        if not isinstance(obj, dict) or not isinstance(obj.get('type'), str):
            raise MahjongError('CONTRACT_MISMATCH', f'MJAI 第 {idx} 行缺少 type 字段')
        events.append(normalize_mjai_event(obj))
    if not events:
        raise MahjongError('CONTRACT_MISMATCH', 'MJAI 牌谱为空')
    return events


def format_mjai_jsonl(events: Sequence[dict[str, Any]]) -> str:
    """Serialize MJAI events as compact UTF-8 JSONL."""
    return ''.join(json.dumps(ev, ensure_ascii=False, separators=(',', ':')) + '\n' for ev in events)


def dispatch_review_convert_cli(options: Any) -> int:
    events = convert_paipu_to_mjai_events(Path(options.input), fmt=options.format)
    text = format_mjai_jsonl(events)
    out = Path(options.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(out.suffix + '.tmp')
    tmp.write_text(text, encoding='utf-8')
    import os
    os.replace(tmp, out)
    print(f'已转换 MJAI JSONL: events={len(events)} output={out}', flush=True)
    return 0
