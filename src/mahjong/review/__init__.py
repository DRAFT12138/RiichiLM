"""Offline MJAI replay, format conversion, exact legal-action policy review, and comparison."""
from .analyzer import (
    ReviewOptions,
    analyze_mjai_comparison,
    analyze_mjai_game,
    compare_review_reports,
    format_action_label,
    jensen_shannon_divergence,
    total_variation_distance,
)
from .convert import (
    convert_paipu_to_mjai_events,
    convert_tenhou_json_to_mjai,
    detect_paipu_format,
    format_mjai_jsonl,
)
from .render import render_review_html, render_review_markdown
from .replay import ReplayedDecision, ReplayedGame, parse_mjai_jsonl, replay_mjai_game

__all__ = [
    'ReplayedDecision',
    'ReplayedGame',
    'ReviewOptions',
    'analyze_mjai_comparison',
    'analyze_mjai_game',
    'compare_review_reports',
    'convert_paipu_to_mjai_events',
    'convert_tenhou_json_to_mjai',
    'detect_paipu_format',
    'format_action_label',
    'format_mjai_jsonl',
    'jensen_shannon_divergence',
    'parse_mjai_jsonl',
    'render_review_html',
    'render_review_markdown',
    'replay_mjai_game',
    'total_variation_distance',
]
