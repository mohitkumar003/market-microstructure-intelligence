"""Pure-Python SVG visualization for synthetic OFI vs. baseline OOS experiments."""

from __future__ import annotations

from collections.abc import Sequence
from html import escape
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from microstructure.evaluation.predictive import HeldOutEvalResult

FloatArray = NDArray[np.float64]


def _normalize_z(arr: FloatArray) -> FloatArray:
    std = float(np.std(arr))
    if std < 1e-12:
        return np.zeros_like(arr)
    return (arr - float(np.mean(arr))) / std


def _polyline_points(
    values: FloatArray,
    *,
    x_left: float,
    x_right: float,
    y_top: float,
    y_bottom: float,
    y_min: float,
    y_max: float,
) -> str:
    n = values.size
    span = max(y_max - y_min, 1e-12)
    pts: list[str] = []
    for idx, val in enumerate(values):
        x_px = x_left + (idx / max(n - 1, 1)) * (x_right - x_left)
        y_px = y_bottom - ((float(val) - y_min) / span) * (y_bottom - y_top)
        pts.append(f"{x_px:.2f},{y_px:.2f}")
    return " ".join(pts)


def render_ofi_experiment_svg(
    *,
    mid_test: FloatArray,
    cum_ofi_l1_test: FloatArray,
    eval_results: Sequence[HeldOutEvalResult],
    title: str,
    subtitle: str,
    output_path: Path,
    footer_note: str = "Held-Out Test Evaluation (Synthetic LOB Simulation - Not Exchange Data)",
) -> Path:
    """Render two-panel SVG: held-out mid vs. cumulative L1 OFI + OOS R^2 comparison."""
    width = 920.0
    height = 560.0
    left = 72.0
    right = 885.0
    plot_w = right - left

    # Top panel: standardized cumulative mid change vs standardized cumulative OFI on held-out test
    p1_top, p1_bot = 68.0, 268.0
    z_mid = _normalize_z(mid_test - mid_test[0])
    z_ofi = _normalize_z(cum_ofi_l1_test - cum_ofi_l1_test[0])
    y1_min = float(min(np.min(z_mid), np.min(z_ofi))) - 0.3
    y1_max = float(max(np.max(z_mid), np.max(z_ofi))) + 0.3
    pts_mid = _polyline_points(
        z_mid, x_left=left, x_right=right, y_top=p1_top, y_bottom=p1_bot, y_min=y1_min, y_max=y1_max
    )
    pts_ofi = _polyline_points(
        z_ofi, x_left=left, x_right=right, y_top=p1_top, y_bottom=p1_bot, y_min=y1_min, y_max=y1_max
    )

    # Bottom panel: grouped bars of OOS R^2 across horizons
    p2_top, p2_bot = 330.0, 510.0
    horizons = sorted({r.horizon_buckets for r in eval_results})
    models = ["ofi_multilevel_k3", "ofi_l1", "signed_trade_volume_baseline"]
    colors = {
        "ofi_multilevel_k3": "#0f766e",
        "ofi_l1": "#1d4ed8",
        "signed_trade_volume_baseline": "#d97706",
    }
    labels = {
        "ofi_multilevel_k3": "Multi-Level OFI (K=3)",
        "ofi_l1": "Level-1 OFI",
        "signed_trade_volume_baseline": "Signed Trade Volume Baseline",
    }
    lookup = {(r.model_name, r.horizon_buckets): r.oos_r2 for r in eval_results}

    r2_vals = [lookup.get((m, h), 0.0) for h in horizons for m in models]
    r2_min = min(-0.05, min(r2_vals) - 0.03)
    r2_max = max(0.25, max(r2_vals) + 0.05)

    def y2_px(val: float) -> float:
        return p2_bot - ((val - r2_min) / max(r2_max - r2_min, 1e-12)) * (p2_bot - p2_top)

    zero_y = y2_px(0.0)
    bar_elems: list[str] = []
    group_w = plot_w / max(len(horizons), 1)
    bar_w = min(56.0, group_w / 4.5)
    for g_idx, h in enumerate(horizons):
        gx = left + g_idx * group_w + group_w * 0.18
        bar_elems.append(
            f'  <text x="{gx + bar_w:.1f}" y="{p2_bot + 16}" class="lbl">h = {h} bucket(s)</text>'
        )
        for m_idx, m in enumerate(models):
            val = lookup.get((m, h), 0.0)
            bx = gx + m_idx * (bar_w + 8.0)
            vy = y2_px(val)
            top_y = min(zero_y, vy)
            bh = max(abs(vy - zero_y), 1.5)
            bar_elems.append(
                f'  <rect x="{bx:.1f}" y="{top_y:.1f}" width="{bar_w:.1f}" '
                f'height="{bh:.1f}" fill="{colors[m]}"/>'
            )
            txt_y = top_y - 4.0 if val >= 0 else top_y + bh + 11.0
            bar_elems.append(
                f'  <text x="{bx + 2:.1f}" y="{txt_y:.1f}" class="tick">{val:.3f}</text>'
            )

    legend_items = []
    for idx, m in enumerate(models):
        lx = left + 8.0 + idx * 230.0
        legend_items.append(
            f'  <rect x="{lx}" y="{p2_top + 8}" width="10" height="10" fill="{colors[m]}"/>'
        )
        legend_items.append(
            f'  <text x="{lx + 15}" y="{p2_top + 17}" class="lbl">{labels[m]}</text>'
        )

    lines = [
        (
            f'<svg xmlns="http://www.w3.org/2000/svg" width="{int(width)}" '
            f'height="{int(height)}" viewBox="0 0 {int(width)} {int(height)}">'
        ),
        '  <rect width="100%" height="100%" fill="#ffffff"/>',
        "  <style>",
        '    .title { font: 700 16px "Segoe UI", Arial, sans-serif; fill: #111827; }',
        '    .sub { font: 400 12px "Segoe UI", Arial, sans-serif; fill: #4b5563; }',
        '    .lbl { font: 600 11px "Segoe UI", Arial, sans-serif; fill: #374151; }',
        "    .tick { font: 400 10px monospace; fill: #6b7280; }",
        "  </style>",
        f'  <text x="{left}" y="28" class="title">{escape(title)}</text>',
        f'  <text x="{left}" y="47" class="sub">{escape(subtitle)}</text>',
        (
            f'  <rect x="{left}" y="{p1_top}" width="{plot_w}" '
            f'height="{p1_bot - p1_top}" fill="#f9fafb" stroke="#d1d5db"/>'
        ),
        (
            f'  <text x="{left + 8}" y="{p1_top + 16}" class="lbl">'
            "Held-Out Test: Standardized Mid-Price (blue) vs. Cumulative Level-1 OFI (teal)</text>"
        ),
        f'  <polyline fill="none" stroke="#1d4ed8" stroke-width="1.8" points="{pts_mid}"/>',
        f'  <polyline fill="none" stroke="#0f766e" stroke-width="1.6" points="{pts_ofi}"/>',
        (
            f'  <rect x="{left}" y="{p2_top}" width="{plot_w}" '
            f'height="{p2_bot - p2_top}" fill="#f9fafb" stroke="#d1d5db"/>'
        ),
        (
            f'  <line x1="{left}" y1="{zero_y:.2f}" x2="{right}" '
            f'y2="{zero_y:.2f}" stroke="#6b7280" stroke-dasharray="4,4"/>'
        ),
        f'  <text x="12" y="{p2_top + 12}" class="tick">R2={r2_max:.2f}</text>',
        f'  <text x="12" y="{zero_y + 3:.1f}" class="tick">0.00</text>',
        *legend_items,
        *bar_elems,
        (
            f'  <text x="{left}" y="548" class="tick">'
            f"{escape(footer_note)}</text>"
        ),
        "</svg>",
    ]
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return output_path
