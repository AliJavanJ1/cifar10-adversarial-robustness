#!/usr/bin/env python3
"""Generate publication-style SVG benchmark charts from the project's experimental results."""

from __future__ import annotations

from pathlib import Path

ASSETS_DIR = Path(__file__).resolve().parents[1] / "docs" / "assets"


def render_grouped_bar_svg(
    title: str,
    subtitle: str,
    categories: list[str],
    series: list[tuple[str, str, list[float]]],
    footer: str = "",
    width: int = 860,
    height: int = 440,
) -> str:
    """Render a clean grouped bar chart as standalone SVG (no external dependencies)."""
    ml, mr, mt, mb = 68, 36, 98, 76
    plot_w = width - ml - mr
    plot_h = height - mt - mb

    n_cats = len(categories)
    n_series = len(series)
    group_w = plot_w / n_cats
    bar_gap = 8
    inner_pad = group_w * 0.16
    bar_w = (group_w - 2 * inner_pad - (n_series - 1) * bar_gap) / n_series

    parts: list[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" width="{width}" height="{height}" role="img" aria-label="{title}">',
        "  <defs>",
        "    <style>",
        "      .bg { fill: #ffffff; stroke: #e2e8f0; stroke-width: 1.2; }",
        "      .title { font: 700 20px -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif; fill: #0f172a; }",
        "      .subtitle { font: 400 13px -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif; fill: #475569; }",
        "      .axis-label { font: 600 12.5px -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif; fill: #334155; }",
        "      .tick { font: 400 11.5px -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif; fill: #64748b; }",
        "      .val { font: 600 11px -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif; fill: #1e293b; }",
        "      .legend { font: 500 12px -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif; fill: #334155; }",
        "      .footer { font: 400 11.5px -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif; fill: #64748b; }",
        "      .grid { stroke: #e2e8f0; stroke-width: 1; stroke-dasharray: 3 3; }",
        "      .axis { stroke: #94a3b8; stroke-width: 1.2; }",
        "    </style>",
        "  </defs>",
        f'  <rect class="bg" x="1" y="1" width="{width - 2}" height="{height - 2}" rx="12"/>',
        f'  <text class="title" x="{ml}" y="36">{title}</text>',
        f'  <text class="subtitle" x="{ml}" y="56">{subtitle}</text>',
    ]

    # Legend (top-right / below subtitle)
    leg_x = ml
    leg_y = 78
    for name, color, _ in series:
        parts.append(f'  <rect x="{leg_x}" y="{leg_y - 10}" width="12" height="12" rx="3" fill="{color}"/>')
        parts.append(f'  <text class="legend" x="{leg_x + 18}" y="{leg_y}">{name}</text>')
        leg_x += max(125, len(name) * 7.2 + 34)

    # Horizontal gridlines and Y ticks (0%..100%)
    for pct in range(0, 101, 20):
        y = mt + plot_h - (pct / 100.0) * plot_h
        cls = "axis" if pct == 0 else "grid"
        parts.append(f'  <line class="{cls}" x1="{ml}" y1="{y:.1f}" x2="{width - mr}" y2="{y:.1f}"/>')
        parts.append(f'  <text class="tick" x="{ml - 10}" y="{y + 4:.1f}" text-anchor="end">{pct}%</text>')

    # Grouped bars
    for c_idx, cat in enumerate(categories):
        gx = ml + c_idx * group_w
        cx = gx + group_w / 2.0
        parts.append(
            f'  <text class="axis-label" x="{cx:.1f}" y="{mt + plot_h + 24}" text-anchor="middle">{cat}</text>'
        )

        for s_idx, (_, color, values) in enumerate(series):
            val = values[c_idx]
            bh = (val / 100.0) * plot_h
            bx = gx + inner_pad + s_idx * (bar_w + bar_gap)
            by = mt + plot_h - bh
            parts.append(
                f'  <rect x="{bx:.1f}" y="{by:.1f}" width="{bar_w:.1f}" height="{bh:.1f}" rx="4" fill="{color}"/>'
            )
            parts.append(
                f'  <text class="val" x="{bx + bar_w / 2:.1f}" y="{by - 6:.1f}" text-anchor="middle">{val:.1f}%</text>'
            )

    if footer:
        parts.append(f'  <text class="footer" x="{ml}" y="{height - 18}">{footer}</text>')

    parts.append("</svg>\n")
    return "\n".join(parts)


def main() -> None:
    ASSETS_DIR.mkdir(parents=True, exist_ok=True)

    evolution_svg = render_grouped_bar_svg(
        title="Model Evolution on CIFAR-10: Clean vs. Adversarial Robustness",
        subtitle="Progression from Baseline to Standard Adversarial Training and TRADES (ResNet-18)",
        categories=[
            "Baseline (Platform)",
            "Standard Adv. Training (Platform)",
            "TRADES Final (Local Val)",
        ],
        series=[
            ("Natural (Clean)", "#2563eb", [37.50, 75.00, 87.30]),
            ("PGD-10 L∞ (ε = 8/255)", "#e11d48", [6.00, 44.15, 47.17]),
            ("PGD-10 L2 (ε = 0.5)", "#0d9488", [25.11, 52.87, 61.43]),
        ],
        footer="TRADES also achieves 45.61% under PGD-20 (L∞); Randomized Defense (σ = 0.25) reaches 81.74% under EOT-PGD-10.",
    )
    (ASSETS_DIR / "model_evolution.svg").write_text(evolution_svg, encoding="utf-8")

    ard_svg = render_grouped_bar_svg(
        title="Adversarial Robust Distillation (ARD): SOTA Teacher vs. Lightweight Student",
        subtitle="Frozen Wang2023Better_WRN-28-10 Teacher distilled into ImageNet-init ResNet-18 (150 epochs)",
        categories=[
            "Natural (Clean)",
            "PGD-20 (L∞)",
            "PGD-10 (L2)",
            "EOT-PGD-10",
        ],
        series=[
            ("Teacher: WRN-28-10 (SOTA)", "#4f46e5", [95.02, 74.51, 81.05, 92.19]),
            ("Student: ResNet-18 (ARD)", "#f59e0b", [76.95, 34.47, 57.91, 54.00]),
        ],
        footer="ARD transfers substantial robustness to a compact ResNet-18 at a fraction of full adversarial training cost.",
    )
    (ASSETS_DIR / "ard_comparison.svg").write_text(ard_svg, encoding="utf-8")
    print(f"Generated SVG charts in {ASSETS_DIR}")


if __name__ == "__main__":
    main()
