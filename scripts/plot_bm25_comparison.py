#!/usr/bin/env python3
"""Render the spanmdl versus Okapi BM25 benchmark comparison chart."""

from pathlib import Path
import shutil
import subprocess
import xml.sax.saxutils as xml_escape

ROWS = [
    ("Codebase answerable @500", 100.0, 80.0),
    ("LoCoMo @4500", 78.2, 66.0),
    ("LoCoMo @500", 76.2, 50.5),
    ("LongMemEval-S @4500", 80.6, 73.7),
    ("LongMemEval-S @500", 77.2, 44.7),
    ("LongMemEval-M 500 Qs @4500", 67.4, 61.6),
    ("LongMemEval-M 500 Qs @500", 65.6, 39.9),
]

WIDTH = 1120
HEIGHT = 720
LEFT = 292
RIGHT = 104
TOP = 138
ROW_HEIGHT = 72
BAR_HEIGHT = 20
PLOT_WIDTH = WIDTH - LEFT - RIGHT
SPANMDL_COLOR = "#1769aa"
BM25_COLOR = "#98a2ad"
TEXT_COLOR = "#1f2933"
MUTED_COLOR = "#5f6b76"
GRID_COLOR = "#dbe1e7"


def esc(text):
    return xml_escape.escape(str(text))


def x_pos(value):
    return LEFT + (value / 100.0) * PLOT_WIDTH


def rect(x, y, width, height, fill, radius=3):
    return (
        f'<rect x="{x:.2f}" y="{y:.2f}" width="{width:.2f}" height="{height}" '
        f'rx="{radius}" fill="{fill}"/>'
    )


def text(x, y, body, size=14, fill=TEXT_COLOR, anchor="start", weight="400"):
    return (
        f'<text x="{x:.2f}" y="{y:.2f}" font-size="{size}" fill="{fill}" '
        f'text-anchor="{anchor}" font-weight="{weight}">{esc(body)}</text>'
    )


def render_svg():
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{WIDTH}" height="{HEIGHT}" viewBox="0 0 {WIDTH} {HEIGHT}">',
        '<rect width="100%" height="100%" fill="#ffffff"/>',
        '<g font-family="Inter, Arial, Helvetica, sans-serif">',
        text(40, 45, "spanmdl versus same-machine Okapi BM25", 24, weight="650"),
        text(40, 72, "Strict answerable accuracy by benchmark and context budget", 14, MUTED_COLOR),
    ]

    legend_y = 47
    legend_x = WIDTH - 300
    parts.append(rect(legend_x, legend_y - 11, 18, 10, SPANMDL_COLOR, 2))
    parts.append(text(legend_x + 25, legend_y, "spanmdl", 13, TEXT_COLOR))
    parts.append(rect(legend_x + 112, legend_y - 11, 18, 10, BM25_COLOR, 2))
    parts.append(text(legend_x + 137, legend_y, "Okapi BM25", 13, TEXT_COLOR))

    plot_bottom = TOP + ROW_HEIGHT * len(ROWS)
    for tick in range(0, 101, 20):
        x = x_pos(tick)
        parts.append(
            f'<line x1="{x:.2f}" y1="{TOP - 14}" x2="{x:.2f}" y2="{plot_bottom + 8}" stroke="{GRID_COLOR}" stroke-width="1"/>'
        )
        parts.append(text(x, plot_bottom + 34, f"{tick}%", 12, MUTED_COLOR, "middle"))

    for index, (label, spanmdl, bm25) in enumerate(ROWS):
        row_y = TOP + index * ROW_HEIGHT
        center_y = row_y + 34
        parts.append(text(40, center_y + 5, label, 14, TEXT_COLOR))

        y_span = row_y + 9
        y_bm25 = row_y + 35
        parts.append(rect(LEFT, y_span, PLOT_WIDTH, BAR_HEIGHT, "#eef2f5", 3))
        parts.append(rect(LEFT, y_bm25, PLOT_WIDTH, BAR_HEIGHT, "#eef2f5", 3))
        parts.append(rect(LEFT, y_span, spanmdl / 100.0 * PLOT_WIDTH, BAR_HEIGHT, SPANMDL_COLOR, 3))
        parts.append(rect(LEFT, y_bm25, bm25 / 100.0 * PLOT_WIDTH, BAR_HEIGHT, BM25_COLOR, 3))
        parts.append(text(x_pos(spanmdl) + 7, y_span + 14, f"{spanmdl:.1f}%", 12, TEXT_COLOR))
        parts.append(text(x_pos(bm25) + 7, y_bm25 + 14, f"{bm25:.1f}%", 12, MUTED_COLOR))

    parts.append(
        f'<line x1="{LEFT}" y1="{TOP - 14}" x2="{LEFT}" y2="{plot_bottom + 8}" stroke="{TEXT_COLOR}" stroke-width="1.2"/>'
    )
    parts.append(text(40, HEIGHT - 22, "Higher is better. Values are measured strict accuracy.", 12, MUTED_COLOR))
    parts.append("</g>")
    parts.append("</svg>")
    return "\n".join(parts) + "\n"


def main():
    root = Path(__file__).resolve().parents[1]
    assets = root / "docs" / "assets"
    assets.mkdir(parents=True, exist_ok=True)
    svg_path = assets / "spanmdl_vs_bm25.svg"
    png_path = assets / "spanmdl_vs_bm25.png"
    svg_path.write_text(render_svg(), encoding="utf-8")

    converter = shutil.which("rsvg-convert")
    if converter:
        subprocess.run(
            [
                converter,
                "--width",
                str(WIDTH * 2),
                "--height",
                str(HEIGHT * 2),
                "--output",
                str(png_path),
                str(svg_path),
            ],
            check=True,
        )
        print(f"wrote {svg_path.relative_to(root)} and {png_path.relative_to(root)}")
    else:
        print(f"wrote {svg_path.relative_to(root)}; rsvg-convert not found, PNG skipped")


if __name__ == "__main__":
    main()
