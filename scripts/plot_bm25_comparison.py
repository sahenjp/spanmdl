#!/usr/bin/env python3
"""Render the spanmdl versus Okapi BM25 benchmark comparison chart."""

import argparse
from pathlib import Path
import shutil
import subprocess
import xml.sax.saxutils as xml_escape

DATASETS = ("LoCoMo", "LongMemEval-S", "LongMemEval-M")
BUDGETS = ("4500", "500")
BASELINES = ("BM25 record", "BM25 sentence")

WIDTH = 1120
HEIGHT = 740
LEFT = 264
RIGHT = 96
TOP = 134
ROW_HEIGHT = 86
BAR_HEIGHT = 19
PLOT_WIDTH = WIDTH - LEFT - RIGHT
COLORS = ("#1769aa", "#b96723", "#328477")
TEXT_COLOR = "#1f2933"
MUTED_COLOR = "#5f6b76"
GRID_COLOR = "#dbe1e7"


def strict_percent(cell):
    rates = [float(value) for value in cell.split("/")]
    if len(rates) != 3 or not all(0 <= rate <= 1 for rate in rates):
        raise ValueError(f"invalid strict/mean/session rates: {cell}")
    return rates[0] * 100


def parse_report(report):
    if not any(line.endswith(" medium_limit=500 compare_bm25=true")
               for line in report.splitlines()):
        raise ValueError("expected spanmdl bench --medium-limit 500 --compare-bm25")

    scores = {}
    in_table = False
    for line in report.splitlines():
        if line.startswith("| Dataset | Baseline | Budget | spanmdl strict/mean/session | BM25 strict/mean/session |"):
            in_table = True
            continue
        if not line.startswith("|"):
            in_table = False
            continue
        if not in_table or line.startswith("|---"):
            continue
        cells = [cell.strip() for cell in line.strip("|").split("|")]
        if cells[0] not in DATASETS:
            continue
        if len(cells) != 9 or not all(cells):
            raise ValueError(f"incomplete comparison row: {line}")
        dataset, baseline, budget = cells[:3]
        key = dataset, budget, baseline
        if key in scores:
            raise ValueError(f"duplicate comparison for {dataset} @{budget} {baseline}")
        scores[key] = strict_percent(cells[3]), strict_percent(cells[4])

    rows = []
    for dataset in DATASETS:
        for budget in BUDGETS:
            label = f"{dataset} @{budget}"
            for baseline in BASELINES:
                if (dataset, budget, baseline) not in scores:
                    raise ValueError(f"missing comparison for {label} {baseline}")
            record, sentence = (scores[dataset, budget, name] for name in BASELINES)
            if record[0] != sentence[0]:
                raise ValueError(f"inconsistent spanmdl Strict TURN for {label}")
            rows.append((label, record[0], record[1], sentence[1]))
    return rows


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


def render_svg(rows):
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{WIDTH}" height="{HEIGHT}" viewBox="0 0 {WIDTH} {HEIGHT}">',
        '<rect width="100%" height="100%" fill="#ffffff"/>',
        '<g font-family="Inter, Arial, Helvetica, sans-serif">',
        text(40, 45, "spanmdl versus same-machine Okapi BM25", 24, weight="650"),
        text(40, 72, "Strict TURN recall by context budget (higher is better)", 16, MUTED_COLOR),
    ]

    for x, name, color in zip((612, 748, 910), ("spanmdl", *BASELINES), COLORS):
        parts.append(rect(x, 33, 18, 12, color, 2))
        parts.append(text(x + 25, 45, name, 15))

    plot_bottom = TOP + ROW_HEIGHT * len(rows)
    for tick in range(0, 101, 20):
        x = x_pos(tick)
        parts.append(
            f'<line x1="{x:.2f}" y1="{TOP - 14}" x2="{x:.2f}" y2="{plot_bottom + 8}" stroke="{GRID_COLOR}" stroke-width="1"/>'
        )
        parts.append(text(x, plot_bottom + 34, f"{tick}%", 12, MUTED_COLOR, "middle"))

    for index, (label, *values) in enumerate(rows):
        row_y = TOP + index * ROW_HEIGHT
        parts.append(text(LEFT - 18, row_y + ROW_HEIGHT / 2 + 5, label, 16, anchor="end"))
        for offset, (value, color) in enumerate(zip(values, COLORS)):
            y = row_y + 9 + offset * 24
            parts.append(rect(LEFT, y, PLOT_WIDTH, BAR_HEIGHT, "#eef2f5"))
            parts.append(rect(LEFT, y, x_pos(value) - LEFT, BAR_HEIGHT, color))
            parts.append(text(x_pos(value) + 7, y + 15, f"{value:.1f}%", 15))

    parts.append(
        f'<line x1="{LEFT}" y1="{TOP - 14}" x2="{LEFT}" y2="{plot_bottom + 8}" stroke="{TEXT_COLOR}" stroke-width="1.2"/>'
    )
    parts.append(text(40, HEIGHT - 22, "LoCoMo @500 includes ADV questions. LoCoMo @4500 excludes them.", 15, MUTED_COLOR))
    parts.append("</g>")
    parts.append("</svg>")
    return "\n".join(parts) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", type=Path, help="output of spanmdl bench --medium-limit 500 --compare-bm25")
    args = parser.parse_args()
    try:
        rows = parse_report(args.report.read_text(encoding="utf-8"))
    except (OSError, ValueError) as error:
        parser.error(str(error))

    root = Path(__file__).resolve().parents[1]
    assets = root / "docs" / "assets"
    assets.mkdir(parents=True, exist_ok=True)
    svg_path = assets / "spanmdl_vs_bm25.svg"
    png_path = assets / "spanmdl_vs_bm25.png"
    svg_path.write_text(render_svg(rows), encoding="utf-8")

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
