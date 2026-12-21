#!/usr/bin/env python3
"""Regenerate the body of tab:cross-model-main from results/*/grid_summary.json.

All rows (k = 1, 4, 8) come from one archived rollout pool per model:
Both metrics count verified tasks using the same first k responses.
Each suite reports compose before pass.
The script replaces the block between the table's \\midrule and \\bottomrule
in paper/sections/appendix.tex in place.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

MODELS = [
    ("GPT-5-nano", "gpt5nano_tools_no_reasoning_cap8192"),
    ("GPT-5", "gpt5_full832_r10_no_reasoning"),
    # GPT-5-mini has no true reasoning-off setting (archives ran at
    # reasoning_effort=minimal, ~26k completion tokens/task) and is excluded
    # from the reasoning-off table.
    ("Claude Sonnet-4.6", "claude_sonnet_4_6_full832_r10_no_thinking"),
    ("DeepSeek V4-Flash", "deepseek_v4_flash_full832_r10_no_thinking_v2"),
]
SUITES = [("linear", 316), ("NLA_lipus", 50), ("Loopy", 466), ("all", 832)]
KS = ("1", "4", "8")


def cell(count, denom, best, decimals=2) -> str:
    value = 100 * count / denom
    rendered = f"\\acc{{{count}/{denom}}}{{{value:.{decimals}f}}}"
    return f"\\textbf{{{rendered}}}" if abs(value - best) < 1e-9 else rendered


def row_values(summary: dict, k: str) -> list[float]:
    comp = summary["compose"][k]
    pas = summary["pass_counts"][k]
    values = []
    for suite, denom in SUITES:
        key = suite if suite != "all" else "all"
        values.extend((100 * comp[key] / denom,
                       100 * pas[key] / denom))
    return values


def block(name: str, summary: dict, best: dict) -> str:
    lines = []
    for row_idx, k in enumerate(KS):
        comp = summary["compose"][k]
        pas = summary["pass_counts"][k]
        cells = []
        for suite_idx, (suite, denom) in enumerate(SUITES):
            key = suite if suite != "all" else "all"
            pass_count = pas[key]
            comp_count = comp[key]
            cells.append(
                f"{cell(comp_count, denom, best[k][2 * suite_idx])} & "
                f"{cell(pass_count, denom, best[k][2 * suite_idx + 1])}"
            )
        model = f"\\multirow{{{len(KS)}}}{{*}}{{{name}}}" if row_idx == 0 else ""
        lines.append(model + " & " + k + "\n  & " + "\n  & ".join(cells) + " \\\\")
    return "\n".join(lines)



def emphasize_column_maxima(body: str) -> str:
    """Bold one displayed maximum per metric column, first occurrence on ties."""
    body = re.sub(r"\\textbf\{(\\acc\{[^{}]*\}\{[^{}]*\})\}", r"\1", body)
    chunks = re.split(r"(\\\\(?=\s*(?:\n|$)))", body)
    rows = []
    for i in range(0, len(chunks), 2):
        cells = chunks[i].split('&')
        if len(cells) != 10:
            continue
        values = [float(re.search(r"\\acc\{[^{}]*\}\{([^{}]*)\}", c).group(1))
                  for c in cells[2:]]
        rows.append((i, cells, values))
    assert rows, 'No cross-model data rows found'
    winners = [max(range(len(rows)), key=lambda r: rows[r][2][j]) for j in range(8)]
    for r, (i, cells, _) in enumerate(rows):
        for j, winner in enumerate(winners):
            if r == winner:
                cells[j+2] = re.sub(r"(\\acc\{[^{}]*\}\{[^{}]*\})",
                                     lambda m: r"\textbf{" + m.group(1) + "}", cells[j+2])
        chunks[i] = '&'.join(cells)
    return ''.join(chunks)


def main() -> None:
    loaded = []
    for name, run in MODELS:
        path = ROOT / "results" / run / "grid_summary.json"
        if not path.is_file():
            path = ROOT / "results/01_rq1_main_verification/paper_summaries/grid_summaries" / f"{run}.json"
        summary = json.loads(path.read_text())
        if summary.get("schema_version") != 3 or "pass_counts" not in summary:
            raise ValueError(f"{path}: regenerate prefix counts from ordered verdicts")
        if summary.get("population") != dict(SUITES):
            raise ValueError(f"{path}: incomplete or incompatible benchmark population")
        for k in KS:
            for metric in ("pass_counts", "compose"):
                counts = summary[metric][k]
                if any(type(counts[s]) is not int or not 0 <= counts[s] <= n for s, n in SUITES):
                    raise ValueError(f"{path}: invalid counts")
                if sum(counts[s] for s, _ in SUITES[:-1]) != counts["all"]:
                    raise ValueError(f"{path}: inconsistent totals")
        loaded.append((name, summary))
    best = {
        k: [max(row_values(summary, k)[i] for _, summary in loaded)
            for i in range(8)]
        for k in KS
    }
    blocks = [block(name, summary, best) for name, summary in loaded]
    body = "\n\\cmidrule(l{3pt}r{3pt}){1-10}\n".join(blocks)

    body = emphasize_column_maxima(body)

    tex = ROOT / "paper" / "sections" / "appendix.tex"
    s = tex.read_text()
    pattern = re.compile(
        r"(\\label\{tab:cross-model-main\}.*?\\midrule\n).*?(\n\\bottomrule)", re.DOTALL
    )
    match = pattern.search(s)
    assert match, "cross-model table not found"
    s = s[: match.end(1)] + body + s[match.start(2):]
    tex.write_text(s)
    print(f"wrote {len(blocks)} model blocks")


if __name__ == "__main__":
    main()
