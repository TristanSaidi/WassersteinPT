"""Validate all W2 scores and make tables for the primary and sensitivity runs."""

import argparse
import csv
import math
from pathlib import Path
from statistics import median

from .study import DIMS, DRAWS, GROUPS, HERE, write_csv

METHODS = ("matern", "mean_shift", "day3_carry_forward")
LABELS = ("Matérn WPT", "Mean shift", "Carry-forward")


def summarize(rows):
    scores = {}
    for r in rows:
        key = (r["condition"], int(r["pcs"]), r["time"], r["method"], int(r["cap"]), int(r["seed"]))
        value = float(r["w2"])
        if key in scores or value < 0 or not math.isfinite(value):
            raise ValueError(f"Repeated or invalid score for {key}")
        scores[key] = value
    for cap in sorted({c for c, _ in DRAWS}):
        seeds = [s for c, s in DRAWS if c == cap]
        for name, (_, times, _) in GROUPS.items():
            for d in DIMS:
                for time in times[1:]:
                    aggregate = {}
                    for method in METHODS[:2 if name == "organoid" else 3]:
                        values = []
                        for seed in seeds:
                            k = (name, d, time, method, cap, seed)
                            if k not in scores:
                                raise ValueError(f"Missing score for {k}")
                            values.append(scores.pop(k))
                        aggregate[method] = median(values)
                    best = min(aggregate, key=aggregate.get)
                    aggregate.setdefault("day3_carry_forward", "")
                    yield dict(cap=cap, draws=len(seeds), condition=name, pcs=d, time=time,
                               **aggregate, best=best)
    if scores:
        raise ValueError(f"Unexpected scores: {list(scores)[:2]}")


def table(summary, name, cap):
    """Tabular block with a separate minimum for each forecast horizon."""
    organoid = name == "organoid"
    times = GROUPS[name][1][1:]
    periods = ("Middle", "Late") if organoid else ("Day 14", "Month 5")
    count = 2 if organoid else 3
    scores = {(r["pcs"], r["time"]): r for r in summary if r["condition"] == name and r["cap"] == cap}
    headers = list(LABELS[:count]) * 2
    head = [rf"\multicolumn{{{count}}}{{c}}{{{period}}}" for period in periods]
    lines = [
        r"\begin{tabular}{@{}c" + "c" * (2 * count) + "@{}}",
        r"\toprule",
        r"$n_{\mathrm{pcs}}$ & " + " & ".join(head) + r" \\",
        rf"\cmidrule(lr){{2-{count+1}}}\cmidrule(lr){{{count+2}-{2*count+1}}}",
        " & " + " & ".join(headers) + r" \\",
        r"\midrule",
    ]
    for d in DIMS:
        row = [str(d)]
        for t in times:
            data = scores[d, t]
            for m in METHODS[:count]:
                value = f"{data[m]:.3f}"
                row.append(r"\textbf{" + value + "}" if data["best"] == m else value)
        lines.append(" & ".join(row) + r" \\")
    lines.extend([r"\bottomrule", r"\end{tabular}"])
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=HERE / "output")
    out = parser.parse_args().out
    with (out / "scores.csv").open() as f:
        summary = list(summarize(csv.DictReader(f)))
    write_csv(out / "summary.csv", summary)
    for cap in sorted({c for c, _ in DRAWS}):
        for condition in GROUPS:
            text = table(summary, condition, cap)
            (out / f"{condition}_{cap}.tex").write_text(text, encoding="utf-8")


if __name__ == "__main__":
    main()
