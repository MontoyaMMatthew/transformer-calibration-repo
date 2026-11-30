"""Audit exported A40 analysis and build v3 tables/figures without GPU inference.

Run with Python including ReportLab. Original run records are not in this checkout;
the saved stratified bootstrap intervals are retained, not independently rerun.
"""

import csv
import hashlib
import json
import math
import statistics
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PAPER = ROOT / "paper"
SOURCE = ROOT / "artifacts/analyses/full-study-a40-v1"
BUDGETS = [0, 2048, 4096, 8192, 16384, 32768]
DATASETS = {"mmlu_pro": ("MMLU-Pro", 1000), "arc_challenge": ("ARC-Challenge", 500)}
METRICS = ["accuracy", "mean_confidence", "nll", "ece", "brier", "entropy", "normalized_entropy", "confidence_gap"]


def read_csv(name):
    return list(csv.DictReader((SOURCE / (name + ".csv")).open()))


def metrics(rows, bins=10):
    values = {m: statistics.mean(float(r[m]) for r in rows)
              for m in METRICS if m not in ["ece", "confidence_gap"]}
    groups = defaultdict(list)
    for row in rows:
        groups[min(int(float(row["mean_confidence"]) * bins), bins - 1)].append(row)
    values["ece"] = sum(abs(sum(float(r["mean_confidence"]) - float(r["accuracy"]) for r in g))
                        for g in groups.values()) / len(rows)
    values["confidence_gap"] = values["mean_confidence"] - values["accuracy"]
    return values


def close(a, b):
    assert math.isclose(float(a), float(b), rel_tol=1e-10, abs_tol=1e-10), (a, b)


def mean(rows, key):
    return statistics.mean(float(r[key]) for r in rows)


def main():
    for directory in [PAPER / "tables", PAPER / "figures"]:
        directory.mkdir(exist_ok=True)
    checksums = json.loads((SOURCE / "SHA256SUMS.json").read_text())
    for name, digest in checksums.items():
        assert hashlib.sha256((SOURCE / name).read_bytes()).hexdigest() == digest, name
    completeness = json.loads((SOURCE / "completeness_report.json").read_text())
    assert completeness["expected_records"] == completeness["saved_records"] == 24000
    assert completeness["paired_complete_questions"] == 1500
    assert not completeness["missing_evaluation_ids"] and not completeness["excluded_questions"]
    examples = read_csv("per_example_metrics")
    assert len(examples) == len({r["evaluation_id"] for r in examples}) == 24000
    by_question = defaultdict(list)
    grouped = defaultdict(list)
    for r in examples:
        by_question[r["question_key"]].append(r)
        grouped[r["dataset"], int(r["context_budget"]), r["distractor_seed"]].append(r)
    planned = {(0, "")} | {(b, str(s)) for b in BUDGETS[1:] for s in [11, 22, 33]}
    assert set(by_question) == set(completeness["complete_question_ids"])
    for rows in by_question.values():
        assert len(rows) == 16
        assert {(int(r["context_budget"]), r["distractor_seed"]) for r in rows} == planned
    by_seed = read_csv("metrics_by_seed")
    for r in by_seed:
        computed = metrics(grouped[r["dataset"], int(r["context_budget"]), r["seed"]], int(r["ece_bins"]))
        for m in METRICS:
            close(computed[m], r[m])
    summary = read_csv("metrics_summary")
    lookup = {(r["dataset"], int(r["context_budget"])): r for r in summary}
    for r in summary:
        rows = [s for s in by_seed if s["dataset"] == r["dataset"]
                and s["context_budget"] == r["context_budget"] and s["ece_bins"] == "10"]
        for m in METRICS:
            close(mean(rows, m), r[m])
    deltas = read_csv("baseline_deltas")
    for r in deltas:
        for m in METRICS:
            close(float(lookup[r["dataset"], int(r["context_budget"])][m]) - float(lookup[r["dataset"], 0][m]), r[m])
    diagnostics = read_csv("diagnostics")
    for r in diagnostics:
        rows = grouped[r["dataset"], int(r["context_budget"]), r["seed"]]
        errors = [s for s in rows if float(s["accuracy"]) == 0]
        assert len(errors) == int(r["incorrect_count"])
        close(mean(errors, "mean_confidence"), r["confidence_on_incorrect"])
        assert sum(int(r[k]) for k in ["correct_to_incorrect", "incorrect_to_correct", "incorrect_to_different_incorrect"]) == int(r["prediction_changes"])
        baseline = lookup[r["dataset"], 0]
        close((int(r["incorrect_to_correct"]) - int(r["correct_to_incorrect"])) / len(rows),
              metrics(rows)["accuracy"] - float(baseline["accuracy"]))
    timing = read_csv("timing_memory")
    sensitivity = {}
    transitions = {}
    for d, (_, n) in DATASETS.items():
        assert len([q for q in by_question if q.startswith(d + ":")]) == n
        sensitivity[d] = {}
        for b in [10, 15, 20]:
            vals = {k: mean([r for r in by_seed if r["dataset"] == d and int(r["context_budget"]) == k
                            and int(r["ece_bins"]) == b], "ece") for k in [0, 32768]}
            sensitivity[d][b] = vals[32768] - vals[0]
        rows = [r for r in diagnostics if r["dataset"] == d and r["context_budget"] == "32768"]
        transitions[d] = {k: sum(int(r[k]) for r in rows) for k in
                          ["questions", "correct_to_incorrect", "incorrect_to_correct", "incorrect_to_different_incorrect", "prediction_changes"]}
        transitions[d]["mean_seed_error_confidence_32k"] = mean(rows, "confidence_on_incorrect")

    # Tables are generated directly from the audited exports to avoid transcription.
    lines = [r"\begin{tabular*}{\textwidth}{@{\extracolsep{\fill}}lrrrrrrr@{}}", r"\toprule",
             r"Context & Accuracy (\%) & Confidence (\%) & ECE & NLL & Brier & $H$ & $H_{\rm norm}$ \\", r"\midrule"]
    for d, (label, n) in DATASETS.items():
        if d == "arc_challenge":
            lines.append(r"\midrule")
        lines.append(r"\multicolumn{8}{@{}l}{\textit{" + f"{label} test ($n={n:,}$ unique questions)" + r"}} \\")
        for b in BUDGETS:
            r = lookup[d, b]
            cells = [f"{b // 1024}K", f"{100*float(r['accuracy']):.2f}", f"{100*float(r['mean_confidence']):.2f}"]
            cells += [f"{float(r[m]):.3f}" for m in ["ece", "nll", "brier", "entropy", "normalized_entropy"]]
            lines.append(" & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular*}"]
    (PAPER / "tables/full_study_trajectories.tex").write_text("\n".join(lines) + "\n")

    lines = [r"\begin{tabular*}{\textwidth}{@{\extracolsep{\fill}}lrrrr@{}}", r"\toprule",
             r" & \multicolumn{2}{c}{MMLU-Pro} & \multicolumn{2}{c}{ARC-Challenge} \\",
             r"Metric & Change & Paired 95\% interval & Change & Paired 95\% interval \\", r"\midrule"]
    for m, label, scale in [("accuracy", r"Accuracy (pp)", 100), ("mean_confidence", r"Confidence (pp)", 100),
                            ("ece", r"ECE", 1), ("nll", r"NLL (nats)", 1), ("brier", r"Brier", 1)]:
        cells = [label]
        for d in DATASETS:
            r = next(r for r in deltas if r["dataset"] == d and r["context_budget"] == "32768")
            digits = 2 if scale == 100 else 4
            cells += [f"${scale*float(r[m]):+.{digits}f}$",
                      f"$[{scale*float(r[m+'_ci_low']):.{digits}f},{scale*float(r[m+'_ci_high']):.{digits}f}]$"]
        lines.append(" & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular*}"]
    (PAPER / "tables/full_study_endpoints.tex").write_text("\n".join(lines) + "\n")

    lines = [r"\begin{tabular}{@{}lrrr@{}}", r"\toprule", r"Dataset & 10 bins & 15 bins & 20 bins \\", r"\midrule"]
    for d, (label, _) in DATASETS.items():
        lines.append(label + " & " + " & ".join(f"${sensitivity[d][b]:+.4f}$" for b in [10, 15, 20]) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    (PAPER / "tables/full_study_sensitivity.tex").write_text("\n".join(lines) + "\n")

    lines = [r"\begin{tabular}{@{}lrrrr@{}}", r"\toprule", r"Dataset & C$\to$I & I$\to$C & I$\to$I$^*$ & Changed \\", r"\midrule"]
    for d, (label, _) in DATASETS.items():
        r = transitions[d]
        lines.append(label + " & " + " & ".join(str(r[k]) for k in
                     ["correct_to_incorrect", "incorrect_to_correct", "incorrect_to_different_incorrect", "prediction_changes"]) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    (PAPER / "tables/full_study_transitions.tex").write_text("\n".join(lines) + "\n")

    source = json.loads((SOURCE / "source_runs.json").read_text())
    audit = {"source_directory": str(SOURCE.relative_to(ROOT)), "source_identity": source["identity"],
             "source_manifest_sha256": source["manifest_sha256"], "source_analysis_created_utc": source["created_utc"],
             "analysis_checksums_verified": len(checksums), "evaluation_rows": len(examples), "unique_questions": len(by_question),
             "checks": ["All 30 exported-file SHA256 checksums match", "Every question has the full 16-condition matrix",
                        "All 96 seed/bin metric rows recomputed from per-example metrics",
                        "All 12 summary rows and baseline-delta point estimates match",
                        "Error counts/confidences and transition arithmetic match"],
             "ece_endpoint_binning_sensitivity": sensitivity, "endpoint_transitions": transitions,
             "summed_forward_and_scoring_hours": sum(float(r["mean_amortized_seconds"])*int(r["observations"]) for r in timing)/3600,
             "peak_cuda_reserved_gib": max(int(r["max_peak_reserved_bytes"]) for r in timing)/2**30,
             "minimum_headroom_fraction": min(float(r["min_headroom_fraction"]) for r in timing),
             "limits": ["Original GPU run directory, full probability vectors, prompts and environment manifest are absent locally",
                        "Original 2,000-resample subject-stratified bootstrap intervals retained from saved analysis; not rerun",
                        "No new GPU inference, prompt changes, calibrator fitting, or hypothesis changes"]}
    (PAPER / "v3_evidence_audit.json").write_text(json.dumps(audit, indent=2) + "\n")
    make_figures(lookup)
    print(json.dumps(audit, indent=2))


def make_figures(lookup):
    """Vector plots with fixed final-size fonts and the original saved intervals."""
    import reportlab
    from reportlab.pdfgen.canvas import Canvas
    from reportlab.lib.colors import HexColor, Color, black
    from reportlab.pdfbase import pdfmetrics
    from reportlab.pdfbase.ttfonts import TTFont

    fonts = Path(reportlab.__file__).parent / "fonts"
    pdfmetrics.registerFont(TTFont("PlotSans", str(fonts / "Vera.ttf")))
    pdfmetrics.registerFont(TTFont("PlotSans-Bold", str(fonts / "VeraBd.ttf")))

    blue, orange = HexColor("#215F9A"), HexColor("#C65E13")
    def panel(c, x, y, w, h, dataset, curves, title, bounds, ticks, ylabel):
        left, bottom, right, top = x + 37, y + 35, x + w - 10, y + h - 24
        c.setFillColor(black); c.setFont("PlotSans-Bold", 8.5)
        c.drawCentredString(x + w / 2, y + h - 12, title)
        lo, hi = bounds
        px = lambda j: left + j * (right-left) / 5
        py = lambda value: bottom + (value-lo) * (top-bottom)/(hi-lo)
        c.setFont("PlotSans", 7.5)
        for tick in ticks:
            yy = py(tick)
            c.setStrokeColor(Color(.85,.85,.85)); c.setLineWidth(.35)
            c.line(left, yy, right, yy)
            c.setFillColor(black); c.drawRightString(left-5, yy-2.5, f"{tick:g}")
        c.setStrokeColor(black); c.setLineWidth(.5)
        c.line(left, bottom, right, bottom); c.line(left, bottom, left, top)
        for j, budget in enumerate(BUDGETS):
            c.drawCentredString(px(j), bottom-11, f"{budget//1024}K")
        c.setFont("PlotSans", 7.5)
        c.drawCentredString((left+right)/2, y+7, "Total context budget")
        c.saveState(); c.translate(x+8, (top+bottom)/2); c.rotate(90)
        c.drawCentredString(0, 0, ylabel); c.restoreState()
        for metric, label, color, scale in curves:
            c.setStrokeColor(color); c.setFillColor(color); c.setLineWidth(1)
            points = []
            for j, b in enumerate(BUDGETS):
                r = lookup[dataset, b]
                xx, yy = px(j), py(scale*float(r[metric]))
                points.append((xx, yy))
                low, high = [py(scale*float(r[metric+k])) for k in ["_ci_low", "_ci_high"]]
                c.setLineWidth(.6); c.line(xx, low, xx, high)
                c.line(xx-2, low, xx+2, low); c.line(xx-2, high, xx+2, high)
                c.circle(xx, yy, 1.9, fill=1, stroke=0)
            c.setLineWidth(1)
            for a, b in zip(points, points[1:]): c.line(*a, *b)
        if len(curves) > 1:
            for j, (_, label, color, _) in enumerate(curves):
                xx, yy = left+7, bottom+12+j*12
                c.setStrokeColor(color); c.setFillColor(black)
                c.line(xx, yy, xx+13, yy); c.setFont("PlotSans", 8)
                c.drawString(xx+17, yy-2.5, label)

    c = Canvas(str(PAPER / "figures/full_study_accuracy_confidence.pdf"), pagesize=(516, 202), initialFontName="PlotSans")
    for col, (d, (label, _)) in enumerate(DATASETS.items()):
        panel(c, col*258, 0, 258, 202, d,
              [("accuracy", "Accuracy", blue, 100), ("mean_confidence", "Mean confidence", orange, 100)],
              label, (0, 100), [0, 20, 40, 60, 80, 100], "Percent")
    c.save()
    c = Canvas(str(PAPER / "figures/full_study_probability_quality.pdf"), pagesize=(516, 326), initialFontName="PlotSans")
    settings = {"mmlu_pro": [("ece", "ECE", (0.40, 0.60), [.4,.45,.5,.55,.6]), ("nll", "NLL (nats)", (4,8), [4,5,6,7,8]), ("brier", "Brier", (.95,1.2), [.95,1,1.05,1.1,1.15,1.2])],
                "arc_challenge": [("ece", "ECE", (.06,.18), [.06,.09,.12,.15,.18]), ("nll", "NLL (nats)", (.8,2.1), [.8,1.1,1.4,1.7,2]), ("brier", "Brier", (.15,.34), [.15,.2,.25,.3])]} 
    for row, (d, (label, _)) in enumerate(DATASETS.items()):
        for col, (metric, title, bounds, ticks) in enumerate(settings[d]):
            panel(c, col*172, (1-row)*163, 172, 163, d, [(metric, title, blue, 1)],
                  f"{label}: {title}", bounds, ticks, title)
    c.save()


if __name__ == "__main__":
    main()
