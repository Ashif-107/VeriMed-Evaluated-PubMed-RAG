"""
Phase 3: Generate visual reports from evaluation results.
Produces: terminal table, PNG bar chart, HTML report.
"""

import json
import os
import sys

RESULTS_FILE = "test_results/evaluation_results.json"
CHART_FILE = "test_results/evaluation_chart.png"
REPORT_FILE = "test_results/evaluation_report.html"


def load_results():
    with open(RESULTS_FILE, encoding="utf-8") as f:
        return json.load(f)


def nan_safe(val):
    if val is None:
        return None
    try:
        if val != val:
            return None
    except (ValueError, TypeError):
        return None
    return float(val)


def print_terminal_table(data):
    overall = data.get("overall", {})
    per_q = data.get("per_question", [])

    print("\n" + "=" * 80)
    print("  MEDICAL RAG - EVALUATION REPORT")
    print("=" * 80)

    print("\n  OVERALL SCORES")
    print("  " + "-" * 40)
    metrics = ["faithfulness", "answer_relevancy", "context_precision", "context_recall"]
    for m in metrics:
        s = nan_safe(overall.get(m))
        if s is None:
            print(f"    {m:20s}  N/A (not computed)")
        else:
            bar = "#" * int(s * 20) + "-" * (20 - int(s * 20))
            print(f"    {m:20s} [{bar}] {s:.4f}")

    count_total = len(per_q)
    count_valid = sum(1 for q in per_q if nan_safe(q.get("faithfulness")) is not None)
    print(f"\n  Questions: {count_total} total, {count_valid} with valid scores")

    print("\n  PER-QUESTION DETAILS")
    print("  " + "-" * 80)
    header = f"  {'#':>3}  {'Question':<55} {'F':>5} {'AR':>5} {'CP':>5} {'CR':>5}"
    print(header)
    print("  " + "-" * 80)
    for i, q in enumerate(per_q):
        qtext = q["question"][:52] + ".." if len(q["question"]) > 52 else q["question"]
        f = nan_safe(q.get("faithfulness"))
        ar = nan_safe(q.get("answer_relevancy"))
        cp = nan_safe(q.get("context_precision"))
        cr = nan_safe(q.get("context_recall"))
        row = f"  {i+1:>3}  {qtext:<55} "
        row += f"{f:>5.2f}" if f is not None else f"{'N/A':>5}"
        row += f"{ar:>5.2f}" if ar is not None else f"{'N/A':>5}"
        row += f"{cp:>5.2f}" if cp is not None else f"{'N/A':>5}"
        row += f"{cr:>5.2f}" if cr is not None else f"{'N/A':>5}"
        print(row)
    print("  " + "-" * 80)
    print("  F=Faithfulness, AR=Answer Relevancy, CP=Context Precision, CR=Context Recall")
    print("=" * 80 + "\n")


def generate_chart(data):
    import numpy as np
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    overall = data.get("overall", {})
    metrics = ["faithfulness", "answer_relevancy", "context_precision", "context_recall"]
    labels = ["Faithfulness", "Answer\nRelevancy", "Context\nPrecision", "Context\nRecall"]
    colors = ["#2ecc71", "#3498db", "#f39c12", "#e74c3c"]

    scores = []
    for m in metrics:
        s = nan_safe(overall.get(m))
        scores.append(s if s is not None else 0)

    fig, ax = plt.subplots(figsize=(10, 6))
    bars = ax.bar(labels, scores, color=colors, width=0.6, edgecolor="white", linewidth=1.5)

    for bar, score in zip(bars, scores):
        if score > 0:
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.02,
                    f"{score:.2f}", ha="center", va="bottom", fontsize=13, fontweight="bold")
        else:
            ax.text(bar.get_x() + bar.get_width() / 2, 0.02,
                    "N/A", ha="center", va="bottom", fontsize=11, color="gray", style="italic")

    ax.set_ylim(0, 1.15)
    ax.set_ylabel("Score", fontsize=12)
    ax.set_title("Medical RAG - Evaluation Metrics", fontsize=15, fontweight="bold", pad=15)
    ax.axhline(y=0.85, color="green", linestyle="--", alpha=0.5, linewidth=1, label="Target (0.85)")
    ax.legend(fontsize=10)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.tick_params(axis="x", labelsize=11)
    ax.tick_params(axis="y", labelsize=10)
    fig.tight_layout()
    fig.savefig(CHART_FILE, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Chart saved: {CHART_FILE}")


def generate_html(data):
    overall = data.get("overall", {})
    per_q = data.get("per_question", [])

    metrics = ["faithfulness", "answer_relevancy", "context_precision", "context_recall"]
    metric_labels = ["Faithfulness", "Answer Relevancy", "Context Precision", "Context Recall"]

    overall_rows = ""
    for i, m in enumerate(metrics):
        s = nan_safe(overall.get(m))
        if s is not None:
            bar_pct = int(s * 100)
            color = "#2ecc71" if s >= 0.85 else "#f39c12" if s >= 0.5 else "#e74c3c"
            overall_rows += f"""
            <tr>
                <td><strong>{metric_labels[i]}</strong></td>
                <td>{s:.4f}</td>
                <td>
                    <div class="bar-container">
                        <div class="bar" style="width:{bar_pct}%;background:{color};">{bar_pct}%</div>
                    </div>
                </td>
            </tr>"""
        else:
            overall_rows += f"""
            <tr>
                <td><strong>{metric_labels[i]}</strong></td>
                <td colspan="2" style="color:#999;font-style:italic;">Not computed</td>
            </tr>"""

    detail_rows = ""
    for i, q in enumerate(per_q):
        qtext = q["question"]
        vals = ""
        for m in metrics:
            s = nan_safe(q.get(m))
            if s is not None:
                color_cls = "good" if s >= 0.85 else "warn" if s >= 0.5 else "bad"
                vals += f'<td class="{color_cls}">{s:.4f}</td>'
            else:
                vals += "<td class='na'>N/A</td>"
        detail_rows += f"""
            <tr>
                <td>{i+1}</td>
                <td>{qtext}</td>
                {vals}
            </tr>"""

    chart_rel = "evaluation_chart.png"

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>Medical RAG - Evaluation Report</title>
<style>
* {{ margin: 0; padding: 0; box-sizing: border-box; }}
body {{ font-family: 'Segoe UI', Arial, sans-serif; background: #f5f7fa; color: #333; padding: 30px; }}
h1 {{ color: #2c3e50; margin-bottom: 10px; }}
h2 {{ color: #34495e; margin: 25px 0 15px; border-bottom: 2px solid #ddd; padding-bottom: 5px; }}
.container {{ max-width: 1100px; margin: 0 auto; background: #fff; border-radius: 10px; padding: 30px; box-shadow: 0 2px 10px rgba(0,0,0,0.1); }}
.meta {{ color: #666; font-size: 14px; margin-bottom: 20px; }}
table {{ width: 100%; border-collapse: collapse; margin: 15px 0; }}
th {{ background: #2c3e50; color: #fff; padding: 10px 12px; text-align: left; font-size: 13px; }}
td {{ padding: 8px 12px; border-bottom: 1px solid #eee; font-size: 13px; }}
tr:hover {{ background: #f0f4f8; }}
.bar-container {{ background: #ecf0f1; border-radius: 8px; overflow: hidden; height: 24px; }}
.bar {{ height: 24px; line-height: 24px; color: #fff; text-align: center; font-size: 12px; font-weight: bold; border-radius: 8px; min-width: 40px; }}
img {{ max-width: 100%; height: auto; display: block; margin: 20px 0; border: 1px solid #ddd; border-radius: 5px; }}
.good {{ color: #27ae60; font-weight: bold; }}
.warn {{ color: #e67e22; font-weight: bold; }}
.bad {{ color: #e74c3c; font-weight: bold; }}
.na {{ color: #bbb; font-style: italic; }}
.summary-grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(200px, 1fr)); gap: 15px; margin: 15px 0; }}
.summary-card {{ background: #f8f9fa; border-radius: 8px; padding: 15px; text-align: center; border: 1px solid #e9ecef; }}
.summary-card .num {{ font-size: 28px; font-weight: bold; color: #2c3e50; }}
.summary-card .label {{ font-size: 13px; color: #666; margin-top: 5px; }}
.footer {{ text-align: center; color: #999; font-size: 12px; margin-top: 30px; }}
</style>
</head>
<body>
<div class="container">
    <h1>Medical RAG Evaluation Report</h1>
    <div class="meta">Generated on {os.path.getmtime(RESULTS_FILE):.0f} | Questions: {len(per_q)}</div>

    <h2>Summary</h2>
    <div class="summary-grid">
        <div class="summary-card">
            <div class="num">{len(per_q)}</div>
            <div class="label">Total Questions</div>
        </div>
        <div class="summary-card">
            <div class="num">{sum(1 for q in per_q if nan_safe(q.get('faithfulness')) is not None)}</div>
            <div class="label">Valid Scores</div>
        </div>
        <div class="summary-card">
            <div class="num">{sum(1 for q in per_q if nan_safe(q.get('faithfulness')) is None)}</div>
            <div class="label">N/A Scores</div>
        </div>
        <div class="summary-card">
            <div class="num">{'N/A' if nan_safe(overall.get('faithfulness')) is None else f"{overall['faithfulness']:.2f}"}</div>
            <div class="label">Overall Faithfulness</div>
        </div>
    </div>

    <h2>Overall Metrics</h2>
    <table>
        <tr><th>Metric</th><th>Score</th><th>Distribution</th></tr>
        {overall_rows}
    </table>

    <h2>Per-Question Scores</h2>
    <div style="overflow-x:auto;">
    <table>
        <tr><th>#</th><th>Question</th><th>Faith</th><th>Ans Rel</th><th>Ctx Prec</th><th>Ctx Rec</th></tr>
        {detail_rows}
    </table>
    </div>

    <h2>Chart</h2>
    <img src="{chart_rel}" alt="Evaluation Chart">

    <div class="footer">
        Medical RAG Evaluation | Powered by Ragas + Groq
    </div>
</div>
</body>
</html>"""

    with open(REPORT_FILE, "w", encoding="utf-8") as f:
        f.write(html)
    print(f"  Report saved: {REPORT_FILE}")


def main():
    if not os.path.exists(RESULTS_FILE):
        print(f"ERROR: {RESULTS_FILE} not found. Run evaluate.py first.")
        sys.exit(1)

    data = load_results()
    print_terminal_table(data)
    generate_chart(data)
    generate_html(data)
    print("\nDone.")


if __name__ == "__main__":
    main()
