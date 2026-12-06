"""Reproduce Chapter 5 quantitative figures directly from frozen evaluation JSONs.

Reads:
  - evaluating/results/pen1/benchmark.json
  - evaluating/results/pen1/ablation_rq2_rq4/summary.json
  - LAVE_Ablations/results/pen1/benchmark.json

Writes (by default into evaluating/figures/):
  - ch5_model_comparison.{pdf,png}: AP, AUROC, and MCC for B0, B2, SUP-LR, PQVE, LAVE
  - ch5_ablation_ci.{pdf,png}: 95% paired group-bootstrap CIs for delta AUROC and delta MCC
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

REPO = Path(__file__).resolve().parents[1]

DEFAULT_BENCHMARK = REPO / "evaluating/results/pen1/benchmark.json"
DEFAULT_ABLATION_SUMMARY = REPO / "evaluating/results/pen1/ablation_rq2_rq4/summary.json"
DEFAULT_NO_INTER_BENCHMARK = REPO / "LAVE_Ablations/results/pen1/benchmark.json"
DEFAULT_OUT_DIR = REPO / "evaluating/figures"

DELTA_MARGINS = {"AUROC": 0.02, "MCC": 0.03}

COLOR_INK = "#2d3142"
COLOR_MUTED = "#4f5d75"
COLOR_ACCENT = "#1f4e8c"
COLOR_CORAL = "#bf4520"
COLOR_DEV_BASE = "#dde2ea"
COLOR_DEV_EDGE = "#4f5d75"
COLOR_REV_BASE = "#dbe3d6"
COLOR_REV_EDGE = "#5e7052"
COLOR_DEV_FOCAL = "#b8cce4"
COLOR_REV_FOCAL = "#1f4e8c"


def fmt_vn(val: float, decimals: int = 4, signed: bool = False) -> str:
    fmt = f"{{:{'+' if signed else ''}.{decimals}f}}"
    return fmt.format(val).replace(".", ",")


def configure_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["DejaVu Sans", "Arial", "Segoe UI"],
            "font.size": 9.5,
            "axes.edgecolor": "#aeb6c4",
            "axes.linewidth": 0.9,
            "xtick.color": COLOR_INK,
            "ytick.color": "#5a6580",
            "figure.facecolor": "#ffffff",
            "axes.facecolor": "#ffffff",
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def plot_model_comparison(benchmark: dict, out_dir: Path, formats: list[str]) -> list[Path]:
    models_spec = [
        ("B0", "B0"),
        ("B2", "B2\n(GRACE)"),
        ("SUP_LR", "SUP-LR"),
        ("P_pre", "PQVE"),
        ("P_post", "LAVE"),
    ]
    metrics_spec = [
        ("AP", "Độ chính xác trung bình (AP)", 0.85, [0.0, 0.2, 0.4, 0.6, 0.8], None),
        ("AUROC", "Khả năng xếp hạng (AUROC)", 1.00, [0.0, 0.25, 0.50, 0.75, 1.00], 0.50),
        ("MCC", "Phân loại tại ngưỡng khóa (MCC)", 0.52, [0.0, 0.10, 0.20, 0.30, 0.40, 0.50], None),
    ]

    fig, axes = plt.subplots(1, 3, figsize=(14.4, 4.8), constrained_layout=False)
    fig.subplots_adjust(left=0.045, right=0.985, top=0.86, bottom=0.20, wspace=0.20)

    x = np.arange(len(models_spec))
    bar_w = 0.34
    pair_half_gap = 0.035

    for ax, (metric, title, ymax, yticks, ref_line) in zip(axes, metrics_spec):
        dev_vals = [benchmark["models"]["devign"][k][metric] for k, _ in models_spec]
        rev_vals = [benchmark["models"]["reveal"][k][metric] for k, _ in models_spec]

        ax.set_ylim(0, ymax)
        ax.set_yticks(yticks)
        ax.set_yticklabels(["0" if v == 0 else fmt_vn(v, 2) for v in yticks], fontsize=8.5)
        ax.yaxis.grid(True, linestyle="-", linewidth=0.6, color="#e6e9ef", zorder=0)
        ax.set_axisbelow(True)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

        if ref_line is not None:
            ax.axhline(ref_line, color="#8c96a8", linestyle="--", linewidth=1.0, zorder=1)

        for i, (mkey, _) in enumerate(models_spec):
            is_focal = mkey == "P_post"
            fd = COLOR_DEV_FOCAL if is_focal else COLOR_DEV_BASE
            ed = COLOR_ACCENT if is_focal else COLOR_DEV_EDGE
            fr = COLOR_REV_FOCAL if is_focal else COLOR_REV_BASE
            er = COLOR_ACCENT if is_focal else COLOR_REV_EDGE
            lw = 1.4 if is_focal else 0.9

            bd = ax.bar(x[i] - bar_w / 2 - pair_half_gap, dev_vals[i], width=bar_w, color=fd, edgecolor=ed, linewidth=lw, zorder=3)
            br = ax.bar(x[i] + bar_w / 2 + pair_half_gap, rev_vals[i], width=bar_w, color=fr, edgecolor=er, linewidth=lw, zorder=3)

            lbl_col = COLOR_ACCENT if is_focal else "#4f5d75"
            fw = "bold" if is_focal else "normal"
            ax.text(
                bd[0].get_x() + bd[0].get_width() / 2 - 0.04,
                dev_vals[i] + ymax * 0.018,
                fmt_vn(dev_vals[i], 4),
                ha="center",
                va="bottom",
                fontsize=6.3,
                fontweight=fw,
                color=lbl_col,
                rotation=0,
            )
            ax.text(
                br[0].get_x() + br[0].get_width() / 2 + 0.04,
                rev_vals[i] + ymax * 0.018,
                fmt_vn(rev_vals[i], 4),
                ha="center",
                va="bottom",
                fontsize=6.3,
                fontweight=fw,
                color=lbl_col,
                rotation=0,
            )

        ax.set_xticks(x)
        ax.set_xticklabels([lbl for _, lbl in models_spec], fontsize=9.0, fontweight="semibold")
        for tick_lbl, (mkey, _) in zip(ax.get_xticklabels(), models_spec):
            if mkey == "P_post":
                tick_lbl.set_color(COLOR_ACCENT)
                tick_lbl.set_fontweight("bold")
        ax.tick_params(axis="x", length=0, pad=6)
        ax.set_title(title, fontsize=10.5, fontweight="bold", color=COLOR_INK, pad=12)

    legend_handles = [
        Patch(facecolor=COLOR_DEV_BASE, edgecolor=COLOR_DEV_EDGE, linewidth=0.9, label="Devign (đối chứng)"),
        Patch(facecolor=COLOR_REV_BASE, edgecolor=COLOR_REV_EDGE, linewidth=0.9, label="ReVeal (đối chứng)"),
        Patch(facecolor=COLOR_DEV_FOCAL, edgecolor=COLOR_ACCENT, linewidth=1.3, label="Devign · LAVE"),
        Patch(facecolor=COLOR_REV_FOCAL, edgecolor=COLOR_ACCENT, linewidth=1.3, label="ReVeal · LAVE (đề xuất)"),
        Line2D([0], [0], color="#8c96a8", linestyle="--", linewidth=1.1, label="Mốc ngẫu nhiên (AUROC = 0,50)"),
    ]
    fig.legend(
        handles=legend_handles,
        loc="lower center",
        ncol=5,
        frameon=False,
        fontsize=8.5,
        bbox_to_anchor=(0.5, 0.02),
        handlelength=1.8,
        columnspacing=1.5,
    )

    saved: list[Path] = []
    for ext in formats:
        out_path = out_dir / f"ch5_model_comparison.{ext}"
        fig.savefig(out_path, dpi=300, bbox_inches="tight", pad_inches=0.12)
        saved.append(out_path)
    plt.close(fig)
    return saved


def _extract_ablation_rows(
    main_benchmark: dict,
    ablation_summary: dict,
    no_inter_benchmark: dict,
) -> list[dict]:
    eval_by_id = {e["id"]: e["datasets"] for e in main_benchmark["evaluations"]}
    no_inter_by_id = {e["id"]: e["datasets"] for e in no_inter_benchmark["evaluations"]}

    return [
        {
            "label": "LAVE − PQVE (toàn khối)",
            "data": eval_by_id["model_comparison/lave_vs_pqve"],
            "focal": True,
        },
        {
            "label": "LAVE-47 − PQVE (tín hiệu GRACE)",
            "data": no_inter_by_id["no_interactions_vs_pqve"],
            "focal": False,
        },
        {
            "label": "LAVE − LAVE-47 (102 tích)",
            "data": no_inter_by_id["lave_vs_no_interactions"],
            "focal": False,
        },
        {
            "label": "Bỏ nhãn đảo (B2-flip & $q_2$)",
            "data": {
                ds: {"delta": ablation_summary["rq2_lave_vs_no_b2_flip"][ds]}
                for ds in ("devign", "reveal")
            },
            "focal": False,
        },
        {
            "label": "Bỏ đồ thị khỏi B2 (B2-nocpg)",
            "data": {
                ds: {"delta": ablation_summary["rq3_lave_vs_b2_nocpg"][ds]}
                for ds in ("devign", "reveal")
            },
            "focal": False,
        },
        {
            "label": "Bỏ nhãn xóa (B2-nolabel & $q_3$)",
            "data": {
                ds: {"delta": ablation_summary["rq2_lave_vs_no_b2_nolabel"][ds]}
                for ds in ("devign", "reveal")
            },
            "focal": False,
        },
        {
            "label": "Bỏ ví dụ ngẫu nhiên (B2-rand)",
            "data": {
                ds: {"delta": ablation_summary["rq2_lave_vs_no_b2_rand"][ds]}
                for ds in ("devign", "reveal")
            },
            "focal": False,
        },
    ]


def plot_ablation_ci(
    main_benchmark: dict,
    ablation_summary: dict,
    no_inter_benchmark: dict,
    out_dir: Path,
    formats: list[str],
) -> list[Path]:
    rows = _extract_ablation_rows(main_benchmark, ablation_summary, no_inter_benchmark)
    n_rows = len(rows)
    y_positions = np.arange(n_rows)[::-1]

    fig, axes = plt.subplots(1, 2, figsize=(12.2, 5.4), sharey=True, constrained_layout=False)
    fig.subplots_adjust(left=0.23, right=0.98, top=0.88, bottom=0.17, wspace=0.10)

    panels = [
        ("AUROC", "Chênh lệch xếp hạng ΔAUROC [CI 95%]", (-0.018, 0.056), [-0.01, 0.0, 0.02, 0.04, 0.05]),
        ("MCC", "Chênh lệch phân loại ΔMCC [CI 95%]", (-0.042, 0.132), [-0.03, 0.0, 0.03, 0.06, 0.10]),
    ]

    for ax_idx, (ax, (metric, title, xlim, xticks)) in enumerate(zip(axes, panels)):
        margin = DELTA_MARGINS[metric]
        ax.set_xlim(*xlim)
        ax.set_ylim(-0.65, n_rows - 0.10)
        ax.set_xticks(xticks)
        ax.set_xticklabels(["0" if abs(v) < 1e-9 else fmt_vn(v, 2, signed=True) for v in xticks], fontsize=8.5)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.spines["left"].set_visible(ax_idx == 0)

        for xt, tlbl in zip(xticks, ax.get_xticklabels()):
            if abs(xt - margin) < 1e-9:
                tlbl.set_color(COLOR_CORAL)
                tlbl.set_fontweight("bold")

        # Alternating subtle row shading
        for idx, row in enumerate(rows):
            yc = y_positions[idx]
            if row["focal"]:
                ax.axhspan(yc - 0.40, yc + 0.40, color="#edf2f8", zorder=0)
            elif idx % 2 == 0:
                ax.axhspan(yc - 0.40, yc + 0.40, color="#f8f9fb", zorder=0)

        # Reference vertical lines: 0 and practical margin delta
        ax.axvline(0.0, color="#6d7687", linewidth=1.1, zorder=1)
        ax.axvline(margin, color=COLOR_CORAL, linestyle="--", linewidth=1.2, zorder=1)
        ax.text(
            margin + (xlim[1] - xlim[0]) * 0.015,
            n_rows - 0.25,
            f"δ = {fmt_vn(margin, 2)}",
            color=COLOR_CORAL,
            fontsize=8.2,
            fontweight="bold",
            va="top",
            ha="left",
        )

        # Horizontal faint guides
        for yc in y_positions:
            ax.axhline(yc, color="#eceff4", linewidth=0.6, zorder=0)

        # Error bars: Devign (+0.14 offset, slate hollow), ReVeal (-0.14 offset, navy filled)
        for idx, row in enumerate(rows):
            yc = y_positions[idx]
            d_dev = row["data"]["devign"]["delta"][metric]
            d_rev = row["data"]["reveal"]["delta"][metric]

            for offset, d_obj, mfc, mec, lcol, lw in [
                (+0.14, d_dev, "#ffffff", COLOR_MUTED, COLOR_MUTED, 1.5),
                (-0.14, d_rev, COLOR_ACCENT, "#1a1a1a", COLOR_ACCENT, 1.9),
            ]:
                val = d_obj["value"]
                lo, hi = d_obj["ci95"]
                ax.plot([lo, hi], [yc + offset, yc + offset], color=lcol, linewidth=lw, solid_capstyle="round", zorder=3)
                ax.scatter(
                    [val],
                    [yc + offset],
                    s=36,
                    facecolor=mfc,
                    edgecolor=mec,
                    linewidth=1.3 if mfc == "#ffffff" else 0.8,
                    zorder=4,
                )

        ax.set_title(title, fontsize=10.5, fontweight="bold", color=COLOR_INK, pad=10)

    axes[0].set_yticks(y_positions)
    axes[0].set_yticklabels([r["label"] for r in rows], fontsize=9.2, fontweight="semibold")
    for idx, (row, tlbl) in enumerate(zip(rows, axes[0].get_yticklabels())):
        if row["focal"]:
            tlbl.set_color(COLOR_ACCENT)
            tlbl.set_fontweight("bold")
    axes[0].tick_params(axis="y", length=0, pad=8)
    axes[1].tick_params(axis="y", length=0)

    legend_handles = [
        Line2D([0], [0], color=COLOR_MUTED, marker="o", markersize=6, markerfacecolor="#ffffff", markeredgecolor=COLOR_MUTED, markeredgewidth=1.4, linewidth=1.5, label="Devign (điểm ước lượng & CI 95%)"),
        Line2D([0], [0], color=COLOR_ACCENT, marker="o", markersize=6.2, markerfacecolor=COLOR_ACCENT, markeredgecolor="#1a1a1a", markeredgewidth=0.8, linewidth=1.9, label="ReVeal (điểm ước lượng & CI 95%)"),
        Line2D([0], [0], color=COLOR_CORAL, linestyle="--", linewidth=1.3, label="Biên thực tế δ = +0,02 (AUROC), +0,03 (MCC) (Bảng 3.6)"),
    ]
    fig.legend(
        handles=legend_handles,
        loc="lower center",
        ncol=3,
        frameon=False,
        fontsize=8.5,
        bbox_to_anchor=(0.60, 0.02),
        handlelength=2.2,
        columnspacing=1.8,
    )

    saved: list[Path] = []
    for ext in formats:
        out_path = out_dir / f"ch5_ablation_ci.{ext}"
        fig.savefig(out_path, dpi=300, bbox_inches="tight", pad_inches=0.12)
        saved.append(out_path)
    plt.close(fig)
    return saved


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate Chapter 5 plots from frozen JSON results.")
    parser.add_argument("--benchmark", type=Path, default=DEFAULT_BENCHMARK)
    parser.add_argument("--ablation-summary", type=Path, default=DEFAULT_ABLATION_SUMMARY)
    parser.add_argument("--no-inter-benchmark", type=Path, default=DEFAULT_NO_INTER_BENCHMARK)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--formats", nargs="+", default=["pdf", "png"], choices=["pdf", "png", "svg"])
    args = parser.parse_args()

    configure_style()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    with args.benchmark.open("r", encoding="utf-8") as f:
        main_benchmark = json.load(f)
    with args.ablation_summary.open("r", encoding="utf-8") as f:
        ablation_summary = json.load(f)
    with args.no_inter_benchmark.open("r", encoding="utf-8") as f:
        no_inter_benchmark = json.load(f)

    written: list[Path] = []
    written.extend(plot_model_comparison(main_benchmark, args.out_dir, args.formats))
    written.extend(plot_ablation_ci(main_benchmark, ablation_summary, no_inter_benchmark, args.out_dir, args.formats))

    for p in written:
        print(f"Wrote {p}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
