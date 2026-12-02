#!/usr/bin/env python3
"""
Geração de Gráficos — Etapa 2 CUDA (Geometria Assimétrica / Coalescência)
==============================================================================
Gera gráficos individuais em PNG (300 DPI) e PDF vetorial em relatorios/etapa3/{png,pdf}/:

  1. etapa2_geometria_assimetrica_kernel.{png,pdf}
     Tempo puro do kernel para 32x8, 8x32 e 32x16 comparados às referências da Etapa 1 (8x8 e 16x16).

  2. etapa2_coalescencia_32x8_vs_8x32.{png,pdf}
     Comparativo controlado (ambos com 256 threads/bloco e 100% de ocupação):
     32x8 (warp horizontal coalescido) vs 16x16 (16x2) vs 8x32 (warp vertical 8x4).

  3. etapa2_tempo_total_gpu.{png,pdf}
     Composição H2D + Kernel + D2H para as 3 geometrias assimétricas.
"""

import os
import sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "axes.titlesize": 11.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 10.5,
    "axes.edgecolor": "#444444",
    "axes.linewidth": 0.9,
    "grid.linestyle": "--",
    "grid.alpha": 0.35,
    "legend.frameon": True,
    "legend.facecolor": "white",
    "legend.edgecolor": "#cccccc",
})


def get_root_dir() -> str:
    script_dir = os.path.dirname(os.path.abspath(__file__))
    return os.path.dirname(script_dir) if os.path.basename(script_dir) == "scripts" else script_dir


def save_fig(fig: plt.Figure, png_dir: str, pdf_dir: str, basename: str) -> None:
    png_path = os.path.join(png_dir, f"{basename}.png")
    pdf_path = os.path.join(pdf_dir, f"{basename}.pdf")
    fig.savefig(png_path, dpi=300, bbox_inches="tight")
    fig.savefig(pdf_path, bbox_inches="tight")
    plt.close(fig)
    print(f"  ✅ Salvo: {os.path.relpath(png_path)} e {os.path.relpath(pdf_path)}")


def _plot_asymmetric_metric(
    df2: pd.DataFrame,
    df_comp: pd.DataFrame,
    png_dir: str,
    pdf_dir: str,
    metric_col: str,
    ylabel: str,
    title_metric: str,
    basename: str,
) -> None:
    gpu_name = df2["GPU"].iloc[0] if "GPU" in df2.columns else "GPU CUDA"

    # Ordena: Etapa 1 (8x8, 16x16, 32x32) + Etapa 2 (32x8, 8x32, 32x16)
    order = ["8x8", "16x16", "32x32", "32x8", "8x32", "32x16"]
    df_plot = df_comp.set_index("Block").loc[[b for b in order if b in df_comp["Block"].values]].reset_index()

    x = np.arange(len(df_plot))
    colors = []
    for _, row in df_plot.iterrows():
        if row["Etapa"] == "Etapa 1":
            colors.append("#7f8c8d")
        elif row["Block"] == "8x32":
            colors.append("#e67e22")
        else:
            colors.append("#1f77b4")

    fig, ax = plt.subplots(figsize=(9.2, 5.2), dpi=150)
    bars = ax.bar(x, df_plot[metric_col], width=0.55, color=colors, edgecolor="#333333", linewidth=0.7)

    for bar, (_, row) in zip(bars, df_plot.iterrows()):
        val = row[metric_col]
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            val + df_plot[metric_col].max() * 0.001,
            f"{val:.2f} ms\n({row['WarpPatch']})\nOcc: {row['TheoreticalOccupancy_%']:.1f}%",
            ha="center", va="bottom", fontsize=8.3, fontweight="bold"
        )

    labels = [
        f"{row['Block']}\n({int(row['ThreadsPerBlock'])} thr)\n[{row['Etapa']}]"
        for _, row in df_plot.iterrows()
    ]
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=9)
    ax.set_xlabel("Geometria do Bloco 2D (Threads/Bloco e Etapa)")
    ax.set_ylabel(ylabel)
    ax.set_title(
        f"Etapa 2 CUDA — Geometria Assimétrica vs. Referências Simétricas ({title_metric}, __constant__)\n"
        f"{gpu_name} (4096², MAX_ITER=1000)"
    )

    y_min = float(df_plot[metric_col].min())
    y_max = float(df_plot[metric_col].max())
    span = max(y_max - y_min, 5.0)
    ax.set_ylim(max(0.0, y_min - span * 0.55), y_max + span * 0.55)
    ax.grid(True, axis="y")

    from matplotlib.patches import Patch
    legend_handles = [
        Patch(facecolor="#7f8c8d", edgecolor="#333333", label="Etapa 1 (Simétricos)"),
        Patch(facecolor="#1f77b4", edgecolor="#333333", label="Etapa 2 (Warp Horizontal 32x1)"),
        Patch(facecolor="#e67e22", edgecolor="#333333", label="Etapa 2 (Warp Compacto 8x4)"),
    ]
    ax.legend(handles=legend_handles, loc="upper left", fontsize=8.8)

    fig.tight_layout()
    save_fig(fig, png_dir, pdf_dir, basename)


def plot_asymmetric_kernel(df2: pd.DataFrame, df_comp: pd.DataFrame, png_dir: str, pdf_dir: str) -> None:
    _plot_asymmetric_metric(
        df2,
        df_comp,
        png_dir,
        pdf_dir,
        metric_col="Kernel_Medio_ms",
        ylabel="Tempo Médio do Kernel (ms)",
        title_metric="Kernel Puro",
        basename="etapa2_geometria_assimetrica_kernel",
    )


def plot_asymmetric_total(df2: pd.DataFrame, df_comp: pd.DataFrame, png_dir: str, pdf_dir: str) -> None:
    _plot_asymmetric_metric(
        df2,
        df_comp,
        png_dir,
        pdf_dir,
        metric_col="TotalGPU_Medio_ms",
        ylabel="Tempo Total Médio da GPU (ms)",
        title_metric="Tempo Total GPU",
        basename="etapa2_geometria_assimetrica_total",
    )


def plot_coalescing_256(df2: pd.DataFrame, df_comp: pd.DataFrame, png_dir: str, pdf_dir: str) -> None:
    gpu_name = df2["GPU"].iloc[0] if "GPU" in df2.columns else "GPU CUDA"
    subset_order = ["32x8", "16x16", "8x32"]
    df_sub = df_comp.set_index("Block").loc[[b for b in subset_order if b in df_comp["Block"].values]].reset_index()

    x = np.arange(len(df_sub))
    colors = ["#1f77b4", "#7f8c8d", "#e67e22"]
    fig, ax = plt.subplots(figsize=(7.8, 5.0), dpi=150)
    bars = ax.bar(x, df_sub["Kernel_Medio_ms"], width=0.48, color=colors, edgecolor="#333333", linewidth=0.7)

    base_32x8 = float(df_sub[df_sub["Block"] == "32x8"]["Kernel_Medio_ms"].iloc[0])
    for bar, (_, row) in zip(bars, df_sub.iterrows()):
        val = row["Kernel_Medio_ms"]
        delta = val - base_32x8
        delta_txt = "Referência" if row["Block"] == "32x8" else f"{delta:+.2f} ms ({delta/base_32x8*100:+.2f}%)"
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            val + (df_sub["Kernel_Medio_ms"].max() - df_sub["Kernel_Medio_ms"].min()) * 0.04 + 0.3,
            f"{val:.2f} ms\n{delta_txt}",
            ha="center", va="bottom", fontsize=9, fontweight="bold"
        )

    labels = [
        f"{row['Block']}\nWarp {row['WarpPatch']}\n(256 thr | Occ {row['TheoreticalOccupancy_%']:.0f}%)"
        for _, row in df_sub.iterrows()
    ]
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=9)
    ax.set_ylabel("Tempo Médio do Kernel (ms)")
    ax.set_title(f"Impacto do Alinhamento de Warp (256 Threads/Bloco, 100% Ocupação)\n{gpu_name} (4096², __constant__)")

    y_min = float(df_sub["Kernel_Medio_ms"].min())
    y_max = float(df_sub["Kernel_Medio_ms"].max())
    span = max(y_max - y_min, 2.0)
    ax.set_ylim(max(0.0, y_min - span * 0.45), y_max + span * 0.45)
    ax.grid(True, axis="y")
    fig.tight_layout()
    save_fig(fig, png_dir, pdf_dir, "etapa2_coalescencia_32x8_vs_8x32")


def plot_total_gpu(df2: pd.DataFrame, png_dir: str, pdf_dir: str) -> None:
    gpu_name = df2["GPU"].iloc[0] if "GPU" in df2.columns else "GPU CUDA"
    x = np.arange(len(df2))
    labels = [
        f"{row['Block']}\n({int(row['ThreadsPerBlock'])} thr | Occ {row['TheoreticalOccupancy_%']:.1f}%)"
        for _, row in df2.iterrows()
    ]

    fig, ax = plt.subplots(figsize=(7.8, 5.0), dpi=150)
    width = 0.45
    ax.bar(x, df2["Kernel_Medio_ms"], width, color="#1f77b4", alpha=0.9, label="Kernel (__constant__)")
    ax.bar(
        x, df2["H2D_Medio_ms"] + df2["D2H_Medio_ms"], width,
        bottom=df2["Kernel_Medio_ms"],
        color="#7fb3d5", alpha=0.92, hatch="//", edgecolor="#1f77b4", label="Transferências H2D + D2H"
    )

    for idx, (_, row) in enumerate(df2.iterrows()):
        tot = row["TotalGPU_Medio_ms"]
        transf = row["H2D_Medio_ms"] + row["D2H_Medio_ms"]
        transf_pct = (transf / tot * 100.0) if tot > 0 else 0.0
        spd = row["Speedup_vs_Seq_TotalGPU"]
        ax.text(
            x[idx], tot + tot * 0.015,
            f"{tot:.2f} ms\n({spd:.2f}× vs Seq)\nH2D+D2H: {transf_pct:.2f}%",
            ha="center", va="bottom", fontsize=8.8, fontweight="bold", color="#1f77b4"
        )

    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=9)
    ax.set_xlabel("Geometria do Bloco 2D")
    ax.set_ylabel("Tempo Médio Aparado (ms)")
    ax.set_title(f"Etapa 2 CUDA — Tempo Total GPU (Kernel + H2D/D2H)\n{gpu_name} (4096², MAX_ITER=1000)")
    ax.set_ylim(0, df2["TotalGPU_Medio_ms"].max() * 1.40)
    ax.grid(True, axis="y")
    ax.legend(loc="upper left", fontsize=9)
    fig.tight_layout()
    save_fig(fig, png_dir, pdf_dir, "etapa2_tempo_total_gpu")


def main() -> None:
    root_dir = get_root_dir()
    summary2_csv = os.path.join(root_dir, "data", "etapa3", "resumo_etapa2_cuda.csv")
    comp2_csv = os.path.join(root_dir, "data", "etapa3", "comparativo_etapa2_geometrias.csv")

    if not os.path.isfile(summary2_csv) or not os.path.isfile(comp2_csv):
        print("❌ CSVs da Etapa 2 não encontrados. Execute scripts/run_etapa2_cuda.py primeiro.")
        sys.exit(1)

    png_dir = os.path.join(root_dir, "relatorios", "etapa3", "png")
    pdf_dir = os.path.join(root_dir, "relatorios", "etapa3", "pdf")
    os.makedirs(png_dir, exist_ok=True)
    os.makedirs(pdf_dir, exist_ok=True)

    df2 = pd.read_csv(summary2_csv)
    df_comp = pd.read_csv(comp2_csv)

    print("\n📊 Gerando gráficos da Etapa 2 CUDA...")
    plot_asymmetric_kernel(df2, df_comp, png_dir, pdf_dir)
    plot_asymmetric_total(df2, df_comp, png_dir, pdf_dir)
    plot_coalescing_256(df2, df_comp, png_dir, pdf_dir)
    plot_total_gpu(df2, png_dir, pdf_dir)
    print("✅ Gráficos da Etapa 2 gerados com sucesso!\n")


if __name__ == "__main__":
    main()
