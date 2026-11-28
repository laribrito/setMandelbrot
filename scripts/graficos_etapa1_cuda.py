#!/usr/bin/env python3
"""
Geração de Gráficos — Etapa 1 CUDA (Memória + Tendência Simétrica)
==============================================================================
Lê os CSVs consolidados em data/etapa3/ e exporta gráficos em alta resolução
(PNG 300 DPI e PDF vetorial) em relatorios/etapa3/{png,pdf}/:

  1. etapa1_curva_tendencia_memoria_blocos.{png,pdf}
     Curva de tendência (8x8 -> 16x16 -> 32x32 | 64 -> 256 -> 1024 threads)
     comparando Kernel Global vs. Kernel __constant__ (Kernel puro e Total GPU).

  2. etapa1_comparativo_paradigmas_4096.{png,pdf}
     Comparativo de desempenho na mesma máquina (4096², Visão Completa):
     Sequencial CPU vs OpenMP 8T vs MPI 8P vs CUDA Global vs CUDA __constant__.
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


def plot_trend_memory_blocks(df: pd.DataFrame, png_dir: str, pdf_dir: str) -> None:
    df_global = df[df["Code"] == "cuda_global"].sort_values("ThreadsPerBlock")
    df_const = df[df["Code"] == "cuda_constant"].sort_values("ThreadsPerBlock")

    x = np.arange(len(df_global))
    labels = [
        f"{row['Block']}\n({int(row['ThreadsPerBlock'])} threads)"
        for _, row in df_global.iterrows()
    ]

    fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.2), dpi=150)
    gpu_name = df["GPU"].iloc[0] if "GPU" in df.columns else "GPU CUDA"
    fig.suptitle(
        f"Etapa 1 CUDA — Memória Global vs. __constant__ na Curva Simétrica (4096², MAX_ITER=1000)\n{gpu_name}",
        fontsize=12.5,
        fontweight="bold",
        y=1.03,
    )

    color_global = "#1f77b4"
    color_const = "#d62728"

    # Painel 1: Tempo de Kernel Puro (ms) com escala Y justa na curva
    ax1 = axes[0]
    ax1.errorbar(
        x, df_global["Kernel_Medio_ms"], yerr=df_global["Kernel_Std_ms"],
        marker="o", markersize=9, linewidth=2.4, capsize=5,
        color=color_global, label="Kernel Global (cudaMalloc)", zorder=3
    )
    ax1.errorbar(
        x, df_const["Kernel_Medio_ms"], yerr=df_const["Kernel_Std_ms"],
        marker="^", markersize=7, linewidth=2.0, linestyle="--", capsize=4,
        color=color_const, label="Kernel __constant__ (cudaMemcpyToSymbol)", zorder=4
    )

    for idx, (_, rg) in enumerate(df_global.iterrows()):
        rc = df_const.iloc[idx]
        occ = rg["TheoreticalOccupancy_%"]
        y_top = max(rg["Kernel_Medio_ms"], rc["Kernel_Medio_ms"])
        ax1.annotate(
            f"G: {rg['Kernel_Medio_ms']:.2f} ms\nC: {rc['Kernel_Medio_ms']:.2f} ms\nOcc: {occ:.1f}%",
            xy=(idx, y_top),
            xytext=(0, 12),
            textcoords="offset points",
            ha="center",
            fontsize=8.2,
            bbox=dict(boxstyle="round,pad=0.3", fc="#f8f9fa", ec="#bbbbbb", alpha=0.94),
        )

    ax1.set_title("Curva de Tendência — Kernel Puro (ms)")
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels)
    ax1.set_xlabel("Geometria do Bloco 2D (Threads por Bloco)")
    ax1.set_ylabel("Tempo Médio Aparado (ms)")
    y_min = float(df["Kernel_Medio_ms"].min())
    y_max = float(df["Kernel_Medio_ms"].max())
    span = max(y_max - y_min, 1.0)
    ax1.set_ylim(max(0.0, y_min - span * 0.30), y_max + span * 0.55)
    ax1.grid(True)
    ax1.legend(loc="lower right", fontsize=8.5)

    # Painel 2: Diferença direta entre as curvas (Global - __constant__) em ms
    ax_diff = axes[1]
    deltas = df_global["Kernel_Medio_ms"].to_numpy() - df_const["Kernel_Medio_ms"].to_numpy()
    delta_errs = np.sqrt(
        df_global["Kernel_Std_ms"].to_numpy() ** 2 + df_const["Kernel_Std_ms"].to_numpy() ** 2
    )
    bar_colors = [color_global if d >= 0 else color_const for d in deltas]
    ax_diff.axhline(0.0, color="#333333", linewidth=1.1, linestyle="-")
    bars_d = ax_diff.bar(
        x, deltas, yerr=delta_errs, capsize=5, width=0.45,
        color=bar_colors, alpha=0.85, edgecolor="#333333", linewidth=0.7
    )
    for idx, (d_val, d_err) in enumerate(zip(deltas, delta_errs)):
        pct = (d_val / df_global.iloc[idx]["Kernel_Medio_ms"]) * 100.0
        y_txt = d_val + d_err + max(np.max(np.abs(deltas) + delta_errs), 0.02) * 0.06
        ax_diff.text(
            x[idx], y_txt,
            f"{d_val:+.4f} ms\n({pct:+.3f}%)",
            ha="center", va="bottom", fontsize=8.3, fontweight="bold"
        )
    ax_diff.set_title("Separação entre Curvas (Global − __constant__)")
    ax_diff.set_xticks(x)
    ax_diff.set_xticklabels(labels)
    ax_diff.set_xlabel("Geometria do Bloco 2D (Threads por Bloco)")
    ax_diff.set_ylabel("Diferença de Tempo (ms)\n(> 0: __constant__ mais rápido)")
    max_abs = max(float(np.max(np.abs(deltas) + delta_errs)), 0.02)
    min_neg = float(np.min(deltas - delta_errs))
    ax_diff.set_ylim(min(-0.015, min_neg * 1.35), max_abs * 1.45)
    ax_diff.grid(True, axis="y")

    # Painel 3: Tempo Total GPU (H2D + Kernel + D2H) + Composição de Transferência
    ax2 = axes[2]
    width = 0.34
    b1 = ax2.bar(
        x - width / 2, df_global["Kernel_Medio_ms"], width,
        color=color_global, alpha=0.88, label="Global — Kernel"
    )
    ax2.bar(
        x - width / 2, df_global["H2D_Medio_ms"] + df_global["D2H_Medio_ms"], width,
        bottom=df_global["Kernel_Medio_ms"],
        color="#7fb3d5", alpha=0.9, hatch="//", edgecolor="#1f77b4", label="Global — H2D+D2H"
    )

    b2 = ax2.bar(
        x + width / 2, df_const["Kernel_Medio_ms"], width,
        color=color_const, alpha=0.88, label="Constant — Kernel"
    )
    ax2.bar(
        x + width / 2, df_const["H2D_Medio_ms"] + df_const["D2H_Medio_ms"], width,
        bottom=df_const["Kernel_Medio_ms"],
        color="#f5b7b1", alpha=0.9, hatch="//", edgecolor="#d62728", label="Constant — H2D+D2H"
    )

    for idx in range(len(x)):
        tg = df_global.iloc[idx]["TotalGPU_Medio_ms"]
        tc = df_const.iloc[idx]["TotalGPU_Medio_ms"]
        pg = (df_global.iloc[idx]["H2D_Medio_ms"] + df_global.iloc[idx]["D2H_Medio_ms"]) / tg * 100.0
        pc = (df_const.iloc[idx]["H2D_Medio_ms"] + df_const.iloc[idx]["D2H_Medio_ms"]) / tc * 100.0
        ax2.text(x[idx] - width / 2, tg + tg * 0.015, f"{tg:.1f}\n({pg:.2f}%)", ha="center", va="bottom", fontsize=7.8, fontweight="bold", color=color_global)
        ax2.text(x[idx] + width / 2, tc + tc * 0.015, f"{tc:.1f}\n({pc:.2f}%)", ha="center", va="bottom", fontsize=7.8, fontweight="bold", color=color_const)

    ax2.set_title("Tempo Total GPU (Kernel + Transferências H2D/D2H)")
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels)
    ax2.set_xlabel("Geometria do Bloco 2D (Threads por Bloco)")
    ax2.set_ylabel("Tempo Médio Aparado (ms)")
    ax2.set_ylim(0, df["TotalGPU_Medio_ms"].max() * 1.32)
    ax2.grid(True, axis="y")
    ax2.legend(loc="upper left", fontsize=8.5, ncol=2)

    fig.tight_layout()
    save_fig(fig, png_dir, pdf_dir, "etapa1_curva_tendencia_memoria_blocos")


def plot_individual_panels(df: pd.DataFrame, png_dir: str, pdf_dir: str) -> None:
    df_global = df[df["Code"] == "cuda_global"].sort_values("ThreadsPerBlock")
    df_const = df[df["Code"] == "cuda_constant"].sort_values("ThreadsPerBlock")

    x = np.arange(len(df_global))
    labels = [
        f"{row['Block']}\n({int(row['ThreadsPerBlock'])} threads)"
        for _, row in df_global.iterrows()
    ]
    gpu_name = df["GPU"].iloc[0] if "GPU" in df.columns else "GPU CUDA"
    color_global = "#1f77b4"
    color_const = "#d62728"

    # 1. Curva de Tendência — Kernel Puro (ms)
    fig1, ax1 = plt.subplots(figsize=(8.0, 5.2), dpi=150)
    ax1.errorbar(
        x, df_global["Kernel_Medio_ms"], yerr=df_global["Kernel_Std_ms"],
        marker="o", markersize=9, linewidth=2.4, capsize=5,
        color=color_global, label="Kernel Global (cudaMalloc)", zorder=3
    )
    ax1.errorbar(
        x, df_const["Kernel_Medio_ms"], yerr=df_const["Kernel_Std_ms"],
        marker="^", markersize=7, linewidth=2.0, linestyle="--", capsize=4,
        color=color_const, label="Kernel __constant__ (cudaMemcpyToSymbol)", zorder=4
    )
    for idx, (_, rg) in enumerate(df_global.iterrows()):
        rc = df_const.iloc[idx]
        occ = rg["TheoreticalOccupancy_%"]
        y_top = max(rg["Kernel_Medio_ms"], rc["Kernel_Medio_ms"])
        ax1.annotate(
            f"G: {rg['Kernel_Medio_ms']:.2f} ms\nC: {rc['Kernel_Medio_ms']:.2f} ms\nOcc: {occ:.1f}%",
            xy=(idx, y_top),
            xytext=(0, 12),
            textcoords="offset points",
            ha="center",
            fontsize=8.5,
            bbox=dict(boxstyle="round,pad=0.3", fc="#f8f9fa", ec="#bbbbbb", alpha=0.94),
        )
    ax1.set_title(f"Curva de Tendência — Kernel Puro (ms)\n{gpu_name} (4096², MAX_ITER=1000)")
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels)
    ax1.set_xlim(-0.45, len(x) - 0.55)
    ax1.set_xlabel("Geometria do Bloco 2D (Threads por Bloco)")
    ax1.set_ylabel("Tempo Médio Aparado (ms)")
    y_min = float(df["Kernel_Medio_ms"].min())
    y_max = float(df["Kernel_Medio_ms"].max())
    span = max(y_max - y_min, 1.0)
    ax1.set_ylim(max(0.0, y_min - span * 0.30), y_max + span * 0.55)
    ax1.grid(True)
    ax1.legend(loc="lower right", fontsize=9)
    fig1.tight_layout()
    save_fig(fig1, png_dir, pdf_dir, "etapa1_curva_tendencia_kernel_puro")

    # 2. Separação entre Curvas (Global - __constant__)
    fig2, ax_diff = plt.subplots(figsize=(8.0, 5.2), dpi=150)
    deltas = df_global["Kernel_Medio_ms"].to_numpy() - df_const["Kernel_Medio_ms"].to_numpy()
    delta_errs = np.sqrt(
        df_global["Kernel_Std_ms"].to_numpy() ** 2 + df_const["Kernel_Std_ms"].to_numpy() ** 2
    )
    bar_colors = [color_global if d >= 0 else color_const for d in deltas]
    ax_diff.axhline(0.0, color="#333333", linewidth=1.1, linestyle="-")
    ax_diff.bar(
        x, deltas, yerr=delta_errs, capsize=5, width=0.45,
        color=bar_colors, alpha=0.85, edgecolor="#333333", linewidth=0.7
    )
    for idx, (d_val, d_err) in enumerate(zip(deltas, delta_errs)):
        pct = (d_val / df_global.iloc[idx]["Kernel_Medio_ms"]) * 100.0
        y_txt = d_val + d_err + max(np.max(np.abs(deltas) + delta_errs), 0.02) * 0.06
        ax_diff.text(
            x[idx], y_txt,
            f"{d_val:+.4f} ms\n({pct:+.3f}%)",
            ha="center", va="bottom", fontsize=8.8, fontweight="bold"
        )
    ax_diff.set_title(f"Separação entre Curvas (Global − __constant__)\n{gpu_name} (4096², MAX_ITER=1000)")
    ax_diff.set_xticks(x)
    ax_diff.set_xticklabels(labels)
    ax_diff.set_xlabel("Geometria do Bloco 2D (Threads por Bloco)")
    ax_diff.set_ylabel("Diferença de Tempo (ms)\n(> 0: __constant__ mais rápido)")
    max_abs = max(float(np.max(np.abs(deltas) + delta_errs)), 0.02)
    min_neg = float(np.min(deltas - delta_errs))
    ax_diff.set_ylim(min(-0.015, min_neg * 1.35), max_abs * 1.45)
    ax_diff.grid(True, axis="y")
    fig2.tight_layout()
    save_fig(fig2, png_dir, pdf_dir, "etapa1_separacao_global_vs_constant")

    # 3. Tempo Total GPU (Kernel + Transferências H2D/D2H)
    fig3, ax2 = plt.subplots(figsize=(8.0, 5.2), dpi=150)
    width = 0.34
    ax2.bar(
        x - width / 2, df_global["Kernel_Medio_ms"], width,
        color=color_global, alpha=0.88, label="Global — Kernel"
    )
    ax2.bar(
        x - width / 2, df_global["H2D_Medio_ms"] + df_global["D2H_Medio_ms"], width,
        bottom=df_global["Kernel_Medio_ms"],
        color="#7fb3d5", alpha=0.9, hatch="//", edgecolor="#1f77b4", label="Global — H2D+D2H"
    )
    ax2.bar(
        x + width / 2, df_const["Kernel_Medio_ms"], width,
        color=color_const, alpha=0.88, label="Constant — Kernel"
    )
    ax2.bar(
        x + width / 2, df_const["H2D_Medio_ms"] + df_const["D2H_Medio_ms"], width,
        bottom=df_const["Kernel_Medio_ms"],
        color="#f5b7b1", alpha=0.9, hatch="//", edgecolor="#d62728", label="Constant — H2D+D2H"
    )
    for idx in range(len(x)):
        tg = df_global.iloc[idx]["TotalGPU_Medio_ms"]
        tc = df_const.iloc[idx]["TotalGPU_Medio_ms"]
        pg = (df_global.iloc[idx]["H2D_Medio_ms"] + df_global.iloc[idx]["D2H_Medio_ms"]) / tg * 100.0
        pc = (df_const.iloc[idx]["H2D_Medio_ms"] + df_const.iloc[idx]["D2H_Medio_ms"]) / tc * 100.0
        ax2.text(x[idx] - width / 2, tg + tg * 0.015, f"{tg:.1f}\n({pg:.2f}%)", ha="center", va="bottom", fontsize=8.2, fontweight="bold", color=color_global)
        ax2.text(x[idx] + width / 2, tc + tc * 0.015, f"{tc:.1f}\n({pc:.2f}%)", ha="center", va="bottom", fontsize=8.2, fontweight="bold", color=color_const)
    ax2.set_title(f"Tempo Total GPU (Kernel + Transferências H2D/D2H)\n{gpu_name} (4096², MAX_ITER=1000)")
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels)
    ax2.set_xlabel("Geometria do Bloco 2D (Threads por Bloco)")
    ax2.set_ylabel("Tempo Médio Aparado (ms)")
    ax2.set_ylim(0, df["TotalGPU_Medio_ms"].max() * 1.32)
    ax2.grid(True, axis="y")
    ax2.legend(loc="upper left", fontsize=8.8, ncol=2)
    fig3.tight_layout()
    save_fig(fig3, png_dir, pdf_dir, "etapa1_tempo_total_gpu")


def plot_paradigm_comparison(df_cuda: pd.DataFrame, baseline_csv: str, png_dir: str, pdf_dir: str) -> None:
    if not os.path.isfile(baseline_csv):
        return
    df_base = pd.read_csv(baseline_csv)
    df_b = df_base[(df_base["ScenarioKey"] == "full") & (df_base["WIDTH"] == 4096)]
    if df_b.empty:
        return

    t_seq = float(df_b[df_b["Paradigm"] == "seq"]["TempoMedio_s"].iloc[0])
    t_omp = float(df_b[df_b["Paradigm"] == "openmp"]["TempoMedio_s"].iloc[0])
    t_mpi = float(df_b[df_b["Paradigm"] == "mpi"]["TempoMedio_s"].iloc[0])

    best_g = df_cuda[df_cuda["Code"] == "cuda_global"].sort_values("TotalGPU_Medio_s").iloc[0]
    best_c = df_cuda[df_cuda["Code"] == "cuda_constant"].sort_values("TotalGPU_Medio_s").iloc[0]

    entries = [
        ("Sequencial\n(ponto_a_ponto_v2, 1T)", t_seq, "#7f8c8d"),
        ("MPI Cíclico\n(mpi_estatico, 8P)", t_mpi, "#e67e22"),
        ("OpenMP Collapse\n(dynamic:1024, 8T)", t_omp, "#2ecc71"),
        (f"CUDA Global\n(bloco {best_g['Block']}, H2D+K+D2H)", float(best_g["TotalGPU_Medio_s"]), "#1f77b4"),
        (f"CUDA __constant__\n(bloco {best_c['Block']}, H2D+K+D2H)", float(best_c["TotalGPU_Medio_s"]), "#d62728"),
    ]

    labels = [e[0] for e in entries]
    times = [e[1] for e in entries]
    colors = [e[2] for e in entries]
    speedups = [t_seq / t for t in times]

    fig, ax = plt.subplots(figsize=(10.5, 5.0), dpi=150)
    y_pos = np.arange(len(entries))
    bars = ax.barh(y_pos, times, color=colors, edgecolor="#333333", linewidth=0.7, height=0.58)
    ax.invert_yaxis()

    for bar, t_val, spd in zip(bars, times, speedups):
        ax.text(
            t_val + max(times) * 0.015,
            bar.get_y() + bar.get_height() / 2,
            f"{t_val:.4f} s  ({spd:.2f}×)",
            va="center",
            ha="left",
            fontsize=9.5,
            fontweight="bold",
        )

    ax.set_yticks(y_pos)
    ax.set_yticklabels(labels)
    ax.set_xlabel("Tempo Médio Aparado (segundos) — Menor é Melhor")
    ax.set_title("Comparativo de Paradigmas na Mesma Máquina — 4096² Visão Completa (MAX_ITER=1000)")
    ax.set_xlim(0, max(times) * 1.24)
    ax.grid(True, axis="x")

    fig.tight_layout()
    save_fig(fig, png_dir, pdf_dir, "etapa1_comparativo_paradigmas_4096")


def main() -> None:
    root_dir = get_root_dir()
    summary_csv = os.path.join(root_dir, "data", "etapa3", "resumo_etapa1_cuda.csv")
    baseline_csv = os.path.join(root_dir, "data", "etapa3", "resumo_baseline_etapa3.csv")

    if not os.path.isfile(summary_csv):
        print(f"❌ Arquivo não encontrado: {summary_csv}. Execute scripts/run_etapa1_cuda.py primeiro.")
        sys.exit(1)

    png_dir = os.path.join(root_dir, "relatorios", "etapa3", "png")
    pdf_dir = os.path.join(root_dir, "relatorios", "etapa3", "pdf")
    os.makedirs(png_dir, exist_ok=True)
    os.makedirs(pdf_dir, exist_ok=True)

    df = pd.read_csv(summary_csv)
    print("\n📊 Gerando gráficos da Etapa 1 CUDA...")
    plot_trend_memory_blocks(df, png_dir, pdf_dir)
    plot_individual_panels(df, png_dir, pdf_dir)
    plot_paradigm_comparison(df, baseline_csv, png_dir, pdf_dir)
    print("✅ Gráficos gerados com sucesso!\n")


if __name__ == "__main__":
    main()
