#!/usr/bin/env python3
"""
Geração de Gráficos — Etapa 3A CUDA (Divergência Crítica + FBC por Bloco)
==============================================================================
Gera gráficos individuais em PNG (300 DPI) e PDF vetorial em relatorios/etapa3/{png,pdf}/:

  1. etapa3a_mapa_calor_fbc_blocos.{png,pdf}
     Mapa de calor 2D (em milhões de ciclos clock64()) da carga de cada bloco
     no Vale dos Cavalos-Marinhos (4096², MAX_ITER=5000), evidenciando o
     desbalanceamento espacial que origina o FBC_bloco.

  2. etapa3a_distribuicao_ciclos_blocos.{png,pdf}
     Histograma da distribuição de duração dos blocos (em milhões de ciclos),
     destacando T_min, Mediana (p50), p95, T_max e o FBC_bloco resultante.

  3. etapa3a_comparativo_paradigmas_zoom.{png,pdf}
     Comparativo na mesma máquina no Vale dos Cavalos-Marinhos (4096², MAX_ITER=5000):
     Sequencial CPU vs OpenMP 8T vs MPI 8P vs CUDA Estático 2D (8x32 e 8x8).
"""

import os
import sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm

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


def plot_heatmap(data_dir: str, df_sum: pd.DataFrame, png_dir: str, pdf_dir: str) -> None:
    row = df_sum[df_sum["Block"] == "8x32"].iloc[0]
    blocks_csv = os.path.join(data_dir, "etapa3a_blocos_8x32.csv")
    df_b = pd.read_csv(blocks_csv)

    gx = int(df_b["bx"].max()) + 1
    gy = int(df_b["by"].max()) + 1
    grid = np.zeros((gy, gx), dtype=np.float64)
    grid[df_b["by"].to_numpy(), df_b["bx"].to_numpy()] = df_b["cycles"].to_numpy() / 1e6

    fig, ax = plt.subplots(figsize=(8.4, 6.8), dpi=150)
    vmin = max(float(grid.min()), 1e-3)
    vmax = float(grid.max())
    im = ax.imshow(
        grid,
        origin="upper",
        cmap="inferno",
        norm=LogNorm(vmin=vmin, vmax=vmax),
        aspect="auto",
    )
    cbar = fig.colorbar(im, ax=ax, pad=0.02)
    cbar.set_label("Duração do Bloco (milhões de ciclos clock64 — escala log)", fontsize=9.5)

    ax.set_title(
        f"Etapa 3A — Mapa Espacial de Carga por Bloco (8×32, {gx}×{gy} blocos)\n"
        f"Vale dos Cavalos-Marinhos (4096², MAX_ITER=5000) | FBC_bloco = {row['FBC_bloco']:.4f} ({row['FBC_bloco_%']:.2f}%)"
    )
    ax.set_xlabel("Índice do Bloco em X (blockIdx.x)")
    ax.set_ylabel("Índice do Bloco em Y (blockIdx.y)")
    fig.tight_layout()
    save_fig(fig, png_dir, pdf_dir, "etapa3a_mapa_calor_fbc_blocos")


def plot_histogram(data_dir: str, df_sum: pd.DataFrame, png_dir: str, pdf_dir: str) -> None:
    row = df_sum[df_sum["Block"] == "8x32"].iloc[0]
    df_b = pd.read_csv(os.path.join(data_dir, "etapa3a_blocos_8x32.csv"))
    cycles_m = df_b["cycles"].to_numpy() / 1e6

    fig, ax = plt.subplots(figsize=(8.6, 5.2), dpi=150)
    ax.hist(cycles_m, bins=60, color="#1f77b4", alpha=0.82, edgecolor="#222222", linewidth=0.4)

    tmin = float(row["T_min_bloco_ciclos"]) / 1e6
    p50 = float(row["P50_bloco_ciclos"]) / 1e6
    p95 = float(row["P95_bloco_ciclos"]) / 1e6
    tmax = float(row["T_max_bloco_ciclos"]) / 1e6

    ax.axvline(tmin, color="#2ecc71", linestyle="--", linewidth=1.8, label=f"T_min = {tmin:.2f} M ciclos")
    ax.axvline(p50, color="#f39c12", linestyle="-.", linewidth=1.8, label=f"Mediana (p50) = {p50:.2f} M ciclos")
    ax.axvline(p95, color="#9b59b6", linestyle=":", linewidth=2.0, label=f"p95 = {p95:.2f} M ciclos")
    ax.axvline(tmax, color="#d62728", linestyle="-", linewidth=2.0, label=f"T_max = {tmax:.2f} M ciclos")

    ax.set_yscale("log")
    ax.set_xlabel("Duração do Bloco (milhões de ciclos clock64)")
    ax.set_ylabel("Quantidade de Blocos (escala log)")
    ax.set_title(
        f"Etapa 3A — Distribuição de Carga dos {int(row['TotalBlocks']):,} Blocos (8×32)\n"
        f"FBC_bloco = (T_max − T_min) / T_max = {row['FBC_bloco']:.4f} ({row['FBC_bloco_%']:.2f}%)"
    )
    ax.grid(True, which="both", alpha=0.3)
    ax.legend(loc="upper right", fontsize=8.8)
    fig.tight_layout()
    save_fig(fig, png_dir, pdf_dir, "etapa3a_distribuicao_ciclos_blocos")


def plot_paradigms_zoom(df_sum: pd.DataFrame, baseline_csv: str, png_dir: str, pdf_dir: str) -> None:
    if not os.path.isfile(baseline_csv):
        return
    df_b = pd.read_csv(baseline_csv)
    df_z = df_b[(df_b["ScenarioKey"] == "zoom") & (df_b["WIDTH"] == 4096)]
    if df_z.empty:
        return

    t_seq = float(df_z[df_z["Paradigm"] == "seq"]["TempoMedio_s"].iloc[0])
    t_omp = float(df_z[df_z["Paradigm"] == "openmp"]["TempoMedio_s"].iloc[0])
    t_mpi = float(df_z[df_z["Paradigm"] == "mpi"]["TempoMedio_s"].iloc[0])

    r_8x32 = df_sum[df_sum["Block"] == "8x32"].iloc[0]
    r_8x8 = df_sum[df_sum["Block"] == "8x8"].iloc[0]

    entries = [
        ("Sequencial\n(ponto_a_ponto_v2, 1T)", t_seq, "#7f8c8d"),
        ("OpenMP Collapse\n(guided:1024, 8T)", t_omp, "#2ecc71"),
        ("MPI Cíclico\n(mpi_estatico, 8P)", t_mpi, "#e67e22"),
        (f"CUDA Estático 2D\n(__constant__, 8×32 | FBC={r_8x32['FBC_bloco']:.3f})", float(r_8x32["TotalGPU_Medio_ms"]) / 1000.0, "#1f77b4"),
        (f"CUDA Estático 2D\n(__constant__, 8×8 | FBC={r_8x8['FBC_bloco']:.3f})", float(r_8x8["TotalGPU_Medio_ms"]) / 1000.0, "#5d6d7e"),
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
            va="center", ha="left", fontsize=9.5, fontweight="bold"
        )

    ax.set_yticks(y_pos)
    ax.set_yticklabels(labels)
    ax.set_xlabel("Tempo Médio Aparado (segundos) — Menor é Melhor")
    ax.set_title("Etapa 3A — Comparativo de Paradigmas no Vale dos Cavalos-Marinhos (4096², MAX_ITER=5000)")
    ax.set_xlim(0, max(times) * 1.26)
    ax.grid(True, axis="x")
    fig.tight_layout()
    save_fig(fig, png_dir, pdf_dir, "etapa3a_comparativo_paradigmas_zoom")


def main() -> None:
    root_dir = get_root_dir()
    data_dir = os.path.join(root_dir, "data", "etapa3")
    summary_csv = os.path.join(data_dir, "resumo_etapa3a_cuda.csv")
    baseline_csv = os.path.join(data_dir, "resumo_baseline_etapa3.csv")

    if not os.path.isfile(summary_csv):
        print("❌ CSV da Etapa 3A não encontrado. Execute scripts/run_etapa3a_cuda.py primeiro.")
        sys.exit(1)

    png_dir = os.path.join(root_dir, "relatorios", "etapa3", "png")
    pdf_dir = os.path.join(root_dir, "relatorios", "etapa3", "pdf")
    os.makedirs(png_dir, exist_ok=True)
    os.makedirs(pdf_dir, exist_ok=True)

    df_sum = pd.read_csv(summary_csv)
    print("\n📊 Gerando gráficos da Etapa 3A CUDA...")
    plot_heatmap(data_dir, df_sum, png_dir, pdf_dir)
    plot_histogram(data_dir, df_sum, png_dir, pdf_dir)
    plot_paradigms_zoom(df_sum, baseline_csv, png_dir, pdf_dir)
    print("✅ Gráficos da Etapa 3A gerados com sucesso!\n")


if __name__ == "__main__":
    main()
