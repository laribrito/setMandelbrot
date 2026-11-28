#!/usr/bin/env python3
"""
Comparativo Aprofundado: Bloco 8x8 (64 thr, Occ 66.7%) vs. 8x32 (256 thr, Occ 100%)
==============================================================================
Ambos compartilham o formato de warp 8x4, mas diferem em ocupação teórica
(66.7% vs 100.0%) e granularidade de bloco (2 warps/bloco vs 8 warps/bloco).

Executa cuda_constant em 4 cenários:
  - 4096² Visão Completa (MAX_ITER=1000)
  - 8192² Visão Completa (MAX_ITER=1000)
  - 4096² Zoom Seahorse  (MAX_ITER=5000)
  - 8192² Zoom Seahorse  (MAX_ITER=5000)

Exporta CSVs em data/etapa3/ e gera 3 gráficos individuais (PNG + PDF):
  1. comp_8x8_vs_8x32_separacao.{png,pdf}
  2. comp_8x8_vs_8x32_kernel_cenarios.{png,pdf}
  3. comp_8x8_vs_8x32_total_gpu.{png,pdf}
"""

import argparse
import csv
import os
import platform
import statistics
import subprocess
import sys
from typing import Dict, List, Optional, Tuple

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

CASES = [
    ("full_4k", "4096²\nVisão Completa", 4096, 1000, -2.0, 1.0, -1.5, 1.5),
    ("full_8k", "8192²\nVisão Completa", 8192, 1000, -2.0, 1.0, -1.5, 1.5),
    ("zoom_4k", "4096²\nZoom Seahorse", 4096, 5000, -0.745144, -0.742144, 0.130326, 0.133326),
    ("zoom_8k", "8192²\nZoom Seahorse", 8192, 5000, -0.745144, -0.742144, 0.130326, 0.133326),
]

BLOCKS = [(8, 8), (8, 32)]


def get_root_dir() -> str:
    script_dir = os.path.dirname(os.path.abspath(__file__))
    return os.path.dirname(script_dir) if os.path.basename(script_dir) == "scripts" else script_dir


def get_gpu_name() -> str:
    try:
        res = subprocess.run(
            ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"],
            stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True, timeout=5
        )
        if res.returncode == 0 and res.stdout.strip():
            return res.stdout.strip().splitlines()[0].strip()
    except Exception:
        pass
    return "NVIDIA GeForce RTX 3050 6GB Laptop GPU"


def parse_cuda_metrics(stdout: str) -> Optional[Dict[str, str]]:
    for line in stdout.splitlines():
        if line.startswith("CUDA_METRICS "):
            return {k: v for tok in line.split()[1:] if "=" in tok for k, v in [tok.split("=", 1)]}
    return None


def trimmed_stats(vals: List[float]) -> Tuple[float, float, float]:
    s = sorted(vals)
    used = s[1:-1] if len(s) >= 5 else s
    m = statistics.mean(used)
    sd = statistics.stdev(used) if len(used) > 1 else 0.0
    cv = (sd / m * 100.0) if m > 0 else 0.0
    return m, sd, cv


def save_fig(fig: plt.Figure, png_dir: str, pdf_dir: str, basename: str) -> None:
    png_path = os.path.join(png_dir, f"{basename}.png")
    pdf_path = os.path.join(pdf_dir, f"{basename}.pdf")
    fig.savefig(png_path, dpi=300, bbox_inches="tight")
    fig.savefig(pdf_path, bbox_inches="tight")
    plt.close(fig)
    print(f"  ✅ Salvo: {os.path.relpath(png_path)} e {os.path.relpath(pdf_path)}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--reps", type=int, default=5)
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--plot-only", action="store_true")
    args = parser.parse_args()

    root_dir = get_root_dir()
    data_dir = os.path.join(root_dir, "data", "etapa3")
    png_dir = os.path.join(root_dir, "relatorios", "etapa3", "png")
    pdf_dir = os.path.join(root_dir, "relatorios", "etapa3", "pdf")
    os.makedirs(data_dir, exist_ok=True)
    os.makedirs(png_dir, exist_ok=True)
    os.makedirs(pdf_dir, exist_ok=True)

    raw_csv = os.path.join(data_dir, "comparativo_8x8_vs_8x32_raw.csv")
    sum_csv = os.path.join(data_dir, "resumo_8x8_vs_8x32.csv")
    gpu_name = get_gpu_name()
    bin_path = os.path.join(root_dir, "cuda_constant")

    if not args.plot_only:
        raw_rows = []
        sum_rows = []
        print("=" * 84)
        print("  COMPARATIVO PROFUNDO: 8x8 (Occ 66.7%) vs 8x32 (Occ 100.0%) — cuda_constant")
        print("=" * 84)

        for case_key, case_label, size, max_iter, rmin, rmax, imin, imax in CASES:
            for bx, by in BLOCKS:
                bstr = f"{bx}x{by}"
                k_vals, g_vals, t_vals = [], [], []
                occ = 0.0
                print(f"\n▶ {case_key:<8} ({size}x{size}, MAX_ITER={max_iter}) | Bloco {bstr}")
                for rep in range(1, args.reps + 1):
                    cmd = [
                        bin_path,
                        "--width", str(size), "--height", str(size), "--max-iter", str(max_iter),
                        "--re-min", str(rmin), "--re-max", str(rmax),
                        "--im-min", str(imin), "--im-max", str(imax),
                        "--block-x", str(bx), "--block-y", str(by),
                        "--warmup", str(args.warmup), "--save-image", "0", "--no-csv",
                    ]
                    res = subprocess.run(cmd, cwd=root_dir, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
                    if res.returncode != 0:
                        print(f"❌ Erro: {res.stderr[:200]}")
                        sys.exit(1)
                    m = parse_cuda_metrics(res.stdout)
                    kms = float(m["kernel_ms"])
                    gms = float(m["total_gpu_ms"])
                    tms = float(m["h2d_ms"]) + float(m["d2h_ms"])
                    occ = float(m["occupancy_pct"])
                    k_vals.append(kms)
                    g_vals.append(gms)
                    t_vals.append(tms)
                    raw_rows.append({
                        "CaseKey": case_key, "CaseLabel": case_label.replace("\n", " "),
                        "WIDTH": size, "MAX_ITER": max_iter, "Block": bstr,
                        "ThreadsPerBlock": bx * by, "Rep": rep,
                        "Kernel_ms": kms, "Transf_ms": tms, "TotalGPU_ms": gms,
                        "Occupancy_%": occ,
                    })
                    print(f"   Rep {rep}/{args.reps}: Kernel={kms:.3f} ms | Transf={tms:.3f} ms | Total={gms:.3f} ms")

                km, ksd, kcv = trimmed_stats(k_vals)
                gm, gsd, gcv = trimmed_stats(g_vals)
                tm, _, _ = trimmed_stats(t_vals)
                sum_rows.append({
                    "CaseKey": case_key,
                    "CaseLabel": case_label.replace("\n", " "),
                    "WIDTH": size,
                    "MAX_ITER": max_iter,
                    "Block": bstr,
                    "ThreadsPerBlock": bx * by,
                    "Occupancy_%": occ,
                    "Kernel_Medio_ms": round(km, 4),
                    "Kernel_Std_ms": round(ksd, 4),
                    "Kernel_CV_%": round(kcv, 4),
                    "Transf_Medio_ms": round(tm, 4),
                    "TotalGPU_Medio_ms": round(gm, 4),
                    "TotalGPU_Std_ms": round(gsd, 4),
                    "Transf_Pct_%": round(tm / gm * 100.0, 3),
                })

        pd.DataFrame(raw_rows).to_csv(raw_csv, index=False)
        pd.DataFrame(sum_rows).to_csv(sum_csv, index=False)

    df = pd.read_csv(sum_csv)
    df_8x8 = df[df["Block"] == "8x8"].set_index("CaseKey").loc[[c[0] for c in CASES]].reset_index()
    df_8x32 = df[df["Block"] == "8x32"].set_index("CaseKey").loc[[c[0] for c in CASES]].reset_index()

    x = np.arange(len(CASES))
    x_labels = [c[1] for c in CASES]

    # 1. Gráfico de Separação entre Curvas (8x8 - 8x32)
    fig1, ax1 = plt.subplots(figsize=(8.6, 5.2), dpi=150)
    deltas = df_8x8["Kernel_Medio_ms"].to_numpy() - df_8x32["Kernel_Medio_ms"].to_numpy()
    delta_errs = np.sqrt(df_8x8["Kernel_Std_ms"].to_numpy() ** 2 + df_8x32["Kernel_Std_ms"].to_numpy() ** 2)
    c_8x32 = "#e67e22"
    c_8x8 = "#2ecc71"
    bar_colors = [c_8x32 if d >= 0 else c_8x8 for d in deltas]

    ax1.axhline(0.0, color="#333333", linewidth=1.1)
    ax1.bar(x, deltas, yerr=delta_errs, capsize=5, width=0.48, color=bar_colors, alpha=0.88, edgecolor="#333333", linewidth=0.7)

    max_abs = max(float(np.max(np.abs(deltas) + delta_errs)), 0.1)
    for idx, (d_val, d_err) in enumerate(zip(deltas, delta_errs)):
        pct = (d_val / df_8x8.iloc[idx]["Kernel_Medio_ms"]) * 100.0
        if d_val >= 0:
            y_txt = d_val + d_err + max_abs * 0.05
            va = "bottom"
        else:
            y_txt = d_val - d_err - max_abs * 0.05
            va = "top"
        ax1.text(x[idx], y_txt, f"{d_val:+.3f} ms\n({pct:+.3f}%)", ha="center", va=va, fontsize=8.6, fontweight="bold")

    ax1.set_title(f"Separação entre Abordagens (8×8 − 8×32) — Kernel __constant__\n{gpu_name}")
    ax1.set_xticks(x)
    ax1.set_xticklabels(x_labels, fontsize=9)
    ax1.set_xlabel("Cenário e Resolução")
    ax1.set_ylabel("Diferença de Tempo (ms)\n(> 0: 8×32 mais rápido | < 0: 8×8 mais rápido)")
    min_y = min(-max_abs * 0.25, float(np.min(deltas - delta_errs)) - max_abs * 0.30)
    max_y = max(max_abs * 0.25, float(np.max(deltas + delta_errs)) + max_abs * 0.30)
    ax1.set_ylim(min_y, max_y)
    ax1.grid(True, axis="y")

    from matplotlib.patches import Patch
    ax1.legend(
        handles=[
            Patch(facecolor=c_8x32, edgecolor="#333333", label="8×32 mais rápido (256 thr, Occ 100%)"),
            Patch(facecolor=c_8x8, edgecolor="#333333", label="8×8 mais rápido (64 thr, Occ 66.7%)"),
        ],
        loc="lower right", fontsize=8.5
    )
    fig1.tight_layout()
    save_fig(fig1, png_dir, pdf_dir, "comp_8x8_vs_8x32_separacao")

    # 2. Comparativo Direto de Kernel Puro (ms) nos 4 Cenários
    fig2, ax2 = plt.subplots(figsize=(9.0, 5.2), dpi=150)
    w = 0.35
    ax2.bar(x - w / 2, df_8x8["Kernel_Medio_ms"], w, yerr=df_8x8["Kernel_Std_ms"], capsize=4, color="#5d6d7e", edgecolor="#333333", label="8×8 (64 thr | Occ 66.7%)")
    ax2.bar(x + w / 2, df_8x32["Kernel_Medio_ms"], w, yerr=df_8x32["Kernel_Std_ms"], capsize=4, color="#e67e22", edgecolor="#333333", label="8×32 (256 thr | Occ 100.0%)")

    for idx in range(len(x)):
        v1 = df_8x8.iloc[idx]["Kernel_Medio_ms"]
        v2 = df_8x32.iloc[idx]["Kernel_Medio_ms"]
        ax2.text(x[idx] - w / 2, v1 + df_8x8["Kernel_Medio_ms"].max() * 0.015, f"{v1:.1f}", ha="center", va="bottom", fontsize=8.3, fontweight="bold", color="#34495e")
        ax2.text(x[idx] + w / 2, v2 + df_8x32["Kernel_Medio_ms"].max() * 0.015, f"{v2:.1f}", ha="center", va="bottom", fontsize=8.3, fontweight="bold", color="#b95c0c")

    ax2.set_title(f"8×8 vs. 8×32 — Tempo Puro de Kernel (__constant__) por Cenário\n{gpu_name}")
    ax2.set_xticks(x)
    ax2.set_xticklabels(x_labels, fontsize=9)
    ax2.set_xlabel("Cenário e Resolução")
    ax2.set_ylabel("Tempo Médio Aparado (ms)")
    ax2.set_ylim(0, max(df["Kernel_Medio_ms"].max()) * 1.18 if False else df["Kernel_Medio_ms"].max() * 1.18)
    ax2.grid(True, axis="y")
    ax2.legend(loc="upper left", fontsize=9)
    fig2.tight_layout()
    save_fig(fig2, png_dir, pdf_dir, "comp_8x8_vs_8x32_kernel_cenarios")

    # 3. Tempo Total GPU + % Transferências
    fig3, ax3 = plt.subplots(figsize=(9.2, 5.2), dpi=150)
    ax3.bar(x - w / 2, df_8x8["Kernel_Medio_ms"], w, color="#5d6d7e", label="8×8 — Kernel")
    ax3.bar(x - w / 2, df_8x8["Transf_Medio_ms"], w, bottom=df_8x8["Kernel_Medio_ms"], color="#aeb6bf", hatch="//", edgecolor="#5d6d7e", label="8×8 — H2D+D2H")
    ax3.bar(x + w / 2, df_8x32["Kernel_Medio_ms"], w, color="#e67e22", label="8×32 — Kernel")
    ax3.bar(x + w / 2, df_8x32["Transf_Medio_ms"], w, bottom=df_8x32["Kernel_Medio_ms"], color="#f5cba7", hatch="//", edgecolor="#e67e22", label="8×32 — H2D+D2H")

    for idx in range(len(x)):
        g1 = df_8x8.iloc[idx]["TotalGPU_Medio_ms"]
        p1 = df_8x8.iloc[idx]["Transf_Pct_%"]
        g2 = df_8x32.iloc[idx]["TotalGPU_Medio_ms"]
        p2 = df_8x32.iloc[idx]["Transf_Pct_%"]
        ax3.text(x[idx] - w / 2, g1 + df["TotalGPU_Medio_ms"].max() * 0.012, f"{g1:.1f}\n({p1:.2f}%)", ha="center", va="bottom", fontsize=7.8, fontweight="bold", color="#34495e")
        ax3.text(x[idx] + w / 2, g2 + df["TotalGPU_Medio_ms"].max() * 0.012, f"{g2:.1f}\n({p2:.2f}%)", ha="center", va="bottom", fontsize=7.8, fontweight="bold", color="#b95c0c")

    ax3.set_title(f"8×8 vs. 8×32 — Tempo Total GPU e % de Transferências\n{gpu_name}")
    ax3.set_xticks(x)
    ax3.set_xticklabels(x_labels, fontsize=9)
    ax3.set_xlabel("Cenário e Resolução")
    ax3.set_ylabel("Tempo Médio Aparado (ms)")
    ax3.set_ylim(0, df["TotalGPU_Medio_ms"].max() * 1.24)
    ax3.grid(True, axis="y")
    ax3.legend(loc="upper left", fontsize=8.5, ncol=2)
    fig3.tight_layout()
    save_fig(fig3, png_dir, pdf_dir, "comp_8x8_vs_8x32_total_gpu")

    print("\n" + "=" * 96)
    print("  RESUMO COMPARATIVO 8×8 vs 8×32")
    print("=" * 96)
    for idx, c in enumerate(CASES):
        k1 = df_8x8.iloc[idx]["Kernel_Medio_ms"]
        k2 = df_8x32.iloc[idx]["Kernel_Medio_ms"]
        d = k1 - k2
        pct = d / k1 * 100.0
        print(f"  {c[0]:<8} ({c[2]}², ITER={c[3]}): 8x8={k1:8.3f} ms vs 8x32={k2:8.3f} ms | Delta={d:+.3f} ms ({pct:+.3f}%)")
    print("=" * 96)


if __name__ == "__main__":
    main()
