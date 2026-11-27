#!/usr/bin/env python3
"""
Benchmark Etapa 1 (CUDA) — Memória + Tendência Simétrica
==============================================================================
Executa o protocolo experimental oficial da Etapa 1:
  - O que testar           : Kernel Global (cuda_global) vs. Kernel __constant__ (cuda_constant)
  - Configurações / Blocos : Blocos simétricos 8x8 (64), 16x16 (256) e 32x32 (1024 threads)
  - Cenário de Entrada     : Padrão (4096x4096, MAX_ITER=1000, RE=[-2.0, 1.0], IM=[-1.5, 1.5])
  - Coleta de FBC?         : Não (apenas tempo)
  - Objetivo no Relatório  : Comparar o acesso à memória observando a curva de tendência
                             (64 -> 256 -> 1024 threads).

Exporta:
  - data/etapa3/etapa1_cuda_raw.csv                       (todas as execuções individuais)
  - data/etapa3/resumo_etapa1_cuda.csv                    (estatísticas, média aparada, Speedup)
  - data/etapa3/comparativo_etapa1_global_vs_constant.csv (diferença direta por tamanho de bloco)
"""

import argparse
import csv
import os
import platform
import statistics
import subprocess
import sys
from datetime import datetime
from typing import Dict, List, Optional, Tuple

SCENARIO_PADRAO = {
    "key": "full",
    "name": "Visao Completa",
    "WIDTH": 4096,
    "HEIGHT": 4096,
    "MAX_ITER": 1000,
    "RE_MIN": -2.0,
    "RE_MAX": 1.0,
    "IM_MIN": -1.5,
    "IM_MAX": 1.5,
}

SYMMETRIC_BLOCKS = [
    (8, 8),     # 64 threads/bloco
    (16, 16),   # 256 threads/bloco
    (32, 32),   # 1024 threads/bloco
]

KERNELS = [
    ("cuda_global", "Global"),
    ("cuda_constant", "__constant__"),
]


def get_root_dir() -> str:
    script_dir = os.path.dirname(os.path.abspath(__file__))
    return os.path.dirname(script_dir) if os.path.basename(script_dir) == "scripts" else script_dir


def get_gpu_name() -> str:
    try:
        res = subprocess.run(
            ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"],
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=5,
        )
        if res.returncode == 0 and res.stdout.strip():
            return res.stdout.strip().splitlines()[0].strip()
    except Exception:
        pass
    return "UnknownGPU"


def parse_cuda_metrics(stdout: str) -> Optional[Dict[str, str]]:
    for line in stdout.splitlines():
        if line.startswith("CUDA_METRICS "):
            data: Dict[str, str] = {}
            for tok in line.split()[1:]:
                if "=" in tok:
                    k, v = tok.split("=", 1)
                    data[k] = v
            return data
    return None


def compute_trimmed_stats(values: List[float]) -> Tuple[float, float, float, float, float, int]:
    """Média aparada (descarta min e max quando N >= 5), consistente com Etapa 2 e Baseline Etapa 3."""
    if not values:
        return 0.0, 0.0, 0.0, 0.0, 0.0, 0
    s = sorted(values)
    used = s[1:-1] if len(s) >= 5 else s
    mean_v = statistics.mean(used)
    std_v = statistics.stdev(used) if len(used) > 1 else 0.0
    cv_pct = (std_v / mean_v * 100.0) if mean_v > 0 else 0.0
    return mean_v, std_v, cv_pct, s[0], s[-1], len(used)


def load_cpu_baselines(baseline_csv: str) -> Dict[str, float]:
    """Carrega os tempos médios da máquina atual para 4096² Visão Completa."""
    baselines: Dict[str, float] = {}
    if not os.path.isfile(baseline_csv):
        return baselines
    with open(baseline_csv, "r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            try:
                if row.get("ScenarioKey") == "full" and int(row.get("WIDTH", 0)) == 4096:
                    paradigm = row.get("Paradigm", "").strip()
                    baselines[paradigm] = float(row["TempoMedio_s"])
            except (KeyError, ValueError):
                continue
    return baselines


def main() -> None:
    default_machine = platform.node() or os.environ.get("COMPUTERNAME") or "CurrentMachine"

    parser = argparse.ArgumentParser(
        description="Etapa 1 CUDA — Benchmark Memória (Global vs __constant__) e Tendência Simétrica (8x8, 16x16, 32x32)."
    )
    parser.add_argument("--reps", type=int, default=5, help="Repetições por configuração (padrão: 5)")
    parser.add_argument("--warmup", type=int, default=1, help="Warm-ups por execução (padrão: 1)")
    parser.add_argument("--machine", type=str, default=default_machine, help="Nome da máquina")
    parser.add_argument("--dry-run", action="store_true", help="Exibe o plano sem executar")
    parser.add_argument("--no-compile", action="store_true", help="Não recompilar antes da bateria")
    args = parser.parse_args()

    root_dir = get_root_dir()
    data_dir = os.path.join(root_dir, "data", "etapa3")
    os.makedirs(data_dir, exist_ok=True)

    raw_csv = os.path.join(data_dir, "etapa1_cuda_raw.csv")
    summary_csv = os.path.join(data_dir, "resumo_etapa1_cuda.csv")
    comp_csv = os.path.join(data_dir, "comparativo_etapa1_global_vs_constant.csv")
    baseline_csv = os.path.join(data_dir, "resumo_baseline_etapa3.csv")

    gpu_name = get_gpu_name()
    baselines = load_cpu_baselines(baseline_csv)

    plan = []
    for code, mem_label in KERNELS:
        for bx, by in SYMMETRIC_BLOCKS:
            plan.append({
                "code": code,
                "memory_label": mem_label,
                "block_x": bx,
                "block_y": by,
                "block_str": f"{bx}x{by}",
                "threads_per_block": bx * by,
            })

    print("\n" + "=" * 86)
    print("  ETAPA 1 CUDA — MEMÓRIA (GLOBAL vs __constant__) + TENDÊNCIA SIMÉTRICA")
    print("=" * 86)
    print(f"  Máquina        : {args.machine}")
    print(f"  GPU            : {gpu_name}")
    print(f"  Cenário        : {SCENARIO_PADRAO['name']} ({SCENARIO_PADRAO['WIDTH']}x{SCENARIO_PADRAO['HEIGHT']}, MAX_ITER={SCENARIO_PADRAO['MAX_ITER']})")
    print(f"  Blocos         : 8x8 (64), 16x16 (256), 32x32 (1024 threads)")
    print(f"  Coleta de FBC  : Não (apenas tempo)")
    print(f"  Repetições     : {args.reps} (+ {args.warmup} warm-up/execução)")
    if baselines:
        print(f"  Baselines 4096²: Seq={baselines.get('seq', 0):.4f}s | OpenMP-8T={baselines.get('openmp', 0):.4f}s | MPI-8P={baselines.get('mpi', 0):.4f}s")
    print("=" * 86)

    if args.dry_run:
        for idx, item in enumerate(plan, 1):
            print(f"  [{idx:02d}] {item['code']:<14} ({item['memory_label']:<12}) | bloco {item['block_str']:<5} ({item['threads_per_block']:>4} threads) x {args.reps} reps")
        return

    if not args.no_compile:
        print("\n🔨 Compilando alvos CUDA (via nvcc -O3 -arch=native --fmad=false)...")
        for code, _ in KERNELS:
            src = os.path.join(root_dir, "src", f"{code}.cu")
            cmd = ["nvcc", "-O3", "-arch=native", "--fmad=false", "-std=c++17", "-Xptxas=-v", "-o", code, src]
            res = subprocess.run(cmd, cwd=root_dir, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
            if res.returncode != 0:
                print(f"❌ Erro ao compilar {code}:\n{res.stdout}")
                sys.exit(res.returncode)
            for ln in res.stdout.splitlines():
                if "Used" in ln or "Compiling entry" in ln or "cmem" in ln or "lmem" in ln:
                    print(f"   [{code}] {ln.strip()}")

    env = os.environ.copy()
    env["COMPUTERNAME"] = args.machine
    env["HOSTNAME"] = args.machine

    raw_rows: List[dict] = []
    grouped: Dict[Tuple[str, int, int], List[dict]] = {}

    for cfg_idx, item in enumerate(plan, 1):
        bin_path = os.path.join(root_dir, item["code"])
        if not os.path.isfile(bin_path):
            print(f"❌ Binário não encontrado: {bin_path}")
            sys.exit(1)

        print(f"\n▶ [{cfg_idx:02d}/{len(plan):02d}] {item['code']} ({item['memory_label']}) | Bloco {item['block_str']} ({item['threads_per_block']} threads/bloco)")
        key = (item["code"], item["block_x"], item["block_y"])
        grouped[key] = []

        for rep in range(1, args.reps + 1):
            cmd = [
                bin_path,
                "--width", str(SCENARIO_PADRAO["WIDTH"]),
                "--height", str(SCENARIO_PADRAO["HEIGHT"]),
                "--max-iter", str(SCENARIO_PADRAO["MAX_ITER"]),
                "--re-min", str(SCENARIO_PADRAO["RE_MIN"]),
                "--re-max", str(SCENARIO_PADRAO["RE_MAX"]),
                "--im-min", str(SCENARIO_PADRAO["IM_MIN"]),
                "--im-max", str(SCENARIO_PADRAO["IM_MAX"]),
                "--block-x", str(item["block_x"]),
                "--block-y", str(item["block_y"]),
                "--warmup", str(args.warmup),
                "--save-image", "0",
                "--etapa", "3",
            ]
            res = subprocess.run(cmd, cwd=root_dir, env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
            if res.returncode != 0:
                print(f"   ❌ Rep {rep}/{args.reps} falhou (exit {res.returncode}): {res.stderr[:250]}")
                sys.exit(1)

            m = parse_cuda_metrics(res.stdout)
            if not m:
                print(f"   ❌ Rep {rep}/{args.reps}: linha CUDA_METRICS não encontrada na saída.")
                sys.exit(1)

            row = {
                "DataHora": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                "Machine": args.machine,
                "GPU": gpu_name,
                "EtapaCUDA": "Etapa 1 - Memoria + Tendencia Simetrica",
                "Code": item["code"],
                "MemoryType": item["memory_label"],
                "ScenarioKey": SCENARIO_PADRAO["key"],
                "Scenario": SCENARIO_PADRAO["name"],
                "WIDTH": SCENARIO_PADRAO["WIDTH"],
                "HEIGHT": SCENARIO_PADRAO["HEIGHT"],
                "MAX_ITER": SCENARIO_PADRAO["MAX_ITER"],
                "BlockX": item["block_x"],
                "BlockY": item["block_y"],
                "Block": item["block_str"],
                "ThreadsPerBlock": item["threads_per_block"],
                "GridX": int(m["grid_x"]),
                "GridY": int(m["grid_y"]),
                "Rep": rep,
                "H2D_ms": float(m["h2d_ms"]),
                "Kernel_ms": float(m["kernel_ms"]),
                "D2H_ms": float(m["d2h_ms"]),
                "TotalGPU_ms": float(m["total_gpu_ms"]),
                "Wall_s": float(m["wall_s"]),
                "RegistersPerThread": int(m["regs"]),
                "ConstBytes": int(m["const_bytes"]),
                "LocalBytes": int(m["local_bytes"]),
                "MaxActiveBlocksPerSM": int(m["active_blocks_sm"]),
                "TheoreticalOccupancy_%": float(m["occupancy_pct"]),
                "SMCount": int(m["sm_count"]),
            }
            raw_rows.append(row)
            grouped[key].append(row)
            print(
                f"   Rep {rep}/{args.reps}: Kernel={row['Kernel_ms']:.3f} ms | "
                f"H2D={row['H2D_ms']:.3f} ms | D2H={row['D2H_ms']:.3f} ms | "
                f"TotalGPU={row['TotalGPU_ms']:.3f} ms"
            )

    # Salva CSV bruto
    with open(raw_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(raw_rows[0].keys()))
        writer.writeheader()
        writer.writerows(raw_rows)

    # Consolida estatísticas com média aparada
    t_seq = baselines.get("seq")
    t_omp = baselines.get("openmp")
    t_mpi = baselines.get("mpi")

    summary_rows: List[dict] = []
    summary_by_key: Dict[Tuple[str, str], dict] = {}

    for item in plan:
        rows = grouped[(item["code"], item["block_x"], item["block_y"])]
        k_mean, k_std, k_cv, k_min, k_max, n_used = compute_trimmed_stats([r["Kernel_ms"] for r in rows])
        h2d_mean, _, _, _, _, _ = compute_trimmed_stats([r["H2D_ms"] for r in rows])
        d2h_mean, _, _, _, _, _ = compute_trimmed_stats([r["D2H_ms"] for r in rows])
        g_mean, g_std, g_cv, g_min, g_max, _ = compute_trimmed_stats([r["TotalGPU_ms"] for r in rows])

        k_s = k_mean / 1000.0
        g_s = g_mean / 1000.0
        sample = rows[0]

        srow = {
            "Machine": args.machine,
            "GPU": gpu_name,
            "Code": item["code"],
            "MemoryType": item["memory_label"],
            "Scenario": SCENARIO_PADRAO["name"],
            "WIDTH": SCENARIO_PADRAO["WIDTH"],
            "HEIGHT": SCENARIO_PADRAO["HEIGHT"],
            "MAX_ITER": SCENARIO_PADRAO["MAX_ITER"],
            "Block": item["block_str"],
            "BlockX": item["block_x"],
            "BlockY": item["block_y"],
            "ThreadsPerBlock": item["threads_per_block"],
            "N_Bruto": len(rows),
            "N_Usado": n_used,
            "H2D_Medio_ms": round(h2d_mean, 4),
            "Kernel_Medio_ms": round(k_mean, 4),
            "Kernel_Std_ms": round(k_std, 4),
            "Kernel_CV_%": round(k_cv, 3),
            "Kernel_Min_ms": round(k_min, 4),
            "Kernel_Max_ms": round(k_max, 4),
            "D2H_Medio_ms": round(d2h_mean, 4),
            "TotalGPU_Medio_ms": round(g_mean, 4),
            "TotalGPU_Std_ms": round(g_std, 4),
            "TotalGPU_CV_%": round(g_cv, 3),
            "Kernel_Medio_s": round(k_s, 6),
            "TotalGPU_Medio_s": round(g_s, 6),
            "Speedup_vs_Seq_Kernel": round(t_seq / k_s, 2) if (t_seq and k_s > 0) else "",
            "Speedup_vs_Seq_TotalGPU": round(t_seq / g_s, 2) if (t_seq and g_s > 0) else "",
            "Speedup_vs_OpenMP8_TotalGPU": round(t_omp / g_s, 2) if (t_omp and g_s > 0) else "",
            "Speedup_vs_MPI8_TotalGPU": round(t_mpi / g_s, 2) if (t_mpi and g_s > 0) else "",
            "RegistersPerThread": sample["RegistersPerThread"],
            "ConstBytes": sample["ConstBytes"],
            "LocalBytes": sample["LocalBytes"],
            "MaxActiveBlocksPerSM": sample["MaxActiveBlocksPerSM"],
            "TheoreticalOccupancy_%": sample["TheoreticalOccupancy_%"],
            "SMCount": sample["SMCount"],
        }
        summary_rows.append(srow)
        summary_by_key[(item["code"], item["block_str"])] = srow

    with open(summary_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()))
        writer.writeheader()
        writer.writerows(summary_rows)

    # Tabela comparativa direta Global vs __constant__ por bloco
    comp_rows: List[dict] = []
    for bx, by in SYMMETRIC_BLOCKS:
        bstr = f"{bx}x{by}"
        g_row = summary_by_key[("cuda_global", bstr)]
        c_row = summary_by_key[("cuda_constant", bstr)]
        diff_k_ms = g_row["Kernel_Medio_ms"] - c_row["Kernel_Medio_ms"]
        gain_k_pct = (diff_k_ms / g_row["Kernel_Medio_ms"] * 100.0) if g_row["Kernel_Medio_ms"] > 0 else 0.0
        diff_t_ms = g_row["TotalGPU_Medio_ms"] - c_row["TotalGPU_Medio_ms"]
        gain_t_pct = (diff_t_ms / g_row["TotalGPU_Medio_ms"] * 100.0) if g_row["TotalGPU_Medio_ms"] > 0 else 0.0

        comp_rows.append({
            "Block": bstr,
            "ThreadsPerBlock": bx * by,
            "Global_Kernel_ms": g_row["Kernel_Medio_ms"],
            "Constant_Kernel_ms": c_row["Kernel_Medio_ms"],
            "Delta_Kernel_ms": round(diff_k_ms, 4),
            "Ganho_Constant_Kernel_%": round(gain_k_pct, 3),
            "Global_TotalGPU_ms": g_row["TotalGPU_Medio_ms"],
            "Constant_TotalGPU_ms": c_row["TotalGPU_Medio_ms"],
            "Delta_TotalGPU_ms": round(diff_t_ms, 4),
            "Ganho_Constant_TotalGPU_%": round(gain_t_pct, 3),
            "Global_Regs": g_row["RegistersPerThread"],
            "Constant_Regs": c_row["RegistersPerThread"],
            "Global_Occupancy_%": g_row["TheoreticalOccupancy_%"],
            "Constant_Occupancy_%": c_row["TheoreticalOccupancy_%"],
        })

    with open(comp_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(comp_rows[0].keys()))
        writer.writeheader()
        writer.writerows(comp_rows)

    # Impressão consolidada no terminal
    print("\n" + "=" * 114)
    print("  RESUMO CONSOLIDADO — ETAPA 1 CUDA (4096x4096, MAX_ITER=1000, Média Aparada)")
    print("=" * 114)
    header = (
        f"{'Kernel':<14} | {'Bloco':<6} | {'Thr':>4} | {'Kernel (ms)':>12} | {'CV%':>6} | "
        f"{'D2H (ms)':>9} | {'GPU Tot (ms)':>12} | {'Spd vs Seq':>10} | {'Regs':>4} | {'Occ%':>6}"
    )
    print(header)
    print("-" * 114)
    for r in summary_rows:
        spd_str = f"{r['Speedup_vs_Seq_TotalGPU']:.2f}x" if r["Speedup_vs_Seq_TotalGPU"] != "" else "N/A"
        print(
            f"{r['Code']:<14} | {r['Block']:<6} | {r['ThreadsPerBlock']:>4} | "
            f"{r['Kernel_Medio_ms']:>12.3f} | {r['Kernel_CV_%']:>5.2f}% | "
            f"{r['D2H_Medio_ms']:>9.3f} | {r['TotalGPU_Medio_ms']:>12.3f} | "
            f"{spd_str:>10} | {r['RegistersPerThread']:>4} | {r['TheoreticalOccupancy_%']:>5.1f}%"
        )
    print("=" * 114)

    print("\n  COMPARATIVO DIRETO: Kernel Global vs. Kernel __constant__")
    print("-" * 92)
    for c in comp_rows:
        print(
            f"  Bloco {c['Block']:<5} ({c['ThreadsPerBlock']:>4} thr): "
            f"Global={c['Global_Kernel_ms']:.3f} ms vs Constant={c['Constant_Kernel_ms']:.3f} ms "
            f"(Delta={c['Delta_Kernel_ms']:+.3f} ms | {c['Ganho_Constant_Kernel_%']:+.2f}%) | "
            f"Regs: {c['Global_Regs']} vs {c['Constant_Regs']}"
        )
    print("-" * 92)
    print(f"  📁 CSV Bruto       : {os.path.relpath(raw_csv, root_dir)}")
    print(f"  📁 CSV Resumo      : {os.path.relpath(summary_csv, root_dir)}")
    print(f"  📁 CSV Comparativo : {os.path.relpath(comp_csv, root_dir)}\n")


if __name__ == "__main__":
    main()
