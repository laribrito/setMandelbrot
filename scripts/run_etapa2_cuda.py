#!/usr/bin/env python3
"""
Benchmark Etapa 2 (CUDA) — Geometria Assimétrica (Coalescência)
==============================================================================
Executa o protocolo experimental oficial da Etapa 2:
  - O que testar           : Vencedor de memória da Etapa 1 (cuda_constant / __constant__)
                             com blocos retangulares
  - Configurações / Blocos : Blocos assimétricos 32x8 (256), 8x32 (256) e 32x16 (512 threads)
  - Cenário de Entrada     : Padrão (4096x4096, MAX_ITER=1000, RE=[-2.0, 1.0], IM=[-1.5, 1.5])
  - Coleta de FBC?         : Não (apenas tempo)
  - Objetivo no Relatório  : Avaliar o ganho de alinhamento com o warp (32 threads
                             horizontais) e coalescência na VRAM.

Exporta:
  - data/etapa3/etapa2_cuda_raw.csv              (todas as execuções individuais)
  - data/etapa3/resumo_etapa2_cuda.csv           (estatísticas, média aparada, Speedup)
  - data/etapa3/comparativo_etapa2_geometrias.csv (comparativo 32x8 vs 8x32 vs 32x16 + Etapa 1)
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

# Blocos assimétricos da Etapa 2
ASYMMETRIC_BLOCKS = [
    (32, 8, "Warp horizontal (32x1), 256 thr"),
    (8, 32, "Warp vertical (8x4), 256 thr"),
    (32, 16, "Warp horizontal (32x1), 512 thr"),
]

WINNER_CODE = "cuda_constant"
WINNER_LABEL = "__constant__"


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
    """Média aparada (descarta min e max quando N >= 5)."""
    if not values:
        return 0.0, 0.0, 0.0, 0.0, 0.0, 0
    s = sorted(values)
    used = s[1:-1] if len(s) >= 5 else s
    mean_v = statistics.mean(used)
    std_v = statistics.stdev(used) if len(used) > 1 else 0.0
    cv_pct = (std_v / mean_v * 100.0) if mean_v > 0 else 0.0
    return mean_v, std_v, cv_pct, s[0], s[-1], len(used)


def load_cpu_baselines(baseline_csv: str) -> Dict[str, float]:
    baselines: Dict[str, float] = {}
    if not os.path.isfile(baseline_csv):
        return baselines
    with open(baseline_csv, "r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            try:
                if row.get("ScenarioKey") == "full" and int(row.get("WIDTH", 0)) == 4096:
                    baselines[row["Paradigm"].strip()] = float(row["TempoMedio_s"])
            except (KeyError, ValueError):
                continue
    return baselines


def load_etapa1_constant(etapa1_csv: str) -> Dict[str, dict]:
    res: Dict[str, dict] = {}
    if not os.path.isfile(etapa1_csv):
        return res
    with open(etapa1_csv, "r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if row.get("Code") == WINNER_CODE:
                res[row["Block"]] = row
    return res


def main() -> None:
    default_machine = platform.node() or os.environ.get("COMPUTERNAME") or "CurrentMachine"

    parser = argparse.ArgumentParser(
        description="Etapa 2 CUDA — Geometria Assimétrica (32x8, 8x32, 32x16) com __constant__."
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

    raw_csv = os.path.join(data_dir, "etapa2_cuda_raw.csv")
    summary_csv = os.path.join(data_dir, "resumo_etapa2_cuda.csv")
    comp_csv = os.path.join(data_dir, "comparativo_etapa2_geometrias.csv")
    baseline_csv = os.path.join(data_dir, "resumo_baseline_etapa3.csv")
    etapa1_csv = os.path.join(data_dir, "resumo_etapa1_cuda.csv")

    gpu_name = get_gpu_name()
    baselines = load_cpu_baselines(baseline_csv)
    etapa1_ref = load_etapa1_constant(etapa1_csv)

    print("\n" + "=" * 88)
    print("  ETAPA 2 CUDA — GEOMETRIA ASSIMÉTRICA (COALESCÊNCIA) — KERNEL __constant__")
    print("=" * 88)
    print(f"  Máquina        : {args.machine}")
    print(f"  GPU            : {gpu_name}")
    print(f"  Vencedor Et. 1 : {WINNER_CODE} ({WINNER_LABEL})")
    print(f"  Cenário        : {SCENARIO_PADRAO['name']} ({SCENARIO_PADRAO['WIDTH']}x{SCENARIO_PADRAO['HEIGHT']}, MAX_ITER={SCENARIO_PADRAO['MAX_ITER']})")
    print("  Blocos         : 32x8 (256 thr), 8x32 (256 thr), 32x16 (512 thr)")
    print(f"  Coleta de FBC  : Não (apenas tempo)")
    print(f"  Repetições     : {args.reps} (+ {args.warmup} warm-up/execução)")
    print("=" * 88)

    if args.dry_run:
        for idx, (bx, by, desc) in enumerate(ASYMMETRIC_BLOCKS, 1):
            print(f"  [{idx:02d}] {WINNER_CODE} | bloco {bx}x{by:<2} ({bx*by} thr) | {desc}")
        return

    if not args.no_compile:
        src = os.path.join(root_dir, "src", f"{WINNER_CODE}.cu")
        cmd = ["nvcc", "-O3", "-arch=native", "-std=c++17", "-Xptxas=-v", "-o", WINNER_CODE, src]
        res = subprocess.run(cmd, cwd=root_dir, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        if res.returncode != 0:
            print(f"❌ Erro ao compilar {WINNER_CODE}:\n{res.stdout}")
            sys.exit(res.returncode)

    bin_path = os.path.join(root_dir, WINNER_CODE)
    if not os.path.isfile(bin_path):
        print(f"❌ Binário não encontrado: {bin_path}")
        sys.exit(1)

    env = os.environ.copy()
    env["COMPUTERNAME"] = args.machine
    env["HOSTNAME"] = args.machine

    raw_rows: List[dict] = []
    grouped: Dict[str, List[dict]] = {}

    for cfg_idx, (bx, by, desc) in enumerate(ASYMMETRIC_BLOCKS, 1):
        bstr = f"{bx}x{by}"
        grouped[bstr] = []
        print(f"\n▶ [{cfg_idx:02d}/{len(ASYMMETRIC_BLOCKS):02d}] {WINNER_CODE} | Bloco {bstr} ({bx*by} thr) — {desc}")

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
                "--block-x", str(bx),
                "--block-y", str(by),
                "--warmup", str(args.warmup),
                "--save-image", "0",
                "--etapa", "3",
            ]
            res = subprocess.run(cmd, cwd=root_dir, env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
            if res.returncode != 0:
                print(f"   ❌ Rep {rep}/{args.reps} falhou: {res.stderr[:250]}")
                sys.exit(1)

            m = parse_cuda_metrics(res.stdout)
            if not m:
                print(f"   ❌ Rep {rep}/{args.reps}: CUDA_METRICS não encontrado.")
                sys.exit(1)

            row = {
                "DataHora": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                "Machine": args.machine,
                "GPU": gpu_name,
                "EtapaCUDA": "Etapa 2 - Geometria Assimetrica",
                "Code": WINNER_CODE,
                "MemoryType": WINNER_LABEL,
                "ScenarioKey": SCENARIO_PADRAO["key"],
                "Scenario": SCENARIO_PADRAO["name"],
                "WIDTH": SCENARIO_PADRAO["WIDTH"],
                "HEIGHT": SCENARIO_PADRAO["HEIGHT"],
                "MAX_ITER": SCENARIO_PADRAO["MAX_ITER"],
                "BlockX": bx,
                "BlockY": by,
                "Block": bstr,
                "ThreadsPerBlock": bx * by,
                "WarpAlignment": "Alinhado (32x1)" if bx >= 32 else f"Desalinhado ({bx}x{32 // bx})",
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
            grouped[bstr].append(row)
            print(
                f"   Rep {rep}/{args.reps}: Kernel={row['Kernel_ms']:.3f} ms | "
                f"H2D={row['H2D_ms']:.3f} ms | D2H={row['D2H_ms']:.3f} ms | "
                f"TotalGPU={row['TotalGPU_ms']:.3f} ms"
            )

    with open(raw_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(raw_rows[0].keys()))
        writer.writeheader()
        writer.writerows(raw_rows)

    t_seq = baselines.get("seq")
    t_omp = baselines.get("openmp")
    t_mpi = baselines.get("mpi")

    summary_rows: List[dict] = []
    summary_map: Dict[str, dict] = {}

    for bx, by, desc in ASYMMETRIC_BLOCKS:
        bstr = f"{bx}x{by}"
        rows = grouped[bstr]
        k_mean, k_std, k_cv, k_min, k_max, n_used = compute_trimmed_stats([r["Kernel_ms"] for r in rows])
        h2d_mean, _, _, _, _, _ = compute_trimmed_stats([r["H2D_ms"] for r in rows])
        d2h_mean, _, _, _, _, _ = compute_trimmed_stats([r["D2H_ms"] for r in rows])
        g_mean, g_std, g_cv, _, _, _ = compute_trimmed_stats([r["TotalGPU_ms"] for r in rows])

        k_s = k_mean / 1000.0
        g_s = g_mean / 1000.0
        sample = rows[0]

        srow = {
            "Machine": args.machine,
            "GPU": gpu_name,
            "Code": WINNER_CODE,
            "MemoryType": WINNER_LABEL,
            "Scenario": SCENARIO_PADRAO["name"],
            "WIDTH": SCENARIO_PADRAO["WIDTH"],
            "HEIGHT": SCENARIO_PADRAO["HEIGHT"],
            "MAX_ITER": SCENARIO_PADRAO["MAX_ITER"],
            "Block": bstr,
            "BlockX": bx,
            "BlockY": by,
            "ThreadsPerBlock": bx * by,
            "WarpAlignment": sample["WarpAlignment"],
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
            "MaxActiveBlocksPerSM": sample["MaxActiveBlocksPerSM"],
            "TheoreticalOccupancy_%": sample["TheoreticalOccupancy_%"],
        }
        summary_rows.append(srow)
        summary_map[bstr] = srow

    with open(summary_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()))
        writer.writeheader()
        writer.writerows(summary_rows)

    # Tabela comparativa consolidando Etapa 1 (simétricos) + Etapa 2 (assimétricos)
    comp_rows: List[dict] = []
    best_et1_k = float(etapa1_ref["8x8"]["Kernel_Medio_ms"]) if "8x8" in etapa1_ref else None
    ref_16x16_k = float(etapa1_ref["16x16"]["Kernel_Medio_ms"]) if "16x16" in etapa1_ref else None

    for bstr, et_label in [("8x8", "Etapa 1"), ("16x16", "Etapa 1"), ("32x32", "Etapa 1")]:
        if bstr in etapa1_ref:
            r1 = etapa1_ref[bstr]
            k_ms = float(r1["Kernel_Medio_ms"])
            comp_rows.append({
                "Etapa": et_label,
                "Block": bstr,
                "ThreadsPerBlock": int(r1["ThreadsPerBlock"]),
                "WarpPatch": "8x4" if bstr == "8x8" else ("16x2" if bstr == "16x16" else "32x1"),
                "Kernel_Medio_ms": k_ms,
                "TotalGPU_Medio_ms": float(r1["TotalGPU_Medio_ms"]),
                "TheoreticalOccupancy_%": float(r1["TheoreticalOccupancy_%"]),
                "Delta_vs_8x8_ms": round(k_ms - best_et1_k, 4) if best_et1_k else "",
                "Ganho_vs_8x8_%": round((best_et1_k - k_ms) / best_et1_k * 100.0, 3) if best_et1_k else "",
            })

    for srow in summary_rows:
        k_ms = srow["Kernel_Medio_ms"]
        bx = srow["BlockX"]
        comp_rows.append({
            "Etapa": "Etapa 2",
            "Block": srow["Block"],
            "ThreadsPerBlock": srow["ThreadsPerBlock"],
            "WarpPatch": "32x1" if bx >= 32 else f"{bx}x{32 // bx}",
            "Kernel_Medio_ms": k_ms,
            "TotalGPU_Medio_ms": srow["TotalGPU_Medio_ms"],
            "TheoreticalOccupancy_%": srow["TheoreticalOccupancy_%"],
            "Delta_vs_8x8_ms": round(k_ms - best_et1_k, 4) if best_et1_k else "",
            "Ganho_vs_8x8_%": round((best_et1_k - k_ms) / best_et1_k * 100.0, 3) if best_et1_k else "",
        })

    with open(comp_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(comp_rows[0].keys()))
        writer.writeheader()
        writer.writerows(comp_rows)

    print("\n" + "=" * 112)
    print("  RESUMO CONSOLIDADO — ETAPA 2 CUDA (GEOMETRIA ASSIMÉTRICA, __constant__, 4096²)")
    print("=" * 112)
    print(f"{'Bloco':<7} | {'Thr':>4} | {'Warp Patch':<18} | {'Kernel (ms)':>12} | {'CV%':>6} | {'D2H (ms)':>9} | {'GPU Tot (ms)':>12} | {'Spd Seq':>8} | {'Occ%':>6}")
    print("-" * 112)
    for r in summary_rows:
        spd = f"{r['Speedup_vs_Seq_TotalGPU']:.2f}x" if r["Speedup_vs_Seq_TotalGPU"] != "" else "N/A"
        print(
            f"{r['Block']:<7} | {r['ThreadsPerBlock']:>4} | {r['WarpAlignment']:<18} | "
            f"{r['Kernel_Medio_ms']:>12.3f} | {r['Kernel_CV_%']:>5.2f}% | "
            f"{r['D2H_Medio_ms']:>9.3f} | {r['TotalGPU_Medio_ms']:>12.3f} | "
            f"{spd:>8} | {r['TheoreticalOccupancy_%']:>5.1f}%"
        )
    print("=" * 112)

    k32x8 = summary_map["32x8"]["Kernel_Medio_ms"]
    k8x32 = summary_map["8x32"]["Kernel_Medio_ms"]
    gain_coalesc = (k8x32 - k32x8) / k8x32 * 100.0
    print(f"\n  🔍 Coalescência Direta (256 thr, 100% occ): 32x8 = {k32x8:.3f} ms vs 8x32 = {k8x32:.3f} ms "
          f"(ganho de {k8x32 - k32x8:+.3f} ms | {gain_coalesc:+.2f}%)")
    if ref_16x16_k:
        print(f"  🔍 vs 16x16 Simétrico (256 thr, Etapa 1)   : 16x16 = {ref_16x16_k:.3f} ms vs 32x8 = {k32x8:.3f} ms "
              f"(delta {ref_16x16_k - k32x8:+.3f} ms | {(ref_16x16_k - k32x8)/ref_16x16_k*100:+.2f}%)")
    print(f"  📁 CSVs: {os.path.relpath(raw_csv, root_dir)}, {os.path.relpath(summary_csv, root_dir)}, {os.path.relpath(comp_csv, root_dir)}\n")


if __name__ == "__main__":
    main()
