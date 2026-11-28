#!/usr/bin/env python3
"""
Benchmark Etapa 3A (CUDA) — Divergência Crítica (Sem Mitigação) + FBC Obrigatório
==============================================================================
Executa o protocolo oficial da Etapa 3A:
  - O que testar           : Vencedor da Etapa 2 (Estático 2D com __constant__)
  - Geometrias             : 8x32 (vencedor Etapa 2, Occ 100%) e 8x8 (ref. Occ 66.7%)
  - Cenário de Entrada     : Vale dos Cavalos-Marinhos (4096², MAX_ITER=5000)
  - Coleta de FBC?         : SIM (Obrigatório — FBC_bloco como métrica principal)
  - Objetivo no Relatório  : Medir o tempo e o FBC de referência do mapeamento estático
                             sob desbalanceamento severo.

Separa rigorosamente:
  1. Tempo oficial: medido via ./cuda_constant (sem instrumentação clock64).
  2. FBC_bloco (e FBC_SM suplementar): medido via ./cuda_etapa3a_fbc (com clock64).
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

SCENARIO_SEAHORSE = {
    "key": "zoom",
    "name": "Vale dos Cavalos-Marinhos (Zoom)",
    "WIDTH": 4096,
    "HEIGHT": 4096,
    "MAX_ITER": 5000,
    "RE_MIN": -0.745144,
    "RE_MAX": -0.742144,
    "IM_MIN": 0.130326,
    "IM_MAX": 0.133326,
}

BLOCKS = [(8, 32), (8, 8)]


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
    return "UnknownGPU"


def parse_kv_line(stdout: str, prefix: str) -> Optional[Dict[str, str]]:
    for line in stdout.splitlines():
        if line.startswith(prefix + " "):
            return {k: v for tok in line.split()[1:] if "=" in tok for k, v in [tok.split("=", 1)]}
    return None


def trimmed_stats(vals: List[float]) -> Tuple[float, float, float, int]:
    s = sorted(vals)
    used = s[1:-1] if len(s) >= 5 else s
    m = statistics.mean(used)
    sd = statistics.stdev(used) if len(used) > 1 else 0.0
    cv = (sd / m * 100.0) if m > 0 else 0.0
    return m, sd, cv, len(used)


def load_cpu_baselines_zoom(baseline_csv: str) -> Dict[str, float]:
    res: Dict[str, float] = {}
    if not os.path.isfile(baseline_csv):
        return res
    with open(baseline_csv, "r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            try:
                if row.get("ScenarioKey") == "zoom" and int(row.get("WIDTH", 0)) == 4096:
                    res[row["Paradigm"].strip()] = float(row["TempoMedio_s"])
            except (KeyError, ValueError):
                continue
    return res


def main() -> None:
    default_machine = platform.node() or os.environ.get("COMPUTERNAME") or "CurrentMachine"
    parser = argparse.ArgumentParser(description="Etapa 3A CUDA — Divergência Crítica + FBC")
    parser.add_argument("--reps", type=int, default=5)
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--machine", type=str, default=default_machine)
    args = parser.parse_args()

    root_dir = get_root_dir()
    data_dir = os.path.join(root_dir, "data", "etapa3")
    os.makedirs(data_dir, exist_ok=True)

    raw_csv = os.path.join(data_dir, "etapa3a_cuda_raw.csv")
    summary_csv = os.path.join(data_dir, "resumo_etapa3a_cuda.csv")
    baseline_csv = os.path.join(data_dir, "resumo_baseline_etapa3.csv")

    bin_time = os.path.join(root_dir, "cuda_constant")
    bin_fbc = os.path.join(root_dir, "cuda_etapa3a_fbc")
    gpu_name = get_gpu_name()
    baselines = load_cpu_baselines_zoom(baseline_csv)

    print("\n" + "=" * 88)
    print("  ETAPA 3A CUDA — DIVERGÊNCIA CRÍTICA (SEM MITIGAÇÃO) + FBC OBRIGATÓRIO")
    print("=" * 88)
    print(f"  Máquina        : {args.machine}")
    print(f"  GPU            : {gpu_name}")
    print(f"  Cenário        : {SCENARIO_SEAHORSE['name']} ({SCENARIO_SEAHORSE['WIDTH']}², MAX_ITER={SCENARIO_SEAHORSE['MAX_ITER']})")
    print("  Blocos         : 8x32 (vencedor Etapa 2) e 8x8 (referência 64 thr)")
    print(f"  FBC Principal  : FBC_bloco = (T_max - T_min) / T_max (via clock64)")
    print("=" * 88)

    env = os.environ.copy()
    env["COMPUTERNAME"] = args.machine
    env["HOSTNAME"] = args.machine

    raw_rows: List[dict] = []
    summary_rows: List[dict] = []

    for bx, by in BLOCKS:
        bstr = f"{bx}x{by}"
        k_vals, t_vals, g_vals = [], [], []
        occ = 0.0
        print(f"\n▶ [Tempo Puro] cuda_constant | Bloco {bstr} ({bx*by} thr)")
        for rep in range(1, args.reps + 1):
            cmd = [
                bin_time,
                "--width", str(SCENARIO_SEAHORSE["WIDTH"]),
                "--height", str(SCENARIO_SEAHORSE["HEIGHT"]),
                "--max-iter", str(SCENARIO_SEAHORSE["MAX_ITER"]),
                "--re-min", str(SCENARIO_SEAHORSE["RE_MIN"]),
                "--re-max", str(SCENARIO_SEAHORSE["RE_MAX"]),
                "--im-min", str(SCENARIO_SEAHORSE["IM_MIN"]),
                "--im-max", str(SCENARIO_SEAHORSE["IM_MAX"]),
                "--block-x", str(bx), "--block-y", str(by),
                "--warmup", str(args.warmup), "--save-image", "0", "--etapa", "3",
            ]
            res = subprocess.run(cmd, cwd=root_dir, env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
            if res.returncode != 0:
                print(f"❌ Erro: {res.stderr[:250]}")
                sys.exit(1)
            m = parse_kv_line(res.stdout, "CUDA_METRICS")
            kms = float(m["kernel_ms"])
            tms = float(m["h2d_ms"]) + float(m["d2h_ms"])
            gms = float(m["total_gpu_ms"])
            occ = float(m["occupancy_pct"])
            k_vals.append(kms)
            t_vals.append(tms)
            g_vals.append(gms)
            raw_rows.append({
                "DataHora": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                "Machine": args.machine,
                "GPU": gpu_name,
                "Block": bstr,
                "ThreadsPerBlock": bx * by,
                "Rep": rep,
                "Kernel_ms": kms,
                "Transf_ms": tms,
                "TotalGPU_ms": gms,
                "Occupancy_%": occ,
            })
            print(f"   Rep {rep}/{args.reps}: Kernel={kms:.3f} ms | Transf={tms:.3f} ms | Total={gms:.3f} ms")

        # Coleta dedicada de FBC (com dump de ciclos por bloco para mapa de calor/histograma)
        dump_csv = os.path.join(data_dir, f"etapa3a_blocos_{bstr}.csv")
        print(f"▶ [Coleta FBC] cuda_etapa3a_fbc | Bloco {bstr} -> {os.path.relpath(dump_csv, root_dir)}")
        cmd_fbc = [
            bin_fbc,
            "--width", str(SCENARIO_SEAHORSE["WIDTH"]),
            "--height", str(SCENARIO_SEAHORSE["HEIGHT"]),
            "--max-iter", str(SCENARIO_SEAHORSE["MAX_ITER"]),
            "--re-min", str(SCENARIO_SEAHORSE["RE_MIN"]),
            "--re-max", str(SCENARIO_SEAHORSE["RE_MAX"]),
            "--im-min", str(SCENARIO_SEAHORSE["IM_MIN"]),
            "--im-max", str(SCENARIO_SEAHORSE["IM_MAX"]),
            "--block-x", str(bx), "--block-y", str(by),
            "--warmup", str(args.warmup), "--save-image", "0", "--no-csv",
            "--dump-blocks", dump_csv,
        ]
        res_fbc = subprocess.run(cmd_fbc, cwd=root_dir, env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        if res_fbc.returncode != 0:
            print(f"❌ Erro FBC: {res_fbc.stderr[:250]}")
            sys.exit(1)
        mf = parse_kv_line(res_fbc.stdout, "CUDA_FBC_METRICS")

        km, ksd, kcv, n_used = trimmed_stats(k_vals)
        tm, _, _, _ = trimmed_stats(t_vals)
        gm, gsd, gcv, _ = trimmed_stats(g_vals)

        t_seq = baselines.get("seq")
        t_omp = baselines.get("openmp")
        t_mpi = baselines.get("mpi")
        g_s = gm / 1000.0
        k_s = km / 1000.0

        fbc_b = float(mf["fbc_block"])
        fbc_sm = float(mf["fbc_sm"])
        print(
            f"   ✅ FBC_bloco = {fbc_b:.4f} ({fbc_b*100:.2f}%) | "
            f"T_min={int(mf['t_min_block']):,} | T_max={int(mf['t_max_block']):,} ciclos | "
            f"FBC_SM (sup)={fbc_sm:.4f}"
        )

        summary_rows.append({
            "Machine": args.machine,
            "GPU": gpu_name,
            "Code": "cuda_constant",
            "Scenario": SCENARIO_SEAHORSE["name"],
            "WIDTH": SCENARIO_SEAHORSE["WIDTH"],
            "MAX_ITER": SCENARIO_SEAHORSE["MAX_ITER"],
            "Block": bstr,
            "ThreadsPerBlock": bx * by,
            "TotalBlocks": int(mf["total_blocks"]),
            "Occupancy_%": occ,
            "N_Usado": n_used,
            "Kernel_Medio_ms": round(km, 4),
            "Kernel_Std_ms": round(ksd, 4),
            "Kernel_CV_%": round(kcv, 3),
            "Transf_Medio_ms": round(tm, 4),
            "TotalGPU_Medio_ms": round(gm, 4),
            "TotalGPU_Std_ms": round(gsd, 4),
            "Transf_Pct_%": round(tm / gm * 100.0, 2),
            "Speedup_vs_Seq_Kernel": round(t_seq / k_s, 2) if t_seq else "",
            "Speedup_vs_Seq_TotalGPU": round(t_seq / g_s, 2) if t_seq else "",
            "Speedup_vs_OpenMP8_TotalGPU": round(t_omp / g_s, 2) if t_omp else "",
            "Speedup_vs_MPI8_TotalGPU": round(t_mpi / g_s, 2) if t_mpi else "",
            "T_min_bloco_ciclos": int(mf["t_min_block"]),
            "T_max_bloco_ciclos": int(mf["t_max_block"]),
            "T_med_bloco_ciclos": float(mf["t_mean_block"]),
            "T_std_bloco_ciclos": float(mf["t_std_block"]),
            "P50_bloco_ciclos": int(mf["p50_block"]),
            "P95_bloco_ciclos": int(mf["p95_block"]),
            "P99_bloco_ciclos": int(mf["p99_block"]),
            "FBC_bloco": round(fbc_b, 6),
            "FBC_bloco_%": round(fbc_b * 100.0, 2),
            "FBC_SM_suplementar": round(fbc_sm, 6),
            "FBC_SM_suplementar_%": round(fbc_sm * 100.0, 2),
            "InstKernel_ms": float(mf["inst_kernel_ms"]),
        })

    with open(raw_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(raw_rows[0].keys()))
        w.writeheader()
        w.writerows(raw_rows)

    with open(summary_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()))
        w.writeheader()
        w.writerows(summary_rows)

    print("\n" + "=" * 108)
    print("  RESUMO CONSOLIDADO — ETAPA 3A (VALE DOS CAVALOS-MARINHOS, 4096², MAX_ITER=5000)")
    print("=" * 108)
    for r in summary_rows:
        print(
            f"  Bloco {r['Block']:<5} | Kernel={r['Kernel_Medio_ms']:.2f} ms | "
            f"TotalGPU={r['TotalGPU_Medio_ms']:.2f} ms ({r['Speedup_vs_Seq_TotalGPU']}x vs Seq) | "
            f"FBC_bloco={r['FBC_bloco']:.4f} ({r['FBC_bloco_%']:.2f}%) | "
            f"T_max/T_min={r['T_max_bloco_ciclos']/max(r['T_min_bloco_ciclos'],1):.1f}x"
        )
    print("=" * 108 + "\n")


if __name__ == "__main__":
    main()
