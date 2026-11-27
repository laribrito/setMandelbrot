#!/usr/bin/env python3
"""
Suíte de Testes de Corretude — Mandelbrot CUDA (Etapa 1)
==============================================================================
Valida pixel a pixel os binários oficiais de produção (compilados em IEEE-754
estrito: -ffp-contract=off na CPU e --fmad=false no CUDA) nos blocos simétricos
8x8, 16x16 e 32x32, resoluções 512x512 e 500x500, cenários Full e Zoom:

  - Exige 0 diferenças (igualdade bit-a-bit) entre cada kernel CUDA e a
    referência serial CPU (ponto_a_ponto_v2).
  - Exige 0 diferenças entre cuda_global e cuda_constant.
"""

import glob
import os
import re
import shutil
import subprocess
import sys
import tempfile

SCENARIOS = {
    "full": {
        "name": "Visao Completa",
        "RE_MIN": -2.0,
        "RE_MAX": 1.0,
        "IM_MIN": -1.5,
        "IM_MAX": 1.5,
        "MAX_ITER": 1000,
    },
    "zoom": {
        "name": "Zoom (Seahorse)",
        "RE_MIN": -0.745144,
        "RE_MAX": -0.742144,
        "IM_MIN": 0.130326,
        "IM_MAX": 0.133326,
        "MAX_ITER": 1000,
    },
}

SYMMETRIC_BLOCKS = [(8, 8), (16, 16), (32, 32)]
RESOLUTIONS = [512, 500]


def get_root_dir() -> str:
    script_dir = os.path.dirname(os.path.abspath(__file__))
    return os.path.dirname(script_dir) if os.path.basename(script_dir) == "scripts" else script_dir


def write_in_txt(filepath: str, params: dict) -> None:
    with open(filepath, "w", encoding="utf-8") as f:
        for k, v in params.items():
            f.write(f"{k}={v}\n")


def find_latest_file(pattern: str):
    files = glob.glob(pattern)
    return max(files, key=os.path.getmtime) if files else None


def compare_tables(comparador_bin: str, file_a: str, file_b: str, cwd: str):
    res = subprocess.run(
        [comparador_bin, file_a, file_b],
        cwd=cwd,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    if "Sucesso! As duas matrizes sao EXATAMENTE iguais." in res.stdout:
        return True, 0
    m = re.search(r"encontradas\s+(\d+)\s+diferencas", res.stdout)
    diffs = int(m.group(1)) if m else -1
    return False, diffs


def main() -> None:
    root_dir = get_root_dir()
    in_txt_path = os.path.join(root_dir, "in.txt")
    legacy_csv_path = os.path.join(root_dir, "data", "dateTimeExecution.csv")

    comparador_bin = os.path.join(root_dir, "comparador")
    ref_bin = os.path.join(root_dir, "ponto_a_ponto_v2")
    cuda_bins = {
        "cuda_global": os.path.join(root_dir, "cuda_global"),
        "cuda_constant": os.path.join(root_dir, "cuda_constant"),
    }

    for name, path in [("comparador", comparador_bin), ("ponto_a_ponto_v2", ref_bin), *cuda_bins.items()]:
        if not os.path.isfile(path):
            print(f"❌ Binário '{name}' não encontrado em '{path}'. Execute scripts/compile.py primeiro.")
            sys.exit(1)

    in_backup = open(in_txt_path, "r", encoding="utf-8").read() if os.path.isfile(in_txt_path) else None
    csv_backup = open(legacy_csv_path, "r", encoding="utf-8").read() if os.path.isfile(legacy_csv_path) else None

    exact_vs_cpu = 0
    total_cpu_checks = 0
    exact_gpu_pair = 0
    failures = []

    print("=" * 88)
    print("  SUÍTE DE VALIDAÇÃO DE CORRETUDE — CUDA ETAPA 1 (IEEE-754 ESTRITO)")
    print(f"  Resoluções: {RESOLUTIONS} | Blocos: {SYMMETRIC_BLOCKS} | Cenários: {list(SCENARIOS.keys())}")
    print("=" * 88)

    with tempfile.TemporaryDirectory() as tmpdir:
        try:
            for sc_key, sc in SCENARIOS.items():
                for size in RESOLUTIONS:
                    total_pixels = size * size
                    print(f"\n📌 Cenário: {sc['name']} | Resolução: {size}x{size} ({total_pixels:,} pixels)")

                    write_in_txt(in_txt_path, {
                        "WIDTH": size,
                        "HEIGHT": size,
                        "MAX_ITER": sc["MAX_ITER"],
                        "RE_MIN": sc["RE_MIN"],
                        "RE_MAX": sc["RE_MAX"],
                        "IM_MIN": sc["IM_MIN"],
                        "IM_MAX": sc["IM_MAX"],
                        "SAVE_IMAGE": 1,
                    })

                    subprocess.run([ref_bin], cwd=root_dir, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, check=True)
                    latest = find_latest_file(os.path.join(root_dir, "out", "mandelbrot_pap_v2_*_table.ppm"))
                    ref_table = os.path.join(tmpdir, f"ref_cpu_{sc_key}_{size}.ppm")
                    shutil.move(latest, ref_table)
                    img_cand = latest.replace("_table.ppm", "_img.ppm")
                    if os.path.isfile(img_cand):
                        os.remove(img_cand)

                    for bx, by in SYMMETRIC_BLOCKS:
                        gpu_tables = {}
                        for cname, cbin in cuda_bins.items():
                            tpath = os.path.join(tmpdir, f"{cname}_{sc_key}_{size}_{bx}x{by}.ppm")
                            cmd = [
                                cbin,
                                "--width", str(size), "--height", str(size), "--max-iter", str(sc["MAX_ITER"]),
                                "--re-min", str(sc["RE_MIN"]), "--re-max", str(sc["RE_MAX"]),
                                "--im-min", str(sc["IM_MIN"]), "--im-max", str(sc["IM_MAX"]),
                                "--block-x", str(bx), "--block-y", str(by),
                                "--warmup", "0", "--save-image", "0", "--no-csv", "--table-out", tpath,
                            ]
                            res = subprocess.run(cmd, cwd=root_dir, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
                            if res.returncode != 0:
                                failures.append(f"{cname} {sc_key} {size} {bx}x{by}: {res.stderr[:180]}")
                                continue
                            gpu_tables[cname] = tpath

                            total_cpu_checks += 1
                            ok, diffs = compare_tables(comparador_bin, ref_table, tpath, root_dir)
                            if ok:
                                exact_vs_cpu += 1
                            else:
                                failures.append(f"{cname} vs CPU ({sc_key} {size} {bx}x{by}): {diffs} difs")
                                print(f"   ❌ [{bx}x{by:<2}] {cname} vs CPU: {diffs} diferenças")

                        if "cuda_global" in gpu_tables and "cuda_constant" in gpu_tables:
                            pair_ok, pair_diffs = compare_tables(
                                comparador_bin, gpu_tables["cuda_global"], gpu_tables["cuda_constant"], root_dir
                            )
                            if pair_ok:
                                exact_gpu_pair += 1
                                print(
                                    f"   ✅ [{bx}x{by:<2}] cuda_global == cuda_constant == CPU "
                                    f"(0 diferenças em {total_pixels:,} pixels)"
                                )
                            else:
                                failures.append(f"Global != Constant ({sc_key} {size} {bx}x{by}): {pair_diffs} difs")
                                print(f"   ❌ [{bx}x{by:<2}] Global != Constant ({pair_diffs} difs)")
        finally:
            if in_backup is not None:
                with open(in_txt_path, "w", encoding="utf-8") as f:
                    f.write(in_backup)
            if csv_backup is not None:
                with open(legacy_csv_path, "w", encoding="utf-8") as f:
                    f.write(csv_backup)

    expected_pairs = len(SCENARIOS) * len(RESOLUTIONS) * len(SYMMETRIC_BLOCKS)
    print("\n" + "=" * 88)
    print("  RESUMO FINAL DE CORRETUDE CUDA — ETAPA 1 (BINÁRIOS OFICIAIS)")
    print("=" * 88)
    print(f"  GPU == CPU bit-a-bit (0 difs)          : {exact_vs_cpu}/{total_cpu_checks}")
    print(f"  cuda_global == cuda_constant (0 difs)  : {exact_gpu_pair}/{expected_pairs}")
    print(f"  Falhas                                 : {len(failures)}")
    if failures:
        for f in failures:
            print(f"   - {f}")
        sys.exit(1)
    print("  🏆 SUCESSO TOTAL: 0% de divergência (igualdade exata) nos binários oficiais!")
    print("=" * 88 + "\n")


if __name__ == "__main__":
    main()
