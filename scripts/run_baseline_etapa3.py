#!/usr/bin/env python3
"""
Bateria Base da Etapa 3 (Pré-CUDA) — Benchmark na Máquina Atual
=================================================================
Executa os campeões de cada paradigma das Etapas 1 e 2 na máquina atual
para estabelecer uma linha de base justa antes das implementações em CUDA:

  1. Melhor Sequencial : ponto_a_ponto_v2 (escalar puro, sem abstração Complex)
  2. Melhor OpenMP     : paralelo_collapse (collapse(2), dynamic:1024 / guided:1024)
  3. Melhor MPI        : mpi_estatico com SCHEDULE=cyclic (chunks ótimos por cenário)

Por padrão utiliza apenas o limite de núcleos FÍSICOS da máquina (sem SMT/Hyper-Threading).

Salva os resultados consolidados em:
  - data/etapa3/baseline_etapa3.csv         (todas as execuções individuais + checkpoint)
  - data/etapa3/resumo_baseline_etapa3.csv  (estatísticas, média aparada, Speedup e Eficiência)
"""

import argparse
import csv
import os
import platform
import re
import shutil
import statistics
import subprocess
import sys
import time
from datetime import datetime
from typing import Dict, List, Optional, Tuple

if sys.platform == "win32":
    try:
        sys.stdout.reconfigure(encoding="utf-8")
        sys.stderr.reconfigure(encoding="utf-8")
    except Exception:
        pass

# ==============================================================================
# Cenários oficiais do projeto (idênticos às Etapas 1 e 2)
# ==============================================================================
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
        "MAX_ITER": 5000,
    },
}

# Configurações campeãs extraídas de data/analise_comparativa_mpi_openmp.csv
BEST_OPENMP_BY_SCENARIO = {
    "full": ("dynamic", 1024),
    "zoom": ("guided", 1024),
}

BEST_MPI_CHUNK_BY_CONFIG = {
    ("full", 4096): 1,
    ("full", 8192): 4,
    ("full", 16384): 4,
    ("zoom", 4096): 2,
    ("zoom", 8192): 2,
    ("zoom", 16384): 1,
}


def get_root_dir() -> str:
    script_dir = os.path.dirname(os.path.abspath(__file__))
    return os.path.dirname(script_dir) if os.path.basename(script_dir) == "scripts" else script_dir


def get_physical_cores() -> int:
    """Detecta a quantidade real de núcleos físicos da CPU (sem threads lógicas/SMT)."""
    logical = os.cpu_count() or 1
    if sys.platform == "win32":
        try:
            res = subprocess.run(
                [
                    "powershell",
                    "-NoProfile",
                    "-Command",
                    "(Get-CimInstance Win32_Processor | Measure-Object -Property NumberOfCores -Sum).Sum",
                ],
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
                text=True,
                timeout=5,
            )
            if res.returncode == 0 and res.stdout.strip().isdigit():
                cores = int(res.stdout.strip())
                if 1 <= cores <= logical:
                    return cores
        except Exception:
            pass
    else:
        # Em WSL2 com CPU Intel híbrida (P-cores + E-cores), o Hyper-V expõe topologia simétrica
        # ao kernel Linux (ex: 6 cores x 2 threads para 8 físicos / 12 lógicos). Consultamos o host.
        is_wsl = False
        if os.path.isfile("/proc/version"):
            try:
                with open("/proc/version", "r", encoding="utf-8", errors="ignore") as f:
                    is_wsl = "microsoft" in f.read().lower()
            except Exception:
                pass
        if is_wsl:
            ps_bin = shutil.which("powershell.exe") or "/mnt/c/Windows/System32/WindowsPowerShell/v1.0/powershell.exe"
            if os.path.isfile(ps_bin):
                try:
                    res = subprocess.run(
                        [
                            ps_bin,
                            "-NoProfile",
                            "-Command",
                            "(Get-CimInstance Win32_Processor | Measure-Object -Property NumberOfCores -Sum).Sum",
                        ],
                        stdout=subprocess.PIPE,
                        stderr=subprocess.DEVNULL,
                        text=True,
                        timeout=6,
                    )
                    if res.returncode == 0 and res.stdout.strip().isdigit():
                        cores = int(res.stdout.strip())
                        if 1 <= cores <= logical:
                            return cores
                except Exception:
                    pass

        try:
            res = subprocess.run(
                ["lscpu", "-p=CORE,SOCKET"],
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
                text=True,
                timeout=3,
            )
            if res.returncode == 0:
                pairs = {
                    line.strip()
                    for line in res.stdout.splitlines()
                    if line.strip() and not line.startswith("#")
                }
                if pairs:
                    return len(pairs)
        except Exception:
            pass

        if os.path.isfile("/proc/cpuinfo"):
            try:
                with open("/proc/cpuinfo", "r", encoding="utf-8", errors="ignore") as f:
                    content = f.read()
                pairs = set()
                for block in content.strip().split("\n\n"):
                    phys_id = re.search(r"^physical id\s*:\s*(\d+)", block, re.M)
                    core_id = re.search(r"^core id\s*:\s*(\d+)", block, re.M)
                    if phys_id and core_id:
                        pairs.add((phys_id.group(1), core_id.group(1)))
                if pairs:
                    return len(pairs)
            except Exception:
                pass

    return max(1, logical // 2) if logical > 1 else 1


def clamp_to_physical_limit(values: List[int], physical_cores: int, label: str) -> List[int]:
    """Garante que nenhum worker ultrapasse o limite físico de núcleos da máquina."""
    clamped: List[int] = []
    warned = False
    for v in values:
        if v < 1:
            continue
        if v > physical_cores:
            warned = True
            v = physical_cores
        if v not in clamped:
            clamped.append(v)
    if warned:
        print(
            f"⚠️  [{label}] Valores acima do limite físico ({physical_cores} núcleos) "
            f"foram ajustados para {clamped} (sem threads lógicas)."
        )
    return clamped or [physical_cores]


def get_enhanced_env(machine_name: Optional[str] = None, threads: Optional[int] = None) -> dict:
    """Prepara variáveis de ambiente, incluindo caminhos comuns do MSYS2 no Windows."""
    env = os.environ.copy()
    if sys.platform == "win32":
        extra_paths = [
            r"C:\msys64\ucrt64\bin",
            r"C:\msys64\mingw64\bin",
            r"C:\Program Files\Microsoft MPI\Bin",
        ]
        existing = [p for p in extra_paths if os.path.isdir(p)]
        if existing:
            env["PATH"] = ";".join(existing) + ";" + env.get("PATH", "")

    if machine_name:
        env["COMPUTERNAME"] = machine_name
        env["HOSTNAME"] = machine_name
    if threads is not None:
        env["OMP_NUM_THREADS"] = str(threads)
    env.pop("DISPLAY", None)
    return env


def find_tool(names: List[str], env: dict) -> Optional[str]:
    for name in names:
        path = shutil.which(name, path=env.get("PATH"))
        if path:
            return path
    return None


def check_toolchain(targets: List[str], need_compile: bool, env: dict) -> Dict[str, Optional[str]]:
    tools = {
        "g++": find_tool(["g++"], env),
        "mpicxx": find_tool(["mpicxx"], env),
        "mpirun": find_tool(["mpirun", "mpiexec"], env),
    }
    missing = []
    if need_compile and ("seq" in targets or "openmp" in targets) and not tools["g++"]:
        missing.append("g++ (necessário para compilar ponto_a_ponto_v2 e paralelo_collapse)")
    if need_compile and "mpi" in targets and not tools["mpicxx"]:
        missing.append("mpicxx (necessário para compilar mpi_estatico)")
    if "mpi" in targets and not tools["mpirun"]:
        missing.append("mpirun / mpiexec (necessário para executar mpi_estatico)")

    if missing:
        print("\n❌ Ferramentas ausentes no ambiente atual:")
        for m in missing:
            print(f"   - {m}")
        print("\n💡 Como habilitar nesta máquina:")
        if sys.platform == "win32":
            print("   Opção A (WSL2 Ubuntu — recomendado para Etapa 3 com CUDA + OpenMPI):")
            print("     1. wsl --install -d Ubuntu")
            print("     2. sudo apt update && sudo apt install -y g++ openmpi-bin libopenmpi-dev python3-pandas")
            print("   Opção B (Windows nativo via MSYS2 + MS-MPI):")
            print("     1. Instalar MSYS2 (C:\\msys64) e executar:")
            print("        pacman -S --needed mingw-w64-ucrt-x86_64-gcc mingw-w64-ucrt-x86_64-msmpi")
            print("     2. Instalar Microsoft MPI (msmpisetup.exe) para ter mpiexec.exe")
        else:
            print("   sudo apt update && sudo apt install -y g++ openmpi-bin libopenmpi-dev")
        print()
    return tools


def clean_out_folder(out_dir: str, threshold: int = 2) -> None:
    """Remove arquivos PPM temporários de out/ para evitar esgotamento de disco (ex: 16K)."""
    if threshold <= 0 or not os.path.isdir(out_dir):
        return
    files = [f for f in os.listdir(out_dir) if os.path.isfile(os.path.join(out_dir, f))]
    if len(files) >= threshold:
        for f in files:
            try:
                os.remove(os.path.join(out_dir, f))
            except Exception:
                pass


def write_in_txt(filepath: str, params: dict) -> None:
    with open(filepath, "w", encoding="utf-8") as f:
        for k, v in params.items():
            f.write(f"{k}={v}\n")


def compile_targets(targets: List[str], root_dir: str, env: dict) -> bool:
    src_dir = os.path.join(root_dir, "src")
    cmds = []
    if "seq" in targets:
        cmds.append((
            "ponto_a_ponto_v2",
            f'g++ -O3 -ffp-contract=off -march=native -std=c++17 -o ponto_a_ponto_v2 "{os.path.join(src_dir, "ponto_a_ponto_v2.cpp")}"'
        ))
    if "openmp" in targets:
        cmds.append((
            "paralelo_collapse",
            f'g++ -O3 -ffp-contract=off -march=native -fopenmp -std=c++17 -o paralelo_collapse "{os.path.join(src_dir, "paralelo_collapse.cpp")}"'
        ))
    if "mpi" in targets:
        cmds.append((
            "mpi_estatico",
            f'mpicxx -O3 -ffp-contract=off -march=native -std=c++17 -o mpi_estatico "{os.path.join(src_dir, "mpi_estatico.cpp")}"'
        ))

    print("\n🔨 Compilando binários base para a máquina atual...")
    for name, cmd in cmds:
        print(f"   -> [{name}] {cmd}")
        res = subprocess.run(cmd, shell=True, cwd=root_dir, env=env)
        if res.returncode != 0:
            print(f"❌ Falha na compilação de {name} (código {res.returncode}).")
            return False
    print("✅ Compilação concluída!\n")
    return True


def parse_elapsed_from_stdout(stdout: str, fallback_wall: float) -> float:
    """Extrai o tempo puro de processamento/comunicação impresso pelo C++."""
    match = re.search(
        r"Tempo gasto(?:\s*\([^)]*\))?:\s*([0-9]+(?:\.[0-9]+)?)\s*segundos",
        stdout,
    )
    if match:
        try:
            return float(match.group(1))
        except ValueError:
            pass
    return fallback_wall


def resolve_binary_path(root_dir: str, exe_name: str) -> Optional[str]:
    candidates = [os.path.join(root_dir, exe_name)]
    if sys.platform == "win32":
        candidates.insert(0, os.path.join(root_dir, f"{exe_name}.exe"))
    for c in candidates:
        if os.path.isfile(c):
            return c
    return None


def run_single_test(
    test: dict,
    root_dir: str,
    machine_name: str,
    mpirun_bin: Optional[str],
    timeout: int = 1800,
) -> Optional[Tuple[float, float]]:
    exe_path = resolve_binary_path(root_dir, test["exe"])
    if not exe_path:
        print(f"\n   ❌ Binário '{test['exe']}' não encontrado em '{root_dir}'.")
        return None

    env = get_enhanced_env(
        machine_name=machine_name,
        threads=test["workers"] if test["paradigm"] == "openmp" else None,
    )

    if test["paradigm"] == "mpi":
        mpi_cmd = mpirun_bin or "mpirun"
        cmd = [mpi_cmd, "-np", str(test["workers"])]
        # No WSL2 com CPU Intel híbrida (8 físicos / 12 lógicos), o kernel Linux vê 6 cores virtuais x 2 threads;
        # --use-hwthread-cpus libera os slots reais para permitir -np 8 sem acionar modo oversubscribe.
        if sys.platform != "win32" and "mpirun" in os.path.basename(mpi_cmd).lower():
            cmd.append("--use-hwthread-cpus")
        cmd.append(exe_path)
    else:
        cmd = [exe_path]

    t0 = time.perf_counter()
    try:
        res = subprocess.run(
            cmd,
            cwd=root_dir,
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            timeout=timeout,
        )
    except subprocess.TimeoutExpired:
        print(f"\n   ⏳ TIMEOUT ({timeout}s) ao executar {test['exe']}")
        return None

    wall_s = time.perf_counter() - t0
    if res.returncode != 0:
        err = (res.stderr or res.stdout or "").strip()[:300]
        print(f"\n   ❌ Erro (exit {res.returncode}): {err}")
        return None

    compute_s = parse_elapsed_from_stdout(res.stdout, wall_s)
    return compute_s, wall_s


def build_test_plan(
    targets: List[str],
    sizes: List[int],
    scenarios: List[str],
    omp_threads_list: List[int],
    mpi_procs_list: List[int],
    omp_override: Optional[str] = None,
    mpi_chunk_override: Optional[int] = None,
) -> List[dict]:
    tests = []
    for sc_key in scenarios:
        sc = SCENARIOS[sc_key]
        for size in sizes:
            # 1. Melhor Sequencial: ponto_a_ponto_v2
            if "seq" in targets:
                tests.append({
                    "paradigm": "seq",
                    "label": "Sequencial (ponto_a_ponto_v2)",
                    "exe": "ponto_a_ponto_v2",
                    "scenario_key": sc_key,
                    "scenario_name": sc["name"],
                    "WIDTH": size,
                    "HEIGHT": size,
                    "MAX_ITER": sc["MAX_ITER"],
                    "RE_MIN": sc["RE_MIN"],
                    "RE_MAX": sc["RE_MAX"],
                    "IM_MIN": sc["IM_MIN"],
                    "IM_MAX": sc["IM_MAX"],
                    "SCHEDULE": "N/A",
                    "CHUNK_SIZE": 0,
                    "workers": 1,
                })

            # 2. Melhor OpenMP: paralelo_collapse
            if "openmp" in targets:
                if omp_override:
                    sched, ch_str = omp_override.split(":")
                    omp_chunk = int(ch_str)
                else:
                    sched, omp_chunk = BEST_OPENMP_BY_SCENARIO[sc_key]

                for t_count in omp_threads_list:
                    tests.append({
                        "paradigm": "openmp",
                        "label": f"OpenMP Collapse ({sched}:{omp_chunk})",
                        "exe": "paralelo_collapse",
                        "scenario_key": sc_key,
                        "scenario_name": sc["name"],
                        "WIDTH": size,
                        "HEIGHT": size,
                        "MAX_ITER": sc["MAX_ITER"],
                        "RE_MIN": sc["RE_MIN"],
                        "RE_MAX": sc["RE_MAX"],
                        "IM_MIN": sc["IM_MIN"],
                        "IM_MAX": sc["IM_MAX"],
                        "SCHEDULE": sched,
                        "CHUNK_SIZE": omp_chunk,
                        "workers": t_count,
                    })

            # 3. Melhor MPI: mpi_estatico (cyclic)
            if "mpi" in targets:
                mpi_chunk = (
                    mpi_chunk_override
                    if mpi_chunk_override is not None
                    else BEST_MPI_CHUNK_BY_CONFIG.get((sc_key, size), 2)
                )
                for p_count in mpi_procs_list:
                    tests.append({
                        "paradigm": "mpi",
                        "label": f"MPI Estático Cíclico (chunk={mpi_chunk})",
                        "exe": "mpi_estatico",
                        "scenario_key": sc_key,
                        "scenario_name": sc["name"],
                        "WIDTH": size,
                        "HEIGHT": size,
                        "MAX_ITER": sc["MAX_ITER"],
                        "RE_MIN": sc["RE_MIN"],
                        "RE_MAX": sc["RE_MAX"],
                        "IM_MIN": sc["IM_MIN"],
                        "IM_MAX": sc["IM_MAX"],
                        "SCHEDULE": "cyclic",
                        "CHUNK_SIZE": mpi_chunk,
                        "workers": p_count,
                    })
    return tests


def test_key(t: dict, machine_name: str) -> Tuple:
    return (
        machine_name.strip().lower(),
        t["exe"],
        t["scenario_key"],
        int(t["WIDTH"]),
        int(t["HEIGHT"]),
        int(t["MAX_ITER"]),
        t["SCHEDULE"].lower(),
        int(t["CHUNK_SIZE"]),
        int(t["workers"]),
    )


def load_existing_runs(csv_path: str) -> Dict[Tuple, List[float]]:
    runs: Dict[Tuple, List[float]] = {}
    if not os.path.isfile(csv_path):
        return runs
    try:
        with open(csv_path, "r", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for row in reader:
                try:
                    k = (
                        row["Machine"].strip().lower(),
                        row["Code"].strip(),
                        row["ScenarioKey"].strip(),
                        int(row["WIDTH"]),
                        int(row["HEIGHT"]),
                        int(row["MAX_ITER"]),
                        row["Schedule"].strip().lower(),
                        int(row["ChunkSize"]),
                        int(row["Workers"]),
                    )
                    runs.setdefault(k, []).append(float(row["TempoGasto_s"]))
                except (KeyError, ValueError, TypeError):
                    continue
    except Exception as e:
        print(f"⚠️  Aviso ao ler '{csv_path}': {e}")
    return runs


def append_run_csv(
    csv_path: str,
    test: dict,
    machine_name: str,
    cpu_model: str,
    physical_cores: int,
    logical_cpus: int,
    rep_idx: int,
    compute_s: float,
    wall_s: float,
) -> None:
    os.makedirs(os.path.dirname(csv_path), exist_ok=True)
    is_new = not os.path.isfile(csv_path) or os.path.getsize(csv_path) == 0
    with open(csv_path, "a", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        if is_new:
            writer.writerow([
                "DataHora",
                "Machine",
                "CPU",
                "PhysicalCores",
                "LogicalCPUs",
                "Paradigm",
                "Code",
                "ScenarioKey",
                "Scenario",
                "WIDTH",
                "HEIGHT",
                "MAX_ITER",
                "Schedule",
                "ChunkSize",
                "Workers",
                "Rep",
                "TempoGasto_s",
                "TempoWall_s",
            ])
        writer.writerow([
            datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            machine_name,
            cpu_model,
            physical_cores,
            logical_cpus,
            test["paradigm"],
            test["exe"],
            test["scenario_key"],
            test["scenario_name"],
            test["WIDTH"],
            test["HEIGHT"],
            test["MAX_ITER"],
            test["SCHEDULE"],
            test["CHUNK_SIZE"],
            test["workers"],
            rep_idx,
            f"{compute_s:.6f}",
            f"{wall_s:.6f}",
        ])


def compute_stats(times: List[float]) -> Tuple[float, float, float, int]:
    """Calcula média aparada (descarta min e max quando N >= 5) seguindo o padrão da Etapa 2."""
    if not times:
        return 0.0, 0.0, 0.0, 0
    s = sorted(times)
    used = s[1:-1] if len(s) >= 5 else s
    mean_v = statistics.mean(used)
    std_v = statistics.stdev(used) if len(used) > 1 else 0.0
    cv_pct = (std_v / mean_v * 100.0) if mean_v > 0 else 0.0
    return mean_v, std_v, cv_pct, len(used)


def export_summary_csv(
    tests: List[dict],
    runs_map: Dict[Tuple, List[float]],
    machine_name: str,
    summary_path: str,
) -> List[dict]:
    # Extrai tempos base T1 (ponto_a_ponto_v2) por (scenario_key, WIDTH)
    t1_map: Dict[Tuple[str, int], float] = {}
    for t in tests:
        if t["exe"] == "ponto_a_ponto_v2":
            vals = runs_map.get(test_key(t, machine_name), [])
            if vals:
                mean_v, _, _, _ = compute_stats(vals)
                t1_map[(t["scenario_key"], t["WIDTH"])] = mean_v

    rows = []
    for t in tests:
        vals = runs_map.get(test_key(t, machine_name), [])
        if not vals:
            continue
        mean_v, std_v, cv_pct, n_used = compute_stats(vals)
        t1 = t1_map.get((t["scenario_key"], t["WIDTH"]))
        speedup = (t1 / mean_v) if (t1 and mean_v > 0) else None
        eff_pct = (speedup / t["workers"] * 100.0) if speedup is not None else None
        rows.append({
            "Machine": machine_name,
            "Paradigm": t["paradigm"],
            "Code": t["exe"],
            "Scenario": t["scenario_name"],
            "ScenarioKey": t["scenario_key"],
            "WIDTH": t["WIDTH"],
            "Schedule": t["SCHEDULE"],
            "ChunkSize": t["CHUNK_SIZE"],
            "Workers": t["workers"],
            "N_Bruto": len(vals),
            "N_Usado": n_used,
            "T1_s": t1,
            "TempoMedio_s": mean_v,
            "Std_s": std_v,
            "CV_%": cv_pct,
            "Speedup": speedup,
            "Eficiencia_%": eff_pct,
        })

    if rows:
        os.makedirs(os.path.dirname(summary_path), exist_ok=True)
        with open(summary_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)
    return rows


def parse_int_list(value: str) -> List[int]:
    return [int(x.strip()) for x in value.split(",") if x.strip()]


def main() -> None:
    physical_cores = get_physical_cores()
    logical_cpus = os.cpu_count() or physical_cores
    default_machine = platform.node() or os.environ.get("COMPUTERNAME") or "CurrentMachine"

    parser = argparse.ArgumentParser(
        description="Bateria Base Etapa 3 (Pré-CUDA): Melhor Sequencial, Melhor OpenMP e Melhor MPI até o limite físico."
    )
    parser.add_argument(
        "--targets",
        nargs="+",
        choices=["seq", "openmp", "mpi"],
        default=["seq", "openmp", "mpi"],
        help="Paradigmas a executar (padrão: seq openmp mpi)",
    )
    parser.add_argument(
        "--sizes",
        nargs="+",
        type=int,
        default=[4096, 8192, 16384],
        help="Resoluções a testar (padrão: 4096 8192 16384)",
    )
    parser.add_argument(
        "--scenarios",
        nargs="+",
        choices=["full", "zoom"],
        default=["full", "zoom"],
        help="Cenários a testar (padrão: full zoom)",
    )
    parser.add_argument(
        "--threads",
        type=str,
        default=str(physical_cores),
        help=f"Threads OpenMP separadas por vírgula, limitadas a {physical_cores} físicos (padrão: {physical_cores})",
    )
    parser.add_argument(
        "--procs",
        type=str,
        default=str(physical_cores),
        help=f"Processos MPI separados por vírgula, limitados a {physical_cores} físicos (padrão: {physical_cores})",
    )
    parser.add_argument(
        "--omp-schedule",
        type=str,
        default=None,
        help="Sobrescrever schedule:chunk do OpenMP (ex: dynamic:1024). Padrão: ótimo por cenário",
    )
    parser.add_argument(
        "--mpi-chunk",
        type=int,
        default=None,
        help="Sobrescrever chunk do MPI cíclico (ex: 2). Padrão: ótimo por cenário/resolução",
    )
    parser.add_argument(
        "--reps",
        type=int,
        default=5,
        help="Repetições por configuração (padrão: 5, compatível com média aparada da Etapa 2)",
    )
    parser.add_argument(
        "--rapido",
        action="store_true",
        help="Teste rápido de verificação: apenas 4096x4096, cenário full, 1 repetição",
    )
    parser.add_argument(
        "--machine",
        type=str,
        default=default_machine,
        help=f"Identificador da máquina no CSV (padrão: {default_machine})",
    )
    parser.add_argument("--no-compile", action="store_true", help="Não recompilar os binários")
    parser.add_argument("--force", "-f", action="store_true", help="Ignorar execuções já registradas no CSV da Etapa 3")
    parser.add_argument("--dry-run", action="store_true", help="Apenas exibir o plano de execução e checar compiladores")
    parser.add_argument("--timeout", type=int, default=1800, help="Timeout por execução em segundos (padrão: 1800)")
    parser.add_argument(
        "--max-out-files",
        type=int,
        default=2,
        help="Limpar pasta out/ ao atingir N arquivos (padrão: 2; 0 desativa)",
    )

    args = parser.parse_args()

    if args.rapido:
        args.sizes = [4096]
        args.scenarios = ["full"]
        args.reps = 1

    omp_threads_list = clamp_to_physical_limit(
        parse_int_list(args.threads), physical_cores, "OpenMP"
    )
    mpi_procs_list = clamp_to_physical_limit(
        parse_int_list(args.procs), physical_cores, "MPI"
    )

    root_dir = get_root_dir()
    csv_path = os.path.join(root_dir, "data", "etapa3", "baseline_etapa3.csv")
    summary_path = os.path.join(root_dir, "data", "etapa3", "resumo_baseline_etapa3.csv")
    in_txt_path = os.path.join(root_dir, "in.txt")
    out_dir = os.path.join(root_dir, "out")

    cpu_model = platform.processor() or platform.machine() or "UnknownCPU"

    tests = build_test_plan(
        targets=args.targets,
        sizes=args.sizes,
        scenarios=args.scenarios,
        omp_threads_list=omp_threads_list,
        mpi_procs_list=mpi_procs_list,
        omp_override=args.omp_schedule,
        mpi_chunk_override=args.mpi_chunk,
    )

    existing_runs = {} if args.force else load_existing_runs(csv_path)

    print("\n" + "=" * 78)
    print("  BATERIA BASE ETAPA 3 (PRÉ-CUDA) — MELHORES DE CADA PARADIGMA")
    print("=" * 78)
    print(f"  Máquina        : {args.machine} ({platform.system()} {platform.release()})")
    print(f"  CPU / Núcleos  : {cpu_model} ({physical_cores} físicos / {logical_cpus} lógicos)")
    print(f"  Limite Paralelo: até {physical_cores} núcleos físicos (sem threads lógicas)")
    print(f"  Resoluções     : {args.sizes}")
    print(f"  Cenários       : {args.scenarios}")
    print(f"  OpenMP Threads : {omp_threads_list if 'openmp' in args.targets else 'desativado'}")
    print(f"  MPI Processos  : {mpi_procs_list if 'mpi' in args.targets else 'desativado'}")
    print(f"  Repetições     : {args.reps}")
    print(f"  Configurações  : {len(tests)} ({len(tests) * args.reps} execuções totais)")
    print(f"  CSV Saída      : {os.path.relpath(csv_path, root_dir)}")
    print("=" * 78)

    env = get_enhanced_env(machine_name=args.machine)
    tools = check_toolchain(args.targets, need_compile=not args.no_compile, env=env)

    if args.dry_run:
        print("\n📋 PLANO DE EXECUÇÃO (DRY-RUN):")
        for idx, t in enumerate(tests, 1):
            done = len(existing_runs.get(test_key(t, args.machine), []))
            print(
                f"  [{idx:02d}] {t['exe']:<18} | {t['scenario_name']:<15} | "
                f"{t['WIDTH']}x{t['HEIGHT']:<5} | {t['SCHEDULE']}:{t['CHUNK_SIZE']:<4} | "
                f"workers={t['workers']:<2} | histórico: {done}/{args.reps}"
            )
        return

    if (
        (not args.no_compile and ("seq" in args.targets or "openmp" in args.targets) and not tools["g++"])
        or (not args.no_compile and "mpi" in args.targets and not tools["mpicxx"])
        or ("mpi" in args.targets and not tools["mpirun"])
    ):
        sys.exit(1)

    if not args.no_compile:
        if not compile_targets(args.targets, root_dir, env):
            sys.exit(1)

    # Backup do in.txt original para restaurar ao finalizar
    in_backup = None
    if os.path.isfile(in_txt_path):
        with open(in_txt_path, "r", encoding="utf-8") as f:
            in_backup = f.read()

    t_battery_start = time.perf_counter()
    try:
        clean_out_folder(out_dir, threshold=args.max_out_files)

        for idx, t in enumerate(tests, 1):
            k = test_key(t, args.machine)
            done_times = existing_runs.get(k, [])
            needed = max(0, args.reps - len(done_times))

            if needed == 0:
                avg_prev, _, _, _ = compute_stats(done_times)
                print(
                    f"⏩ [{idx:02d}/{len(tests)}] {t['label']:<34} | {t['scenario_name']:<15} | "
                    f"{t['WIDTH']}x{t['HEIGHT']} | w={t['workers']} -> JÁ CONCLUÍDO ({len(done_times)}/{args.reps}, média={avg_prev:.2f}s)"
                )
                continue

            print(
                f"\n📌 [{idx:02d}/{len(tests)}] {t['label']:<34} | {t['scenario_name']:<15} | "
                f"{t['WIDTH']}x{t['HEIGHT']} | workers={t['workers']} (rodando {needed}/{args.reps})"
            )

            write_in_txt(in_txt_path, {
                "WIDTH": t["WIDTH"],
                "HEIGHT": t["HEIGHT"],
                "MAX_ITER": t["MAX_ITER"],
                "RE_MIN": t["RE_MIN"],
                "RE_MAX": t["RE_MAX"],
                "IM_MIN": t["IM_MIN"],
                "IM_MAX": t["IM_MAX"],
                "SCHEDULE": t["SCHEDULE"],
                "CHUNK_SIZE": t["CHUNK_SIZE"],
                "THREADS": t["workers"],
                "ETAPA": 3,
                "SAVE_IMAGE": 0,
            })

            for rep in range(len(done_times) + 1, args.reps + 1):
                print(f"   -> Repetição {rep}/{args.reps}... ", end="", flush=True)
                result = run_single_test(
                    t, root_dir, args.machine, tools["mpirun"], timeout=args.timeout
                )
                if result is None:
                    print("FALHOU")
                else:
                    compute_s, wall_s = result
                    append_run_csv(
                        csv_path,
                        t,
                        args.machine,
                        cpu_model,
                        physical_cores,
                        logical_cpus,
                        rep,
                        compute_s,
                        wall_s,
                    )
                    existing_runs.setdefault(k, []).append(compute_s)
                    print(f"OK ({compute_s:.3f}s | wall {wall_s:.3f}s)")

                clean_out_folder(out_dir, threshold=args.max_out_files)

            cur_vals = existing_runs.get(k, [])
            if cur_vals:
                mean_v, std_v, cv_pct, _ = compute_stats(cur_vals)
                print(f"   ⭐ Consolidado: {mean_v:.3f}s ± {std_v:.3f}s (CV={cv_pct:.2f}%)")
    finally:
        if in_backup is not None:
            with open(in_txt_path, "w", encoding="utf-8") as f:
                f.write(in_backup)

    rows = export_summary_csv(tests, existing_runs, args.machine, summary_path)
    total_wall = time.perf_counter() - t_battery_start

    print("\n" + "=" * 98)
    print(f"🎉 BATERIA BASE FINALIZADA EM {total_wall / 60:.2f} min ({total_wall:.1f}s)")
    print(f"   Dados brutos : {os.path.relpath(csv_path, root_dir)}")
    print(f"   Resumo       : {os.path.relpath(summary_path, root_dir)}")
    print("=" * 98)
    if rows:
        print(
            f"{'Código':<18} | {'Cenário':<15} | {'Res':<5} | {'Sched:Chunk':<13} | "
            f"{'W':<3} | {'N':<5} | {'Tempo (s)':<10} | {'Speedup':<8} | {'Ef.(%)':<7}"
        )
        print("-" * 98)
        for r in rows:
            sp_str = f"{r['Speedup']:.2f}x" if r["Speedup"] is not None else "—"
            ef_str = f"{r['Eficiencia_%']:.1f}%" if r["Eficiencia_%"] is not None else "—"
            sc_str = f"{r['Schedule']}:{r['ChunkSize']}"
            n_str = f"{r['N_Usado']}/{r['N_Bruto']}"
            print(
                f"{r['Code']:<18} | {r['Scenario']:<15} | {r['WIDTH']:<5} | {sc_str:<13} | "
                f"{r['Workers']:<3} | {n_str:<5} | {r['TempoMedio_s']:<10.3f} | {sp_str:<8} | {ef_str:<7}"
            )
    print("=" * 98 + "\n")


if __name__ == "__main__":
    main()
