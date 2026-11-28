import os
import subprocess
import sys

def main():
    # Encontra a raiz do repositório (onde está a pasta src)
    script_dir = os.path.dirname(os.path.abspath(__file__))
    root_dir = os.path.dirname(script_dir) if os.path.basename(script_dir) == "scripts" else script_dir

    src_dir = os.path.join(root_dir, "src")
    if not os.path.isdir(src_dir):
        src_dir = root_dir

    cmds = [
        f"g++ -O3 -ffp-contract=off -march=native -o sequencial \"{os.path.join(src_dir, 'sequencial.cpp')}\"",
        f"g++ -O3 -ffp-contract=off -march=native -std=c++17 -o ponto_a_ponto \"{os.path.join(src_dir, 'ponto_a_ponto.cpp')}\"",
        f"g++ -O3 -ffp-contract=off -march=native -std=c++17 -o ponto_a_ponto_linha \"{os.path.join(src_dir, 'ponto_a_ponto_linha.cpp')}\"",
        f"g++ -O3 -ffp-contract=off -march=native -std=c++17 -o ponto_a_ponto_v2 \"{os.path.join(src_dir, 'ponto_a_ponto_v2.cpp')}\"",
        f"g++ -O3 -ffp-contract=off -march=native -fopenmp -std=c++17 -o paralelo \"{os.path.join(src_dir, 'paralelo.cpp')}\"",
        f"g++ -O3 -ffp-contract=off -march=native -fopenmp -std=c++17 -o paralelo_collapse \"{os.path.join(src_dir, 'paralelo_collapse.cpp')}\"",
        f"g++ -O3 -o comparador \"{os.path.join(src_dir, 'comparador.cpp')}\"",
    ]

    import shutil
    has_mpicxx = shutil.which("mpicxx") is not None
    if has_mpicxx:
        cmds.append(f"mpicxx -O3 -ffp-contract=off -march=native -std=c++17 -o mpi_estatico \"{os.path.join(src_dir, 'mpi_estatico.cpp')}\"")
        cmds.append(f"mpicxx -O3 -ffp-contract=off -march=native -std=c++17 -o mpi_dinamico \"{os.path.join(src_dir, 'mpi_dinamico.cpp')}\"")
        cmds.append(f"mpicxx -O3 -ffp-contract=off -march=native -std=c++17 -o mpi_dinamico_participativo \"{os.path.join(src_dir, 'mpi_dinamico_participativo.cpp')}\"")
        cmds.append(f"mpicxx -O3 -ffp-contract=off -march=native -std=c++17 -o mpi_dinamico_meia_linha \"{os.path.join(src_dir, 'mpi_dinamico_meia_linha.cpp')}\"")

    has_nvcc = shutil.which("nvcc") is not None
    if has_nvcc:
        cuda_targets = [
            ("cuda_global", "cuda_global.cu"),
            ("cuda_constant", "cuda_constant.cu"),
            ("cuda_etapa3a_fbc", "cuda_etapa3a_fbc.cu"),
        ]
        for out_bin, src_file in cuda_targets:
            full_src = os.path.join(src_dir, src_file)
            if os.path.isfile(full_src):
                cmds.append(
                    f"nvcc -O3 -arch=native --fmad=false -std=c++17 -Xptxas=-v -o {out_bin} \"{full_src}\""
                )
    
    # Adicionando o mingw64 ao PATH dinamicamente apenas no Windows para o g++ encontrar suas DLLs
    env = os.environ.copy()
    if sys.platform == "win32":
        env["PATH"] = "C:\\msys64\\mingw64\\bin;" + env.get("PATH", "")
    
    try:
        for cmd in cmds:
            print(f"Executando: {cmd}")
            subprocess.run(cmd, check=True, shell=True, env=env, cwd=root_dir)
        print("✅ Compilação concluída com sucesso.")
        if not has_mpicxx:
            print("\n⚠️  Aviso: 'mpicxx' não foi detectado no sistema.")
            print("   Para compilar os programas do Relatório 2 (MPI), instale o OpenMPI:")
            print("   - Linux (Ubuntu/Debian): sudo apt update && sudo apt install -y openmpi-bin libopenmpi-dev")
            print("   - Windows (MSYS2): pacman -S mingw-w64-x86_64-msmpi\n")
        if not has_nvcc:
            print("\n⚠️  Aviso: 'nvcc' não foi detectado no sistema.")
            print("   Instale o CUDA Toolkit para compilar os alvos CUDA da Etapa 3.\n")
    except subprocess.CalledProcessError as e:
        print(f"[ERRO] Erro durante a compilacao: {e}")
        sys.exit(e.returncode)

if __name__ == "__main__":
    main()
