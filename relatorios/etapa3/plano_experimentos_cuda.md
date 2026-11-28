# Plano Experimental — Etapa 3 (CUDA / GPU)

Documento vivo com os cabeçalhos oficiais da matriz de experimentos CUDA e o registro progressivo de cada etapa de desenvolvimento e coleta para o relatório de **DEC107 — Processamento Paralelo (UESC)**.

## Hardware de Referência
- **GPU**: NVIDIA GeForce RTX 3050 6GB Laptop GPU (Arquitetura Ampere, Compute Capability `8.6` / `sm_86`, 6144 MiB VRAM)
- **CUDA Toolkit**: `nvcc` 12.9 (Driver `576.80`)
- **CPU (Baseline Pré-CUDA)**: 13th Gen Intel Core i5-13420H (8 núcleos físicos / 12 lógicos)
- **Baseline CPU 4096² (Visão Completa, `MAX_ITER=1000`)** — fonte: [resumo_baseline_etapa3.csv](file:///home/dev/setMandelbrot/data/etapa3/resumo_baseline_etapa3.csv):
  - Sequencial (`ponto_a_ponto_v2`): `6,7226 s`
  - OpenMP (`paralelo_collapse`, `dynamic:1024`, 8 threads): `0,8589 s` (Speedup `7,83x`)
  - MPI (`mpi_estatico`, `cyclic:1`, 8 processos): `0,9456 s` (Speedup `7,11x`)

---

## Cabeçalhos Oficiais da Matriz Experimental

```markdown
| Etapa | O que testar | Configurações / Blocos | Cenário de Entrada | Coleta de FBC? | Objetivo no Relatório |
| :--- | :--- | :--- | :--- | :--- | :--- |
```

---

## Matriz de Experimentos CUDA

| Etapa | O que testar | Configurações / Blocos | Cenário de Entrada | Coleta de FBC? | Objetivo no Relatório |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **1. Memória + Tendência Simétrica** | Kernel Global vs. Kernel `__constant__` | Blocos simétricos: `8×8`, `16×16` e `32×32` | Padrão (`4096²`, `MAX_ITER=1000`) | Não *(apenas tempo)* | Comparar o acesso à memória observando a curva de tendência (`64 -> 256 -> 1024 threads`). |
| **2. Geometria Assimétrica (Coalescência)** | Vencedor de memória da Etapa 1 (`__constant__`) com blocos retangulares | Blocos assimétricos: `32×8`, `8×32` e `32×16` | Padrão (`4096²`, `MAX_ITER=1000`) | Não *(apenas tempo)* | Avaliar o ganho de alinhamento com o *warp* (32 *threads* horizontais) e coalescência na VRAM. |

*(Próximas etapas serão adicionadas a esta tabela conforme forem iniciadas.)*

---

## Resultados Consolidados — Etapa 1 (Concluída)

- **Validação de Corretude**: `12/12` pares `cuda_global == cuda_constant` (0 diferenças) e `24/24` validações IEEE-754 estritas (`--fmad=false` vs. `g++ -ffp-contract=off`) com **0 diferenças** em `512×512` e `500×500` (Full e Zoom).
- **Datasets gerados**:
  - [etapa1_cuda_raw.csv](file:///home/dev/setMandelbrot/data/etapa3/etapa1_cuda_raw.csv)
  - [resumo_etapa1_cuda.csv](file:///home/dev/setMandelbrot/data/etapa3/resumo_etapa1_cuda.csv)
  - [comparativo_etapa1_global_vs_constant.csv](file:///home/dev/setMandelbrot/data/etapa3/comparativo_etapa1_global_vs_constant.csv)
- **Gráficos gerados**:
  - [etapa1_curva_tendencia_memoria_blocos.png](file:///home/dev/setMandelbrot/relatorios/etapa3/png/etapa1_curva_tendencia_memoria_blocos.png) / `.pdf`
  - [etapa1_comparativo_paradigmas_4096.png](file:///home/dev/setMandelbrot/relatorios/etapa3/png/etapa1_comparativo_paradigmas_4096.png) / `.pdf`

| Kernel | Bloco | Threads/Bloco | Kernel Médio (ms) | CV (%) | D2H Médio (ms) | Total GPU (ms) | Speedup vs. Seq | Regs/Thread | Ocupação Teórica |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `cuda_global` | `8×8` | 64 | **379,363** | 0,00% | 10,890 | **390,314** | **17,22×** | 24 | 66,7% |
| `cuda_global` | `16×16` | 256 | 381,900 | 0,00% | 11,027 | 393,048 | 17,10× | 24 | 100,0% |
| `cuda_global` | `32×32` | 1024 | 391,466 | 0,00% | 11,129 | 402,693 | 16,69× | 24 | 66,7% |
| `cuda_constant` | `8×8` | 64 | 382,558 | 0,00% | 10,665 | 393,309 | 17,09× | 22 | 66,7% |
| `cuda_constant` | `16×16` | 256 | 385,102 | 0,00% | 10,984 | 396,144 | 16,97× | 22 | 100,0% |
| `cuda_constant` | `32×32` | 1024 | 392,686 | 0,01% | 10,756 | 403,570 | 16,66× | 22 | 66,7% |

---

## Resultados Consolidados — Etapa 2 (Concluída)

- **Kernel avaliado**: `cuda_constant` (`__constant__`, vencedor da Etapa 1), `4096²`, `MAX_ITER=1000`.
- **Validação de Corretude**: `500×500` em `32×8`, `8×32` e `32×16` com **0 diferenças** contra a referência.
- **Datasets gerados**:
  - [etapa2_cuda_raw.csv](file:///home/dev/setMandelbrot/data/etapa3/etapa2_cuda_raw.csv)
  - [resumo_etapa2_cuda.csv](file:///home/dev/setMandelbrot/data/etapa3/resumo_etapa2_cuda.csv)
  - [comparativo_etapa2_geometrias.csv](file:///home/dev/setMandelbrot/data/etapa3/comparativo_etapa2_geometrias.csv)
- **Gráficos gerados**:
  - [etapa2_geometria_assimetrica_kernel.png](file:///home/dev/setMandelbrot/relatorios/etapa3/png/etapa2_geometria_assimetrica_kernel.png) / `.pdf`
  - [etapa2_coalescencia_32x8_vs_8x32.png](file:///home/dev/setMandelbrot/relatorios/etapa3/png/etapa2_coalescencia_32x8_vs_8x32.png) / `.pdf`
  - [etapa2_tempo_total_gpu.png](file:///home/dev/setMandelbrot/relatorios/etapa3/png/etapa2_tempo_total_gpu.png) / `.pdf`

| Bloco | Threads/Bloco | Formato do Warp | Kernel Médio (ms) | CV (%) | D2H Médio (ms) | Total GPU (ms) | Speedup vs. Seq | Ocupação Teórica |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `32×8` | 256 | `32×1` (horizontal) | 447,150 | 0,01% | 11,334 | 458,587 | 12,76× | 100,0% |
| `8×32` | 256 | `8×4` (bloco compacto) | **435,784** | 0,01% | 10,889 | **446,761** | **13,09×** | 100,0% |
| `32×16` | 512 | `32×1` (horizontal) | 447,103 | 0,00% | 10,935 | 458,175 | 12,77× | 100,0% |

- **Conclusão Técnica**: Em um kernel fortemente *compute-bound* (1 única escrita `STG.E` de 4 bytes por pixel ao final de até 1000 iterações FP64), o ganho de coalescência na VRAM do warp `32×1` é desprezível frente ao custo aritmético. Por outro lado, o formato compacto `8×4` (`8×32` e `8×8`) reduz drasticamente a **divergência de warp** nas fronteiras do cardióide, superando `32×8` em **11,366 ms (`2,61%`)** mesmo mantendo exatamente os mesmos 256 threads/bloco e 100% de ocupação.


