# Benchmark de Geração do Conjunto de Mandelbrot com OpenMP

Projeto de avaliação de desempenho, escalabilidade e políticas de escalonamento paralelo utilizando **OpenMP** e **C++17**, com suíte de automação, métricas e geração de gráficos em **Python**.

> **Instituição**: Universidade Estadual de Santa Cruz (UESC)  
> **Disciplina**: DEC107 — Processamento Paralelo  
> **Autora**: Larissa de Brito Santos  

---

## 📁 Estrutura do Repositório

```text
setMandel/
├── src/                                  # Códigos-fonte em C++17 (OpenMP, MPI) e CUDA
│   ├── sequencial.cpp                    # Versão sequencial com otimização geométrica (simetria)
│   ├── ponto_a_ponto.cpp                 # Versão sequencial pura (baseline de referência)
│   ├── ponto_a_ponto_linha.cpp           # Versão sequencial orientada a linhas
│   ├── ponto_a_ponto_v2.cpp              # Versão sequencial otimizada Tipo A (escalar puro e ILP)
│   ├── paralelo.cpp                      # Paralelismo 1D com OpenMP (#pragma omp parallel for)
│   ├── paralelo_collapse.cpp             # Paralelismo 2D com OpenMP (collapse(2))
│   ├── mpi_estatico.cpp                  # MPI: Decomposição Estática (Blocos e Cíclico via MPI_Gatherv)
│   ├── mpi_dinamico.cpp                  # MPI: Dinâmico Coordenador Dedicado (Coordinator-Worker)
│   ├── mpi_dinamico_participativo.cpp    # MPI: Dinâmico Coordenador Participativo (MPI_Iprobe)
│   ├── mpi_dinamico_meia_linha.cpp       # MPI: Experimento de Granularidade Sub-Linha (Meia Linha)
│   ├── cuda_common.cuh                   # Cabeçalho comum CUDA (helpers, eventos e macros)
│   ├── cuda_global.cu                    # CUDA Etapa 1: kernel com parâmetros em memória global
│   ├── cuda_constant.cu                  # CUDA Etapas 1 e 2: kernel com __constant__ e blocos 2D
│   ├── cuda_etapa3a_fbc.cu               # CUDA Etapa 3A: coleta de divergência crítica (FBC por bloco)
│   └── comparador.cpp                    # Utilitário de validação e equivalência de matrizes PPM
│
├── scripts/                              # Suíte de automação, métricas e gráficos em Python
│   ├── compile.py                        # Compilação multiplataforma (C++, OpenMP, MPI e CUDA)
│   ├── run_tests.py                      # Automação de baterias OpenMP (Etapa 1)
│   ├── run_mpi.py                        # Automação de baterias MPI (Etapa 2)
│   ├── run_baseline_etapa3.py            # Benchmark baseline pré-CUDA (Etapa 3)
│   ├── run_etapa1_cuda.py                # Automação CUDA Etapa 1 (Global vs. Constant)
│   ├── run_etapa2_cuda.py                # Automação CUDA Etapa 2 (geometrias assimétricas 2D)
│   ├── run_etapa3a_cuda.py               # Automação CUDA Etapa 3A (divergência e FBC)
│   ├── comparar_8x8_vs_8x32.py           # Comparativo aprofundado 8x8 vs. 8x32 em múltiplos cenários
│   ├── test_corretude_mpi.py             # Validação de corretude dos binários MPI
│   ├── test_corretude_cuda.py            # Validação de corretude dos kernels CUDA vs. CPU
│   ├── metricas.py                       # Métricas estatísticas, Speedup e Eficiência (OpenMP)
│   ├── tratar_dados_mpi.py               # Tratamento e consolidação de dados MPI
│   ├── comparar_agregacoes.py            # Comparativo de agregações e métricas MPI
│   ├── gerar_csv_balanceamento.py        # Geração de CSVs de balanceamento de carga MPI
│   ├── gerar_tabelas_csv.py              # Exportação de tabelas consolidadas em CSV
│   ├── graficos.py                       # Gráficos da Etapa 1 (OpenMP)
│   ├── gerar_graficos_escalabilidade.py  # Gráficos de escalabilidade
│   ├── gerar_graficos_mpi.py             # Gráficos da Etapa 2 (MPI)
│   ├── gerar_graficos_comparativo_mpi_openmp.py # Comparativo OpenMP vs. MPI
│   ├── graficos_etapa1_cuda.py           # Gráficos CUDA Etapa 1
│   ├── graficos_etapa2_cuda.py           # Gráficos CUDA Etapa 2
│   └── graficos_etapa3a_cuda.py          # Gráficos CUDA Etapa 3A
│
├── data/                                 # Bases de dados e análises em CSV
│   ├── dateTimeExecution.csv             # Registro histórico de execuções
│   ├── dados_tratados_mpi.csv            # Dados consolidados da Etapa 2 (MPI)
│   ├── dados_tratados_ranks_mpi.csv      # Dados por rank MPI
│   ├── analise_*.csv / tabela_geral_mpi.csv / tempos_processos_mpi.csv # Análises MPI e comparativas
│   ├── etapa1/                           # Datasets e análises da Etapa 1 (OpenMP)
│   ├── etapa2/                           # Registro de execuções da Etapa 2 (MPI)
│   └── etapa3/                           # Datasets brutos, resumos e FBC da Etapa 3 (CUDA)
│
├── relatorios/                           # Relatórios técnicos e gráficos gerados
│   ├── casos_de_teste_mpi.md             # Documentação dos casos de teste MPI
│   ├── etapa1/                           # Etapa 1 (OpenMP): relatorio1.pdf, compilado, pdf/ e png/
│   ├── etapa2/                           # Etapa 2 (MPI): setMandelbrot_2.pdf, pdf/ e png/
│   └── etapa3/                           # Etapa 3 (CUDA): setMandelbrot_3.pdf, pdf/ e png/
│
├── requirements.txt                      # Dependências Python (pandas, numpy, matplotlib)
├── in.txt                                # Arquivo de configuração de entrada padrão
├── compile_flags.txt                     # Flags de compilação para análise estática/LSP
└── .gitignore                            # Regras de exclusão de binários, imagens PPM e ambientes
```

---

## 🚀 Como Compilar e Executar

### 1. Pré-requisitos e Dependências Python
Para utilizar os scripts de métricas e geração de gráficos, instale as dependências com:

```bash
pip install -r requirements.txt
```

### 2. Compilação dos Programas C++
Compile todos os programas C++ através do script Python multiplataforma:

```bash
python3 scripts/compile.py
```

### 3. Executando um Teste Manual
Configure os parâmetros no arquivo `in.txt` e execute o binário desejado:

```bash
./paralelo
# ou
./paralelo_collapse
```

Os resultados de tempo e parâmetros serão automaticamente registrados em `data/dateTimeExecution.csv` e a imagem gerada será salva em `out/`.

### 3. Automação de Baterias de Benchmarks
Para rodar todos os cenários (4096, 8192, 16384 em Full e Zoom) com 3 repetições:

```bash
python3 scripts/run_tests.py --tudo --threads 4
# ou pelo menu interativo:
python3 scripts/run_tests.py
```

### 4. Análise de Métricas (Speedup e Eficiência)
Para processar os dados do CSV, calcular Speedup/Eficiência e exportar tabelas comparativas:

```bash
python3 scripts/metricas.py --export-csv
```

### 5. Geração de Gráficos e Relatório PDF
Para gerar todos os 18 gráficos individuais (PNG/PDF) e o relatório compilado multi-páginas:

```bash
python3 scripts/graficos.py
```

Os arquivos serão exportados para a pasta `relatorios/`.

---

## 🌐 Etapa 2: Benchmarking com MPI (Relatório 2)

### 1. Pré-requisito (Instalação do OpenMPI)
Caso ainda não possua o compilador `mpicxx` e o executor `mpirun`:
```bash
# No Ubuntu / Debian:
sudo apt update && sudo apt install -y openmpi-bin libopenmpi-dev

# No Windows via MSYS2:
pacman -S mingw-w64-x86_64-msmpi
```

### 2. Compilação
Execute o script de compilação (ele detectará o `mpicxx` e compilará todas as versões MPI):
```bash
python3 scripts/compile.py
```
Ou compile manualmente:
```bash
mpicxx -O3 -ffast-math -std=c++17 -o mpi_estatico src/mpi_estatico.cpp
mpicxx -O3 -ffast-math -std=c++17 -o mpi_dinamico src/mpi_dinamico.cpp
mpicxx -O3 -ffast-math -std=c++17 -o mpi_dinamico_participativo src/mpi_dinamico_participativo.cpp
mpicxx -O3 -ffast-math -std=c++17 -o mpi_dinamico_meia_linha src/mpi_dinamico_meia_linha.cpp
```

### 3. Execução Manual com MPI
Configure os parâmetros em `in.txt` e execute com o número de processos desejado (`-np <P>`):

```bash
# 1. Execução Estática com Decomposição em Blocos Contíguos (SCHEDULE=block em in.txt)
mpirun -np 4 ./mpi_estatico

# 2. Execução Estática Intercalada / Cíclica (SCHEDULE=cyclic em in.txt)
mpirun -np 4 ./mpi_estatico

# 3. Execução Dinâmica Coordenador Dedicado (Rank 0 apenas coordena)
mpirun -np 4 ./mpi_dinamico

# 4. Execução Dinâmica Coordenador Participativo (Rank 0 também calcula pixels com MPI_Iprobe)
mpirun -np 4 ./mpi_dinamico_participativo

# 5. Execução Dinâmica de Teste com Meia-Linha (Experimento de Granularidade Fina vs Overhead)
mpirun -np 4 ./mpi_dinamico_meia_linha
```

### 4. Automação de Benchmarks MPI
Para rodar baterias completas com repetições e diferentes quantidades de processos (1, 2, 4, 8):
```bash
python3 scripts/run_mpi.py
# ou com parâmetros CLI:
python3 scripts/run_mpi.py --mode all --procs 1,2,4 --reps 3
```

---

## 🤖 Declaração de Transparência e Uso de Inteligência Artificial

Eu, **Larissa de Brito Santos**, regularmente matriculada no curso de Ciência da Computação, declaro para os devidos fins que, na elaboração do trabalho/projeto intitulado **"Benchmark de Geração do Conjunto de Mandelbrot (OpenMP, MPI e CUDA)"**, submetido como requisito para a disciplina/atividade **DEC107 — Processamento Paralelo**, adotei as seguintes práticas em relação ao uso de ferramentas de Inteligência Artificial (IA) generativa:

( ) Não utilizei ferramentas de Inteligência Artificial na concepção, desenvolvimento, programação ou redação deste trabalho.

(X) Utilizei ferramentas de Inteligência Artificial como recursos de apoio.

**Detalhamento do Uso:** **Antigravity** foi a ferramenta utilizada. O uso se deu nas seguintes etapas do projeto:

- Aceleração do desenvolvimento dos códigos-fonte e auxílio no entendimento das abstrações desenvolvidas
- Auxílio na depuração (*debugging*) de blocos específicos de código
- Geração e ajuste de scripts base para automação de testes de desempenho, métricas e geração de gráficos
- Auxílio na organização e documentação do repositório (estruturação de diretórios, `README.md`, padronização de arquivos e de mensagens de *commit*)

**Termo de Responsabilidade:** Declaro estar ciente de que ferramentas de IA não são isentas de erros, vieses ou alucinações. Sendo assim, atesto que toda a responsabilidade pela autoria, integridade, originalidade e exatidão do conteúdo submetido é exclusivamente minha. Confirmo que todo o código-fonte, dados de testes e textos gerados ou modificados com o auxílio de IA foram rigorosamente revisados, testados e validados por mim, garantindo que os resultados refletem meu próprio entendimento e esforço intelectual, sem incorrer em plágio intelectual ou acadêmico.

Ilhéus - BA, 01 de Dezembro de 2026.

**Larissa de Brito Santos**  
Matrícula: 202210349


