#ifndef CUDA_COMMON_CUH
#define CUDA_COMMON_CUH

#include <cuda_runtime.h>
#include <iostream>
#include <fstream>
#include <iomanip>
#include <sstream>
#include <string>
#include <vector>
#include <cmath>
#include <chrono>
#include <ctime>
#include <cstdlib>
#include <filesystem>

// ==============================================================================
// Verificação rigorosa de erros da API CUDA
// ==============================================================================
#define CUDA_CHECK(call)                                                       \
    do {                                                                       \
        cudaError_t err__ = (call);                                            \
        if (err__ != cudaSuccess) {                                            \
            std::cerr << "[CUDA ERRO] " << __FILE__ << ":" << __LINE__         \
                      << " -> " << cudaGetErrorString(err__)                   \
                      << " (codigo " << static_cast<int>(err__) << ")\n";      \
            std::exit(EXIT_FAILURE);                                           \
        }                                                                      \
    } while (0)

// ==============================================================================
// Estrutura de parâmetros somente-leitura para os kernels Mandelbrot
// Alinhada explicitamente em múltiplos de 8 bytes (56 bytes no total)
// ==============================================================================
struct alignas(8) MandelbrotParams {
    int width;
    int height;
    int max_iter;
    int _pad;
    double re_min;
    double im_max;
    double tam_pixel_re;
    double tam_pixel_im;
    double escape_sq;
};

struct RGB {
    int r, g, b;
};

inline RGB getPaletteColor(double t_base) {
    double t = std::cbrt(t_base);
    int r = static_cast<int>(9.0 * (1.0 - t) * t * t * t * 255.0);
    int g = static_cast<int>(15.0 * (1.0 - t) * (1.0 - t) * t * t * 255.0);
    int b = static_cast<int>(8.5 * (1.0 - t) * (1.0 - t) * (1.0 - t) * t * 255.0);
    return {r, g, b};
}

// ==============================================================================
// Configuração de execução (lida de in.txt e sobrescrita opcionalmente via CLI)
// ==============================================================================
struct CudaConfig {
    int width = 4096;
    int height = 4096;
    int maxIter = 1000;
    double reMin = -2.0;
    double reMax = 1.0;
    double imMin = -1.5;
    double imMax = 1.5;
    int blockX = 16;
    int blockY = 16;
    int etapa = 3;
    int warmupRuns = 1;
    bool saveImage = false;
    bool logCsv = true;
    std::string tableOutOverride;
};

inline std::string trimStr(const std::string& s) {
    size_t start = s.find_first_not_of(" \t\r\n");
    if (start == std::string::npos) return "";
    size_t end = s.find_last_not_of(" \t\r\n");
    return s.substr(start, end - start + 1);
}

inline CudaConfig loadCudaConfig(int argc, char* argv[]) {
    CudaConfig cfg;

    // 1. Leitura padrão do arquivo in.txt (compatível com Etapas 1 e 2)
    std::ifstream inFile("in.txt");
    if (inFile.is_open()) {
        std::string line;
        while (std::getline(inFile, line)) {
            std::string trimmed = trimStr(line);
            if (trimmed.empty() || trimmed[0] == '#') continue;
            size_t pos = trimmed.find('=');
            if (pos != std::string::npos) {
                std::string key = trimStr(trimmed.substr(0, pos));
                std::string value = trimStr(trimmed.substr(pos + 1));

                if      (key == "WIDTH")      cfg.width      = std::stoi(value);
                else if (key == "HEIGHT")     cfg.height     = std::stoi(value);
                else if (key == "MAX_ITER")   cfg.maxIter    = std::stoi(value);
                else if (key == "RE_MIN")     cfg.reMin      = std::stod(value);
                else if (key == "RE_MAX")     cfg.reMax      = std::stod(value);
                else if (key == "IM_MIN")     cfg.imMin      = std::stod(value);
                else if (key == "IM_MAX")     cfg.imMax      = std::stod(value);
                else if (key == "BLOCK_X")    cfg.blockX     = std::stoi(value);
                else if (key == "BLOCK_Y")    cfg.blockY     = std::stoi(value);
                else if (key == "ETAPA")      cfg.etapa      = std::stoi(value);
                else if (key == "WARMUP")     cfg.warmupRuns = std::stoi(value);
                else if (key == "SAVE_IMAGE") cfg.saveImage  = (std::stoi(value) != 0);
            }
        }
        inFile.close();
    } else {
        std::cerr << "Aviso: Nao foi possivel abrir in.txt. Utilizando parametros padroes (4096x4096, 16x16).\n";
    }

    // 2. Sobrescrita opcional via linha de comando (útil para automação e testes)
    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        auto needVal = [&](const std::string& flag) -> std::string {
            if (i + 1 >= argc) {
                std::cerr << "Erro: argumento ausente para " << flag << "\n";
                std::exit(EXIT_FAILURE);
            }
            return argv[++i];
        };

        if      (arg == "--width")      cfg.width      = std::stoi(needVal(arg));
        else if (arg == "--height")     cfg.height     = std::stoi(needVal(arg));
        else if (arg == "--max-iter")   cfg.maxIter    = std::stoi(needVal(arg));
        else if (arg == "--re-min")     cfg.reMin      = std::stod(needVal(arg));
        else if (arg == "--re-max")     cfg.reMax      = std::stod(needVal(arg));
        else if (arg == "--im-min")     cfg.imMin      = std::stod(needVal(arg));
        else if (arg == "--im-max")     cfg.imMax      = std::stod(needVal(arg));
        else if (arg == "--block-x")    cfg.blockX     = std::stoi(needVal(arg));
        else if (arg == "--block-y")    cfg.blockY     = std::stoi(needVal(arg));
        else if (arg == "--warmup")     cfg.warmupRuns = std::stoi(needVal(arg));
        else if (arg == "--etapa")      cfg.etapa      = std::stoi(needVal(arg));
        else if (arg == "--save-image") cfg.saveImage  = (std::stoi(needVal(arg)) != 0);
        else if (arg == "--no-csv")     cfg.logCsv     = false;
        else if (arg == "--table-out")  cfg.tableOutOverride = needVal(arg);
        else if (arg == "--help" || arg == "-h") {
            std::cout << "Uso: " << argv[0] << " [opcoes]\n"
                      << "  --width N        Largura da imagem (padrao: in.txt ou 4096)\n"
                      << "  --height N       Altura da imagem (padrao: in.txt ou 4096)\n"
                      << "  --max-iter N     Iteracoes maximas (padrao: in.txt ou 1000)\n"
                      << "  --block-x N      Threads no eixo X do bloco (ex: 8, 16, 32)\n"
                      << "  --block-y N      Threads no eixo Y do bloco (ex: 8, 16, 32)\n"
                      << "  --warmup N       Execucoes de aquecimento nao cronometradas (padrao: 1)\n"
                      << "  --save-image 0|1 Salvar tabela e imagem PPM (padrao: 0)\n"
                      << "  --table-out PATH Caminho especifico para salvar tabela de iteracoes\n"
                      << "  --no-csv         Nao gravar em data/etapa3/dateTimeExecution.csv\n";
            std::exit(EXIT_SUCCESS);
        }
    }

    return cfg;
}

inline MandelbrotParams makeParams(const CudaConfig& cfg) {
    MandelbrotParams p{};
    p.width = cfg.width;
    p.height = cfg.height;
    p.max_iter = cfg.maxIter;
    p._pad = 0;
    p.re_min = cfg.reMin;
    p.im_max = cfg.imMax;
    p.tam_pixel_re = (cfg.reMax - cfg.reMin) / static_cast<double>(cfg.width);
    p.tam_pixel_im = (cfg.imMax - cfg.imMin) / static_cast<double>(cfg.height);
    p.escape_sq = 4.0;
    return p;
}

inline void validateBlockConfig(const CudaConfig& cfg, const cudaDeviceProp& prop) {
    if (cfg.width <= 0 || cfg.height <= 0 || cfg.maxIter <= 0) {
        std::cerr << "[ERRO] WIDTH, HEIGHT e MAX_ITER devem ser positivos.\n";
        std::exit(EXIT_FAILURE);
    }
    if (cfg.blockX <= 0 || cfg.blockY <= 0) {
        std::cerr << "[ERRO] BLOCK_X e BLOCK_Y devem ser positivos.\n";
        std::exit(EXIT_FAILURE);
    }
    int blockThreads = cfg.blockX * cfg.blockY;
    if (blockThreads > prop.maxThreadsPerBlock ||
        cfg.blockX > prop.maxThreadsDim[0] ||
        cfg.blockY > prop.maxThreadsDim[1]) {
        std::cerr << "[ERRO] Bloco " << cfg.blockX << "x" << cfg.blockY
                  << " (" << blockThreads << " threads) excede o limite da GPU ("
                  << prop.maxThreadsPerBlock << " threads/bloco).\n";
        std::exit(EXIT_FAILURE);
    }
}

struct CudaTimings {
    float h2d_ms = 0.0f;
    float kernel_ms = 0.0f;
    float d2h_ms = 0.0f;
    float total_gpu_ms = 0.0f;
    double total_wall_s = 0.0;
};

struct KernelStats {
    int numRegs = 0;
    size_t constSizeBytes = 0;
    size_t localSizeBytes = 0;
    size_t sharedSizeBytes = 0;
    int maxActiveBlocksPerSM = 0;
    double theoreticalOccupancyPct = 0.0;
};

template <typename KernelFunc>
inline KernelStats queryKernelStats(KernelFunc kernel, int blockThreads, const cudaDeviceProp& prop) {
    KernelStats st{};
    cudaFuncAttributes attr{};
    CUDA_CHECK(cudaFuncGetAttributes(&attr, kernel));
    st.numRegs = attr.numRegs;
    st.constSizeBytes = attr.constSizeBytes;
    st.localSizeBytes = attr.localSizeBytes;
    st.sharedSizeBytes = attr.sharedSizeBytes;

    CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(
        &st.maxActiveBlocksPerSM, kernel, blockThreads, 0));

    int activeThreadsPerSM = st.maxActiveBlocksPerSM * blockThreads;
    st.theoreticalOccupancyPct =
        (prop.maxThreadsPerMultiProcessor > 0)
            ? (100.0 * static_cast<double>(activeThreadsPerSM) /
               static_cast<double>(prop.maxThreadsPerMultiProcessor))
            : 0.0;
    return st;
}

inline void saveOutputsIfRequested(const CudaConfig& cfg,
                                   const std::string& codeName,
                                   const std::vector<int>& h_temps,
                                   int executionNum) {
    if (!cfg.saveImage && cfg.tableOutOverride.empty()) return;

    std::filesystem::create_directories("out");
    std::string blockTag = std::to_string(cfg.blockX) + "x" + std::to_string(cfg.blockY);
    std::string prefix = "out/mandelbrot_" + codeName + "_" + blockTag + "_" + std::to_string(executionNum);
    std::string tableFilename = cfg.tableOutOverride.empty() ? (prefix + "_table.ppm") : cfg.tableOutOverride;

    {
        std::filesystem::path p(tableFilename);
        if (p.has_parent_path()) {
            std::filesystem::create_directories(p.parent_path());
        }
        std::ofstream tableFile(tableFilename);
        if (tableFile.is_open()) {
            for (int j = 0; j < cfg.height; ++j) {
                const int rowOffset = j * cfg.width;
                for (int i = 0; i < cfg.width; ++i) {
                    tableFile << h_temps[rowOffset + i] << (i == cfg.width - 1 ? "" : " ");
                }
                tableFile << "\n";
            }
            tableFile.close();
            std::cout << "Tabela de iteracoes salva com sucesso em '" << tableFilename << "'\n";
        } else {
            std::cerr << "Erro ao abrir " << tableFilename << " para escrita.\n";
        }
    }

    if (cfg.saveImage) {
        std::string ppmFilename = prefix + "_img.ppm";
        std::ofstream ppmFile(ppmFilename);
        if (ppmFile.is_open()) {
            int blackLineWidth = static_cast<int>(cfg.width * 0.01);
            int gradientWidth = static_cast<int>(cfg.width * 0.10);
            int ppmWidth = cfg.width + blackLineWidth + gradientWidth;

            ppmFile << "P3\n" << ppmWidth << " " << cfg.height << "\n255\n";
            for (int j = 0; j < cfg.height; ++j) {
                const int rowOffset = j * cfg.width;
                for (int i = 0; i < cfg.width; ++i) {
                    int val = h_temps[rowOffset + i];
                    if (val >= cfg.maxIter) {
                        ppmFile << "0 0 0 ";
                    } else {
                        RGB color = getPaletteColor(static_cast<double>(val) / cfg.maxIter);
                        ppmFile << color.r << " " << color.g << " " << color.b << " ";
                    }
                }
                for (int i = 0; i < blackLineWidth; ++i) {
                    ppmFile << "0 0 0 ";
                }
                double t_grad = (cfg.height > 1)
                                    ? static_cast<double>(cfg.height - 1 - j) / (cfg.height - 1)
                                    : 0.0;
                RGB gradColor = getPaletteColor(t_grad);
                for (int i = 0; i < gradientWidth; ++i) {
                    ppmFile << gradColor.r << " " << gradColor.g << " " << gradColor.b << " ";
                }
                ppmFile << "\n";
            }
            ppmFile.close();
            std::cout << "Imagem salva com sucesso em '" << ppmFilename << "'\n";
        } else {
            std::cerr << "Erro ao abrir " << ppmFilename << " para escrita.\n";
        }
    }
}

inline int countCsvExecutionNumber(const std::string& csvPath) {
    int executionNum = 1;
    std::ifstream checkFile(csvPath);
    if (checkFile.is_open()) {
        std::string line;
        while (std::getline(checkFile, line)) {
            if (!line.empty()) executionNum++;
        }
        checkFile.close();
    }
    return executionNum;
}

inline void logAndPrintSummary(const CudaConfig& cfg,
                               const std::string& codeName,
                               const std::string& memoryLabel,
                               const cudaDeviceProp& prop,
                               const dim3& gridDim,
                               const dim3& blockDim,
                               const CudaTimings& t,
                               const KernelStats& st) {
    const double kernel_s = static_cast<double>(t.kernel_ms) / 1000.0;
    const double total_gpu_s = static_cast<double>(t.total_gpu_ms) / 1000.0;
    const int threadsPerBlock = static_cast<int>(blockDim.x * blockDim.y);
    const std::string blockTag = std::to_string(blockDim.x) + "x" + std::to_string(blockDim.y);

    std::cout << std::fixed << std::setprecision(6);
    std::cout << "========================================================\n"
              << "  Benchmark Mandelbrot - CUDA (" << memoryLabel << ")\n"
              << "  GPU          : " << prop.name << " (SM " << prop.major << "." << prop.minor
              << ", " << prop.multiProcessorCount << " SMs)\n"
              << "  Resolucao    : " << cfg.width << "x" << cfg.height
              << " (MAX_ITER=" << cfg.maxIter << ")\n"
              << "  Bloco / Grid : " << blockDim.x << "x" << blockDim.y
              << " (" << threadsPerBlock << " threads/bloco) | Grid "
              << gridDim.x << "x" << gridDim.y << "\n"
              << "  Kernel Stats : regs=" << st.numRegs
              << " | constBytes=" << st.constSizeBytes
              << " | localBytes=" << st.localSizeBytes
              << " | activeBlocks/SM=" << st.maxActiveBlocksPerSM
              << " | occupancy=" << std::setprecision(2) << st.theoreticalOccupancyPct << "%\n"
              << std::setprecision(6)
              << "  Tempo H2D    : " << t.h2d_ms << " ms\n"
              << "  Tempo Kernel : " << t.kernel_ms << " ms (" << kernel_s << " segundos)\n"
              << "  Tempo D2H    : " << t.d2h_ms << " ms\n"
              << "  Tempo GPU    : " << t.total_gpu_ms << " ms (" << total_gpu_s << " segundos)\n"
              << "  Tempo gasto (H2D + Kernel + D2H): " << total_gpu_s << " segundos.\n"
              << "  Tempo total (acao completa): " << t.total_wall_s << " segundos.\n"
              << "========================================================\n";

    // Linha estruturada de fácil parse para os scripts de automação
    std::cout << "CUDA_METRICS"
              << " code=" << codeName
              << " memory=" << memoryLabel
              << " width=" << cfg.width
              << " height=" << cfg.height
              << " max_iter=" << cfg.maxIter
              << " block_x=" << blockDim.x
              << " block_y=" << blockDim.y
              << " threads_per_block=" << threadsPerBlock
              << " grid_x=" << gridDim.x
              << " grid_y=" << gridDim.y
              << " h2d_ms=" << t.h2d_ms
              << " kernel_ms=" << t.kernel_ms
              << " d2h_ms=" << t.d2h_ms
              << " total_gpu_ms=" << t.total_gpu_ms
              << " wall_s=" << t.total_wall_s
              << " regs=" << st.numRegs
              << " const_bytes=" << st.constSizeBytes
              << " local_bytes=" << st.localSizeBytes
              << " active_blocks_sm=" << st.maxActiveBlocksPerSM
              << " occupancy_pct=" << std::setprecision(2) << st.theoreticalOccupancyPct
              << " sm_count=" << prop.multiProcessorCount
              << "\n";

    if (!cfg.logCsv) return;

    std::string etapaFolder = "data/etapa" + std::to_string(cfg.etapa);
    std::filesystem::create_directories(etapaFolder);
    std::string csvPath = etapaFolder + "/dateTimeExecution.csv";

    bool isNewFile = true;
    {
        std::ifstream testFile(csvPath);
        if (testFile.is_open() && testFile.peek() != std::ifstream::traits_type::eof()) {
            isNewFile = false;
        }
    }

    std::ofstream csvFile(csvPath, std::ios::app);
    if (csvFile.is_open()) {
        const char* machineName = std::getenv("COMPUTERNAME");
        if (!machineName) machineName = std::getenv("HOSTNAME");
        if (!machineName) machineName = "Unknown";

        auto now = std::chrono::system_clock::now();
        std::time_t current_time = std::chrono::system_clock::to_time_t(now);

        if (isNewFile) {
            csvFile << "DataHora,TempoGasto,TempoTotal,WIDTH,HEIGHT,MAX_ITER,RE_MIN,RE_MAX,IM_MIN,IM_MAX,Machine,Code,Schedule,ChunkSize,Threads\n";
        }
        csvFile << std::put_time(std::localtime(&current_time), "%Y-%m-%d %H:%M:%S")
                << "," << std::fixed << std::setprecision(6) << total_gpu_s
                << "," << t.total_wall_s
                << "," << cfg.width
                << "," << cfg.height
                << "," << cfg.maxIter
                << "," << cfg.reMin
                << "," << cfg.reMax
                << "," << cfg.imMin
                << "," << cfg.imMax
                << "," << machineName
                << "," << codeName
                << "," << blockTag
                << ",0"
                << "," << threadsPerBlock
                << "\n";
        csvFile.close();
        std::cout << "Registro salvo em '" << csvPath << "'\n";
    }
}

#endif // CUDA_COMMON_CUH
