/**
 * Mandelbrot CUDA — Etapa 3A: Coleta de FBC (Divergência Crítica / Estático 2D)
 * ==============================================================================
 * Versão instrumentada com clock64() do kernel vencedor da Etapa 2 (__constant__)
 * para medir o Fator de Balanceamento de Carga (FBC) conforme o Roteiro da Etapa 3:
 *
 *   FBC = (T_max - T_min) / T_max
 *
 * Métrica principal:
 *   - FBC_bloco: T_max e T_min correspondem à duração em ciclos (clock64()) de cada
 *     bloco da grade (t_fim - t_ini após __syncthreads()).
 * Dado suplementar:
 *   - FBC_SM: soma de ciclos acumulada por SM físico (%smid).
 *
 * Nota metodológica: Os tempos oficiais de execução são medidos pelo binário
 * não instrumentado (cuda_constant) para evitar qualquer overhead de clock64()
 * e __syncthreads().
 */

#include "cuda_common.cuh"
#include <algorithm>
#include <numeric>

__constant__ MandelbrotParams c_params;

__device__ __forceinline__ unsigned int getSmId() {
    unsigned int smid;
    asm volatile("mov.u32 %0, %%smid;" : "=r"(smid));
    return smid;
}

__global__ void mandelbrotConstantFbcKernel(int* __restrict__ d_temps,
                                          unsigned long long* __restrict__ d_block_cycles,
                                          unsigned long long* __restrict__ d_sm_cycles) {
    __shared__ unsigned long long s_t_start;
    if (threadIdx.x == 0 && threadIdx.y == 0) {
        s_t_start = static_cast<unsigned long long>(clock64());
    }
    __syncthreads();

    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const int j = blockIdx.y * blockDim.y + threadIdx.y;

    const int width = c_params.width;
    const int height = c_params.height;

    if (i < width && j < height) {
        const double x = c_params.re_min + static_cast<double>(i) * c_params.tam_pixel_re;
        const double y = c_params.im_max - static_cast<double>(j) * c_params.tam_pixel_im;
        const int max_iter = c_params.max_iter;
        const double escape_sq = c_params.escape_sq;

        double zr = 0.0, zi = 0.0;
        double zr2 = 0.0, zi2 = 0.0;
        int temp = 0;

        while (zr2 + zi2 < escape_sq && temp < max_iter) {
            zi = 2.0 * zr * zi + y;
            zr = zr2 - zi2 + x;
            zr2 = zr * zr;
            zi2 = zi * zi;
            ++temp;
        }

        d_temps[j * width + i] = temp;
    }

    // Garante que todas as threads/warps do bloco concluíram antes de fechar o relógio
    __syncthreads();
    if (threadIdx.x == 0 && threadIdx.y == 0) {
        const unsigned long long t_end = static_cast<unsigned long long>(clock64());
        const unsigned long long delta = (t_end >= s_t_start) ? (t_end - s_t_start) : 0ULL;
        const size_t block_idx = static_cast<size_t>(blockIdx.y) * gridDim.x + blockIdx.x;
        d_block_cycles[block_idx] = delta;

        const unsigned int smid = getSmId();
        atomicAdd(&d_sm_cycles[smid], delta);
    }
}

int main(int argc, char* argv[]) {
    std::string dumpBlocksPath;
    std::vector<char*> passArgs;
    passArgs.push_back(argv[0]);
    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        if (arg == "--dump-blocks" && i + 1 < argc) {
            dumpBlocksPath = argv[++i];
        } else {
            passArgs.push_back(argv[i]);
        }
    }

    CudaConfig cfg = loadCudaConfig(static_cast<int>(passArgs.size()), passArgs.data());

    int deviceId = 0;
    CUDA_CHECK(cudaSetDevice(deviceId));
    cudaDeviceProp prop{};
    CUDA_CHECK(cudaGetDeviceProperties(&prop, deviceId));
    validateBlockConfig(cfg, prop);

    const MandelbrotParams h_params = makeParams(cfg);
    const size_t totalPixels = static_cast<size_t>(cfg.width) * static_cast<size_t>(cfg.height);
    const size_t matrixBytes = totalPixels * sizeof(int);

    const dim3 blockDim(static_cast<unsigned int>(cfg.blockX),
                        static_cast<unsigned int>(cfg.blockY));
    const dim3 gridDim(static_cast<unsigned int>((cfg.width + cfg.blockX - 1) / cfg.blockX),
                       static_cast<unsigned int>((cfg.height + cfg.blockY - 1) / cfg.blockY));
    const size_t totalBlocks = static_cast<size_t>(gridDim.x) * static_cast<size_t>(gridDim.y);
    const size_t smSlots = static_cast<size_t>(std::max(prop.multiProcessorCount * 2, 128));

    std::vector<int> h_temps(totalPixels, 0);
    std::vector<unsigned long long> h_block_cycles(totalBlocks, 0);
    std::vector<unsigned long long> h_sm_cycles(smSlots, 0);

    int* d_temps = nullptr;
    unsigned long long* d_block_cycles = nullptr;
    unsigned long long* d_sm_cycles = nullptr;
    CUDA_CHECK(cudaMalloc(&d_temps, matrixBytes));
    CUDA_CHECK(cudaMalloc(&d_block_cycles, totalBlocks * sizeof(unsigned long long)));
    CUDA_CHECK(cudaMalloc(&d_sm_cycles, smSlots * sizeof(unsigned long long)));

    // Warm-up
    for (int w = 0; w < cfg.warmupRuns; ++w) {
        CUDA_CHECK(cudaMemcpyToSymbol(c_params, &h_params, sizeof(MandelbrotParams)));
        CUDA_CHECK(cudaMemset(d_sm_cycles, 0, smSlots * sizeof(unsigned long long)));
        mandelbrotConstantFbcKernel<<<gridDim, blockDim>>>(d_temps, d_block_cycles, d_sm_cycles);
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaDeviceSynchronize());
    }

    CUDA_CHECK(cudaMemcpyToSymbol(c_params, &h_params, sizeof(MandelbrotParams)));
    CUDA_CHECK(cudaMemset(d_block_cycles, 0, totalBlocks * sizeof(unsigned long long)));
    CUDA_CHECK(cudaMemset(d_sm_cycles, 0, smSlots * sizeof(unsigned long long)));

    cudaEvent_t evStart, evStop;
    CUDA_CHECK(cudaEventCreate(&evStart));
    CUDA_CHECK(cudaEventCreate(&evStop));
    CUDA_CHECK(cudaEventRecord(evStart));
    mandelbrotConstantFbcKernel<<<gridDim, blockDim>>>(d_temps, d_block_cycles, d_sm_cycles);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaEventRecord(evStop));
    CUDA_CHECK(cudaEventSynchronize(evStop));

    float instKernelMs = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&instKernelMs, evStart, evStop));

    CUDA_CHECK(cudaMemcpy(h_block_cycles.data(), d_block_cycles, totalBlocks * sizeof(unsigned long long), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_sm_cycles.data(), d_sm_cycles, smSlots * sizeof(unsigned long long), cudaMemcpyDeviceToHost));
    if (!cfg.tableOutOverride.empty() || cfg.saveImage) {
        CUDA_CHECK(cudaMemcpy(h_temps.data(), d_temps, matrixBytes, cudaMemcpyDeviceToHost));
        saveOutputsIfRequested(cfg, "cuda_etapa3a_fbc", h_temps, 1);
    }

    // Estatísticas de FBC por bloco
    auto [itMinB, itMaxB] = std::minmax_element(h_block_cycles.begin(), h_block_cycles.end());
    unsigned long long minBlock = *itMinB;
    unsigned long long maxBlock = *itMaxB;
    double fbcBlock = (maxBlock > 0)
                          ? static_cast<double>(maxBlock - minBlock) / static_cast<double>(maxBlock)
                          : 0.0;

    double sumBlock = 0.0;
    for (auto v : h_block_cycles) sumBlock += static_cast<double>(v);
    double meanBlock = sumBlock / static_cast<double>(totalBlocks);
    double sqSum = 0.0;
    for (auto v : h_block_cycles) {
        double d = static_cast<double>(v) - meanBlock;
        sqSum += d * d;
    }
    double stdBlock = std::sqrt(sqSum / static_cast<double>(totalBlocks));

    std::vector<unsigned long long> sortedBlocks = h_block_cycles;
    std::sort(sortedBlocks.begin(), sortedBlocks.end());
    unsigned long long p50Block = sortedBlocks[totalBlocks / 2];
    unsigned long long p95Block = sortedBlocks[static_cast<size_t>(totalBlocks * 0.95)];
    unsigned long long p99Block = sortedBlocks[static_cast<size_t>(totalBlocks * 0.99)];

    // Estatísticas suplementares por SM
    std::vector<unsigned long long> activeSmCycles;
    for (auto v : h_sm_cycles) {
        if (v > 0) activeSmCycles.push_back(v);
    }
    unsigned long long minSm = 0, maxSm = 0;
    double fbcSm = 0.0;
    if (!activeSmCycles.empty()) {
        auto [itMinS, itMaxS] = std::minmax_element(activeSmCycles.begin(), activeSmCycles.end());
        minSm = *itMinS;
        maxSm = *itMaxS;
        fbcSm = (maxSm > 0) ? static_cast<double>(maxSm - minSm) / static_cast<double>(maxSm) : 0.0;
    }

    if (!dumpBlocksPath.empty()) {
        std::filesystem::path p(dumpBlocksPath);
        if (p.has_parent_path()) std::filesystem::create_directories(p.parent_path());
        std::ofstream df(dumpBlocksPath);
        if (df.is_open()) {
            df << "block_idx,bx,by,cycles\n";
            for (unsigned int by = 0; by < gridDim.y; ++by) {
                for (unsigned int bx = 0; bx < gridDim.x; ++bx) {
                    size_t idx = static_cast<size_t>(by) * gridDim.x + bx;
                    df << idx << "," << bx << "," << by << "," << h_block_cycles[idx] << "\n";
                }
            }
            df.close();
        }
    }

    std::cout << std::fixed << std::setprecision(6);
    std::cout << "========================================================\n"
              << "  Etapa 3A — Coleta de FBC (clock64) — " << cfg.blockX << "x" << cfg.blockY << "\n"
              << "  Grid         : " << gridDim.x << "x" << gridDim.y << " (" << totalBlocks << " blocos)\n"
              << "  Kernel Inst. : " << instKernelMs << " ms\n"
              << "  T_min bloco  : " << minBlock << " ciclos\n"
              << "  T_max bloco  : " << maxBlock << " ciclos\n"
              << "  T_med bloco  : " << std::setprecision(1) << meanBlock << " ciclos (p50=" << p50Block << ", p95=" << p95Block << ", p99=" << p99Block << ")\n"
              << "  FBC_bloco    : " << std::setprecision(6) << fbcBlock << " (" << std::setprecision(2) << fbcBlock * 100.0 << "%)\n"
              << "  FBC_SM (sup) : " << std::setprecision(6) << fbcSm << " (" << std::setprecision(2) << fbcSm * 100.0 << "%, " << activeSmCycles.size() << " SMs)\n"
              << "========================================================\n";

    std::cout << "CUDA_FBC_METRICS"
              << " block=" << cfg.blockX << "x" << cfg.blockY
              << " grid_x=" << gridDim.x
              << " grid_y=" << gridDim.y
              << " total_blocks=" << totalBlocks
              << " inst_kernel_ms=" << std::setprecision(4) << instKernelMs
              << " t_min_block=" << minBlock
              << " t_max_block=" << maxBlock
              << " t_mean_block=" << std::setprecision(2) << meanBlock
              << " t_std_block=" << stdBlock
              << " p50_block=" << p50Block
              << " p95_block=" << p95Block
              << " p99_block=" << p99Block
              << " fbc_block=" << std::setprecision(6) << fbcBlock
              << " active_sms=" << activeSmCycles.size()
              << " t_min_sm=" << minSm
              << " t_max_sm=" << maxSm
              << " fbc_sm=" << fbcSm
              << "\n";

    CUDA_CHECK(cudaEventDestroy(evStart));
    CUDA_CHECK(cudaEventDestroy(evStop));
    CUDA_CHECK(cudaFree(d_temps));
    CUDA_CHECK(cudaFree(d_block_cycles));
    CUDA_CHECK(cudaFree(d_sm_cycles));
    return 0;
}
