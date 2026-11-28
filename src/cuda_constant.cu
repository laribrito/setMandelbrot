/**
 * Mandelbrot CUDA — Etapa 1: Kernel __constant__
 * ==============================================================================
 * Os parâmetros de configuração do fractal (dimensões, limites do plano
 * complexo, passos de pixel, MAX_ITER e raio de escape) são armazenados em
 * MEMÓRIA CONSTANTE (__constant__ MandelbrotParams c_params), transferidos via
 * cudaMemcpyToSymbol para aproveitar a cache dedicada de constantes com
 * broadcast uniforme por warp.
 *
 * A matriz de saída (d_temps) permanece em memória global (escrita coalescida).
 *
 * Objetivo na Etapa 1:
 *   Comparar o acesso à memória constante contra o Kernel Global
 *   (src/cuda_global.cu) observando a curva de tendência nos blocos simétricos
 *   8x8 (64 threads), 16x16 (256 threads) e 32x32 (1024 threads).
 */

#include "cuda_common.cuh"

__constant__ MandelbrotParams c_params;

__global__ void mandelbrotConstantKernel(int* __restrict__ d_temps) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const int j = blockIdx.y * blockDim.y + threadIdx.y;

    const int width = c_params.width;
    const int height = c_params.height;
    if (i >= width || j >= height) {
        return;
    }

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

int main(int argc, char* argv[]) {
    auto totalStart = std::chrono::high_resolution_clock::now();

    CudaConfig cfg = loadCudaConfig(argc, argv);

    int deviceId = 0;
    CUDA_CHECK(cudaSetDevice(deviceId));
    cudaDeviceProp prop{};
    CUDA_CHECK(cudaGetDeviceProperties(&prop, deviceId));
    validateBlockConfig(cfg, prop);

    const MandelbrotParams h_params = makeParams(cfg);
    const size_t totalPixels = static_cast<size_t>(cfg.width) * static_cast<size_t>(cfg.height);
    const size_t matrixBytes = totalPixels * sizeof(int);

    std::vector<int> h_temps(totalPixels, 0);

    int* d_temps = nullptr;
    CUDA_CHECK(cudaMalloc(&d_temps, matrixBytes));

    const dim3 blockDim(static_cast<unsigned int>(cfg.blockX),
                        static_cast<unsigned int>(cfg.blockY));
    const dim3 gridDim(static_cast<unsigned int>((cfg.width + cfg.blockX - 1) / cfg.blockX),
                       static_cast<unsigned int>((cfg.height + cfg.blockY - 1) / cfg.blockY));

    // Warm-up não cronometrado (estabiliza contexto CUDA e clock P0 da GPU)
    for (int w = 0; w < cfg.warmupRuns; ++w) {
        CUDA_CHECK(cudaMemcpyToSymbol(c_params, &h_params, sizeof(MandelbrotParams)));
        mandelbrotConstantKernel<<<gridDim, blockDim>>>(d_temps);
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaDeviceSynchronize());
    }

    // Eventos CUDA para cronometragem de precisão de hardware
    cudaEvent_t evH2DStart, evH2DStop;
    cudaEvent_t evKernelStart, evKernelStop;
    cudaEvent_t evD2HStart, evD2HStop;
    CUDA_CHECK(cudaEventCreate(&evH2DStart));
    CUDA_CHECK(cudaEventCreate(&evH2DStop));
    CUDA_CHECK(cudaEventCreate(&evKernelStart));
    CUDA_CHECK(cudaEventCreate(&evKernelStop));
    CUDA_CHECK(cudaEventCreate(&evD2HStart));
    CUDA_CHECK(cudaEventCreate(&evD2HStop));

    // 1. Transferência H2D (símbolo __constant__)
    CUDA_CHECK(cudaEventRecord(evH2DStart));
    CUDA_CHECK(cudaMemcpyToSymbol(c_params, &h_params, sizeof(MandelbrotParams)));
    CUDA_CHECK(cudaEventRecord(evH2DStop));

    // 2. Execução do Kernel __constant__
    CUDA_CHECK(cudaEventRecord(evKernelStart));
    mandelbrotConstantKernel<<<gridDim, blockDim>>>(d_temps);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaEventRecord(evKernelStop));

    // 3. Transferência D2H (matriz de iterações de volta ao host)
    CUDA_CHECK(cudaEventRecord(evD2HStart));
    CUDA_CHECK(cudaMemcpy(h_temps.data(), d_temps, matrixBytes, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaEventRecord(evD2HStop));

    CUDA_CHECK(cudaEventSynchronize(evD2HStop));

    CudaTimings timings{};
    CUDA_CHECK(cudaEventElapsedTime(&timings.h2d_ms, evH2DStart, evH2DStop));
    CUDA_CHECK(cudaEventElapsedTime(&timings.kernel_ms, evKernelStart, evKernelStop));
    CUDA_CHECK(cudaEventElapsedTime(&timings.d2h_ms, evD2HStart, evD2HStop));
    CUDA_CHECK(cudaEventElapsedTime(&timings.total_gpu_ms, evH2DStart, evD2HStop));

    const KernelStats kstats =
        queryKernelStats(mandelbrotConstantKernel, cfg.blockX * cfg.blockY, prop);

    CUDA_CHECK(cudaEventDestroy(evH2DStart));
    CUDA_CHECK(cudaEventDestroy(evH2DStop));
    CUDA_CHECK(cudaEventDestroy(evKernelStart));
    CUDA_CHECK(cudaEventDestroy(evKernelStop));
    CUDA_CHECK(cudaEventDestroy(evD2HStart));
    CUDA_CHECK(cudaEventDestroy(evD2HStop));
    CUDA_CHECK(cudaFree(d_temps));

    const std::string csvPath = "data/etapa" + std::to_string(cfg.etapa) + "/dateTimeExecution.csv";
    const int execNum = countCsvExecutionNumber(csvPath);
    saveOutputsIfRequested(cfg, "cuda_constant", h_temps, execNum);

    auto totalEnd = std::chrono::high_resolution_clock::now();
    timings.total_wall_s = std::chrono::duration<double>(totalEnd - totalStart).count();

    logAndPrintSummary(cfg, "cuda_constant", "constant", prop, gridDim, blockDim, timings, kstats);
    return 0;
}
