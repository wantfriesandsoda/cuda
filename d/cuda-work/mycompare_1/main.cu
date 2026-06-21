#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <random>
#include <string>
#include <vector>

#define CUDA_CHECK(x) do { \
    cudaError_t e = (x); \
    if (e != cudaSuccess) { \
        std::cerr << "CUDA error: " << cudaGetErrorString(e) \
                  << " at " << __FILE__ << ":" << __LINE__ << "\n"; \
        std::exit(EXIT_FAILURE); \
    } \
} while (0)

struct Run
{
    uint32_t offset;
    uint32_t len;
    uint8_t value;
};

__global__ void decompress_kernel(
    const Run* runs,
    uint32_t runCount,
    uint8_t* out)
{
    uint32_t r = blockIdx.x;

    if (r >= runCount)
        return;

    Run run = runs[r];

    for (uint32_t i = threadIdx.x; i < run.len; i += blockDim.x)
    {
        out[run.offset + i] = run.value;
    }
}

std::vector<Run> make_rle(size_t sz)
{
    std::mt19937 rng(12345);

    std::uniform_int_distribution<uint32_t> lenDist(16, 512);
    std::uniform_int_distribution<int> valueDist(0, 255);

    std::vector<Run> runs;

    uint32_t offset = 0;

    while (offset < sz)
    {
        uint32_t len = lenDist(rng);

        if (offset + len > sz)
        {
            len = static_cast<uint32_t>(sz - offset);
        }

        runs.push_back(
        {
            offset,
            len,
            static_cast<uint8_t>(valueDist(rng))
        });

        offset += len;
    }

    return runs;
}

void cpu_decompress(
    const std::vector<Run>& runs,
    std::vector<uint8_t>& out)
{
    for (const auto& r : runs)
    {
        std::fill(
            out.begin() + r.offset,
            out.begin() + r.offset + r.len,
            r.value);
    }
}

double benchmark_cpu(
    const std::vector<Run>& runs,
    std::vector<uint8_t>& out,
    int iterations)
{
    auto start =
        std::chrono::high_resolution_clock::now();

    for (int i = 0; i < iterations; i++)
    {
        cpu_decompress(runs, out);
    }

    auto stop =
        std::chrono::high_resolution_clock::now();

    return std::chrono::duration<double, std::milli>(
        stop - start).count() / iterations;
}

double benchmark_gpu_kernel(
    const std::vector<Run>& runs,
    uint8_t* dOut,
    int iterations)
{
    Run* dRuns = nullptr;

    CUDA_CHECK(cudaMalloc(
        &dRuns,
        runs.size() * sizeof(Run)));

    CUDA_CHECK(cudaMemcpy(
        dRuns,
        runs.data(),
        runs.size() * sizeof(Run),
        cudaMemcpyHostToDevice));

    cudaEvent_t start;
    cudaEvent_t stop;

    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&stop));

    CUDA_CHECK(cudaEventRecord(start));

    for (int i = 0; i < iterations; i++)
    {
        decompress_kernel<<<
            static_cast<unsigned>(runs.size()),
            256>>>(
                dRuns,
                static_cast<uint32_t>(runs.size()),
                dOut);
    }

    CUDA_CHECK(cudaEventRecord(stop));
    CUDA_CHECK(cudaEventSynchronize(stop));

    float elapsedMs = 0.0f;

    CUDA_CHECK(cudaEventElapsedTime(
        &elapsedMs,
        start,
        stop));

    CUDA_CHECK(cudaEventDestroy(start));
    CUDA_CHECK(cudaEventDestroy(stop));
    CUDA_CHECK(cudaFree(dRuns));

    return elapsedMs / iterations;
}

int main(int argc, char** argv)
{
    int iterations = 100;

    std::string csvName =
        "mycompare_1_results.csv";

    if (argc >= 2)
    {
        iterations = std::atoi(argv[1]);
    }

    if (argc >= 3)
    {
        csvName = argv[2];
    }

    cudaDeviceProp prop{};

    CUDA_CHECK(
        cudaGetDeviceProperties(&prop, 0));

    int driverVersion = 0;
    int runtimeVersion = 0;

    CUDA_CHECK(
        cudaDriverGetVersion(&driverVersion));

    CUDA_CHECK(
        cudaRuntimeGetVersion(&runtimeVersion));

    double globalMemGB =
        static_cast<double>(prop.totalGlobalMem) /
        (1024.0 * 1024.0 * 1024.0);

    std::ofstream csv(csvName);

    csv <<
        "gpu,"
        "cuda_driver,"
        "cuda_runtime,"
        "sm_count,"
        "global_mem_gb,"
        "compute_capability,"
        "SZ_bytes,"
        "runs,"
        "iterations,"
        "cpu_ms,"
        "gpu_kernel_ms,"
        "speedup\n";

    std::vector<size_t> sizes =
    {
        64ull * 1024,
        256ull * 1024,
        1ull * 1024 * 1024,
        4ull * 1024 * 1024,
        16ull * 1024 * 1024,
        64ull * 1024 * 1024,
        128ull * 1024 * 1024
    };

    std::cout << "\n";
    std::cout << "Benchmark : mycompare_1\n";
    std::cout << "GPU       : " << prop.name << "\n";
    std::cout << "CC        : "
              << prop.major << "."
              << prop.minor << "\n";
    std::cout << "Driver    : "
              << driverVersion << "\n";
    std::cout << "Runtime   : "
              << runtimeVersion << "\n";
    std::cout << "SMs       : "
              << prop.multiProcessorCount << "\n";
    std::cout << "Memory GB : "
              << globalMemGB << "\n\n";

    for (size_t sz : sizes)
    {
        auto runs = make_rle(sz);

        std::vector<uint8_t> cpuOut(sz);
        std::vector<uint8_t> gpuOut(sz);

        uint8_t* dOut = nullptr;

        CUDA_CHECK(cudaMalloc(&dOut, sz));

        double cpuMs =
            benchmark_cpu(
                runs,
                cpuOut,
                iterations);

        double gpuMs =
            benchmark_gpu_kernel(
                runs,
                dOut,
                iterations);

        CUDA_CHECK(cudaMemcpy(
            gpuOut.data(),
            dOut,
            sz,
            cudaMemcpyDeviceToHost));

        cpu_decompress(runs, cpuOut);

        bool valid =
            std::equal(
                cpuOut.begin(),
                cpuOut.end(),
                gpuOut.begin());

        if (!valid)
        {
            std::cerr
                << "Validation failed for size "
                << sz
                << "\n";

            CUDA_CHECK(cudaFree(dOut));
            return EXIT_FAILURE;
        }

        double speedup =
            cpuMs / gpuMs;

        std::cout
            << "SZ=" << sz
            << " CPU=" << cpuMs
            << "ms GPU=" << gpuMs
            << "ms Speedup="
            << speedup << "x\n";

        csv
            << "\"" << prop.name << "\","
            << driverVersion << ","
            << runtimeVersion << ","
            << prop.multiProcessorCount << ","
            << globalMemGB << ","
            << prop.major << "."
            << prop.minor << ","
            << sz << ","
            << runs.size() << ","
            << iterations << ","
            << cpuMs << ","
            << gpuMs << ","
            << speedup << "\n";

        CUDA_CHECK(cudaFree(dOut));
    }

    std::cout
        << "\nResults written to "
        << csvName
        << "\n";

    return 0;
}