/*
 * kmeans.cu
 *
 * CUDA ML : K-Means Clustering
 *
 * EXAMPLE :
 *   - Shared memory      : broadcast centroids to all threads in a block
 *   - Parallel reduction : tree reduction for inertia (sum of N values -> 1)
 *   - Atomic operations  : 2-level aggregation (block shared mem -> global)
 *   - Iterative GPU algorithm with convergence check
 *
 * Algorithm per iteration:
 *   1. ASSIGN  : each point finds nearest centroid  (embarrassingly parallel)
 *   2. REDUCE  : accumulate coordinate sums         (2-level reduction)
 *   3. UPDATE  : new centroids = sum / count        (convergence check)
 *
 * Data: 4 Gaussian blobs at corners of a square
 * Output: convergence table + ASCII cluster map + CPU vs GPU timing
 */

#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <float.h>
#include <time.h>
#include <cuda_runtime.h>

// ============================================================
// PARAMETERS
// ============================================================
#define N          4096    // number of data points
#define K          4       // number of clusters
#define D          2       // dimensions (must stay 2 for the ASCII map)
#define MAX_ITER   200     // maximum iterations
#define BLOCK_SIZE 256     // threads per block
#define CONVERGE   1e-6f   // stop when centroid movement drops below this

// ============================================================
// ERROR CHECK MACRO
// ============================================================
#define CUDA_CHECK(call)                                                      \
    do {                                                                       \
        cudaError_t err = (call);                                              \
        if (err != cudaSuccess) {                                              \
            fprintf(stderr, "CUDA error at %s:%d  %s\n",                      \
                    __FILE__, __LINE__, cudaGetErrorString(err));              \
            exit(EXIT_FAILURE);                                                \
        }                                                                      \
    } while (0)

// ============================================================
// KERNEL 1: assign_clusters
//
// One thread per data point.
// Finds the nearest centroid using squared Euclidean distance.
//
// SHARED MEMORY BROADCAST:
//   Every thread needs all K centroids.
//   Instead of each thread loading them from slow global memory,
//   the block cooperatively loads centroids into shared memory once,
//   then everyone reads from fast on-chip SRAM (~4 cycle latency
//   vs ~600 cycles for global memory).
// ============================================================
__global__ void assign_clusters(
    const float *X,           // [N x D]
    const float *centroids,   // [K x D]
    int         *labels,      // [N] output
    int          n, int k, int d)
{
    // Declared extern -- size provided at kernel launch call site
    extern __shared__ float s_centroids[];   // [K x D]

    // Cooperatively load all centroids into shared memory
    for (int idx = threadIdx.x; idx < k * d; idx += blockDim.x)
        s_centroids[idx] = centroids[idx];

    __syncthreads();   // barrier: no thread reads until all writes are done

    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;

    float best_dist = FLT_MAX;
    int   best_c    = 0;

    for (int c = 0; c < k; c++) {
        float dist = 0.0f;
        for (int f = 0; f < d; f++) {
            float diff = X[i * d + f] - s_centroids[c * d + f];
            dist += diff * diff;
        }
        if (dist < best_dist) { best_dist = dist; best_c = c; }
    }

    labels[i] = best_c;
}

// ============================================================
// KERNEL 2: accumulate_clusters
//
// Sums the coordinates of every point in each cluster.
//
// 2-LEVEL REDUCTION WITH ATOMIC OPERATIONS:
//   Level 1 -- atomicAdd to SHARED MEMORY  (intra-block, very fast SRAM)
//   Level 2 -- atomicAdd to GLOBAL MEMORY  (one op per block, not per thread)
//
//   This cuts global atomic traffic by a factor of BLOCK_SIZE (256x here).
//   NOTE : stage reductions through shared memory.
// ============================================================
__global__ void accumulate_clusters(
    const float *X,        // [N x D]
    const int   *labels,   // [N]
    float       *g_sum,    // [K x D] pre-zeroed global accumulator
    int         *g_count,  // [K]     pre-zeroed global count
    int          n, int k, int d)
{
    extern __shared__ float s_mem[];
    float *s_sum   = s_mem;               // [K x D] block-local sums
    int   *s_count = (int *)&s_mem[k*d]; // [K]     block-local counts

    // Zero shared memory cooperatively
    for (int idx = threadIdx.x; idx < k * d; idx += blockDim.x) s_sum[idx]   = 0.0f;
    for (int idx = threadIdx.x; idx < k;     idx += blockDim.x) s_count[idx] = 0;
    __syncthreads();

    // Level 1: each thread accumulates its point into shared memory
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        int c = labels[i];
        for (int f = 0; f < d; f++)
            atomicAdd(&s_sum[c * d + f], X[i * d + f]);
        atomicAdd(&s_count[c], 1);
    }
    __syncthreads();

    // Level 2: push this block's totals to global memory (few atomics)
    for (int idx = threadIdx.x; idx < k * d; idx += blockDim.x)
        atomicAdd(&g_sum[idx], s_sum[idx]);
    for (int idx = threadIdx.x; idx < k; idx += blockDim.x)
        atomicAdd(&g_count[idx], s_count[idx]);
}

// ============================================================
// KERNEL 3: update_centroids
//
// new centroid = sum of member coords / member count
// Also computes total squared movement for convergence check.
// One thread per cluster (very small launch, K=4 threads).
// ============================================================
__global__ void update_centroids(
    float       *centroids,   // [K x D] updated in place
    const float *g_sum,       // [K x D]
    const int   *g_count,     // [K]
    float       *d_movement,  // scalar: total squared centroid movement
    int          k, int d)
{
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= k) return;

    float move_sq = 0.0f;
    for (int f = 0; f < d; f++) {
        float old_val = centroids[c * d + f];
        float new_val = (g_count[c] > 0)
                      ? g_sum[c * d + f] / (float)g_count[c]
                      : old_val;
        float delta   = new_val - old_val;
        move_sq      += delta * delta;
        centroids[c * d + f] = new_val;
    }
    atomicAdd(d_movement, move_sq);
}

// ============================================================
// KERNEL 4: compute_inertia
//
// Within-cluster sum of squared distances -- the standard
// K-Means quality metric (lower = tighter clusters).
//
// CLASSIC PARALLEL TREE REDUCTION:
//   Goal: sum N floats to a single result.
//   Step 1: Each thread loads one value into shared memory.
//   Step 2: Repeatedly halve the active threads:
//             stride=128: threads 0..127 add threads 128..255
//             stride= 64: threads 0..63  add threads 64..127
//             ...
//             stride=  1: thread 0 adds thread 1  --> block total
//   Step 3: Thread 0 does ONE atomicAdd to the global result.
//
//   Work    : O(N)      -- same as serial
//   Steps   : O(log N)  -- that's the speedup
// ============================================================
__global__ void compute_inertia(
    const float *X,
    const float *centroids,
    const int   *labels,
    float       *d_inertia,
    int          n, int d)
{
    __shared__ float s_val[BLOCK_SIZE];

    int i   = blockIdx.x * blockDim.x + threadIdx.x;
    int tid = threadIdx.x;

    float val = 0.0f;
    if (i < n) {
        int c = labels[i];
        for (int f = 0; f < d; f++) {
            float diff = X[i * d + f] - centroids[c * d + f];
            val += diff * diff;
        }
    }
    s_val[tid] = val;
    __syncthreads();

    // Tree reduction
    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (tid < stride)
            s_val[tid] += s_val[tid + stride];
        __syncthreads();
    }

    if (tid == 0)
        atomicAdd(d_inertia, s_val[0]);
}

// ============================================================
// CPU K-Means reference
// ============================================================
void kmeans_cpu(
    const float *X, float *centroids, int *labels,
    int n, int k, int d, int max_iter)
{
    float *sum   = (float *)calloc(k * d, sizeof(float));
    int   *count = (int   *)calloc(k,     sizeof(int));

    for (int iter = 0; iter < max_iter; iter++) {
        for (int i = 0; i < n; i++) {
            float best = FLT_MAX; int best_c = 0;
            for (int c = 0; c < k; c++) {
                float dist = 0.0f;
                for (int f = 0; f < d; f++) {
                    float diff = X[i*d+f] - centroids[c*d+f];
                    dist += diff * diff;
                }
                if (dist < best) { best = dist; best_c = c; }
            }
            labels[i] = best_c;
        }

        for (int i = 0; i < k*d; i++) sum[i]   = 0.0f;
        for (int i = 0; i < k;   i++) count[i] = 0;
        for (int i = 0; i < n; i++) {
            int c = labels[i];
            for (int f = 0; f < d; f++) sum[c*d+f] += X[i*d+f];
            count[c]++;
        }

        float movement = 0.0f;
        for (int c = 0; c < k; c++) {
            for (int f = 0; f < d; f++) {
                float nv  = count[c] > 0 ? sum[c*d+f] / count[c] : centroids[c*d+f];
                float dv  = nv - centroids[c*d+f];
                movement += dv * dv;
                centroids[c*d+f] = nv;
            }
        }
        if (sqrtf(movement) < CONVERGE) break;
    }

    free(sum); free(count);
}

// ============================================================
// Data generation: K Gaussian blobs at the corners of a square
// ============================================================
static float randf() { return (float)rand() / (float)RAND_MAX; }

static float gaussian(float mean, float std)
{
    float u1 = randf() + 1e-6f, u2 = randf();
    return mean + std * sqrtf(-2.0f * logf(u1)) * cosf(2.0f * 3.14159265f * u2);
}

void generate_data(float *X, int n)
{
    float cx[K] = {-3.0f,  3.0f,  3.0f, -3.0f};
    float cy[K] = {-3.0f, -3.0f,  3.0f,  3.0f};
    srand(42);
    for (int i = 0; i < n; i++) {
        int c = i % K;
        X[i * D + 0] = gaussian(cx[c], 0.8f);
        X[i * D + 1] = gaussian(cy[c], 0.8f);
    }
}

// ============================================================
// ASCII map: 60 x 24 grid of cluster assignments
// ============================================================
void ascii_map(const float *X, const int *labels, const float *centroids, int n)
{
    const int   COLS = 60, ROWS = 24;
    const float XMIN = -5.5f, XMAX = 5.5f;
    const float YMIN = -5.5f, YMAX = 5.5f;
    const char  sym[K] = {'.', 'o', '+', '*'};

    char grid[24][60];
    for (int r = 0; r < ROWS; r++)
        for (int c = 0; c < COLS; c++)
            grid[r][c] = ' ';

    for (int i = 0; i < n; i++) {
        int col = (int)((X[i*D+0] - XMIN) / (XMAX - XMIN) * (COLS - 1));
        int row = ROWS - 1 - (int)((X[i*D+1] - YMIN) / (YMAX - YMIN) * (ROWS - 1));
        col = col < 0 ? 0 : (col >= COLS ? COLS-1 : col);
        row = row < 0 ? 0 : (row >= ROWS ? ROWS-1 : row);
        grid[row][col] = sym[labels[i] % K];
    }

    for (int c = 0; c < K; c++) {
        int col = (int)((centroids[c*D+0] - XMIN) / (XMAX - XMIN) * (COLS - 1));
        int row = ROWS - 1 - (int)((centroids[c*D+1] - YMIN) / (YMAX - YMIN) * (ROWS - 1));
        col = col < 0 ? 0 : (col >= COLS ? COLS-1 : col);
        row = row < 0 ? 0 : (row >= ROWS ? ROWS-1 : row);
        grid[row][col] = '#';
    }

    printf("\n  Cluster map  (# = centroid | . o + * = clusters 0-3)\n");
    printf("  +"); for (int c = 0; c < COLS; c++) printf("-"); printf("+\n");
    for (int r = 0; r < ROWS; r++) {
        printf("  |");
        for (int c = 0; c < COLS; c++) printf("%c", grid[r][c]);
        printf("|\n");
    }
    printf("  +"); for (int c = 0; c < COLS; c++) printf("-"); printf("+\n");
}

// ============================================================
// MAIN
// ============================================================
int main()
{
    printf("===========================================\n");
    printf("  CUDA K-Means Clustering\n");
    printf("===========================================\n");
    printf("Points: %d | Clusters: %d | Dims: %d | MaxIter: %d\n\n",
           N, K, D, MAX_ITER);

    // ----------------------------------------------------------
    // 1. Generate data and initial centroids
    // ----------------------------------------------------------
    float *h_X          = (float *)malloc(N * D * sizeof(float));
    int   *h_labels     = (int   *)malloc(N     * sizeof(int));
    float *h_centroids  = (float *)malloc(K * D * sizeof(float));
    float *h_cent_cpu   = (float *)malloc(K * D * sizeof(float));
    int   *h_labels_cpu = (int   *)malloc(N     * sizeof(int));

    generate_data(h_X, N);

    // Initial centroids: K evenly-spaced points from the dataset
    for (int c = 0; c < K; c++) {
        int idx = c * (N / K);
        for (int f = 0; f < D; f++)
            h_centroids[c * D + f] = h_X[idx * D + f];
    }
    for (int i = 0; i < K * D; i++) h_cent_cpu[i] = h_centroids[i];

    // ----------------------------------------------------------
    // 2. CPU K-Means (timed)
    // ----------------------------------------------------------
    printf("Running K-Means on CPU...\n");
    cudaEvent_t cpu_start, cpu_stop;
    CUDA_CHECK(cudaEventCreate(&cpu_start));
    CUDA_CHECK(cudaEventCreate(&cpu_stop));
    CUDA_CHECK(cudaEventRecord(cpu_start));
    kmeans_cpu(h_X, h_cent_cpu, h_labels_cpu, N, K, D, MAX_ITER);
    CUDA_CHECK(cudaEventRecord(cpu_stop));
    CUDA_CHECK(cudaEventSynchronize(cpu_stop));
    float cpu_ms = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&cpu_ms, cpu_start, cpu_stop));
    printf("CPU time: %.3f ms\n\n", cpu_ms);
    CUDA_CHECK(cudaEventDestroy(cpu_start));
    CUDA_CHECK(cudaEventDestroy(cpu_stop));

    // ----------------------------------------------------------
    // 3. Allocate GPU memory and copy data
    // ----------------------------------------------------------
    float *d_X, *d_centroids, *d_sum, *d_movement, *d_inertia;
    int   *d_labels, *d_count;

    CUDA_CHECK(cudaMalloc(&d_X,         N * D * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_centroids, K * D * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_sum,       K * D * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_labels,    N     * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&d_count,     K     * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&d_movement,          sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_inertia,           sizeof(float)));

    CUDA_CHECK(cudaMemcpy(d_X,         h_X,         N * D * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_centroids, h_centroids, K * D * sizeof(float), cudaMemcpyHostToDevice));

    int    blocks      = (N + BLOCK_SIZE - 1) / BLOCK_SIZE;
    size_t smem_assign = K * D * sizeof(float);
    size_t smem_accum  = K * D * sizeof(float) + K * sizeof(int);

    cudaEvent_t ev_start, ev_stop;
    CUDA_CHECK(cudaEventCreate(&ev_start));
    CUDA_CHECK(cudaEventCreate(&ev_stop));

    // ----------------------------------------------------------
    // 4. GPU training loop
    // ----------------------------------------------------------
    printf("Running K-Means on GPU...\n");
    printf("%-12s  %-14s  %-12s\n", "Iteration", "Movement", "Inertia");
    printf("------------------------------------------\n");

    CUDA_CHECK(cudaEventRecord(ev_start));

    int   iter       = 0;
    float h_movement = FLT_MAX;

    for (iter = 0; iter < MAX_ITER; iter++) {

        // STEP 1: Assign
        assign_clusters<<<blocks, BLOCK_SIZE, smem_assign>>>(
            d_X, d_centroids, d_labels, N, K, D);

        // STEP 2: Zero accumulators
        CUDA_CHECK(cudaMemset(d_sum,      0, K * D * sizeof(float)));
        CUDA_CHECK(cudaMemset(d_count,    0, K     * sizeof(int)));

        // STEP 3: Accumulate (2-level reduction)
        accumulate_clusters<<<blocks, BLOCK_SIZE, smem_accum>>>(
            d_X, d_labels, d_sum, d_count, N, K, D);

        // STEP 4: Update centroids
        CUDA_CHECK(cudaMemset(d_movement, 0, sizeof(float)));
        update_centroids<<<1, K>>>(
            d_centroids, d_sum, d_count, d_movement, K, D);
        CUDA_CHECK(cudaMemcpy(&h_movement, d_movement, sizeof(float), cudaMemcpyDeviceToHost));

        // Print progress every 10 iterations (inertia costs an extra kernel)
        if (iter % 10 == 0 || sqrtf(h_movement) < CONVERGE) {
            float h_inertia = 0.0f;
            CUDA_CHECK(cudaMemset(d_inertia, 0, sizeof(float)));
            compute_inertia<<<blocks, BLOCK_SIZE>>>(
                d_X, d_centroids, d_labels, d_inertia, N, D);
            CUDA_CHECK(cudaMemcpy(&h_inertia, d_inertia, sizeof(float), cudaMemcpyDeviceToHost));
            printf("%-12d  %-14.8f  %-12.2f\n", iter + 1, sqrtf(h_movement), h_inertia);
        }

        if (sqrtf(h_movement) < CONVERGE) break;
    }

    CUDA_CHECK(cudaEventRecord(ev_stop));
    CUDA_CHECK(cudaEventSynchronize(ev_stop));
    float gpu_ms = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&gpu_ms, ev_start, ev_stop));

    // Copy final results to host
    CUDA_CHECK(cudaMemcpy(h_labels,    d_labels,    N     * sizeof(int),   cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_centroids, d_centroids, K * D * sizeof(float), cudaMemcpyDeviceToHost));

    // ----------------------------------------------------------
    // 5. Summary
    // ----------------------------------------------------------
    int sizes[K]; for (int c = 0; c < K; c++) sizes[c] = 0;
    for (int i = 0; i < N; i++) sizes[h_labels[i]]++;

    printf("\n=== Results ===\n");
    printf("Converged in %d iterations\n", iter + 1);
    printf("CPU time : %.3f ms\n", cpu_ms);
    printf("GPU time : %.3f ms\n", gpu_ms);
    printf("Speedup  : %.2fx\n\n", cpu_ms / gpu_ms);

    printf("Final centroids:\n");
    for (int c = 0; c < K; c++)
        printf("  Cluster %d: (%.3f, %.3f)  size=%d\n",
               c, h_centroids[c*D+0], h_centroids[c*D+1], sizes[c]);

    // ----------------------------------------------------------
    // 6. ASCII cluster map
    // ----------------------------------------------------------
    ascii_map(h_X, h_labels, h_centroids, N);

    // ----------------------------------------------------------
    // 7. Cleanup
    // ----------------------------------------------------------
    free(h_X); free(h_labels); free(h_centroids);
    free(h_cent_cpu); free(h_labels_cpu);
    cudaFree(d_X); cudaFree(d_centroids); cudaFree(d_sum);
    cudaFree(d_labels); cudaFree(d_count);
    cudaFree(d_movement); cudaFree(d_inertia);
    cudaEventDestroy(ev_start); cudaEventDestroy(ev_stop);

    return 0;
}
