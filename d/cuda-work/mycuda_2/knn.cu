/*
 * knn.cu
 *
 * CUDA : k-Nearest Neighbors (kNN)
 *
 * MY EXAMPLE:
 *   - parallel NOTE:  (no data dependencies between threads)
 *   - Memory access patterns and coalescing
 *   - GPU vs CPU timing comparison
 *   - Pure inference -- no training phase
 *
 * Algorithm:
 *   For each test point, find the K training points with the
 *   smallest Euclidean distance, then take a majority vote.
 *
 * Data:
 *   Three 2D Gaussian blobs (3-class classification).
 *   Each thread handles exactly one test point independently.
 */

#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <float.h>
#include <chrono>
#include <cuda_runtime.h>

// ============================================================
// PARAMETERS -- change these to experiment
// ============================================================
#define N_TRAIN    1024   // number of training points
#define N_TEST     256    // number of test points
#define N_FEATURES 2      // dimensionality (x1, x2)
#define N_CLASSES  3      // number of blob classes
#define K          5      // number of nearest neighbours
#define MAX_K      32     // upper bound for register arrays (K <= MAX_K)
#define BLOCK_SIZE 128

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
// KERNEL: knn_classify
//
// One thread per test point.
// Each thread independently:
//   1. Loops over every training point
//   2. Computes squared Euclidean distance
//   3. Maintains a sorted list of the K closest (insertion sort)
//   4. Majority-votes among K neighbours to pick a class
//
// THIS IS PARALLEL:
//   Thread i only reads X_test[i] and reads all of X_train
//   (read-only, shared). No thread writes to another thread's
//   output. Zero synchronisation needed.
//
// MEMORY COALESCING NOTE:
//   X_train is row-major [N_TRAIN x N_FEATURES].
//   All threads loop over the same train_idx each iteration,
//   so adjacent threads access non-adjacent training rows --
//   training accesses are NOT coalesced (each thread has its
//   own loop counter). This is a classic teaching point:
//   tiling X_train into shared memory would fix this.
//   X_test access IS coalesced: adjacent threads load
//   adjacent rows (thread i loads X_test[i], thread i+1
//   loads X_test[i+1]).
// ============================================================
__global__ void knn_classify(
    const float *X_train,   // [N_TRAIN x N_FEATURES]
    const int   *y_train,   // [N_TRAIN]
    const float *X_test,    // [N_TEST  x N_FEATURES]
    int         *y_pred,    // [N_TEST]  output
    int          n_train,
    int          n_test,
    int          n_features,
    int          k)
{
    int test_i = blockIdx.x * blockDim.x + threadIdx.x;
    if (test_i >= n_test) return;

    // Register arrays for the K best candidates
    // (allocated in fast registers -- keep K small)
    float best_dist[MAX_K];
    int   best_label[MAX_K];

    for (int i = 0; i < k; i++) {
        best_dist[i]  = FLT_MAX;
        best_label[i] = -1;
    }

    // ---- Step 1: find K nearest training points ----
    for (int train_i = 0; train_i < n_train; train_i++) {

        // Squared Euclidean distance (sqrt not needed for comparison)
        float dist = 0.0f;
        for (int f = 0; f < n_features; f++) {
            float diff = X_test[test_i  * n_features + f]
                       - X_train[train_i * n_features + f];
            dist += diff * diff;
        }

        // If closer than our current worst neighbour, insert it
        if (dist < best_dist[k - 1]) {
            best_dist[k - 1]  = dist;
            best_label[k - 1] = y_train[train_i];

            // Insertion sort: bubble the new entry into place
            for (int i = k - 2; i >= 0; i--) {
                if (best_dist[i + 1] < best_dist[i]) {
                    float tmp_d      = best_dist[i];
                    best_dist[i]     = best_dist[i + 1];
                    best_dist[i + 1] = tmp_d;

                    int tmp_l        = best_label[i];
                    best_label[i]    = best_label[i + 1];
                    best_label[i + 1]= tmp_l;
                } else {
                    break;
                }
            }
        }
    }

    // ---- Step 2: majority vote among K neighbours ----
    int votes[N_CLASSES];
    for (int c = 0; c < N_CLASSES; c++) votes[c] = 0;

    for (int i = 0; i < k; i++) {
        if (best_label[i] >= 0 && best_label[i] < N_CLASSES) {
            votes[best_label[i]]++;
        }
    }

    int best_class = 0;
    for (int c = 1; c < N_CLASSES; c++) {
        if (votes[c] > votes[best_class]) best_class = c;
    }

    y_pred[test_i] = best_class;
}

// ============================================================
// CPU REFERENCE: same algorithm, single-threaded
// Used to measure the speedup the GPU gives us.
// ============================================================
void knn_cpu(
    const float *X_train, const int *y_train,
    const float *X_test,  int *y_pred,
    int n_train, int n_test, int n_features, int k)
{
    float best_dist[MAX_K];
    int   best_label[MAX_K];

    for (int test_i = 0; test_i < n_test; test_i++) {

        for (int i = 0; i < k; i++) {
            best_dist[i]  = FLT_MAX;
            best_label[i] = -1;
        }

        for (int train_i = 0; train_i < n_train; train_i++) {
            float dist = 0.0f;
            for (int f = 0; f < n_features; f++) {
                float diff = X_test[test_i  * n_features + f]
                           - X_train[train_i * n_features + f];
                dist += diff * diff;
            }

            if (dist < best_dist[k - 1]) {
                best_dist[k - 1]  = dist;
                best_label[k - 1] = y_train[train_i];
                for (int i = k - 2; i >= 0; i--) {
                    if (best_dist[i + 1] < best_dist[i]) {
                        float tmp_d      = best_dist[i];
                        best_dist[i]     = best_dist[i + 1];
                        best_dist[i + 1] = tmp_d;
                        int tmp_l        = best_label[i];
                        best_label[i]    = best_label[i + 1];
                        best_label[i + 1]= tmp_l;
                    } else break;
                }
            }
        }

        int votes[N_CLASSES] = {0};
        for (int i = 0; i < k; i++) {
            if (best_label[i] >= 0) votes[best_label[i]]++;
        }
        int best_class = 0;
        for (int c = 1; c < N_CLASSES; c++) {
            if (votes[c] > votes[best_class]) best_class = c;
        }
        y_pred[test_i] = best_class;
    }
}

// ============================================================
// CPU: Generate N 2D points across N_CLASSES Gaussian blobs
// Blob centres are spread around a circle of radius 2.5
// ============================================================
static float randf() { return (float)rand() / (float)RAND_MAX; }

static float gaussian_noise(float mean, float stddev)
{
    float u1 = randf() + 1e-6f;
    float u2 = randf();
    float z  = sqrtf(-2.0f * logf(u1)) * cosf(2.0f * 3.14159265f * u2);
    return mean + stddev * z;
}

void generate_data(float *X, int *y, int n, int n_classes, unsigned int seed)
{
    srand(seed);
    for (int i = 0; i < n; i++) {
        int   c     = i % n_classes;
        float angle = 2.0f * 3.14159265f * c / (float)n_classes;
        float cx    = 2.5f * cosf(angle);
        float cy    = 2.5f * sinf(angle);

        X[i * N_FEATURES + 0] = gaussian_noise(cx, 0.6f);
        X[i * N_FEATURES + 1] = gaussian_noise(cy, 0.6f);
        y[i] = c;
    }
}

// ============================================================
// Accuracy helper
// ============================================================
float accuracy(const int *y_true, const int *y_pred, int n)
{
    int correct = 0;
    for (int i = 0; i < n; i++) correct += (y_true[i] == y_pred[i]);
    return 100.0f * correct / (float)n;
}

// ============================================================
// MAIN
// ============================================================
int main()
{
    printf("===========================================\n");
    printf("  CUDA k-Nearest Neighbors (kNN)\n");
    printf("===========================================\n");
    printf("Train: %d  Test: %d  Features: %d  Classes: %d  K: %d\n\n",
           N_TRAIN, N_TEST, N_FEATURES, N_CLASSES, K);

    // ----------------------------------------------------------
    // 1. Generate data
    // ----------------------------------------------------------
    size_t bytes_train_X = N_TRAIN * N_FEATURES * sizeof(float);
    size_t bytes_test_X  = N_TEST  * N_FEATURES * sizeof(float);
    size_t bytes_train_y = N_TRAIN * sizeof(int);
    size_t bytes_test_y  = N_TEST  * sizeof(int);

    float *h_X_train = (float *)malloc(bytes_train_X);
    float *h_X_test  = (float *)malloc(bytes_test_X);
    int   *h_y_train = (int   *)malloc(bytes_train_y);
    int   *h_y_test  = (int   *)malloc(bytes_test_y);
    int   *h_y_pred_gpu = (int *)malloc(bytes_test_y);
    int   *h_y_pred_cpu = (int *)malloc(bytes_test_y);

    generate_data(h_X_train, h_y_train, N_TRAIN, N_CLASSES, 42);
    generate_data(h_X_test,  h_y_test,  N_TEST,  N_CLASSES, 99);

    // ----------------------------------------------------------
    // 2. CPU kNN -- timed
    // ----------------------------------------------------------
    printf("Running kNN on CPU...\n");
    auto cpu_start = std::chrono::steady_clock::now();

    knn_cpu(h_X_train, h_y_train, h_X_test, h_y_pred_cpu,
            N_TRAIN, N_TEST, N_FEATURES, K);

    auto cpu_end = std::chrono::steady_clock::now();
    double cpu_ms = std::chrono::duration_cast<std::chrono::microseconds>(cpu_end - cpu_start).count() / 1000.0;
    printf("CPU time : %.3f ms  |  Accuracy: %.1f%%\n\n",
           cpu_ms, accuracy(h_y_test, h_y_pred_cpu, N_TEST));

    // ----------------------------------------------------------
    // 3. GPU kNN -- timed with CUDA events
    // ----------------------------------------------------------
    float *d_X_train, *d_X_test;
    int   *d_y_train, *d_y_pred;

    CUDA_CHECK(cudaMalloc(&d_X_train, bytes_train_X));
    CUDA_CHECK(cudaMalloc(&d_X_test,  bytes_test_X));
    CUDA_CHECK(cudaMalloc(&d_y_train, bytes_train_y));
    CUDA_CHECK(cudaMalloc(&d_y_pred,  bytes_test_y));

    CUDA_CHECK(cudaMemcpy(d_X_train, h_X_train, bytes_train_X, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_X_test,  h_X_test,  bytes_test_X,  cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_y_train, h_y_train, bytes_train_y, cudaMemcpyHostToDevice));

    // CUDA events give microsecond-accurate GPU timing
    cudaEvent_t gpu_start, gpu_stop;
    CUDA_CHECK(cudaEventCreate(&gpu_start));
    CUDA_CHECK(cudaEventCreate(&gpu_stop));

    int blocks = (N_TEST + BLOCK_SIZE - 1) / BLOCK_SIZE;

    printf("Running kNN on GPU (%d threads, %d blocks)...\n", BLOCK_SIZE, blocks);

    CUDA_CHECK(cudaEventRecord(gpu_start));

    knn_classify<<<blocks, BLOCK_SIZE>>>(
        d_X_train, d_y_train,
        d_X_test,  d_y_pred,
        N_TRAIN, N_TEST, N_FEATURES, K);

    CUDA_CHECK(cudaEventRecord(gpu_stop));
    CUDA_CHECK(cudaEventSynchronize(gpu_stop));

    float gpu_ms = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&gpu_ms, gpu_start, gpu_stop));

    CUDA_CHECK(cudaMemcpy(h_y_pred_gpu, d_y_pred, bytes_test_y, cudaMemcpyDeviceToHost));

    printf("GPU time : %.3f ms  |  Accuracy: %.1f%%\n\n",
           gpu_ms, accuracy(h_y_test, h_y_pred_gpu, N_TEST));

    // ----------------------------------------------------------
    // 4. Speedup summary
    // ----------------------------------------------------------
    printf("=== Results ===\n");
    printf("CPU Accuracy : %.1f%%\n", accuracy(h_y_test, h_y_pred_cpu, N_TEST));
    printf("GPU Accuracy : %.1f%%\n", accuracy(h_y_test, h_y_pred_gpu, N_TEST));
    printf("Speedup      : %.2fx  (CPU %.3f ms  vs  GPU %.3f ms)\n",
           cpu_ms / gpu_ms, cpu_ms, gpu_ms);

    // Verify GPU and CPU agree
    int mismatches = 0;
    for (int i = 0; i < N_TEST; i++) {
        if (h_y_pred_gpu[i] != h_y_pred_cpu[i]) mismatches++;
    }
    printf("GPU/CPU agreement: %s (%d mismatches)\n",
           mismatches == 0 ? "PERFECT" : "DIFFERS", mismatches);

    // ----------------------------------------------------------
    // 5. Cleanup
    // ----------------------------------------------------------
    free(h_X_train); free(h_X_test);
    free(h_y_train); free(h_y_test);
    free(h_y_pred_gpu); free(h_y_pred_cpu);

    cudaFree(d_X_train); cudaFree(d_X_test);
    cudaFree(d_y_train); cudaFree(d_y_pred);
    cudaEventDestroy(gpu_start);
    cudaEventDestroy(gpu_stop);

    return 0;
}
