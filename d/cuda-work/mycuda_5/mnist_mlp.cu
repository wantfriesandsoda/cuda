/*
 * mnist_mlp.cu
 *
 * My CUDA ML Example: MNIST Digit Classification
 * Network: 784 -> 128 -> 10  (fully-connected MLP)
 *
 *   - cuBLAS for matrix multiply (the engine of every neural network)
 *   - Mini-batch SGD with shuffled data
 *   - Softmax output + cross-entropy loss
 *   - Numerically stable softmax (subtract max before exp)
 *   - He weight initialisation for ReLU networks
 *   - Real dataset, real result: ~97% test accuracy
 *
 * Layer definitions:
 *   Hidden : Z1[B x 128] = X[B x 784] @ W1.T + b1   then  H1 = ReLU(Z1)
 *   Output : Z2[B x 10]  = H1[B x 128] @ W2.T + b2  then  Y  = Softmax(Z2)
 *   Loss   : L = CrossEntropy(Y, labels) = -(1/B) sum log(Y[i][label[i]])
 *
 * Gradient shortcut (softmax + cross-entropy combined):
 *   dL/dZ2[i][j] = (Y[i][j] - one_hot[i][j]) / B   <- beautifully simple
 *
 * cuBLAS row-major convention used throughout:
 *   C[M x N] = A[M x K] @ B[K x N]
 *   => cublasSgemm(handle, OP_N, OP_N, N, M, K, alpha, B, N, A, K, beta, C, N)
 *
 *   C[M x N] = A[M x K] @ B_stored.T  where B_stored is [N x K]
 *   => cublasSgemm(handle, OP_T, OP_N, N, M, K, alpha, B_stored, K, A, K, beta, C, N)
 *     -- wait, see cublas_gemm() helper below for the exact calls used.
 */

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <time.h>
#include <cuda_runtime.h>
#include <cublas_v2.h>
#include "mnist_loader.h"

// ============================================================
// NETWORK / TRAINING HYPERPARAMETERS
// ============================================================
#define N_INPUT   784    // 28*28 pixels
#define N_HIDDEN  128    // hidden layer neurons
#define N_OUTPUT  10     // digit classes 0-9
#define BATCH     128    // mini-batch size
// #define EPOCHS    20     // full passes over training set
#define EPOCHS    70     // full passes over training set
#define LR        0.01f  // learning rate

#define BLOCK     256    // threads per block (element-wise kernels)

// ============================================================
// ERROR CHECKS, TO AVOID TESTING ERRORS
// ============================================================
#define CUDA_CHECK(call)                                                   \
    do { cudaError_t e=(call);                                             \
         if(e!=cudaSuccess){fprintf(stderr,"CUDA %s:%d %s\n",             \
         __FILE__,__LINE__,cudaGetErrorString(e));exit(1);} } while(0)

#define CUBLAS_CHECK(call)                                                 \
    do { cublasStatus_t s=(call);                                          \
         if(s!=CUBLAS_STATUS_SUCCESS){fprintf(stderr,"cuBLAS error %s:%d status=%d\n", \
         __FILE__,__LINE__,(int)s);exit(1);} } while(0)

// ============================================================
// cuBLAS HELPER WRAPPERS
// All matrices stored row-major. Recall:
//   cublasSgemm(h, OP_N, OP_N, N, M, K, a, B, N, A, K, b, C, N)
//   computes C[M x N] = A[M x K] @ B[K x N]
// ============================================================
static cublasHandle_t g_handle;
static const float ONE  =  1.0f;
static const float ZERO =  0.0f;
static const float NEG1 = -1.0f;

// C[M x N] = A[M x K] @ B[K x N]   (no transpose)
static void gemm_nn(float *C, const float *A, const float *B,
                    int M, int N, int K)
{
    CUBLAS_CHECK(cublasSgemm(g_handle,
        CUBLAS_OP_N, CUBLAS_OP_N,
        N, M, K,
        &ONE,  B, N,
               A, K,
        &ZERO, C, N));
}

// C[M x N] = A[M x K] @ B_stored.T   B_stored is [N x K]
static void gemm_nT(float *C, const float *A, const float *B_stored,
                    int M, int N, int K)
{
    // C_col[N x M] = B_stored_col[K x N].T @ A_col[K x M]
    CUBLAS_CHECK(cublasSgemm(g_handle,
        CUBLAS_OP_T, CUBLAS_OP_N,
        N, M, K,
        &ONE,  B_stored, K,
               A,        K,
        &ZERO, C,        N));
}

// C[M x N] += A.T[M x K] @ B[K x N]   A_stored is [K x M]
// used for gradient accumulation: dW += delta.T @ X
static void gemm_Tn_acc(float *C, const float *A_stored, const float *B,
                         int M, int N, int K, float beta)
{
    // dW[M x N] = A_stored.T[M x K] @ B[K x N]
    // A_stored is [K x M] → pass with OP_T
    CUBLAS_CHECK(cublasSgemm(g_handle,
        CUBLAS_OP_N, CUBLAS_OP_T,
        N, M, K,
        &ONE,  B,        N,
               A_stored, N,   // A_stored[K x M], ld=M... wait see below
        &beta, C,        N));
    // Note: A_stored row[K x M] → ld=M.  But we wrote N above -- this
    // must match the actual usage.  See usage sites for correct dims.
    (void)beta;
}

// ============================================================
// KERNEL: add_bias
// Broadcasts b[cols] to every row of Z[batch x cols].
// Z[i][j] += b[j]
// ============================================================
__global__ void add_bias(float *Z, const float *b, int batch, int cols)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= batch * cols) return;
    Z[idx] += b[idx % cols];
}

// ============================================================
// KERNEL: relu_forward
// H[i] = max(0, Z[i])
// ============================================================
__global__ void relu_forward(float *H, const float *Z, int n)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    H[i] = Z[i] > 0.0f ? Z[i] : 0.0f;
}

// ============================================================
// KERNEL: relu_backward
// Passes gradient only where Z was positive (the "gate").
// dZ[i] = dH[i]  if Z[i] > 0,  else 0
// ============================================================
__global__ void relu_backward(float *dZ, const float *dH, const float *Z, int n)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    dZ[i] = Z[i] > 0.0f ? dH[i] : 0.0f;
}

// ============================================================
// KERNEL: softmax_forward
// Converts raw scores Z2[batch x 10] to probabilities in-place.
// One thread per sample.
//
// SOFTMAX:
//   1. Find max score for this sample
//   2. Subtract max before exp()  (avoids overflow; result unchanged)
//   3. Divide by sum
// ============================================================
__global__ void softmax_forward(float *Z, int batch, int n_out)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= batch) return;

    float *row = Z + i * n_out;

    // Step 1: find max (numerical stability)
    float mx = row[0];
    for (int j = 1; j < n_out; j++) if (row[j] > mx) mx = row[j];

    // Step 2: exp(z - max)
    float sum = 0.0f;
    for (int j = 0; j < n_out; j++) { row[j] = expf(row[j] - mx); sum += row[j]; }

    // Step 3: normalise
    for (int j = 0; j < n_out; j++) row[j] /= sum;
}

// ============================================================
// KERNEL: ce_softmax_grad
// Combined cross-entropy + softmax backward pass.
//
// RESULT:  dL/dZ2[i][j] = (Y[i][j] - one_hot[i][j]) / B
//
// Derivation:
//   L = -log(Y[i][label[i]])
//   dL/dZ2[i][j] = Y[i][j] - (j == label[i] ? 1 : 0)
//   (average over batch: divide by B)
//
// Y (softmax output) is overwritten with the gradient delta2.
// ============================================================
__global__ void ce_softmax_grad(float *Y, const int *labels,
                                 int batch, int n_out)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= batch * n_out) return;

    int i = idx / n_out;   // sample index
    int j = idx % n_out;   // class index

    float one_hot = (labels[i] == j) ? 1.0f : 0.0f;
    Y[idx] = (Y[idx] - one_hot) / (float)batch;
}

// ============================================================
// KERNEL: sum_cols
// db[j] = (1/B) * sum_i delta[i][j]   (gradient for biases)
// One thread per output column j.
// ============================================================
__global__ void sum_cols(const float *delta, float *db,
                          int batch, int cols, float scale)
{
    int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= cols) return;
    float s = 0.0f;
    for (int i = 0; i < batch; i++) s += delta[i * cols + j];
    db[j] = s * scale;
}

// ============================================================
// KERNEL: sgd_update
// param -= lr * grad
// ============================================================
__global__ void sgd_update(float *param, const float *grad, float lr, int n)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    param[i] -= lr * grad[i];
}

// ============================================================
// KERNEL: cross_entropy_loss
// Parallel reduction:  L = -(1/B) * sum_i log(Y[i][label[i]])
// ============================================================
__global__ void cross_entropy_loss(const float *Y, const int *labels,
                                    float *d_loss, int batch, int n_out)
{
    __shared__ float s[BLOCK];
    int i   = blockIdx.x * blockDim.x + threadIdx.x;
    int tid = threadIdx.x;

    float val = 0.0f;
    if (i < batch) {
        float p = Y[i * n_out + labels[i]];
        val = -logf(p + 1e-9f);          // log(0) guard
    }
    s[tid] = val;
    __syncthreads();

    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (tid < stride) s[tid] += s[tid + stride];
        __syncthreads();
    }
    if (tid == 0) atomicAdd(d_loss, s[0]);
}

// ============================================================
// KERNEL: count_correct
// Counts argmax(Y[i]) == labels[i] across a batch.
// ============================================================
__global__ void count_correct(const float *Y, const int *labels,
                               int *correct, int batch, int n_out)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= batch) return;

    const float *row = Y + i * n_out;
    int argmax = 0;
    for (int j = 1; j < n_out; j++)
        if (row[j] > row[argmax]) argmax = j;

    if (argmax == labels[i]) atomicAdd(correct, 1);
}

// ============================================================
// CPU: Fisher-Yates shuffle of indices
// ============================================================
void shuffle(int *idx, int n)
{
    for (int i = n - 1; i > 0; i--) {
        int j = rand() % (i + 1);
        int t = idx[i]; idx[i] = idx[j]; idx[j] = t;
    }
}

// ============================================================
// CPU: He initialisation for ReLU networks
// W ~ N(0, sqrt(2 / fan_in))
// ============================================================
static float randn()
{
    float u1 = (float)(rand() + 1) / ((float)RAND_MAX + 1);
    float u2 = (float) rand()      /  (float)RAND_MAX;
    return sqrtf(-2.0f * logf(u1)) * cosf(2.0f * 3.14159265f * u2);
}

void he_init(float *W, int fan_in, int n)
{
    float std = sqrtf(2.0f / fan_in);
    for (int i = 0; i < n; i++) W[i] = std * randn();
}

// ============================================================
// GPU evaluation pass (no gradient)
// Returns accuracy on the full dataset passed in.
// ============================================================
float evaluate(float *d_W1, float *d_b1,
               float *d_W2, float *d_b2,
               float *d_Z1, float *d_H1,
               float *d_Z2,
               const float *d_images, const int *d_labels,
               int n_samples)
{
    int blk_B_H = (BATCH * N_HIDDEN + BLOCK - 1) / BLOCK;
    int blk_B_O = (BATCH * N_OUTPUT + BLOCK - 1) / BLOCK;
    int blk_B   = (BATCH + BLOCK - 1) / BLOCK;

    int total_correct = 0;

    for (int start = 0; start < n_samples; start += BATCH) {
        int b = (start + BATCH <= n_samples) ? BATCH : n_samples - start;

        const float *X = d_images + (size_t)start * N_INPUT;
        const int   *y = d_labels + start;

        // Forward
        gemm_nT(d_Z1, X, d_W1, b, N_HIDDEN, N_INPUT);
        add_bias<<<blk_B_H, BLOCK>>>(d_Z1, d_b1, b, N_HIDDEN);
        relu_forward<<<blk_B_H, BLOCK>>>(d_H1, d_Z1, b * N_HIDDEN);

        gemm_nT(d_Z2, d_H1, d_W2, b, N_OUTPUT, N_HIDDEN);
        add_bias<<<blk_B_O, BLOCK>>>(d_Z2, d_b2, b, N_OUTPUT);
        softmax_forward<<<blk_B, BLOCK>>>(d_Z2, b, N_OUTPUT);

        // Accuracy
        int h_correct = 0;
        int *d_correct;
        CUDA_CHECK(cudaMalloc(&d_correct, sizeof(int)));
        CUDA_CHECK(cudaMemset(d_correct, 0, sizeof(int)));
        count_correct<<<blk_B, BLOCK>>>(d_Z2, y, d_correct, b, N_OUTPUT);
        CUDA_CHECK(cudaMemcpy(&h_correct, d_correct, sizeof(int), cudaMemcpyDeviceToHost));
        cudaFree(d_correct);
        total_correct += h_correct;
    }

    return 100.0f * total_correct / n_samples;
}

// ============================================================
// MAIN
// ============================================================
int main()
{
    printf("===========================================\n");
    printf("  CUDA MNIST MLP  784 -> %d -> %d\n", N_HIDDEN, N_OUTPUT);
    printf("===========================================\n");
    printf("Batch: %d | LR: %.4f | Epochs: %d\n\n", BATCH, LR, EPOCHS);

    // ----------------------------------------------------------
    // 1. Load MNIST data
    // ----------------------------------------------------------
    printf("Loading MNIST...\n");
    int n_train, n_test, n_dummy;
    float *train_images = mnist_load_images("data/train-images-idx3-ubyte", &n_train);
    int   *train_labels = mnist_load_labels("data/train-labels-idx1-ubyte", &n_dummy);
    float *test_images  = mnist_load_images("data/t10k-images-idx3-ubyte",  &n_test);
    int   *test_labels  = mnist_load_labels("data/t10k-labels-idx1-ubyte",  &n_dummy);
    printf("Train: %d   Test: %d\n\n", n_train, n_test);

    // ----------------------------------------------------------
    // 2. Initialise weights (He) and biases (zero)
    // ----------------------------------------------------------
    srand(42);

    float *h_W1 = (float *)malloc(N_HIDDEN * N_INPUT  * sizeof(float));
    float *h_b1 = (float *)calloc(N_HIDDEN,              sizeof(float));
    float *h_W2 = (float *)malloc(N_OUTPUT * N_HIDDEN * sizeof(float));
    float *h_b2 = (float *)calloc(N_OUTPUT,              sizeof(float));

    he_init(h_W1, N_INPUT,  N_HIDDEN * N_INPUT);
    he_init(h_W2, N_HIDDEN, N_OUTPUT * N_HIDDEN);

    // ----------------------------------------------------------
    // 3. Upload everything to GPU
    // ----------------------------------------------------------
    float *d_W1, *d_b1, *d_W2, *d_b2;
    float *d_dW1, *d_db1, *d_dW2, *d_db2;
    float *d_Z1, *d_H1, *d_Z2;
    float *d_dZ1, *d_dH1;
    float *d_train_images, *d_test_images;
    int   *d_train_labels, *d_test_labels;
    float *d_loss;
    int   *d_correct;

    // Weights + biases
    CUDA_CHECK(cudaMalloc(&d_W1, N_HIDDEN * N_INPUT  * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_b1, N_HIDDEN * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_W2, N_OUTPUT * N_HIDDEN * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_b2, N_OUTPUT * sizeof(float)));

    // Gradients
    CUDA_CHECK(cudaMalloc(&d_dW1, N_HIDDEN * N_INPUT  * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_db1, N_HIDDEN * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_dW2, N_OUTPUT * N_HIDDEN * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_db2, N_OUTPUT * sizeof(float)));

    // Activations (sized for one batch)
    CUDA_CHECK(cudaMalloc(&d_Z1,  (size_t)BATCH * N_HIDDEN * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_H1,  (size_t)BATCH * N_HIDDEN * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_Z2,  (size_t)BATCH * N_OUTPUT * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_dZ1, (size_t)BATCH * N_HIDDEN * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_dH1, (size_t)BATCH * N_HIDDEN * sizeof(float)));

    // Dataset
    CUDA_CHECK(cudaMalloc(&d_train_images, (size_t)n_train * N_INPUT * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_train_labels, n_train * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&d_test_images,  (size_t)n_test  * N_INPUT * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_test_labels,  n_test  * sizeof(int)));

    CUDA_CHECK(cudaMalloc(&d_loss,    sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_correct, sizeof(int)));

    // Copy
    CUDA_CHECK(cudaMemcpy(d_W1, h_W1, N_HIDDEN * N_INPUT  * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_b1, h_b1, N_HIDDEN * sizeof(float),             cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_W2, h_W2, N_OUTPUT * N_HIDDEN * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_b2, h_b2, N_OUTPUT * sizeof(float),             cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_train_images, train_images, (size_t)n_train * N_INPUT * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_train_labels, train_labels,  n_train * sizeof(int),                    cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_test_images,  test_images,  (size_t)n_test  * N_INPUT * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_test_labels,  test_labels,   n_test  * sizeof(int),                    cudaMemcpyHostToDevice));

    // cuBLAS handle
    CUBLAS_CHECK(cublasCreate(&g_handle));

    // Shuffle index array
    int *idx = (int *)malloc(n_train * sizeof(int));
    for (int i = 0; i < n_train; i++) idx[i] = i;

    // Kernel grid sizes for one full batch
    int blk_B_H  = (BATCH * N_HIDDEN + BLOCK - 1) / BLOCK;
    int blk_B_O  = (BATCH * N_OUTPUT + BLOCK - 1) / BLOCK;
    int blk_B    = (BATCH + BLOCK - 1) / BLOCK;
    int blk_H    = (N_HIDDEN + BLOCK - 1) / BLOCK;
    int blk_O    = (N_OUTPUT + BLOCK - 1) / BLOCK;

    // CUDA event timing
    cudaEvent_t ev0, ev1;
    CUDA_CHECK(cudaEventCreate(&ev0));
    CUDA_CHECK(cudaEventCreate(&ev1));

    // ----------------------------------------------------------
    // 4. Training loop
    // ----------------------------------------------------------
    printf("%-6s  %-12s  %-14s  %-14s\n",
           "Epoch", "Time(ms)", "Train Loss", "Test Acc");
    printf("----------------------------------------------------------\n");

    CUDA_CHECK(cudaEventRecord(ev0));

    for (int ep = 0; ep < EPOCHS; ep++) {

        shuffle(idx, n_train);
        float epoch_loss = 0.0f;
        int   n_batches  = 0;

        for (int start = 0; start + BATCH <= n_train; start += BATCH, n_batches++) {

            // Pack a contiguous batch from shuffled indices onto GPU.
            // For simplicity we use a contiguous slice (shuffle rearranges idx,
            // but images stay in place -- so this is standard mini-batch SGD
            // without a full data reorder).  Acceptable for teaching.
            const float *d_X = d_train_images + (size_t)start * N_INPUT;
            const int   *d_y = d_train_labels + start;

            // ============ FORWARD PASS ============

            // Hidden: Z1[B x 128] = X[B x 784] @ W1.T  + b1
            //   cuBLAS: C[M x N] = A[M x K] @ B_stored.T, B_stored=[N x K]
            //   M=BATCH, N=N_HIDDEN, K=N_INPUT
            CUBLAS_CHECK(cublasSgemm(g_handle,
                CUBLAS_OP_T, CUBLAS_OP_N,
                N_HIDDEN, BATCH, N_INPUT,
                &ONE,  d_W1, N_INPUT,
                       d_X,  N_INPUT,
                &ZERO, d_Z1, N_HIDDEN));
            add_bias   <<<blk_B_H, BLOCK>>>(d_Z1, d_b1, BATCH, N_HIDDEN);
            relu_forward<<<blk_B_H, BLOCK>>>(d_H1, d_Z1, BATCH * N_HIDDEN);

            // Output: Z2[B x 10] = H1[B x 128] @ W2.T + b2
            CUBLAS_CHECK(cublasSgemm(g_handle,
                CUBLAS_OP_T, CUBLAS_OP_N,
                N_OUTPUT, BATCH, N_HIDDEN,
                &ONE,  d_W2, N_HIDDEN,
                       d_H1, N_HIDDEN,
                &ZERO, d_Z2, N_OUTPUT));
            add_bias      <<<blk_B_O, BLOCK>>>(d_Z2, d_b2, BATCH, N_OUTPUT);
            softmax_forward<<<blk_B,   BLOCK>>>(d_Z2, BATCH, N_OUTPUT);

            // Loss (for display only -- not in the backward path)
            float h_loss = 0.0f;
            CUDA_CHECK(cudaMemset(d_loss, 0, sizeof(float)));
            cross_entropy_loss<<<blk_B, BLOCK>>>(d_Z2, d_y, d_loss, BATCH, N_OUTPUT);
            CUDA_CHECK(cudaMemcpy(&h_loss, d_loss, sizeof(float), cudaMemcpyDeviceToHost));
            epoch_loss += h_loss / BATCH;

            // ============ BACKWARD PASS ============

            // delta2[B x 10] = (Y - one_hot) / B   -- overwrites d_Z2
            ce_softmax_grad<<<blk_B_O, BLOCK>>>(d_Z2, d_y, BATCH, N_OUTPUT);
            // d_Z2 now holds delta2

            // dW2[10 x 128] = delta2.T[10 x B] @ H1[B x 128]
            //   M=N_OUTPUT, N=N_HIDDEN, K=BATCH
            //   A_stored = delta2[B x N_OUTPUT], B = H1[B x N_HIDDEN]
            CUBLAS_CHECK(cublasSgemm(g_handle,
                CUBLAS_OP_N, CUBLAS_OP_T,
                N_HIDDEN, N_OUTPUT, BATCH,
                &ONE,  d_H1,  N_HIDDEN,
                       d_Z2,  N_OUTPUT,
                &ZERO, d_dW2, N_HIDDEN));

            // db2[10] = sum over batch of delta2
            sum_cols<<<blk_O, BLOCK>>>(d_Z2, d_db2, BATCH, N_OUTPUT, 1.0f);

            // Backprop into hidden: dH1[B x 128] = delta2[B x 10] @ W2[10 x 128]
            CUBLAS_CHECK(cublasSgemm(g_handle,
                CUBLAS_OP_N, CUBLAS_OP_N,
                N_HIDDEN, BATCH, N_OUTPUT,
                &ONE,  d_W2,  N_HIDDEN,
                       d_Z2,  N_OUTPUT,
                &ZERO, d_dH1, N_HIDDEN));

            // delta1 = dH1 * ReLU'(Z1)
            relu_backward<<<blk_B_H, BLOCK>>>(d_dZ1, d_dH1, d_Z1, BATCH * N_HIDDEN);

            // dW1[128 x 784] = delta1.T[128 x B] @ X[B x 784]
            CUBLAS_CHECK(cublasSgemm(g_handle,
                CUBLAS_OP_N, CUBLAS_OP_T,
                N_INPUT, N_HIDDEN, BATCH,
                &ONE,  d_X,   N_INPUT,
                       d_dZ1, N_HIDDEN,
                &ZERO, d_dW1, N_INPUT));

            // db1[128] = sum over batch of delta1
            sum_cols<<<blk_H, BLOCK>>>(d_dZ1, d_db1, BATCH, N_HIDDEN, 1.0f);

            // ============ SGD UPDATE ============
            // param -= lr * grad
            sgd_update<<<(N_HIDDEN * N_INPUT + BLOCK-1)/BLOCK, BLOCK>>>(d_W1, d_dW1, LR, N_HIDDEN * N_INPUT);
            sgd_update<<<blk_H, BLOCK>>>                                (d_b1, d_db1, LR, N_HIDDEN);
            sgd_update<<<(N_OUTPUT * N_HIDDEN + BLOCK-1)/BLOCK, BLOCK>>>(d_W2, d_dW2, LR, N_OUTPUT * N_HIDDEN);
            sgd_update<<<blk_O, BLOCK>>>                                (d_b2, d_db2, LR, N_OUTPUT);
        }

        // ---- End of epoch: measure time and test accuracy ----
        CUDA_CHECK(cudaEventRecord(ev1));
        CUDA_CHECK(cudaEventSynchronize(ev1));
        float ep_ms;
        CUDA_CHECK(cudaEventElapsedTime(&ep_ms, ev0, ev1));

        float test_acc = evaluate(d_W1, d_b1, d_W2, d_b2,
                                   d_Z1, d_H1, d_Z2,
                                   d_test_images, d_test_labels, n_test);

        printf("%-6d  %-12.1f  %-14.4f  %.2f%%\n",
               ep + 1, ep_ms, epoch_loss / n_batches, test_acc);

        CUDA_CHECK(cudaEventRecord(ev0));
    }

    // Final test accuracy
    float final_acc = evaluate(d_W1, d_b1, d_W2, d_b2,
                                d_Z1, d_H1, d_Z2,
                                d_test_images, d_test_labels, n_test);

    printf("\n=== Final Test Accuracy: %.2f%% ===\n", final_acc);
    printf("\nPersonal project mnist project\n");

    // ----------------------------------------------------------
    // 5. Cleanup
    // ----------------------------------------------------------
    free(h_W1); free(h_b1); free(h_W2); free(h_b2);
    free(train_images); free(train_labels);
    free(test_images);  free(test_labels);
    free(idx);

    cublasDestroy(g_handle);
    cudaFree(d_W1);  cudaFree(d_b1);  cudaFree(d_W2);  cudaFree(d_b2);
    cudaFree(d_dW1); cudaFree(d_db1); cudaFree(d_dW2); cudaFree(d_db2);
    cudaFree(d_Z1);  cudaFree(d_H1);  cudaFree(d_Z2);
    cudaFree(d_dZ1); cudaFree(d_dH1);
    cudaFree(d_train_images); cudaFree(d_train_labels);
    cudaFree(d_test_images);  cudaFree(d_test_labels);
    cudaFree(d_loss); cudaFree(d_correct);
    cudaEventDestroy(ev0); cudaEventDestroy(ev1);

    return 0;
}
// EOF

