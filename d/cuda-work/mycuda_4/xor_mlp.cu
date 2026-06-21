/*
 * xor_mlp.cu
 *
 * CUDA ML : XOR Network  2 -> 2 -> 1  MLP
 *
 * My example shows:
 *   - Forward pass    : layer-by-layer computation mapped to CUDA kernels
 *   - Backpropagation : chain rule expressed as a sequence of kernels
 *   - Parallel reduction: gradient accumulation over the batch
 *   - Hand verification: final weights printed so students can check by hand
 *
 * Network architecture:
 *
 *   x1, x2  -->  [W1, b1]  -->  sigmoid  -->  h1, h2
 *                                         -->  [W2, b2]  -->  sigmoid  -->  y_hat
 *
 * Loss: Mean Squared Error  L = (1/N) * sum( (y_hat - y)^2 )
 *
 * Batch: 4096 copies of the 4 XOR truth-table rows.
 *   (0,0)->0   (0,1)->1   (1,0)->1   (1,1)->0
 *
 * Hand-verification section shows the exact equations for ONE sample
 * so students can plug in the final weights and trace the numbers.
 */

#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <cuda_runtime.h>

// ============================================================
// NETWORK DIMENSIONS  (do not change -- math is hardcoded for these)
// ============================================================
#define N_IN    2   // input  neurons
#define N_HID   2   // hidden neurons
#define N_OUT   1   // output neurons

// ============================================================
// TRAINING HYPERPARAMETERS  -- change these to experiment
// ============================================================
#define N       4096    // batch size  (must be a multiple of 4)
#define LR      0.5f    // learning rate
#define EPOCHS  15000   // training epochs
#define BLOCK   256     // threads per block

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

// sigmoid helper (device)
__device__ __forceinline__ float sigmoid(float x)
{
    return 1.0f / (1.0f + expf(-x));
}

// ============================================================
// KERNEL 1: forward_hidden
//
// Computes the hidden layer pre-activation z1 and activation h1.
//
// EQUATION (for sample i, hidden neuron j):
//   z1[i][j] = b1[j] + W1[j][0]*X[i][0] + W1[j][1]*X[i][1]
//   h1[i][j] = sigmoid(z1[i][j])
//
// One thread per (sample, hidden neuron) pair.
// Total threads = N * N_HID
// ============================================================
__global__ void forward_hidden(
    const float *X,    // [N  x N_IN]  input
    const float *W1,   // [N_HID x N_IN]
    const float *b1,   // [N_HID]
    float       *z1,   // [N  x N_HID] pre-activation
    float       *h1,   // [N  x N_HID] activation
    int          n)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n * N_HID) return;

    int i = idx / N_HID;   // which sample
    int j = idx % N_HID;   // which hidden neuron

    float z = b1[j];
    for (int k = 0; k < N_IN; k++)
        z += W1[j * N_IN + k] * X[i * N_IN + k];

    z1[idx] = z;
    h1[idx] = sigmoid(z);
}

// ============================================================
// KERNEL 2: forward_output
//
// Computes the output layer pre-activation z2 and prediction y_hat.
//
// EQUATION (for sample i):
//   z2[i] = b2 + W2[0]*h1[i][0] + W2[1]*h1[i][1]
//   y_hat[i] = sigmoid(z2[i])
//
// One thread per sample.
// ============================================================
__global__ void forward_output(
    const float *h1,     // [N x N_HID]
    const float *W2,     // [N_HID]  (N_OUT=1 so W2 is a vector)
    const float *b2,     // [1]
    float       *z2,     // [N]
    float       *y_hat,  // [N]
    int          n)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;

    float z = b2[0];
    for (int j = 0; j < N_HID; j++)
        z += W2[j] * h1[i * N_HID + j];

    z2[i]     = z;
    y_hat[i]  = sigmoid(z);
}

// ============================================================
// KERNEL 3: delta_output
//
// Output layer error signal (delta) via chain rule.
//
// MSE loss:     L = (1/N) * sum( (y_hat - y)^2 )
// Chain rule:
//   dL/dy_hat[i] = (y_hat[i] - y[i])          [drop 2/N into LR]
//   dy_hat/dz2   = sigmoid'(z2) = y_hat*(1-y_hat)
//   delta2[i]    = dL/dz2 = (y_hat[i]-y[i]) * y_hat[i]*(1-y_hat[i])
//
// One thread per sample.
// ============================================================
__global__ void delta_output(
    const float *y_hat,   // [N]
    const float *y,       // [N] ground truth
    float       *delta2,  // [N] output error signal
    int          n)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;

    float yh  = y_hat[i];
    float err = yh - y[i];

    // dL/dz2 = error * sigmoid'(z2) = error * y_hat*(1-y_hat)
    delta2[i] = err * yh * (1.0f - yh);
}

// ============================================================
// KERNEL 4: delta_hidden
//
// Hidden layer error signal via chain rule (backpropagation).
//
// Chain rule:
//   dL/dh1[i][j]  =  W2[j] * delta2[i]       <- backprop through W2
//   dL/dz1[i][j]  =  dL/dh1 * sigmoid'(z1)
//                 =  dL/dh1 * h1*(1-h1)       <- backprop through sigmoid
//   delta1[i][j]  =  W2[j] * delta2[i] * h1[i][j] * (1 - h1[i][j])
//
// One thread per (sample, hidden neuron) pair.
// ============================================================
__global__ void delta_hidden(
    const float *delta2,  // [N]
    const float *W2,      // [N_HID]
    const float *h1,      // [N x N_HID]
    float       *delta1,  // [N x N_HID] output
    int          n)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n * N_HID) return;

    int i = idx / N_HID;
    int j = idx % N_HID;

    float h   = h1[idx];
    float dh  = W2[j] * delta2[i];          // chain through W2

    delta1[idx] = dh * h * (1.0f - h);      // chain through sigmoid'
}

// ============================================================
// KERNEL 5: grad_W2
//
// Gradient for output weights:
//   dL/dW2[j] = (1/N) * sum_i ( delta2[i] * h1[i][j] )
//
// This is a PARALLEL REDUCTION.
// Launch: N_HID blocks (one per weight), BLOCK threads each.
// Each thread accumulates N/BLOCK terms, then tree-reduces.
// ============================================================
__global__ void grad_W2(
    const float *delta2,  // [N]
    const float *h1,      // [N x N_HID]
    float       *dW2,     // [N_HID]
    int          n)
{
    __shared__ float s[BLOCK];

    int j   = blockIdx.x;    // which weight
    int tid = threadIdx.x;

    float sum = 0.0f;
    for (int i = tid; i < n; i += blockDim.x)
        sum += delta2[i] * h1[i * N_HID + j];

    s[tid] = sum;
    __syncthreads();

    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (tid < stride) s[tid] += s[tid + stride];
        __syncthreads();
    }

    if (tid == 0) dW2[j] = s[0] / (float)n;
}

// ============================================================
// KERNEL 6: grad_b2
//
// Gradient for output bias:
//   dL/db2 = (1/N) * sum_i ( delta2[i] )
//
// One block, BLOCK threads, full reduction.
// ============================================================
__global__ void grad_b2(
    const float *delta2,  // [N]
    float       *db2,     // [1]
    int          n)
{
    __shared__ float s[BLOCK];
    int tid = threadIdx.x;

    float sum = 0.0f;
    for (int i = tid; i < n; i += blockDim.x)
        sum += delta2[i];

    s[tid] = sum;
    __syncthreads();

    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (tid < stride) s[tid] += s[tid + stride];
        __syncthreads();
    }

    if (tid == 0) *db2 = s[0] / (float)n;
}

// ============================================================
// KERNEL 7: grad_W1
//
// Gradient for hidden weights:
//   dL/dW1[j][k] = (1/N) * sum_i ( delta1[i][j] * X[i][k] )
//
// Launch: dim3(N_HID, N_IN) blocks (one per weight).
// ============================================================
__global__ void grad_W1(
    const float *delta1,  // [N x N_HID]
    const float *X,       // [N x N_IN]
    float       *dW1,     // [N_HID x N_IN]
    int          n)
{
    __shared__ float s[BLOCK];

    int j   = blockIdx.x;   // hidden neuron index
    int k   = blockIdx.y;   // input  feature index
    int tid = threadIdx.x;

    float sum = 0.0f;
    for (int i = tid; i < n; i += blockDim.x)
        sum += delta1[i * N_HID + j] * X[i * N_IN + k];

    s[tid] = sum;
    __syncthreads();

    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (tid < stride) s[tid] += s[tid + stride];
        __syncthreads();
    }

    if (tid == 0) dW1[j * N_IN + k] = s[0] / (float)n;
}

// ============================================================
// KERNEL 8: grad_b1
//
// Gradient for hidden biases:
//   dL/db1[j] = (1/N) * sum_i ( delta1[i][j] )
//
// Launch: N_HID blocks (one per bias).
// ============================================================
__global__ void grad_b1(
    const float *delta1,  // [N x N_HID]
    float       *db1,     // [N_HID]
    int          n)
{
    __shared__ float s[BLOCK];

    int j   = blockIdx.x;
    int tid = threadIdx.x;

    float sum = 0.0f;
    for (int i = tid; i < n; i += blockDim.x)
        sum += delta1[i * N_HID + j];

    s[tid] = sum;
    __syncthreads();

    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (tid < stride) s[tid] += s[tid + stride];
        __syncthreads();
    }

    if (tid == 0) db1[j] = s[0] / (float)n;
}

// ============================================================
// KERNEL 9: update_params
//
// Gradient descent step:
//   param[i] -= lr * grad[i]
//
// Generic -- used for W1, b1, W2, b2.
// ============================================================
__global__ void update_params(
    float       *param,   // weights or biases
    const float *grad,    // gradient
    float        lr,
    int          size)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= size) return;
    param[i] -= lr * grad[i];
}

// ============================================================
// KERNEL 10: mse_loss
//
// Parallel reduction for MSE:
//   L = (1/N) * sum_i ( y_hat[i] - y[i] )^2
// ============================================================
__global__ void mse_loss(
    const float *y_hat,
    const float *y,
    float       *d_loss,
    int          n)
{
    __shared__ float s[BLOCK];

    int i   = blockIdx.x * blockDim.x + threadIdx.x;
    int tid = threadIdx.x;

    float val = 0.0f;
    if (i < n) {
        float d = y_hat[i] - y[i];
        val = d * d;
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
// CPU helpers
// ============================================================
static float randf_11()  // uniform in [-1, 1]
{
    return 2.0f * (float)rand() / (float)RAND_MAX - 1.0f;
}

// Xavier initialisation for sigmoid: range [-1/sqrt(fan_in), 1/sqrt(fan_in)]
static float xavier(int fan_in)
{
    float lim = 1.0f / sqrtf((float)fan_in);
    return lim * randf_11();
}

// Build the 4096-sample XOR batch: repeat the truth table N/4 times
void build_xor_batch(float *X, float *y, int n)
{
    float xor_X[4][2] = {{0,0},{0,1},{1,0},{1,1}};
    float xor_y[4]    = {  0,    1,    1,    0  };
    for (int i = 0; i < n; i++) {
        int row      = i % 4;
        X[i*N_IN+0]  = xor_X[row][0];
        X[i*N_IN+1]  = xor_X[row][1];
        y[i]         = xor_y[row];
    }
}

// CPU forward pass for a single sample -- used in hand-verification printout
void cpu_forward(
    float x0, float x1,
    const float *W1, const float *b1,
    const float *W2, const float  b2,
    float *out_h1, float *out_y_hat)
{
    float z1_0 = b1[0] + W1[0]*x0 + W1[1]*x1;
    float z1_1 = b1[1] + W1[2]*x0 + W1[3]*x1;
    out_h1[0]  = 1.0f / (1.0f + expf(-z1_0));
    out_h1[1]  = 1.0f / (1.0f + expf(-z1_1));
    float z2   = b2 + W2[0]*out_h1[0] + W2[1]*out_h1[1];
    *out_y_hat = 1.0f / (1.0f + expf(-z2));
}

// ============================================================
// MAIN
// ============================================================
int main()
{
    printf("===========================================\n");
    printf("  CUDA XOR MLP  (2 -> 2 -> 1)\n");
    printf("===========================================\n");
    printf("Batch: %d samples | LR: %.2f | Epochs: %d\n\n", N, LR, EPOCHS);

    // ----------------------------------------------------------
    // 1. Build dataset
    // ----------------------------------------------------------
    float *h_X    = (float *)malloc(N * N_IN  * sizeof(float));
    float *h_y    = (float *)malloc(N * N_OUT * sizeof(float));
    build_xor_batch(h_X, h_y, N);

    // ----------------------------------------------------------
    // 2. Initialise weights  (Xavier, fixed seed)
    // ----------------------------------------------------------
    srand(42);
    float h_W1[N_HID * N_IN], h_b1[N_HID];
    float h_W2[N_HID],         h_b2[1];

    for (int i = 0; i < N_HID * N_IN; i++) h_W1[i] = xavier(N_IN);
    for (int i = 0; i < N_HID;         i++) h_b1[i] = 0.0f;
    for (int i = 0; i < N_HID;         i++) h_W2[i] = xavier(N_HID);
    h_b2[0] = 0.0f;

    printf("=== Initial Weights ===\n");
    printf("W1 = [[%6.4f, %6.4f],\n      [%6.4f, %6.4f]]\n",
           h_W1[0], h_W1[1], h_W1[2], h_W1[3]);
    printf("b1 = [%6.4f, %6.4f]\n", h_b1[0], h_b1[1]);
    printf("W2 = [%6.4f, %6.4f]\n", h_W2[0], h_W2[1]);
    printf("b2 = %6.4f\n\n", h_b2[0]);

    // ----------------------------------------------------------
    // 3. Allocate GPU memory
    // ----------------------------------------------------------
    float *d_X, *d_y;
    float *d_W1, *d_b1, *d_W2, *d_b2;
    float *d_z1, *d_h1, *d_z2, *d_y_hat;
    float *d_delta1, *d_delta2;
    float *d_dW1, *d_db1, *d_dW2, *d_db2;
    float *d_loss;

    CUDA_CHECK(cudaMalloc(&d_X,      N * N_IN  * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_y,      N * N_OUT * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_W1,     N_HID * N_IN * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_b1,     N_HID * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_W2,     N_HID * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_b2,     sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_z1,     N * N_HID * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_h1,     N * N_HID * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_z2,     N * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_y_hat,  N * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_delta1, N * N_HID * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_delta2, N * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_dW1,    N_HID * N_IN * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_db1,    N_HID * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_dW2,    N_HID * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_db2,    sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_loss,   sizeof(float)));

    CUDA_CHECK(cudaMemcpy(d_X,  h_X,  N * N_IN  * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_y,  h_y,  N * N_OUT * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_W1, h_W1, N_HID * N_IN * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_b1, h_b1, N_HID * sizeof(float),         cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_W2, h_W2, N_HID * sizeof(float),         cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_b2, h_b2, sizeof(float),                 cudaMemcpyHostToDevice));

    // Grid sizes
    int blk_N    = (N          + BLOCK - 1) / BLOCK;
    int blk_NxH  = (N * N_HID  + BLOCK - 1) / BLOCK;
    dim3 blk_W1(N_HID, N_IN);   // for grad_W1: one block per weight

    // CUDA event timing
    cudaEvent_t ev0, ev1;
    CUDA_CHECK(cudaEventCreate(&ev0));
    CUDA_CHECK(cudaEventCreate(&ev1));

    // ----------------------------------------------------------
    // 4. Training loop
    // ----------------------------------------------------------
    printf("=== Training ===\n");
    printf("%-10s  %-12s\n", "Epoch", "MSE Loss");
    printf("------------------------\n");

    CUDA_CHECK(cudaEventRecord(ev0));

    for (int ep = 0; ep < EPOCHS; ep++) {

        // ---- FORWARD PASS ----

        // Hidden layer: z1 = X @ W1.T + b1,  h1 = sigmoid(z1)
        forward_hidden<<<blk_NxH, BLOCK>>>(d_X, d_W1, d_b1, d_z1, d_h1, N);

        // Output layer: z2 = h1 @ W2 + b2,   y_hat = sigmoid(z2)
        forward_output<<<blk_N, BLOCK>>>(d_h1, d_W2, d_b2, d_z2, d_y_hat, N);

        // ---- BACKWARD PASS ----

        // delta2 = (y_hat - y) * y_hat * (1 - y_hat)
        delta_output<<<blk_N, BLOCK>>>(d_y_hat, d_y, d_delta2, N);

        // delta1 = (W2 * delta2) * h1 * (1 - h1)
        delta_hidden<<<blk_NxH, BLOCK>>>(d_delta2, d_W2, d_h1, d_delta1, N);

        // ---- GRADIENT COMPUTATION (parallel reduction) ----

        // dW2[j]    = (1/N) sum_i  delta2[i] * h1[i][j]
        grad_W2<<<N_HID, BLOCK>>>(d_delta2, d_h1, d_dW2, N);

        // db2       = (1/N) sum_i  delta2[i]
        grad_b2<<<1, BLOCK>>>(d_delta2, d_db2, N);

        // dW1[j][k] = (1/N) sum_i  delta1[i][j] * X[i][k]
        grad_W1<<<blk_W1, BLOCK>>>(d_delta1, d_X, d_dW1, N);

        // db1[j]    = (1/N) sum_i  delta1[i][j]
        grad_b1<<<N_HID, BLOCK>>>(d_delta1, d_db1, N);

        // ---- WEIGHT UPDATE ----

        update_params<<<1, N_HID * N_IN>>>(d_W1, d_dW1, LR, N_HID * N_IN);
        update_params<<<1, N_HID>>>       (d_b1, d_db1, LR, N_HID);
        update_params<<<1, N_HID>>>       (d_W2, d_dW2, LR, N_HID);
        update_params<<<1, 1>>>           (d_b2, d_db2, LR, 1);

        // ---- PRINT LOSS every 1000 epochs ----
        if ((ep + 1) % 1000 == 0) {
            float h_loss = 0.0f;
            CUDA_CHECK(cudaMemset(d_loss, 0, sizeof(float)));
            mse_loss<<<blk_N, BLOCK>>>(d_y_hat, d_y, d_loss, N);
            CUDA_CHECK(cudaMemcpy(&h_loss, d_loss, sizeof(float), cudaMemcpyDeviceToHost));
            printf("%-10d  %.8f\n", ep + 1, h_loss / N);
        }
    }

    CUDA_CHECK(cudaEventRecord(ev1));
    CUDA_CHECK(cudaEventSynchronize(ev1));
    float gpu_ms;
    CUDA_CHECK(cudaEventElapsedTime(&gpu_ms, ev0, ev1));

    // ----------------------------------------------------------
    // 5. Copy final weights back to host
    // ----------------------------------------------------------
    CUDA_CHECK(cudaMemcpy(h_W1, d_W1, N_HID * N_IN * sizeof(float), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_b1, d_b1, N_HID * sizeof(float),         cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_W2, d_W2, N_HID * sizeof(float),         cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_b2, d_b2, sizeof(float),                 cudaMemcpyDeviceToHost));

    printf("\nTraining time: %.2f ms  (%d epochs)\n", gpu_ms, EPOCHS);

    // ----------------------------------------------------------
    // 6. Final predictions
    // ----------------------------------------------------------
    printf("\n=== Final Predictions ===\n");
    float xor_in[4][2] = {{0,0},{0,1},{1,0},{1,1}};
    int   xor_gt[4]    = {  0,    1,    1,    0  };
    int   all_correct  = 1;

    for (int t = 0; t < 4; t++) {
        float h1_out[N_HID], y_hat_out;
        cpu_forward(xor_in[t][0], xor_in[t][1], h_W1, h_b1, h_W2, h_b2[0],
                    h1_out, &y_hat_out);
        int pred = (y_hat_out >= 0.5f) ? 1 : 0;
        if (pred != xor_gt[t]) all_correct = 0;
        printf("  XOR(%d,%d) -> y_hat=%.4f  predict=%d  target=%d  %s\n",
               (int)xor_in[t][0], (int)xor_in[t][1],
               y_hat_out, pred, xor_gt[t],
               pred == xor_gt[t] ? "CORRECT" : "WRONG");
    }
    printf("  %s\n", all_correct ? "All correct!" : "Some wrong -- try more epochs or different LR.");

    // ----------------------------------------------------------
    // 7. Hand-verification section
    //    Students can plug these weights into a calculator and
    //    trace every number shown below.
    // ----------------------------------------------------------
    printf("\n=== Final Weights (for hand verification) ===\n");
    printf("W1 = [[%8.5f, %8.5f],\n      [%8.5f, %8.5f]]\n",
           h_W1[0], h_W1[1], h_W1[2], h_W1[3]);
    printf("b1 = [%8.5f, %8.5f]\n", h_b1[0], h_b1[1]);
    printf("W2 = [%8.5f, %8.5f]\n", h_W2[0], h_W2[1]);
    printf("b2 = %8.5f\n", h_b2[0]);

    printf("\n=== Hand-Trace: XOR(0,1) -- expected output 1 ===\n");
    {
        float x0 = 0.0f, x1 = 1.0f;
        float z1_0 = h_b1[0] + h_W1[0]*x0 + h_W1[1]*x1;
        float z1_1 = h_b1[1] + h_W1[2]*x0 + h_W1[3]*x1;
        float h1_0 = 1.0f / (1.0f + expf(-z1_0));
        float h1_1 = 1.0f / (1.0f + expf(-z1_1));
        float z2   = h_b2[0] + h_W2[0]*h1_0 + h_W2[1]*h1_1;
        float yhat = 1.0f / (1.0f + expf(-z2));

        printf("  Input: x1=%.1f  x2=%.1f\n", x0, x1);
        printf("  z1[0] = b1[0] + W1[0][0]*x1 + W1[0][1]*x2\n");
        printf("        = %8.5f + %8.5f*0 + %8.5f*1 = %8.5f\n",
               h_b1[0], h_W1[0], h_W1[1], z1_0);
        printf("  z1[1] = b1[1] + W1[1][0]*x1 + W1[1][1]*x2\n");
        printf("        = %8.5f + %8.5f*0 + %8.5f*1 = %8.5f\n",
               h_b1[1], h_W1[2], h_W1[3], z1_1);
        printf("  h1[0] = sigmoid(%8.5f) = %8.5f\n", z1_0, h1_0);
        printf("  h1[1] = sigmoid(%8.5f) = %8.5f\n", z1_1, h1_1);
        printf("  z2    = b2 + W2[0]*h1[0] + W2[1]*h1[1]\n");
        printf("        = %8.5f + %8.5f*%8.5f + %8.5f*%8.5f = %8.5f\n",
               h_b2[0], h_W2[0], h1_0, h_W2[1], h1_1, z2);
        printf("  y_hat = sigmoid(%8.5f) = %8.5f\n", z2, yhat);
        printf("  predict = %d  (target = 1)\n", (yhat >= 0.5f) ? 1 : 0);
    }

    // ----------------------------------------------------------
    // 8. Cleanup
    // ----------------------------------------------------------
    free(h_X); free(h_y);
    cudaFree(d_X);  cudaFree(d_y);
    cudaFree(d_W1); cudaFree(d_b1); cudaFree(d_W2); cudaFree(d_b2);
    cudaFree(d_z1); cudaFree(d_h1); cudaFree(d_z2); cudaFree(d_y_hat);
    cudaFree(d_delta1); cudaFree(d_delta2);
    cudaFree(d_dW1); cudaFree(d_db1); cudaFree(d_dW2); cudaFree(d_db2);
    cudaFree(d_loss);
    cudaEventDestroy(ev0); cudaEventDestroy(ev1);

    return 0;
}
