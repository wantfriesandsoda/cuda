/* 
 * logistic_regression.cu
 *   - Write to basic CUDA kernels
 *   - Element-wise GPU operations (sigmoid)
 *   - Parallel reduction (loss computation)
 *   - Gradient descent on the GPU
 * Model:  y_hat = sigmoid(w1*x1 + w2*x2 + bias)
 * Data:   Two 2D Gaussian distributions (linearly separable)
 * Loss:   Binary cross-entropy
 * Update: Gradient descent
 */

#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <cuda_runtime.h>

// ============================================================
// HYPERPARAMETERS  -- I.C. : initial conditions
// ============================================================
#define N_SAMPLES     2000
#define N_FEATURES    2
#define LEARNING_RATE 0.05f
#define N_EPOCHS      22000
#define BLOCK_SIZE    256

// ============================================================
// Macro CUDA calls to catch errors
// ============================================================
#define CUDA_CHECK(call)                                                      \
    do {                                                                       \
        cudaError_t err = (call);                                              \
        if (err != cudaSuccess) {                                              \
            const char *name = cudaGetErrorName(err);                          \
            const char *msg  = cudaGetErrorString(err);                        \
            fprintf(stderr, "CUDA error at %s:%d: %s (%s)\n",                \
                    __FILE__, __LINE__, name ? name : "<unknown>",          \
                    msg  ? msg  : "<no message>");                          \
            exit(EXIT_FAILURE);                                                \
        }                                                                      \
    } while (0)

// ============================================================
// KERNEL 1: compute_predictions
//
// Each thread handles one sample i:
//   z        = bias + w[0]*X[i,0] + w[1]*X[i,1]
//   y_hat[i] = sigmoid(z) = 1 / (1 + exp(-z))
//
// This is the FORWARD PASS.
// ============================================================
__global__ void compute_predictions(
    const float *X,       // [N_SAMPLES x N_FEATURES] row-major
    const float *w,       // [N_FEATURES]
    const float *bias,    // scalar (pointer so device can update it)
    float       *y_hat,   // [N_SAMPLES] output
    int          n)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;

    float z = *bias;
    for (int j = 0; j < N_FEATURES; j++) {
        z += w[j] * X[i * N_FEATURES + j];
    }

    // Sigmoid activation
    y_hat[i] = 1.0f / (1.0f + expf(-z));
}

// ============================================================
// KERNEL 2: compute_gradients 
//  ... you can do the math ...
// For binary cross-entropy loss the gradient simplifies to:
//   error      = y_hat[i] - y[i]
//   dL/dw[j]  += error * X[i,j]
//   dL/dbias  += error
//
// Each thread computes one sample's contribution.
// atomicAdd accumulates across threads safely.
// ============================================================
__global__ void compute_gradients(
    const float *X,
    const float *y,
    const float *y_hat,
    float       *grad_w,    // [N_FEATURES]
    float       *grad_bias, // scalar
    int          n)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;

    float error = y_hat[i] - y[i];   // prediction error

    for (int j = 0; j < N_FEATURES; j++) {
        atomicAdd(&grad_w[j], error * X[i * N_FEATURES + j]);
    }
    atomicAdd(grad_bias, error);
}

// ============================================================
// KERNEL 3: zero_gradients
//
// Must be called at the start of each epoch to reset accumulators.
// ============================================================
__global__ void zero_gradients(float *grad_w, float *grad_bias, int n_features)
{
    int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j < n_features) grad_w[j] = 0.0f;
    if (j == 0)        *grad_bias = 0.0f;
}

// ============================================================
// KERNEL 4: update_weights, THIS IS THE MACHINE LEARNING MODEL 
//
// Gradient descent step (averaged over N samples):
//   w[j]  -= lr * grad_w[j] / N
//   bias  -= lr * grad_bias / N
// ============================================================
__global__ void update_weights(
    float       *w,
    float       *bias,
    const float *grad_w,
    const float *grad_bias,
    float        lr,
    int          n,
    int          n_features)
{
    int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j < n_features) {
        w[j] -= lr * grad_w[j] / (float)n;
    }
    if (j == 0) {
        *bias -= lr * (*grad_bias) / (float)n;
    }
}

// ============================================================
// KERNEL 5: compute_loss, Like the error between truth and predicted
//
// Binary cross-entropy (parallel reduction):
//   loss = -1/N * sum( y*log(y_hat) + (1-y)*log(1-y_hat) )
//
// Each block reduces its share into shared memory, then
// atomicAdd accumulates block results into a single value.
// ============================================================
__global__ void compute_loss(
    const float *y,
    const float *y_hat,
    float       *loss_out,
    int          n)
{
    __shared__ float shared[BLOCK_SIZE];

    int tid = threadIdx.x;
    int i   = blockIdx.x * blockDim.x + tid;

    float val = 0.0f;
    if (i < n) {
        const float eps = 1e-7f;  
        val = -(y[i] * logf(y_hat[i] + eps)
              + (1.0f - y[i]) * logf(1.0f - y_hat[i] + eps));
    }
    shared[tid] = val;
    __syncthreads();

    // Tree reduction: halve active threads each step
    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (tid < stride) {
            shared[tid] += shared[tid + stride];
        }
        __syncthreads();
    }

    if (tid == 0) {
        atomicAdd(loss_out, shared[0]);
    }
}

// ============================================================
// KERNEL 6: compute_accuracy
// Threshold y_hat at 0.5 and compare to true label.
// ============================================================
__global__ void compute_accuracy(
    const float *y,
    const float *y_hat,
    int         *correct,
    int          n)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;

    int predicted = (y_hat[i] >= 0.5f) ? 1 : 0;
    int actual    = (int)y[i];
    if (predicted == actual) {
        atomicAdd(correct, 1);
    }
}

// ============================================================
// CPU: Synthetic Data:  Generate two 2D Gaussian distributions
//   Class 0: centered at (-1.5, -1.5)
//   Class 1: centered at (+1.5, +1.5)
//   Std dev: 0.6 in each axis
// ============================================================
static float randf() { return (float)rand() / (float)RAND_MAX; }

static float gaussian_noise(float mean, float stddev)
{
    // Box-Muller transform
    float u1 = randf() + 1e-6f;
    float u2 = randf();
    float z  = sqrtf(-2.0f * logf(u1)) * cosf(2.0f * 3.14159265f * u2);
    return mean + stddev * z;
}

void generate_data(float *X, float *y, int n)
{
    srand(42);
    for (int i = 0; i < n; i++) {
        int label = (i < n / 2) ? 0 : 1;
        float cx  = label ?  2.0f : 0.0f;
        float cy  = label ?  2.0f : 0.0f;
        X[i * N_FEATURES + 0] = gaussian_noise(cx, 1.0f);
        X[i * N_FEATURES + 1] = gaussian_noise(cy, 1.0f);

        y[i] = (float)label;
    }
}

// ============================================================
// MAIN
// ============================================================
int main()
{
    printf("===========================================\n");
    printf("  CUDA Logistic Regression\n");
    printf("===========================================\n");
    printf("Samples: %d | Features: %d | Epochs: %d | LR: %.3f\n\n",
           N_SAMPLES, N_FEATURES, N_EPOCHS, LEARNING_RATE);

    // Check CUDA device availability early so failures are descriptive
    int devCount = 0;
    cudaError_t devErr = cudaGetDeviceCount(&devCount);
    if (devErr != cudaSuccess) {
        const char *name = cudaGetErrorName(devErr);
        const char *msg  = cudaGetErrorString(devErr);
        int drvVer = 0, rtVer = 0;
        cudaDriverGetVersion(&drvVer);
        cudaRuntimeGetVersion(&rtVer);
        fprintf(stderr, "Failed to query CUDA devices: code=%d name=%s msg=%s\n",
                (int)devErr,
                name ? name : "<unknown>",
                msg  ? msg  : "<no message>");
        fprintf(stderr, "CUDA driver/runtime versions: driver=%d runtime=%d\n",
                drvVer, rtVer);
        cudaError_t last = cudaGetLastError();
        fprintf(stderr, "cudaGetLastError() => %d (%s)\n",
                (int)last, cudaGetErrorName(last) ? cudaGetErrorName(last) : "<none>");
        return 1;
    }
    if (devCount == 0) {
        fprintf(stderr, "No CUDA devices found.\n");
        return 1;
    }
    CUDA_CHECK(cudaSetDevice(0));

    // ----------------------------------------------------------
    // 1. Generate data on CPU
    // ----------------------------------------------------------
    size_t bytes_X = N_SAMPLES * N_FEATURES * sizeof(float);
    size_t bytes_y = N_SAMPLES * sizeof(float);

    float *h_X = (float *)malloc(bytes_X);
    float *h_y = (float *)malloc(bytes_y);
    generate_data(h_X, h_y, N_SAMPLES);

    // ----------------------------------------------------------
    // 2. Allocate device memory
    // ----------------------------------------------------------
    float *d_X, *d_y, *d_y_hat;
    float *d_w, *d_bias;
    float *d_grad_w, *d_grad_bias;
    float *d_loss;
    int   *d_correct;


    CUDA_CHECK(cudaMalloc(&d_X,         bytes_X));
    CUDA_CHECK(cudaMalloc(&d_y,         bytes_y));
    CUDA_CHECK(cudaMalloc(&d_y_hat,     bytes_y));
    CUDA_CHECK(cudaMalloc(&d_w,         N_FEATURES * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_bias,      sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_grad_w,    N_FEATURES * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_grad_bias, sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_loss,      sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_correct,   sizeof(int)));

    // ----------------------------------------------------------
    // 3. Initialise weights to zero, copy data to device
    // ----------------------------------------------------------
    CUDA_CHECK(cudaMemcpy(d_X, h_X, bytes_X, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_y, h_y, bytes_y, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemset(d_w,    0, N_FEATURES * sizeof(float)));
    CUDA_CHECK(cudaMemset(d_bias, 0, sizeof(float)));

    int blocks = (N_SAMPLES + BLOCK_SIZE - 1) / BLOCK_SIZE;

    // ----------------------------------------------------------
    // Training loop
    // ----------------------------------------------------------
    for (int epoch = 0; epoch < N_EPOCHS; epoch++) {

        // Step A: zero_gradients 
	    // KERNEL Launch Configuration: --------------------------
	    //   num blocks            = 1 
	    //   num threads per block = N_FEATURES 
        zero_gradients<<<1, N_FEATURES>>>(d_grad_w, d_grad_bias, N_FEATURES);

        // Step B: forward pass — compute y_hat for every sample, inference
	    // KERNEL Launch Configuration: --------------------------
	    //   num blocks            = blocks 
	    //   num threads per block = BLOCK_SIZE 
        compute_predictions<<<blocks, BLOCK_SIZE>>>(
            d_X, d_w, d_bias, d_y_hat, N_SAMPLES);

        // Step C: compute gradients from prediction errors
	    // KERNEL Launch Configuration: --------------------------
	    //   num blocks            = blocks 
	    //   num threads per block = BLOCK_SIZE 
        compute_gradients<<<blocks, BLOCK_SIZE>>>(
            d_X, d_y, d_y_hat, d_grad_w, d_grad_bias, N_SAMPLES);

        // Step D: gradient descent weight update
	    // KERNEL Launch Configuration: --------------------------
	    //   num blocks            = 1
	    //   num threads per block = N_FEATURES
        update_weights<<<1, N_FEATURES>>>(
            d_w, d_bias, d_grad_w, d_grad_bias,
            LEARNING_RATE, N_SAMPLES, N_FEATURES);

        // Print stats every 200 epochs
        if ((epoch + 1) % 200 == 0) {
            // Refresh y_hat with the updated weights before computing metrics
            compute_predictions<<<blocks, BLOCK_SIZE>>>(
                d_X, d_w, d_bias, d_y_hat, N_SAMPLES);

            // Loss
            float h_loss = 0.0f;
            CUDA_CHECK(cudaMemcpy(d_loss, &h_loss, sizeof(float), cudaMemcpyHostToDevice));
            compute_loss<<<blocks, BLOCK_SIZE>>>(d_y, d_y_hat, d_loss, N_SAMPLES);
            CUDA_CHECK(cudaMemcpy(&h_loss, d_loss, sizeof(float), cudaMemcpyDeviceToHost));

            // Accuracy
            int h_correct = 0;
            CUDA_CHECK(cudaMemcpy(d_correct, &h_correct, sizeof(int), cudaMemcpyHostToDevice));
            compute_accuracy<<<blocks, BLOCK_SIZE>>>(d_y, d_y_hat, d_correct, N_SAMPLES);
            CUDA_CHECK(cudaMemcpy(&h_correct, d_correct, sizeof(int), cudaMemcpyDeviceToHost));

            // Weights
            float h_w[N_FEATURES];
            float h_bias;
            CUDA_CHECK(cudaMemcpy(h_w,    d_w,    N_FEATURES * sizeof(float), cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(&h_bias, d_bias, sizeof(float),             cudaMemcpyDeviceToHost));

            printf("Epoch %4d | Loss: %6.4f | Accuracy: %5.1f%% | "
                   "w=[%6.3f, %6.3f]  b=%6.3f\n",
                   epoch + 1,
                   h_loss / N_SAMPLES,
                   100.0f * h_correct / N_SAMPLES,
                   h_w[0], h_w[1], h_bias);
        }
    }

    // ----------------------------------------------------------
    // 5. Final results
    // ----------------------------------------------------------
    float h_w[N_FEATURES];
    float h_bias;
    CUDA_CHECK(cudaMemcpy(h_w,    d_w,    N_FEATURES * sizeof(float), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(&h_bias, d_bias, sizeof(float),             cudaMemcpyDeviceToHost));

    printf("\n=== Training Complete ===\n");
    printf("Final weights : w1 = %.4f   w2 = %.4f   bias = %.4f\n",
           h_w[0], h_w[1], h_bias);
    printf("Decision boundary: %.4f*x1 + %.4f*x2 + %.4f = 0\n",
           h_w[0], h_w[1], h_bias);

    // ----------------------------------------------------------
    // 6. Cleanup
    // ----------------------------------------------------------
    free(h_X);
    free(h_y);
    cudaFree(d_X);
    cudaFree(d_y);
    cudaFree(d_y_hat);
    cudaFree(d_w);
    cudaFree(d_bias);
    cudaFree(d_grad_w);
    cudaFree(d_grad_bias);
    cudaFree(d_loss);
    cudaFree(d_correct);

    return 0;
}
