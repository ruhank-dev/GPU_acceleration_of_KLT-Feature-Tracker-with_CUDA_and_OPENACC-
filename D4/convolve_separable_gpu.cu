// convolve_separable_gpu.cu - OPTIMIZED separable convolution WITH STREAMS
// FIXED: Made kernels static to avoid conflicts with convolve_gpu.cu

#include <cuda_runtime.h>
#include <stdio.h>
#include "gpu_memory_pool.h"

extern "C" void record_convolve_stats(double h2d, double kernel, double d2h, int is_vert);

// 🔥 NEW: Get stream for async operations
extern "C" {
    cudaStream_t GPU_GetConvolutionStream();
}

typedef struct {
    int ncols;
    int nrows;
    float *data;
} _KLT_FloatImageRec, *_KLT_FloatImage;

typedef struct {
    int width;
    float *data;
} ConvolutionKernel;

#define CUDA_CHECK(call) \
    do { \
        cudaError_t err = call; \
        if (err != cudaSuccess) { \
            fprintf(stderr, "CUDA error at %s:%d: %s\n", __FILE__, __LINE__, \
                    cudaGetErrorString(err)); \
            exit(EXIT_FAILURE); \
        } \
    } while(0)

//=============================================================================
// STATIC KERNELS (file-local, won't conflict with convolve_gpu.cu)
//=============================================================================
static __global__ void convolveSepVertKernel(
    const float *d_input, float *d_output, const float *d_kernel,
    int ncols, int nrows, int kernel_width)
{
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    
    if (col >= ncols || row >= nrows) return;
    
    int radius = kernel_width / 2;
    int idx = row * ncols + col;
    
    if (row < radius || row >= nrows - radius) {
        d_output[idx] = 0.0f;
        return;
    }
    
    float sum = 0.0f;
    for (int k = 0; k < kernel_width; k++) {
        int r = row - radius + k;
        sum += d_input[r * ncols + col] * d_kernel[kernel_width - 1 - k];
    }
    d_output[idx] = sum;
}

static __global__ void convolveSepHorizKernel(
    const float *d_input, float *d_output, const float *d_kernel,
    int ncols, int nrows, int kernel_width)
{
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    
    if (col >= ncols || row >= nrows) return;
    
    int radius = kernel_width / 2;
    int idx = row * ncols + col;
    
    if (col < radius || col >= ncols - radius) {
        d_output[idx] = 0.0f;
        return;
    }
    
    float sum = 0.0f;
    for (int k = 0; k < kernel_width; k++) {
        int c = col - radius + k;
        sum += d_input[row * ncols + c] * d_kernel[kernel_width - 1 - k];
    }
    d_output[idx] = sum;
}

//=============================================================================
// 🔥 BATCHED SEPARABLE CONVOLUTION WITH STREAMS
// Transfer ONCE, compute BOTH passes, transfer ONCE
//=============================================================================
extern "C" {

void convolveSeparable_GPU(
    _KLT_FloatImage imgin,
    ConvolutionKernel horiz_kernel,
    ConvolutionKernel vert_kernel,
    _KLT_FloatImage imgout,
    GPUSyncMode sync)  // 🔥 NEW PARAMETER
{
    int ncols = imgin->ncols;
    int nrows = imgin->nrows;
    size_t img_size = (size_t)ncols * (size_t)nrows * sizeof(float);

    float *d_input = GPU_GetWorkInput();
    float *d_temp = GPU_GetWorkTemp();
    float *d_output = GPU_GetWorkOutput();
    float *d_kernel = GPU_GetKernel();
    cudaStream_t stream = GPU_GetConvolutionStream();

    cudaEvent_t h2d_start, h2d_end, k_start, k_end, d2h_start, d2h_end;
    CUDA_CHECK(cudaEventCreate(&h2d_start));
    CUDA_CHECK(cudaEventCreate(&h2d_end));
    CUDA_CHECK(cudaEventCreate(&k_start));
    CUDA_CHECK(cudaEventCreate(&k_end));
    CUDA_CHECK(cudaEventCreate(&d2h_start));
    CUDA_CHECK(cudaEventCreate(&d2h_end));

    // ONE H2D transfer
    CUDA_CHECK(cudaEventRecord(h2d_start, stream));
    CUDA_CHECK(cudaMemcpyAsync(d_input, imgin->data, img_size, 
                               cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaEventRecord(h2d_end, stream));

    dim3 blockSize(16, 16);
    dim3 gridSize((ncols + blockSize.x - 1) / blockSize.x,
                  (nrows + blockSize.y - 1) / blockSize.y);

    CUDA_CHECK(cudaEventRecord(k_start, stream));

    // Pass 1: Horizontal
    CUDA_CHECK(cudaMemcpyAsync(d_kernel, horiz_kernel.data, 
                               horiz_kernel.width * sizeof(float), 
                               cudaMemcpyHostToDevice, stream));
    convolveSepHorizKernel<<<gridSize, blockSize, 0, stream>>>(
        d_input, d_temp, d_kernel, ncols, nrows, horiz_kernel.width);
    CUDA_CHECK(cudaGetLastError());

    // Pass 2: Vertical
    CUDA_CHECK(cudaMemcpyAsync(d_kernel, vert_kernel.data,
                               vert_kernel.width * sizeof(float), 
                               cudaMemcpyHostToDevice, stream));
    convolveSepVertKernel<<<gridSize, blockSize, 0, stream>>>(
        d_temp, d_output, d_kernel, ncols, nrows, vert_kernel.width);
    CUDA_CHECK(cudaGetLastError());

    CUDA_CHECK(cudaEventRecord(k_end, stream));

    // ONE D2H transfer
    CUDA_CHECK(cudaEventRecord(d2h_start, stream));
    CUDA_CHECK(cudaMemcpyAsync(imgout->data, d_output, img_size, 
                               cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaEventRecord(d2h_end, stream));

    // 🔥 CONDITIONAL SYNC
    // ALWAYS sync events for accurate timing
// 🔥 KEY FIX: Always sync events for timing AND record stats
// 🔥 KEY FIX: Always sync events for timing AND record stats
CUDA_CHECK(cudaEventSynchronize(d2h_end));
    
float h2d_ms = 0.0f, kernel_ms = 0.0f, d2h_ms = 0.0f;
CUDA_CHECK(cudaEventElapsedTime(&h2d_ms, h2d_start, h2d_end));
CUDA_CHECK(cudaEventElapsedTime(&kernel_ms, k_start, k_end));
CUDA_CHECK(cudaEventElapsedTime(&d2h_ms, d2h_start, d2h_end));

// Always record stats for both passes
record_convolve_stats(h2d_ms / 1000.0, kernel_ms / 2.0 / 1000.0, d2h_ms / 1000.0, 0);  // Horiz
record_convolve_stats(0.0, kernel_ms / 2.0 / 1000.0, 0.0, 1);  // Vert

// Only sync stream/device if explicitly requested
if (sync == GPU_SYNC_STREAM) {
    CUDA_CHECK(cudaStreamSynchronize(stream));
} else if (sync == GPU_SYNC_ALL) {
    CUDA_CHECK(cudaDeviceSynchronize());
}
// GPU_SYNC_NONE: events synced for timing, stream continues async
// GPU_SYNC_NONE: events synced for timing, stream continues async
// If GPU_SYNC_NONE, we already synced events for timing, but don't sync stream

    CUDA_CHECK(cudaEventDestroy(h2d_start));
    CUDA_CHECK(cudaEventDestroy(h2d_end));
    CUDA_CHECK(cudaEventDestroy(k_start));
    CUDA_CHECK(cudaEventDestroy(k_end));
    CUDA_CHECK(cudaEventDestroy(d2h_start));
    CUDA_CHECK(cudaEventDestroy(d2h_end));
}

} // extern "C"