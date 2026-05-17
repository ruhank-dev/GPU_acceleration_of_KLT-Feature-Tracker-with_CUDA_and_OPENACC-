// convolve_gpu_shared.cu - Convolution with SHARED MEMORY optimization
#include <cuda_runtime.h>
#include <stdio.h>
#include "gpu_memory_pool.h"

extern "C" void record_convolve_stats(double h2d, double kernel, double d2h, int is_vert);

extern "C" {
    float* GPU_GetWorkInput();
    float* GPU_GetWorkOutput();
    float* GPU_GetKernel();
    cudaStream_t GPU_GetConvolutionStream();
}

typedef struct {
    int width;
    float *data;
} ConvolutionKernel;

typedef struct {
    int ncols;
    int nrows;
    float *data;
} _KLT_FloatImageRec, *_KLT_FloatImage;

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
// SHARED MEMORY KERNELS - OPTIMIZED
//=============================================================================

/**
 * Vertical Convolution with Shared Memory
 * 
 * OPTIMIZATION STRATEGY:
 * - Load TILE + HALO into shared memory (one load per thread)
 * - All threads in block reuse this cached data
 * - Reduces global memory bandwidth by ~kernel_width factor
 */
__global__ void convolveVertKernel_Shared(
    const float *d_input,
    float *d_output,
    const float *d_kernel,
    int ncols,
    int nrows,
    int kernel_width)
{
    // Thread coordinates
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    
    int tx = threadIdx.x;
    int ty = threadIdx.y;
    int radius = kernel_width / 2;
    
    // Shared memory for tile + halo regions
    extern __shared__ float s_data[];
    
    // Calculate shared memory dimensions (tile + halo)
    int s_width = blockDim.x;
    int s_height = blockDim.y + 2 * radius;
    
    // Load center tile
    if (col < ncols && row < nrows) {
        s_data[ty * s_width + tx] = d_input[row * ncols + col];
    }
    
    // Load TOP halo (first threads load extra rows above)
    if (ty < radius && row >= radius) {
        int halo_row = row - radius;
        if (col < ncols && halo_row >= 0) {
            s_data[(ty) * s_width + tx] = d_input[halo_row * ncols + col];
        }
    }
    
    // Load BOTTOM halo (last threads load extra rows below)
    if (ty >= blockDim.y - radius && row + radius < nrows) {
        int halo_row = row + radius;
        if (col < ncols) {
            s_data[(ty + 2 * radius) * s_width + tx] = d_input[halo_row * ncols + col];
        }
    }
    
    __syncthreads();  // Wait for all loads to complete
    
    // Boundary check
    if (col >= ncols || row >= nrows) return;
    
    // Check if we're in valid region
    if (row < radius || row >= nrows - radius) {
        d_output[row * ncols + col] = 0.0f;
        return;
    }
    
    // Perform convolution using shared memory
    float sum = 0.0f;
    for (int k = 0; k < kernel_width; k++) {
        int s_row = ty + k;  // Offset in shared memory
        sum += s_data[s_row * s_width + tx] * d_kernel[kernel_width - 1 - k];
    }
    
    d_output[row * ncols + col] = sum;
}

/**
 * Horizontal Convolution with Shared Memory
 * 
 * OPTIMIZATION STRATEGY:
 * - Load TILE + LEFT/RIGHT HALO into shared memory
 * - Coalesced global memory access (consecutive threads → consecutive addresses)
 * - Shared memory bank conflict optimization (padding if needed)
 */
__global__ void convolveHorizKernel_Shared(
    const float *d_input,
    float *d_output,
    const float *d_kernel,
    int ncols,
    int nrows,
    int kernel_width)
{
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    
    int tx = threadIdx.x;
    int ty = threadIdx.y;
    int radius = kernel_width / 2;
    
    // Shared memory with padding to avoid bank conflicts
    extern __shared__ float s_data[];
    
    // Shared memory dimensions
    int s_width = blockDim.x + 2 * radius;
    
    // Load center tile
    if (col < ncols && row < nrows) {
        s_data[ty * s_width + (tx + radius)] = d_input[row * ncols + col];
    }
    
    // Load LEFT halo
    if (tx < radius) {
        int halo_col = col - radius;
        if (halo_col >= 0 && row < nrows) {
            s_data[ty * s_width + tx] = d_input[row * ncols + halo_col];
        } else {
            s_data[ty * s_width + tx] = 0.0f;
        }
    }
    
    // Load RIGHT halo
    if (tx >= blockDim.x - radius) {
        int halo_col = col + radius;
        if (halo_col < ncols && row < nrows) {
            s_data[ty * s_width + (tx + 2 * radius)] = d_input[row * ncols + halo_col];
        } else {
            s_data[ty * s_width + (tx + 2 * radius)] = 0.0f;
        }
    }
    
    __syncthreads();
    
    if (col >= ncols || row >= nrows) return;
    
    if (col < radius || col >= ncols - radius) {
        d_output[row * ncols + col] = 0.0f;
        return;
    }
    
    // Perform convolution using shared memory
    float sum = 0.0f;
    for (int k = 0; k < kernel_width; k++) {
        int s_col = tx + k;  // Offset in shared memory
        sum += s_data[ty * s_width + s_col] * d_kernel[kernel_width - 1 - k];
    }
    
    d_output[row * ncols + col] = sum;
}

//=============================================================================
// HOST WRAPPER FUNCTIONS
//=============================================================================

extern "C" {

void convolveImageVert_GPU_Shared(
    _KLT_FloatImage imgin,
    ConvolutionKernel kernel,
    _KLT_FloatImage imgout,
    GPUSyncMode sync)
{
    int ncols = imgin->ncols;
    int nrows = imgin->nrows;
    size_t img_size = (size_t)ncols * (size_t)nrows * sizeof(float);
    size_t kernel_size = (size_t)kernel.width * sizeof(float);

    if (kernel.width % 2 != 1) {
        fprintf(stderr, "Error: Kernel width must be odd\n");
        return;
    }

    float *d_input = GPU_GetWorkInput();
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

    // H2D Transfer
    CUDA_CHECK(cudaEventRecord(h2d_start, stream));
    CUDA_CHECK(cudaMemcpyAsync(d_input, imgin->data, img_size, 
                               cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaMemcpyAsync(d_kernel, kernel.data, kernel_size, 
                               cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaEventRecord(h2d_end, stream));

    // Launch configuration for shared memory
    dim3 blockSize(16, 16);  // 256 threads per block
    dim3 gridSize((ncols + blockSize.x - 1) / blockSize.x,
                  (nrows + blockSize.y - 1) / blockSize.y);

    // Calculate shared memory size
    int radius = kernel.width / 2;
    int s_width = blockSize.x;
    int s_height = blockSize.y + 2 * radius;
    size_t shared_mem_size = s_width * s_height * sizeof(float);

    CUDA_CHECK(cudaEventRecord(k_start, stream));
    convolveVertKernel_Shared<<<gridSize, blockSize, shared_mem_size, stream>>>(
        d_input, d_output, d_kernel, ncols, nrows, kernel.width);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaEventRecord(k_end, stream));

    // D2H Transfer
    CUDA_CHECK(cudaEventRecord(d2h_start, stream));
    CUDA_CHECK(cudaMemcpyAsync(imgout->data, d_output, img_size, 
                               cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaEventRecord(d2h_end, stream));

    // Conditional sync
    // ALWAYS sync events for accurate timing
// ✅ ONLY sync if explicitly requested (for functional correctness)
CUDA_CHECK(cudaEventSynchronize(d2h_end));
    
float h2d_ms = 0.0f, kernel_ms = 0.0f, d2h_ms = 0.0f;
CUDA_CHECK(cudaEventElapsedTime(&h2d_ms, h2d_start, h2d_end));
CUDA_CHECK(cudaEventElapsedTime(&kernel_ms, k_start, k_end));
CUDA_CHECK(cudaEventElapsedTime(&d2h_ms, d2h_start, d2h_end));

// Always record stats (use is_vert=1 for Vert, is_vert=0 for Horiz)
record_convolve_stats(h2d_ms / 1000.0, kernel_ms / 1000.0, d2h_ms / 1000.0, 1);  // Vert
// OR
record_convolve_stats(h2d_ms / 1000.0, kernel_ms / 1000.0, d2h_ms / 1000.0, 0);  // Horiz

// Only sync stream/device if explicitly requested
if (sync == GPU_SYNC_STREAM) {
    CUDA_CHECK(cudaStreamSynchronize(stream));
} else if (sync == GPU_SYNC_ALL) {
    CUDA_CHECK(cudaDeviceSynchronize());
}else if (sync == GPU_SYNC_ALL) {
    CUDA_CHECK(cudaDeviceSynchronize());
    
    float h2d_ms = 0.0f, kernel_ms = 0.0f, d2h_ms = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&h2d_ms, h2d_start, h2d_end));
    CUDA_CHECK(cudaEventElapsedTime(&kernel_ms, k_start, k_end));
    CUDA_CHECK(cudaEventElapsedTime(&d2h_ms, d2h_start, d2h_end));
    record_convolve_stats(h2d_ms / 1000.0, kernel_ms / 1000.0, d2h_ms / 1000.0, 1);
}
// If GPU_SYNC_NONE: no sync, no timing - maximum async performance!
// If GPU_SYNC_NONE, we already synced events for timing, but don't sync stream

    CUDA_CHECK(cudaEventDestroy(h2d_start));
    CUDA_CHECK(cudaEventDestroy(h2d_end));
    CUDA_CHECK(cudaEventDestroy(k_start));
    CUDA_CHECK(cudaEventDestroy(k_end));
    CUDA_CHECK(cudaEventDestroy(d2h_start));
    CUDA_CHECK(cudaEventDestroy(d2h_end));
}

void convolveImageHoriz_GPU_Shared(
    _KLT_FloatImage imgin,
    ConvolutionKernel kernel,
    _KLT_FloatImage imgout,
    GPUSyncMode sync)
{
    int ncols = imgin->ncols;
    int nrows = imgin->nrows;
    size_t img_size = (size_t)ncols * (size_t)nrows * sizeof(float);
    size_t kernel_size = (size_t)kernel.width * sizeof(float);

    if (kernel.width % 2 != 1) {
        fprintf(stderr, "Error: Kernel width must be odd\n");
        return;
    }

    float *d_input = GPU_GetWorkInput();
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

    // H2D Transfer
    CUDA_CHECK(cudaEventRecord(h2d_start, stream));
    CUDA_CHECK(cudaMemcpyAsync(d_input, imgin->data, img_size, 
                               cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaMemcpyAsync(d_kernel, kernel.data, kernel_size, 
                               cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaEventRecord(h2d_end, stream));

    // Launch configuration
    dim3 blockSize(16, 16);
    dim3 gridSize((ncols + blockSize.x - 1) / blockSize.x,
                  (nrows + blockSize.y - 1) / blockSize.y);

    // Calculate shared memory size
    int radius = kernel.width / 2;
    int s_width = blockSize.x + 2 * radius;
    int s_height = blockSize.y;
    size_t shared_mem_size = s_width * s_height * sizeof(float);

    CUDA_CHECK(cudaEventRecord(k_start, stream));
    convolveHorizKernel_Shared<<<gridSize, blockSize, shared_mem_size, stream>>>(
        d_input, d_output, d_kernel, ncols, nrows, kernel.width);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaEventRecord(k_end, stream));

    // D2H Transfer
    CUDA_CHECK(cudaEventRecord(d2h_start, stream));
    CUDA_CHECK(cudaMemcpyAsync(imgout->data, d_output, img_size, 
                               cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaEventRecord(d2h_end, stream));

    // Conditional sync
// ✅ ONLY sync if explicitly requested (for functional correctness)
CUDA_CHECK(cudaEventSynchronize(d2h_end));
    
float h2d_ms = 0.0f, kernel_ms = 0.0f, d2h_ms = 0.0f;
CUDA_CHECK(cudaEventElapsedTime(&h2d_ms, h2d_start, h2d_end));
CUDA_CHECK(cudaEventElapsedTime(&kernel_ms, k_start, k_end));
CUDA_CHECK(cudaEventElapsedTime(&d2h_ms, d2h_start, d2h_end));

// Always record stats (use is_vert=1 for Vert, is_vert=0 for Horiz)
record_convolve_stats(h2d_ms / 1000.0, kernel_ms / 1000.0, d2h_ms / 1000.0, 1);  // Vert
// OR
record_convolve_stats(h2d_ms / 1000.0, kernel_ms / 1000.0, d2h_ms / 1000.0, 0);  // Horiz

// Only sync stream/device if explicitly requested
if (sync == GPU_SYNC_STREAM) {
    CUDA_CHECK(cudaStreamSynchronize(stream));
} else if (sync == GPU_SYNC_ALL) {
    CUDA_CHECK(cudaDeviceSynchronize());
}else if (sync == GPU_SYNC_ALL) {
    CUDA_CHECK(cudaDeviceSynchronize());
    
    float h2d_ms = 0.0f, kernel_ms = 0.0f, d2h_ms = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&h2d_ms, h2d_start, h2d_end));
    CUDA_CHECK(cudaEventElapsedTime(&kernel_ms, k_start, k_end));
    CUDA_CHECK(cudaEventElapsedTime(&d2h_ms, d2h_start, d2h_end));
    record_convolve_stats(h2d_ms / 1000.0, kernel_ms / 1000.0, d2h_ms / 1000.0, 1);
}
// If GPU_SYNC_NONE: no sync, no timing - maximum async performance!
// If GPU_SYNC_NONE, we already synced events for timing, but don't sync stream

    CUDA_CHECK(cudaEventDestroy(h2d_start));
    CUDA_CHECK(cudaEventDestroy(h2d_end));
    CUDA_CHECK(cudaEventDestroy(k_start));
    CUDA_CHECK(cudaEventDestroy(k_end));
    CUDA_CHECK(cudaEventDestroy(d2h_start));
    CUDA_CHECK(cudaEventDestroy(d2h_end));
}

} // extern "C"
