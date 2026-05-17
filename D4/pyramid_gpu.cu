// pyramid_gpu.cu - V3.1 GPU pyramid builder using POOL BUFFERS + STREAMS
// Zero malloc/free overhead - everything stays on GPU!
// NOW WITH ASYNC OPERATIONS!

#include <cuda_runtime.h>
#include <stdio.h>
#include <string.h>
#include "gpu_memory_pool.h"

extern "C" void record_convolve_stats(double h2d, double kernel, double d2h, int is_vert);
extern "C" void record_pyramid_gradient_stats(double time);  // 🔥 ADD THIS
extern "C" void record_pyramid_build_stats(double time);
// 🔥 NEW: Get pyramid stream for async operations
extern "C" {
    cudaStream_t GPU_GetPyramidStream();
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
// CUDA KERNELS (UNCHANGED)
//=============================================================================

/**
 * Subsample image 2x2 -> 1 (pyramid downsampling)
 */
__global__ void subsampleKernel(
    const float *d_input,
    float *d_output,
    int in_ncols, int in_nrows,
    int out_ncols, int out_nrows,
    int subsampling)
{
    int out_x = blockIdx.x * blockDim.x + threadIdx.x;
    int out_y = blockIdx.y * blockDim.y + threadIdx.y;
    
    if (out_x >= out_ncols || out_y >= out_nrows) return;
    
    int subhalf = subsampling / 2;
    int in_x = subsampling * out_x + subhalf;
    int in_y = subsampling * out_y + subhalf;
    
    if (in_x < in_ncols && in_y < in_nrows) {
        d_output[out_y * out_ncols + out_x] = d_input[in_y * in_ncols + in_x];
    } else {
        d_output[out_y * out_ncols + out_x] = 0.0f;
    }
}

/**
 * Separable Gaussian - Horizontal pass
 */
__global__ void gaussHorizKernel(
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

/**
 * Separable Gaussian - Vertical pass
 */
__global__ void gaussVertKernel(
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

/**
 * Compute gradients using derivative kernel
 */
__global__ void computeGradientKernel(
    const float *d_input,
    float *d_gradx,
    float *d_grady,
    const float *d_gauss_kernel,
    const float *d_deriv_kernel,
    int ncols, int nrows,
    int gauss_width,
    int deriv_width)
{
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    
    if (col >= ncols || row >= nrows) return;
    
    int grad_radius = deriv_width / 2;
    int gauss_radius = gauss_width / 2;
    
    // Compute gradx (deriv_x * gauss_y)
    if (col >= grad_radius && col < ncols - grad_radius &&
        row >= gauss_radius && row < nrows - gauss_radius) {
        
        float sum_x = 0.0f;
        for (int k = 0; k < deriv_width; k++) {
            int c = col - grad_radius + k;
            float val = 0.0f;
            for (int ky = 0; ky < gauss_width; ky++) {
                int r = row - gauss_radius + ky;
                val += d_input[r * ncols + c] * d_gauss_kernel[gauss_width - 1 - ky];
            }
            sum_x += val * d_deriv_kernel[deriv_width - 1 - k];
        }
        d_gradx[row * ncols + col] = sum_x;
    } else {
        d_gradx[row * ncols + col] = 0.0f;
    }
    
    // Compute grady (gauss_x * deriv_y)
    if (col >= gauss_radius && col < ncols - gauss_radius &&
        row >= grad_radius && row < nrows - grad_radius) {
        
        float sum_y = 0.0f;
        for (int k = 0; k < deriv_width; k++) {
            int r = row - grad_radius + k;
            float val = 0.0f;
            for (int kx = 0; kx < gauss_width; kx++) {
                int c = col - gauss_radius + kx;
                val += d_input[r * ncols + c] * d_gauss_kernel[gauss_width - 1 - kx];
            }
            sum_y += val * d_deriv_kernel[deriv_width - 1 - k];
        }
        d_grady[row * ncols + col] = sum_y;
    } else {
        d_grady[row * ncols + col] = 0.0f;
    }
}

//=============================================================================
// 🔥 HOST FUNCTIONS - PYRAMID COMPUTATION WITH STREAMS
//=============================================================================

extern "C" {

/**
 * Build complete pyramid using GPU pool buffers + STREAMS (ZERO malloc overhead!)
 */
 
 void _KLTComputePyramid_GPU(
    _KLT_FloatImage img_level0,
    void *pyramid_ptr,
    ConvolutionKernel gauss_kernel,
    int subsampling)
{
    typedef struct {
        int subsampling;
        int nLevels;
        _KLT_FloatImage *img;
        int *ncols;
        int *nrows;
    } _KLT_PyramidRec;
    
    _KLT_PyramidRec *pyramid = (_KLT_PyramidRec *)pyramid_ptr;
    
    printf("\n🔺 GPU Pyramid Build (subsampling=%d, levels=%d)\n", 
           subsampling, pyramid->nLevels);
    
    cudaStream_t stream = GPU_GetPyramidStream();
    
    // Upload kernel (async)
    float *d_kernel = GPU_GetKernel();
    CUDA_CHECK(cudaMemcpyAsync(d_kernel, gauss_kernel.data,
                               gauss_kernel.width * sizeof(float),
                               cudaMemcpyHostToDevice, stream));
    
    cudaEvent_t start, stop;
    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&stop));
    CUDA_CHECK(cudaEventRecord(start, stream));
    
    // Level 0: Upload base image (async)
    float *d_level0 = GPU_GetPyramidImage(0);
    int ncols = img_level0->ncols;
    int nrows = img_level0->nrows;
    size_t level0_size = ncols * nrows * sizeof(float);
    
    CUDA_CHECK(cudaMemcpyAsync(d_level0, img_level0->data, level0_size,
                               cudaMemcpyHostToDevice, stream));
    
    memcpy(pyramid->img[0]->data, img_level0->data, level0_size);
    
    double total_h2d = 0.0, total_kernel = 0.0, total_d2h = 0.0;
    
    // Build remaining levels (ALL ASYNC - no intermediate syncs!)
    // Build remaining levels (ALL ASYNC - no intermediate syncs!)
    for (int level = 1; level < pyramid->nLevels; level++) {
        // 🔥 Events for this level's convolutions
        cudaEvent_t h_start, h_end, v_start, v_end;
        CUDA_CHECK(cudaEventCreate(&h_start));
        CUDA_CHECK(cudaEventCreate(&h_end));
        CUDA_CHECK(cudaEventCreate(&v_start));
        CUDA_CHECK(cudaEventCreate(&v_end));
        
        float *d_curr_level = GPU_GetPyramidImage(level - 1);
        float *d_next_level = GPU_GetPyramidImage(level);
        float *d_temp = GPU_GetWorkTemp();
        
        int curr_ncols = pyramid->ncols[level - 1];
        int curr_nrows = pyramid->nrows[level - 1];
        int next_ncols = curr_ncols / subsampling;
        int next_nrows = curr_nrows / subsampling;
        
        printf("  Level %d: %dx%d -> %dx%d\n", 
               level, curr_ncols, curr_nrows, next_ncols, next_nrows);
        
        dim3 blockSize(16, 16);
        dim3 gridSize((curr_ncols + 15) / 16, (curr_nrows + 15) / 16);
        
        // 🔥 Horizontal pass with timing
        CUDA_CHECK(cudaEventRecord(h_start, stream));
        gaussHorizKernel<<<gridSize, blockSize, 0, stream>>>(
            d_curr_level, d_temp, d_kernel,
            curr_ncols, curr_nrows, gauss_kernel.width);
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaEventRecord(h_end, stream));
        
        // 🔥 Vertical pass with timing
        CUDA_CHECK(cudaEventRecord(v_start, stream));
        gaussVertKernel<<<gridSize, blockSize, 0, stream>>>(
            d_temp, d_curr_level, d_kernel,
            curr_ncols, curr_nrows, gauss_kernel.width);
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaEventRecord(v_end, stream));
        
        // 🔥 Sync events and record stats for this level
        CUDA_CHECK(cudaEventSynchronize(h_end));
        CUDA_CHECK(cudaEventSynchronize(v_end));
        
        float h_ms = 0.0f, v_ms = 0.0f;
        CUDA_CHECK(cudaEventElapsedTime(&h_ms, h_start, h_end));
        CUDA_CHECK(cudaEventElapsedTime(&v_ms, v_start, v_end));
        
        // Record as convolution operations (no transfer overhead - already on GPU)
        record_convolve_stats(0.0, h_ms / 1000.0, 0.0, 0);  // Horizontal
        record_convolve_stats(0.0, v_ms / 1000.0, 0.0, 1);  // Vertical
        
        CUDA_CHECK(cudaEventDestroy(h_start));
        CUDA_CHECK(cudaEventDestroy(h_end));
        CUDA_CHECK(cudaEventDestroy(v_start));
        CUDA_CHECK(cudaEventDestroy(v_end));
        // Subsample (async)
        dim3 subGrid((next_ncols + 15) / 16, (next_nrows + 15) / 16);
        subsampleKernel<<<subGrid, blockSize, 0, stream>>>(
            d_curr_level, d_next_level,
            curr_ncols, curr_nrows,
            next_ncols, next_nrows,
            subsampling);
        CUDA_CHECK(cudaGetLastError());
        
        // Download this level (async)
        size_t level_size = next_ncols * next_nrows * sizeof(float);
        CUDA_CHECK(cudaMemcpyAsync(pyramid->img[level]->data, d_next_level,
                                   level_size, cudaMemcpyDeviceToHost, stream));
        
       // CUDA_CHECK(cudaEventRecord(level_end, stream));
        
        // 🔥 DON'T SYNC HERE - let all levels queue up!
        // We'll sync once at the very end
        
       // CUDA_CHECK(cudaEventDestroy(level_start));
        //CUDA_CHECK(cudaEventDestroy(level_end));
    }
    
    // 🔥 SYNC ONCE at the very end
    CUDA_CHECK(cudaEventRecord(stop, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));
    
    float elapsed_ms = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&elapsed_ms, start, stop));
    
    printf("  ✅ Pyramid built in %.2f ms (all levels overlapped!)\n", elapsed_ms);
    
    record_pyramid_build_stats(elapsed_ms / 1000.0);  // Convert to seconds

    CUDA_CHECK(cudaEventDestroy(start));
    CUDA_CHECK(cudaEventDestroy(stop));
}


/**
 * Compute gradients for pyramid level - NO SYNC until end
 */
void _KLTComputePyramidGradients_GPU(
    int level,
    ConvolutionKernel gauss_kernel,
    ConvolutionKernel deriv_kernel,
    int ncols,
    int nrows)
{
    printf("🔍 Computing gradients for level %d (%dx%d)\n", level, ncols, nrows);
    
    cudaStream_t stream = GPU_GetPyramidStream();
    
    float *d_img = GPU_GetPyramidImage(level);
    float *d_gradx = GPU_GetPyramidGradX(level);
    float *d_grady = GPU_GetPyramidGradY(level);
    float *d_gauss = GPU_GetKernel();
    float *d_deriv = GPU_GetWorkTemp();
    
    // Upload kernels (async)
    CUDA_CHECK(cudaMemcpyAsync(d_gauss, gauss_kernel.data,
                               gauss_kernel.width * sizeof(float),
                               cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaMemcpyAsync(d_deriv, deriv_kernel.data,
                               deriv_kernel.width * sizeof(float),
                               cudaMemcpyHostToDevice, stream));
    
    dim3 blockSize(16, 16);
    dim3 gridSize((ncols + 15) / 16, (nrows + 15) / 16);
    
    cudaEvent_t start, stop;
    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&stop));
    CUDA_CHECK(cudaEventRecord(start, stream));
    
    // Compute gradients (async)
    computeGradientKernel<<<gridSize, blockSize, 0, stream>>>(
        d_img, d_gradx, d_grady,
        d_gauss, d_deriv,
        ncols, nrows,
        gauss_kernel.width,
        deriv_kernel.width);
    CUDA_CHECK(cudaGetLastError());
    
    CUDA_CHECK(cudaEventRecord(stop, stream));
    
    // 🔥 SYNC at end (gradients computed async)
    CUDA_CHECK(cudaStreamSynchronize(stream));
    
    float elapsed_ms = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&elapsed_ms, start, stop));
    
    printf("  ✅ Gradients computed in %.2f ms\n", elapsed_ms);

    // ADD THIS:
    record_pyramid_gradient_stats(elapsed_ms / 1000.0);  // Convert to seconds
    
    CUDA_CHECK(cudaEventDestroy(start));
    CUDA_CHECK(cudaEventDestroy(stop));
}


/**
 * Get gradient images - MUST sync before returning
 */
void _KLTGetPyramidGradients_GPU(
    int level,
    _KLT_FloatImage gradx_out,
    _KLT_FloatImage grady_out,
    int ncols,
    int nrows)
{
    cudaStream_t stream = GPU_GetPyramidStream();
    
    float *d_gradx = GPU_GetPyramidGradX(level);
    float *d_grady = GPU_GetPyramidGradY(level);
    
    size_t size = ncols * nrows * sizeof(float);
    
    // Async transfers
    CUDA_CHECK(cudaMemcpyAsync(gradx_out->data, d_gradx, size, 
                               cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaMemcpyAsync(grady_out->data, d_grady, size, 
                               cudaMemcpyDeviceToHost, stream));
    
    // 🔥 MUST sync - CPU needs this data immediately
    CUDA_CHECK(cudaStreamSynchronize(stream));
}
/**
 * Upload pyramid image from CPU to GPU
 */
void _KLTUploadPyramidImage_GPU(
    int level,
    _KLT_FloatImage img)
{
    cudaStream_t stream = GPU_GetPyramidStream();
    float *d_img = GPU_GetPyramidImage(level);
    
    size_t size = img->ncols * img->nrows * sizeof(float);
    
    CUDA_CHECK(cudaMemcpyAsync(d_img, img->data, size,
                               cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));
}
} // extern "C"
