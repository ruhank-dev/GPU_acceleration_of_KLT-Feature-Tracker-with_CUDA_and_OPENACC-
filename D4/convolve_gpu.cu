// convolve_gpu.cu - GPU implementation with STREAMS + DEFERRED SYNC (V3.2)
#include <cuda_runtime.h>
#include <stdio.h>
#include <sys/time.h>
#include "gpu_memory_pool.h" 

//=============================================================================
// EXTERNAL DECLARATIONS
//=============================================================================
extern "C" void record_convolve_stats(double h2d, double kernel, double d2h, int is_vert);

extern "C" {
    float* GPU_GetWorkInput();
    float* GPU_GetWorkOutput();
    float* GPU_GetKernel();
    cudaStream_t GPU_GetConvolutionStream();
}

//=============================================================================
// TYPE DEFINITIONS
//=============================================================================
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
// CUDA KERNELS (UNCHANGED)
//=============================================================================
__global__ void convolveVertKernel(
    const float *d_input,
    float *d_output,
    const float *d_kernel,
    int ncols,
    int nrows,
    int kernel_width)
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
        int input_idx = r * ncols + col;
        sum += d_input[input_idx] * d_kernel[kernel_width - 1 - k];
    }
    
    d_output[idx] = sum;
}

__global__ void convolveHorizKernel(
    const float *d_input,
    float *d_output,
    const float *d_kernel,
    int ncols,
    int nrows,
    int kernel_width)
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
        int input_idx = row * ncols + c;
        sum += d_input[input_idx] * d_kernel[kernel_width - 1 - k];
    }
    
    d_output[idx] = sum;
}

//=============================================================================
// 🔥 HOST FUNCTIONS WITH DEFERRED SYNC
//=============================================================================
extern "C" {

void convolveImageVert_GPU(
    _KLT_FloatImage imgin,
    ConvolutionKernel kernel,
    _KLT_FloatImage imgout,
    GPUSyncMode sync)  // 🔥 NEW PARAMETER
{
    int ncols = imgin->ncols;
    int nrows = imgin->nrows;
    size_t img_size = (size_t)ncols * (size_t)nrows * sizeof(float);
    size_t kernel_size = (size_t)kernel.width * sizeof(float);

    if (kernel.width % 2 != 1) {
        fprintf(stderr, "Error: Kernel width must be odd\n");
        return;
    }
    if (imgin == imgout) {
        fprintf(stderr, "Error: Input and output must be different images\n");
        return;
    }

    float *d_input = GPU_GetWorkInput();
    float *d_output = GPU_GetWorkOutput();
    float *d_kernel = GPU_GetKernel();
    cudaStream_t stream = GPU_GetConvolutionStream();

    if (!d_input || !d_output || !d_kernel) {
        fprintf(stderr, "ERROR: GPU memory pool not initialized!\n");
        return;
    }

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

    // Kernel Launch
    dim3 blockSize(16, 16);
    dim3 gridSize((ncols + blockSize.x - 1) / blockSize.x,
                  (nrows + blockSize.y - 1) / blockSize.y);

    CUDA_CHECK(cudaEventRecord(k_start, stream));
    convolveVertKernel<<<gridSize, blockSize, 0, stream>>>(
        d_input, d_output, d_kernel, ncols, nrows, kernel.width);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaEventRecord(k_end, stream));

    // D2H Transfer
    CUDA_CHECK(cudaEventRecord(d2h_start, stream));
    CUDA_CHECK(cudaMemcpyAsync(imgout->data, d_output, img_size, 
                               cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaEventRecord(d2h_end, stream));

    // 🔥 CONDITIONAL SYNC
    // ALWAYS sync events for accurate timing
// 🔥 KEY FIX: Always sync events for timing AND record stats
CUDA_CHECK(cudaEventSynchronize(d2h_end));
    
float h2d_ms = 0.0f, kernel_ms = 0.0f, d2h_ms = 0.0f;
CUDA_CHECK(cudaEventElapsedTime(&h2d_ms, h2d_start, h2d_end));
CUDA_CHECK(cudaEventElapsedTime(&kernel_ms, k_start, k_end));
CUDA_CHECK(cudaEventElapsedTime(&d2h_ms, d2h_start, d2h_end));

// Always record stats (use is_vert=1 for Vert, is_vert=0 for Horiz)
record_convolve_stats(h2d_ms / 1000.0, kernel_ms / 1000.0, d2h_ms / 1000.0, 1);  // Change to 0 for Horiz

// Only sync stream/device if explicitly requested
if (sync == GPU_SYNC_STREAM) {
    CUDA_CHECK(cudaStreamSynchronize(stream));
} else if (sync == GPU_SYNC_ALL) {
    CUDA_CHECK(cudaDeviceSynchronize());
}
// GPU_SYNC_NONE: events synced for timing, stream continues async
// If GPU_SYNC_NONE: no sync, no timing - maximum async performance!
// If GPU_SYNC_NONE, we already synced events for timing, but don't sync stream

    CUDA_CHECK(cudaEventDestroy(h2d_start));
    CUDA_CHECK(cudaEventDestroy(h2d_end));
    CUDA_CHECK(cudaEventDestroy(k_start));
    CUDA_CHECK(cudaEventDestroy(k_end));
    CUDA_CHECK(cudaEventDestroy(d2h_start));
    CUDA_CHECK(cudaEventDestroy(d2h_end));
}

void convolveImageHoriz_GPU(
    _KLT_FloatImage imgin,
    ConvolutionKernel kernel,
    _KLT_FloatImage imgout,
    GPUSyncMode sync)  // 🔥 NEW PARAMETER
{
    int ncols = imgin->ncols;
    int nrows = imgin->nrows;
    size_t img_size = (size_t)ncols * (size_t)nrows * sizeof(float);
    size_t kernel_size = (size_t)kernel.width * sizeof(float);

    if (kernel.width % 2 != 1) {
        fprintf(stderr, "Error: Kernel width must be odd\n");
        return;
    }
    if (imgin == imgout) {
        fprintf(stderr, "Error: Input and output must be different images\n");
        return;
    }

    float *d_input = GPU_GetWorkInput();
    float *d_output = GPU_GetWorkOutput();
    float *d_kernel = GPU_GetKernel();
    cudaStream_t stream = GPU_GetConvolutionStream();

    if (!d_input || !d_output || !d_kernel) {
        fprintf(stderr, "ERROR: GPU memory pool not initialized!\n");
        return;
    }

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

    // Kernel Launch
    dim3 blockSize(16, 16);
    dim3 gridSize((ncols + blockSize.x - 1) / blockSize.x,
                  (nrows + blockSize.y - 1) / blockSize.y);

    CUDA_CHECK(cudaEventRecord(k_start, stream));
    convolveHorizKernel<<<gridSize, blockSize, 0, stream>>>(
        d_input, d_output, d_kernel, ncols, nrows, kernel.width);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaEventRecord(k_end, stream));

    // D2H Transfer
    CUDA_CHECK(cudaEventRecord(d2h_start, stream));
    CUDA_CHECK(cudaMemcpyAsync(imgout->data, d_output, img_size, 
                               cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaEventRecord(d2h_end, stream));

    // 🔥 CONDITIONAL SYNC
   // ALWAYS sync events for accurate timing
// 🔥 KEY FIX: Always sync events for timing AND record stats
CUDA_CHECK(cudaEventSynchronize(d2h_end));
    
float h2d_ms = 0.0f, kernel_ms = 0.0f, d2h_ms = 0.0f;
CUDA_CHECK(cudaEventElapsedTime(&h2d_ms, h2d_start, h2d_end));
CUDA_CHECK(cudaEventElapsedTime(&kernel_ms, k_start, k_end));
CUDA_CHECK(cudaEventElapsedTime(&d2h_ms, d2h_start, d2h_end));

// Always record stats (use is_vert=1 for Vert, is_vert=0 for Horiz)
record_convolve_stats(h2d_ms / 1000.0, kernel_ms / 1000.0, d2h_ms / 1000.0, 0);  // Change to 0 for Horiz

// Only sync stream/device if explicitly requested
if (sync == GPU_SYNC_STREAM) {
    CUDA_CHECK(cudaStreamSynchronize(stream));
} else if (sync == GPU_SYNC_ALL) {
    CUDA_CHECK(cudaDeviceSynchronize());
}
// GPU_SYNC_NONE: events synced for timing, stream continues async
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