// gpu_memory_pool.cu - V3.1 GPU Memory Pool with CUDA Streams
// ONLY memory management - NO pyramid kernels!

#include <cuda_runtime.h>
#include <stdio.h>
#include <stdlib.h>
#include <sys/time.h>
#include "gpu_memory_pool.h"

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
// GPU MEMORY POOL STRUCTURE (WITH STREAMS)
//=============================================================================
typedef struct {
    // Image dimensions
    int max_ncols;
    int max_nrows;
    size_t max_img_size;  // bytes for level 0
    
    // Pyramid buffers
    int num_pyramid_levels;
    float **pyramid_images;      // One per level
    float **pyramid_gradx;       // X-gradients per level
    float **pyramid_grady;       // Y-gradients per level
    size_t *pyramid_sizes;       // Bytes per level
    int *pyramid_ncols;          // Cols per level
    int *pyramid_nrows;          // Rows per level
    
    // Working buffers (reused for all operations)
    float *work_input;           // Input buffer
    float *work_output;          // Output buffer
    float *work_temp;            // Temporary buffer
    float *kernel_buffer;        // Convolution kernels
    
    // Feature buffers
    size_t max_n_features;
    float *feat_x;
    float *feat_y;
    int *feat_val;
    int *pointlist;              // For feature selection
    
    // 🔥 CUDA STREAMS FOR ASYNC OPERATIONS
    cudaStream_t stream_convolution;  // For convolution ops
    cudaStream_t stream_features;     // For feature ops
    cudaStream_t stream_pyramid;      // For pyramid building
    cudaStream_t stream_default;      // Default stream (NULL)
    
    // Status
    int initialized;
    double init_time;
} GPUMemoryPool;

static GPUMemoryPool pool = {0};

//=============================================================================
// INITIALIZATION
//=============================================================================
void GPU_InitMemoryPool(int max_ncols, int max_nrows, int max_n_features, int num_pyramid_levels) {
    if (pool.initialized) {
        fprintf(stderr, "[GPU POOL] Already initialized, skipping\n");
        return;
    }
    
    printf("\n╔═══════════════════════════════════════════════════════════╗\n");
    printf("║         GPU MEMORY POOL INITIALIZATION (V3.1)             ║\n");
    printf("║                   WITH CUDA STREAMS                       ║\n");
    printf("╚═══════════════════════════════════════════════════════════╝\n\n");
    
    struct timeval start, end;
    gettimeofday(&start, NULL);
    
    pool.max_ncols = max_ncols;
    pool.max_nrows = max_nrows;
    pool.max_img_size = (size_t)max_ncols * (size_t)max_nrows * sizeof(float);
    pool.num_pyramid_levels = num_pyramid_levels;
    pool.max_n_features = max_n_features;
    
    printf("📊 Configuration:\n");
    printf("   Image: %dx%d (%zu MB)\n", max_ncols, max_nrows, pool.max_img_size / (1024*1024));
    printf("   Pyramid levels: %d\n", num_pyramid_levels);
    printf("   Max features: %zu\n", max_n_features);
    
    // Allocate pyramid metadata
    pool.pyramid_images = (float**)malloc(num_pyramid_levels * sizeof(float*));
    pool.pyramid_gradx = (float**)malloc(num_pyramid_levels * sizeof(float*));
    pool.pyramid_grady = (float**)malloc(num_pyramid_levels * sizeof(float*));
    pool.pyramid_sizes = (size_t*)malloc(num_pyramid_levels * sizeof(size_t));
    pool.pyramid_ncols = (int*)malloc(num_pyramid_levels * sizeof(int));
    pool.pyramid_nrows = (int*)malloc(num_pyramid_levels * sizeof(int));
    
    // Allocate pyramid buffers
    printf("\n📷 Allocating pyramid buffers:\n");
    int curr_ncols = max_ncols;
    int curr_nrows = max_nrows;
    size_t total_pyramid = 0;
    
    for (int level = 0; level < num_pyramid_levels; level++) {
        size_t level_size = (size_t)curr_ncols * (size_t)curr_nrows * sizeof(float);
        pool.pyramid_sizes[level] = level_size;
        pool.pyramid_ncols[level] = curr_ncols;
        pool.pyramid_nrows[level] = curr_nrows;
        
        CUDA_CHECK(cudaMalloc(&pool.pyramid_images[level], level_size));
        CUDA_CHECK(cudaMalloc(&pool.pyramid_gradx[level], level_size));
        CUDA_CHECK(cudaMalloc(&pool.pyramid_grady[level], level_size));
        
        total_pyramid += level_size * 3;
        printf("   Level %d: %dx%d (%zu KB)\n", level, curr_ncols, curr_nrows, level_size / 1024);
        
        curr_ncols /= 2;
        curr_nrows /= 2;
    }
    
    // Allocate working buffers
    printf("\n📦 Allocating working buffers:\n");
    CUDA_CHECK(cudaMalloc(&pool.work_input, pool.max_img_size));
    CUDA_CHECK(cudaMalloc(&pool.work_output, pool.max_img_size));
    CUDA_CHECK(cudaMalloc(&pool.work_temp, pool.max_img_size));
    CUDA_CHECK(cudaMalloc(&pool.kernel_buffer, 128 * sizeof(float)));
    printf("   Work buffers: 3x %zu KB + kernel\n", pool.max_img_size / 1024);
    
    // Allocate feature buffers
    printf("\n🎯 Allocating feature buffers:\n");
    size_t feat_float_size = max_n_features * sizeof(float);
    size_t feat_int_size = max_n_features * sizeof(int);
    size_t pointlist_size = max_n_features * 3 * sizeof(int);
    
    CUDA_CHECK(cudaMalloc(&pool.feat_x, feat_float_size));
    CUDA_CHECK(cudaMalloc(&pool.feat_y, feat_float_size));
    CUDA_CHECK(cudaMalloc(&pool.feat_val, feat_int_size));
    CUDA_CHECK(cudaMalloc(&pool.pointlist, pointlist_size));
    printf("   Features: %zu points (%zu KB)\n", max_n_features, 
           (feat_float_size * 2 + feat_int_size + pointlist_size) / 1024);
    
    // 🔥 CREATE CUDA STREAMS FOR ASYNC OPERATIONS
    printf("\n🌊 Creating CUDA streams for async operations:\n");
    
    // Create non-blocking streams for concurrent execution
    CUDA_CHECK(cudaStreamCreateWithFlags(&pool.stream_convolution, cudaStreamNonBlocking));
    CUDA_CHECK(cudaStreamCreateWithFlags(&pool.stream_features, cudaStreamNonBlocking));
    CUDA_CHECK(cudaStreamCreateWithFlags(&pool.stream_pyramid, cudaStreamNonBlocking));
    pool.stream_default = NULL;  // Default stream (synchronous)
    
    printf("   ✓ Convolution stream: %p\n", (void*)pool.stream_convolution);
    printf("   ✓ Feature ops stream: %p\n", (void*)pool.stream_features);
    printf("   ✓ Pyramid stream:     %p\n", (void*)pool.stream_pyramid);
    printf("   ✓ Default stream:     NULL (synchronous)\n");
    
    pool.initialized = 1;
    
    gettimeofday(&end, NULL);
    pool.init_time = (end.tv_sec - start.tv_sec) + (end.tv_usec - start.tv_usec) / 1e6;
    
    size_t total = total_pyramid + pool.max_img_size * 3 + feat_float_size * 2 + feat_int_size + pointlist_size;
    printf("\n✅ GPU Memory Pool initialized in %.3f seconds\n", pool.init_time);
    printf("   Total allocated: %.2f MB\n", total / (1024.0 * 1024.0));
    printf("   Streams created: 3 async + 1 default\n");
    printf("═══════════════════════════════════════════════════════════\n\n");
}

void GPU_FreeMemoryPool() {
    if (!pool.initialized) return;
    
    printf("\n🧹 Freeing GPU memory pool...\n");
    
    // Free pyramid buffers
    for (int i = 0; i < pool.num_pyramid_levels; i++) {
        cudaFree(pool.pyramid_images[i]);
        cudaFree(pool.pyramid_gradx[i]);
        cudaFree(pool.pyramid_grady[i]);
    }
    
    free(pool.pyramid_images);
    free(pool.pyramid_gradx);
    free(pool.pyramid_grady);
    free(pool.pyramid_sizes);
    free(pool.pyramid_ncols);
    free(pool.pyramid_nrows);
    
    // Free working buffers
    cudaFree(pool.work_input);
    cudaFree(pool.work_output);
    cudaFree(pool.work_temp);
    cudaFree(pool.kernel_buffer);
    
    // Free feature buffers
    cudaFree(pool.feat_x);
    cudaFree(pool.feat_y);
    cudaFree(pool.feat_val);
    cudaFree(pool.pointlist);
    
    // 🔥 DESTROY CUDA STREAMS
    printf("   Destroying CUDA streams...\n");
    if (pool.stream_convolution) cudaStreamDestroy(pool.stream_convolution);
    if (pool.stream_features) cudaStreamDestroy(pool.stream_features);
    if (pool.stream_pyramid) cudaStreamDestroy(pool.stream_pyramid);
    
    pool.initialized = 0;
    printf("✅ GPU memory pool freed (including streams)\n\n");
}

//=============================================================================
// 🔥 STREAM ACCESSOR FUNCTIONS
//=============================================================================

cudaStream_t GPU_GetDefaultStream() {
    return pool.stream_default;  // NULL = default stream
}

cudaStream_t GPU_GetConvolutionStream() {
    if (!pool.initialized) {
        fprintf(stderr, "[GPU POOL ERROR] Pool not initialized!\n");
        return NULL;
    }
    return pool.stream_convolution;
}

cudaStream_t GPU_GetFeatureStream() {
    if (!pool.initialized) {
        fprintf(stderr, "[GPU POOL ERROR] Pool not initialized!\n");
        return NULL;
    }
    return pool.stream_features;
}

cudaStream_t GPU_GetPyramidStream() {
    if (!pool.initialized) {
        fprintf(stderr, "[GPU POOL ERROR] Pool not initialized!\n");
        return NULL;
    }
    return pool.stream_pyramid;
}

void GPU_SyncAllStreams() {
    if (!pool.initialized) return;
    
    cudaStreamSynchronize(pool.stream_convolution);
    cudaStreamSynchronize(pool.stream_features);
    cudaStreamSynchronize(pool.stream_pyramid);
}

void GPU_SyncStream(cudaStream_t stream) {
    if (stream) {
        cudaStreamSynchronize(stream);
    } else {
        cudaDeviceSynchronize();  // NULL stream = sync all
    }
}

//=============================================================================
// 🔥 NEW: CONVENIENCE SYNC FUNCTIONS
//=============================================================================

void GPU_SyncConvolutionStream() {
    if (!pool.initialized) return;
    cudaStreamSynchronize(pool.stream_convolution);
}

void GPU_SyncFeatureStream() {
    if (!pool.initialized) return;
    cudaStreamSynchronize(pool.stream_features);
}

void GPU_SyncPyramidStream() {
    if (!pool.initialized) return;
    cudaStreamSynchronize(pool.stream_pyramid);
}

//=============================================================================
// EXISTING ACCESSOR FUNCTIONS (UNCHANGED)
//=============================================================================

float* GPU_GetPyramidImage(int level) {
    if (level < 0 || level >= pool.num_pyramid_levels) {
        fprintf(stderr, "[GPU POOL ERROR] Invalid pyramid level %d\n", level);
        return NULL;
    }
    return pool.pyramid_images[level];
}

float* GPU_GetPyramidGradX(int level) {
    if (level < 0 || level >= pool.num_pyramid_levels) {
        fprintf(stderr, "[GPU POOL ERROR] Invalid pyramid level %d\n", level);
        return NULL;
    }
    return pool.pyramid_gradx[level];
}

float* GPU_GetPyramidGradY(int level) {
    if (level < 0 || level >= pool.num_pyramid_levels) {
        fprintf(stderr, "[GPU POOL ERROR] Invalid pyramid level %d\n", level);
        return NULL;
    }
    return pool.pyramid_grady[level];
}

size_t GPU_GetPyramidSize(int level) {
    if (level < 0 || level >= pool.num_pyramid_levels) return 0;
    return pool.pyramid_sizes[level];
}

int GPU_GetNumPyramidLevels() {
    return pool.num_pyramid_levels;
}

float* GPU_GetWorkInput() { return pool.work_input; }
float* GPU_GetWorkOutput() { return pool.work_output; }
float* GPU_GetWorkTemp() { return pool.work_temp; }
float* GPU_GetKernel() { return pool.kernel_buffer; }

float* GPU_GetFeatX() { return pool.feat_x; }
float* GPU_GetFeatY() { return pool.feat_y; }
int* GPU_GetFeatVal() { return pool.feat_val; }
int* GPU_GetPointlist() { return pool.pointlist; }

size_t GPU_GetMaxImageSize() { return pool.max_img_size; }
size_t GPU_GetMaxKernelSize() { return 128 * sizeof(float); }
size_t GPU_GetMaxFeatures() { return pool.max_n_features; }
int GPU_IsPoolInitialized() { return pool.initialized; }
double GPU_GetInitTime() { return pool.init_time; }

void GPU_GetPoolDimensions(int *ncols, int *nrows) {
    if (ncols) *ncols = pool.max_ncols;
    if (nrows) *nrows = pool.max_nrows;
}

void GPU_PrintPoolStatus() {
    printf("\n╔═══════════════════════════════════════════════════════════╗\n");
    printf("║              GPU MEMORY POOL STATUS                       ║\n");
    printf("╚═══════════════════════════════════════════════════════════╝\n");
    printf("Status: %s\n", pool.initialized ? "INITIALIZED" : "NOT INITIALIZED");
    if (pool.initialized) {
        printf("Image: %dx%d\n", pool.max_ncols, pool.max_nrows);
        printf("Pyramid levels: %d\n", pool.num_pyramid_levels);
        printf("Max features: %zu\n", pool.max_n_features);
        printf("Init time: %.3f s\n", pool.init_time);
        printf("Streams:\n");
        printf("  - Convolution: %p\n", (void*)pool.stream_convolution);
        printf("  - Features:    %p\n", (void*)pool.stream_features);
        printf("  - Pyramid:     %p\n", (void*)pool.stream_pyramid);
    }
    printf("═══════════════════════════════════════════════════════════\n\n");
}

//=============================================================================
// PINNED MEMORY ALLOCATION HELPERS
//=============================================================================
float* GPU_AllocPinnedFloat(size_t n) {
    float* ptr;
    CUDA_CHECK(cudaHostAlloc(&ptr, n * sizeof(float), cudaHostAllocDefault));
    return ptr;
}

void GPU_FreePinned(void *ptr) {
    if (ptr) {
        CUDA_CHECK(cudaFreeHost(ptr));
    }
}

//=============================================================================
// 5.2 - STREAM SYNCHRONIZATION HELPERS
//=============================================================================
int* GPU_AllocPinnedInt(size_t n) {
    int* ptr;
    CUDA_CHECK(cudaHostAlloc(&ptr, n * sizeof(int), cudaHostAllocDefault));
    return ptr;
}

unsigned char* GPU_AllocPinnedUChar(size_t n) {
    unsigned char* ptr;
    CUDA_CHECK(cudaHostAlloc(&ptr, n * sizeof(unsigned char), cudaHostAllocDefault));
    return ptr;
}
