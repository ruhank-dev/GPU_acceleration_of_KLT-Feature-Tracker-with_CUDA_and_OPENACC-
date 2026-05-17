// feature_ops_gpu.cu - GPU implementations with UNIFIED stats + STREAMS
#include <cuda_runtime.h>
#include <stdio.h>
#include <sys/time.h>
#include <float.h>
#include <math.h>
#include <stdlib.h>
#include "gpu_memory_pool.h"
extern "C" void record_convolve_stats(double h2d, double kernel, double d2h, int is_vert);
// 🔥 NEW: Get feature stream for async operations
extern "C" {
    float* GPU_GetWorkInput();
    float* GPU_GetWorkOutput();
    int*   GPU_GetPointlist();
    float* GPU_GetFeatX();
    float* GPU_GetFeatY();
    int*   GPU_GetFeatVal();
    size_t GPU_GetMaxFeatures();
    cudaStream_t GPU_GetFeatureStream();  // 🔥 NEW
}

//=============================================================================
// TYPE DEFINITIONS
//=============================================================================
typedef struct {
    int ncols;
    int nrows;
    float *data;
} _KLT_FloatImageRec, *_KLT_FloatImage;

//=============================================================================
// ERROR CHECKING MACRO
//=============================================================================
#define CUDA_CHECK(call) \
    do { \
        cudaError_t err = call; \
        if (err != cudaSuccess) { \
            fprintf(stderr, "[GPU ERROR] %s:%d: %s\n", __FILE__, __LINE__, \
                    cudaGetErrorString(err)); \
            exit(EXIT_FAILURE); \
        } \
    } while(0)

//=============================================================================
// EXTERNAL UNIFIED STATS RECORDING FUNCTIONS
//=============================================================================
extern "C" {
    void record_interpolate_stats(double h2d, double kernel, double d2h);
    void record_store_stats(double h2d, double kernel, double d2h);
    void record_extract_stats(double h2d, double kernel, double d2h);
    void record_select_stats(double h2d, double kernel, double d2h);
}

//=============================================================================
// CUDA KERNELS (UPDATED)
//=============================================================================

__global__ void interpolateKernel(
    const float *d_img_data,
    float x,
    float y,
    float *d_result,
    int ncols,
    int nrows)
{
    int xt = (int)floorf(x);
    int yt = (int)floorf(y);
    float ax = x - xt;
    float ay = y - yt;

    // Bounds check with safe handling for very small images
    if (ncols <= 1 || nrows <= 1 ||
        xt < 0 || yt < 0 || xt >= ncols - 1 || yt >= nrows - 1) {
        *d_result = 0.0f;
        return;
    }

    int base_idx = ncols * yt + xt;
    float v00 = d_img_data[base_idx];
    float v10 = d_img_data[base_idx + 1];
    float v01 = d_img_data[base_idx + ncols];
    float v11 = d_img_data[base_idx + ncols + 1];

    *d_result = (1.0f - ax) * (1.0f - ay) * v00 +
                ax * (1.0f - ay) * v10 +
                (1.0f - ax) * ay * v01 +
                ax * ay * v11;
}

// store/extract kernels unchanged except bounds-safety
__global__ void storeFeatureListKernel(
    const float *d_feat_x,
    const float *d_feat_y,
    const int *d_feat_val,
    float *d_table_x,
    float *d_table_y,
    int *d_table_val,
    int frame,
    int n_features,
    int table_stride) // >>> new param for robust stride
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_features) return;

    int table_idx = frame * table_stride + idx;
    d_table_x[table_idx] = d_feat_x[idx];
    d_table_y[table_idx] = d_feat_y[idx];
    d_table_val[table_idx] = d_feat_val[idx];
}

__global__ void extractFeatureListKernel(
    const float *d_table_x,
    const float *d_table_y,
    const int *d_table_val,
    float *d_feat_x,
    float *d_feat_y,
    int *d_feat_val,
    int frame,
    int n_features,
    int table_stride) // >>> new param for robust stride
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_features) return;

    int table_idx = frame * table_stride + idx;
    d_feat_x[idx] = d_table_x[table_idx];
    d_feat_y[idx] = d_table_y[table_idx];
    d_feat_val[idx] = d_table_val[table_idx];
}

// Updated: accept grid_width and n_points_to_compute to avoid out-of-bounds
__global__ void computeMinEigenvalueKernel(
    const float *d_gradx,
    const float *d_grady,
    int *d_pointlist,
    int ncols,
    int nrows,
    int window_hw,
    int window_hh,
    int borderx,
    int bordery,
    int n_skipped_pixels,
    int grid_width,
    int grid_height,
    int n_points_to_compute)
{
    int grid_x = blockIdx.x * blockDim.x + threadIdx.x;
    int grid_y = blockIdx.y * blockDim.y + threadIdx.y;

    if (grid_x >= grid_width || grid_y >= grid_height) return;

    int x = borderx + grid_x * (n_skipped_pixels + 1);
    int y = bordery + grid_y * (n_skipped_pixels + 1);

    // extra safety check: clip to valid image center range
    if (x < borderx) x = borderx;
    if (y < bordery) y = bordery;
    if (x >= ncols - borderx) x = ncols - borderx - 1;
    if (y >= nrows - bordery) y = nrows - bordery - 1;

    float gxx = 0.0f, gxy = 0.0f, gyy = 0.0f;

    int ymin = max(0, y - window_hh);
    int ymax = min(nrows - 1, y + window_hh);
    int xmin = max(0, x - window_hw);
    int xmax = min(ncols - 1, x + window_hw);

    for (int yy = ymin; yy <= ymax; yy++) {
        int row_base = ncols * yy;
        for (int xx = xmin; xx <= xmax; xx++) {
            int idx = row_base + xx;
            float gx = d_gradx[idx];
            float gy = d_grady[idx];
            gxx += gx * gx;
            gxy += gx * gy;
            gyy += gy * gy;
        }
    }

    float trace = gxx + gyy;
    float det = gxx * gyy - gxy * gxy;
    float discriminant = trace * trace - 4.0f * det;
    float val = (trace - sqrtf(fmaxf(discriminant, 0.0f))) / 2.0f;

    int point_idx = grid_y * grid_width + grid_x;
    if (point_idx >= n_points_to_compute) return; // safety
    int out_base = point_idx * 3;
    d_pointlist[out_base + 0] = x;
    d_pointlist[out_base + 1] = y;
    d_pointlist[out_base + 2] = (int)val;
}

//=============================================================================
// HOST FUNCTIONS WITH STREAMS + UNIFIED STATS RECORDING (UPDATED)
//=============================================================================

extern "C" {

void interpolate_GPU(
    _KLT_FloatImage img,
    float x,
    float y,
    float *result)
{
    if (!img || !img->data || img->ncols <= 0 || img->nrows <= 0) {
        if (result) *result = 0.0f;
        return;
    }

    size_t img_size = (size_t)img->ncols * (size_t)img->nrows * sizeof(float);

    // Get buffers
    float *d_img_data = GPU_GetWorkInput();
    float *d_result = GPU_GetWorkOutput(); // >>> use GetWorkOutput for temp
    cudaStream_t stream = GPU_GetFeatureStream();

    // Create timing events
    cudaEvent_t h2d_start, h2d_end, k_start, k_end, d2h_start, d2h_end;
    CUDA_CHECK(cudaEventCreate(&h2d_start));
    CUDA_CHECK(cudaEventCreate(&h2d_end));
    CUDA_CHECK(cudaEventCreate(&k_start));
    CUDA_CHECK(cudaEventCreate(&k_end));
    CUDA_CHECK(cudaEventCreate(&d2h_start));
    CUDA_CHECK(cudaEventCreate(&d2h_end));

    // H2D Transfer (async on stream)
    CUDA_CHECK(cudaEventRecord(h2d_start, stream));
    CUDA_CHECK(cudaMemcpyAsync(d_img_data, img->data, img_size, 
                               cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaEventRecord(h2d_end, stream));

    // Kernel Execution (on stream)
    CUDA_CHECK(cudaEventRecord(k_start, stream));
    interpolateKernel<<<1, 1, 0, stream>>>(d_img_data, x, y, d_result, 
                                           img->ncols, img->nrows);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaEventRecord(k_end, stream));

    // D2H Transfer (async on stream)
    CUDA_CHECK(cudaEventRecord(d2h_start, stream));
    CUDA_CHECK(cudaMemcpyAsync(result, d_result, sizeof(float), 
                               cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaEventRecord(d2h_end, stream));

    // Synchronize the stream before timing
    CUDA_CHECK(cudaStreamSynchronize(stream));

    // Calculate timing
    float h2d_ms = 0.0f, kernel_ms = 0.0f, d2h_ms = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&h2d_ms, h2d_start, h2d_end));
    CUDA_CHECK(cudaEventElapsedTime(&kernel_ms, k_start, k_end));
    CUDA_CHECK(cudaEventElapsedTime(&d2h_ms, d2h_start, d2h_end));

    // Record to unified stats
    record_interpolate_stats(h2d_ms / 1000.0, kernel_ms / 1000.0, d2h_ms / 1000.0);

    // Cleanup
    CUDA_CHECK(cudaEventDestroy(h2d_start));
    CUDA_CHECK(cudaEventDestroy(h2d_end));
    CUDA_CHECK(cudaEventDestroy(k_start));
    CUDA_CHECK(cudaEventDestroy(k_end));
    CUDA_CHECK(cudaEventDestroy(d2h_start));
    CUDA_CHECK(cudaEventDestroy(d2h_end));
}

void KLTStoreFeatureList_GPU(
    const float *feat_x,
    const float *feat_y,
    const int *feat_val,
    float *table_x,
    float *table_y,
    int *table_val,
    int frame,
    int n_features)
{
    if (n_features <= 0) return;

    size_t float_size = (size_t)n_features * sizeof(float);
    size_t int_size = (size_t)n_features * sizeof(int);

    // Feature buffers from pool (feature buffers sized for max features)
    float *d_feat_x = GPU_GetFeatX();
    float *d_feat_y = GPU_GetFeatY();
    int   *d_feat_val = GPU_GetFeatVal();

    // Temporary table buffers (use work output buffer for table copy)
    float *d_table_x = GPU_GetWorkOutput(); // >>> use dedicated temp
    float *d_table_y = d_table_x + n_features; // careful: depends on pool allocation
    int   *d_table_val = (int*)(d_table_x + 2 * n_features); // >>> user must ensure pool large enough

    // Get stream
    cudaStream_t stream = GPU_GetFeatureStream();

    cudaEvent_t h2d_start, h2d_end, k_start, k_end, d2h_start, d2h_end;
    CUDA_CHECK(cudaEventCreate(&h2d_start));
    CUDA_CHECK(cudaEventCreate(&h2d_end));
    CUDA_CHECK(cudaEventCreate(&k_start));
    CUDA_CHECK(cudaEventCreate(&k_end));
    CUDA_CHECK(cudaEventCreate(&d2h_start));
    CUDA_CHECK(cudaEventCreate(&d2h_end));

    // H2D Transfer (async on stream)
    CUDA_CHECK(cudaEventRecord(h2d_start, stream));
    CUDA_CHECK(cudaMemcpyAsync(d_feat_x, feat_x, float_size, cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaMemcpyAsync(d_feat_y, feat_y, float_size, cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaMemcpyAsync(d_feat_val, feat_val, int_size, cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaEventRecord(h2d_end, stream));

    // Kernel (on stream)
    int blockSize = 256;
    int gridSize = (n_features + blockSize - 1) / blockSize;

    // table_stride: allow table per-frame stride >= n_features to support any table layout
    int table_stride = n_features; // >>> if upstream uses larger stride, pass it (default safe)
    CUDA_CHECK(cudaEventRecord(k_start, stream));
    storeFeatureListKernel<<<gridSize, blockSize, 0, stream>>>(
        d_feat_x, d_feat_y, d_feat_val,
        d_table_x, d_table_y, d_table_val,
        frame, n_features, table_stride);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaEventRecord(k_end, stream));

    // D2H Transfer (async on stream)
    size_t table_offset = (size_t)frame * (size_t)table_stride;
    CUDA_CHECK(cudaEventRecord(d2h_start, stream));
    CUDA_CHECK(cudaMemcpyAsync(&table_x[table_offset], d_table_x, float_size, cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaMemcpyAsync(&table_y[table_offset], d_table_y, float_size, cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaMemcpyAsync(&table_val[table_offset], d_table_val, int_size, cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaEventRecord(d2h_end, stream));

    // Synchronize
    CUDA_CHECK(cudaStreamSynchronize(stream));

    // Timing
    float h2d_ms=0.0f, kernel_ms=0.0f, d2h_ms=0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&h2d_ms, h2d_start, h2d_end));
    CUDA_CHECK(cudaEventElapsedTime(&kernel_ms, k_start, k_end));
    CUDA_CHECK(cudaEventElapsedTime(&d2h_ms, d2h_start, d2h_end));
    record_store_stats(h2d_ms/1000.0, kernel_ms/1000.0, d2h_ms/1000.0);

    // Cleanup
    CUDA_CHECK(cudaEventDestroy(h2d_start));
    CUDA_CHECK(cudaEventDestroy(h2d_end));
    CUDA_CHECK(cudaEventDestroy(k_start));
    CUDA_CHECK(cudaEventDestroy(k_end));
    CUDA_CHECK(cudaEventDestroy(d2h_start));
    CUDA_CHECK(cudaEventDestroy(d2h_end));
}

void KLTExtractFeatureList_GPU(
    float *feat_x,
    float *feat_y,
    int *feat_val,
    const float *table_x,
    const float *table_y,
    const int *table_val,
    int frame,
    int n_features)
{
    if (n_features <= 0) return;

    size_t float_size = (size_t)n_features * sizeof(float);
    size_t int_size = (size_t)n_features * sizeof(int);

    float *d_feat_x = GPU_GetFeatX();
    float *d_feat_y = GPU_GetFeatY();
    int   *d_feat_val = GPU_GetFeatVal();

    // Temporary table buffers
    float *d_table_x = GPU_GetWorkOutput();
    float *d_table_y = d_table_x + n_features;
    int   *d_table_val = (int*)(d_table_x + 2 * n_features);

    cudaStream_t stream = GPU_GetFeatureStream();

    cudaEvent_t h2d_start, h2d_end, k_start, k_end, d2h_start, d2h_end;
    CUDA_CHECK(cudaEventCreate(&h2d_start));
    CUDA_CHECK(cudaEventCreate(&h2d_end));
    CUDA_CHECK(cudaEventCreate(&k_start));
    CUDA_CHECK(cudaEventCreate(&k_end));
    CUDA_CHECK(cudaEventCreate(&d2h_start));
    CUDA_CHECK(cudaEventCreate(&d2h_end));

    int table_stride = n_features;

    // H2D Transfer
    size_t table_offset = (size_t)frame * (size_t)table_stride;
    CUDA_CHECK(cudaEventRecord(h2d_start, stream));
    CUDA_CHECK(cudaMemcpyAsync(d_table_x, &table_x[table_offset], float_size, cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaMemcpyAsync(d_table_y, &table_y[table_offset], float_size, cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaMemcpyAsync(d_table_val, &table_val[table_offset], int_size, cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaEventRecord(h2d_end, stream));

    // Kernel
    int blockSize = 256;
    int gridSize = (n_features + blockSize - 1) / blockSize;
    CUDA_CHECK(cudaEventRecord(k_start, stream));
    extractFeatureListKernel<<<gridSize, blockSize, 0, stream>>>(
        d_table_x, d_table_y, d_table_val,
        d_feat_x, d_feat_y, d_feat_val,
        frame, n_features, table_stride);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaEventRecord(k_end, stream));

    // D2H Transfer
    CUDA_CHECK(cudaEventRecord(d2h_start, stream));
    CUDA_CHECK(cudaMemcpyAsync(feat_x, d_feat_x, float_size, cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaMemcpyAsync(feat_y, d_feat_y, float_size, cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaMemcpyAsync(feat_val, d_feat_val, int_size, cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaEventRecord(d2h_end, stream));

    CUDA_CHECK(cudaStreamSynchronize(stream));

    float h2d_ms=0.0f, kernel_ms=0.0f, d2h_ms=0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&h2d_ms, h2d_start, h2d_end));
    CUDA_CHECK(cudaEventElapsedTime(&kernel_ms, k_start, k_end));
    CUDA_CHECK(cudaEventElapsedTime(&d2h_ms, d2h_start, d2h_end));
    record_extract_stats(h2d_ms/1000.0, kernel_ms/1000.0, d2h_ms/1000.0);

    CUDA_CHECK(cudaEventDestroy(h2d_start));
    CUDA_CHECK(cudaEventDestroy(h2d_end));
    CUDA_CHECK(cudaEventDestroy(k_start));
    CUDA_CHECK(cudaEventDestroy(k_end));
    CUDA_CHECK(cudaEventDestroy(d2h_start));
    CUDA_CHECK(cudaEventDestroy(d2h_end));
}

void selectGoodFeatures_GPU(
    _KLT_FloatImage gradx,
    _KLT_FloatImage grady,
    int **pointlist_out,
    int *npoints_out,
    int window_width,
    int window_height,
    int borderx,
    int bordery,
    int n_skipped_pixels,
    GPUSyncMode sync)
{
    if (!gradx || !grady || !gradx->data || !grady->data) {
        *pointlist_out = NULL;
        *npoints_out = 0;
        return;
    }

    int ncols = gradx->ncols;
    int nrows = gradx->nrows;
    int window_hw = window_width / 2;
    int window_hh = window_height / 2;

    // ✅ FIXED: Use EXACT same grid calculation as CPU
    // This matches the CPU's loop: for (y = bordery; y < nrows - bordery; y += n_skipped_pixels + 1)
    int grid_width = ((ncols - 2 * borderx) + n_skipped_pixels) / (n_skipped_pixels + 1);
    int grid_height = ((nrows - 2 * bordery) + n_skipped_pixels) / (n_skipped_pixels + 1);

    // Safety bounds
    if (grid_width <= 0) grid_width = 1;
    if (grid_height <= 0) grid_height = 1;

    size_t total_candidates = (size_t)grid_width * (size_t)grid_height;
    size_t max_pool_points = GPU_GetMaxFeatures();

    // ✅ CRITICAL FIX: NEVER downscale the grid - fail instead
    if (total_candidates > max_pool_points) {
        fprintf(stderr, "\n❌ ERROR: Feature candidate pool too small!\n");
        fprintf(stderr, "   Image: %dx%d, Border: (%d,%d), Skip: %d\n",
                ncols, nrows, borderx, bordery, n_skipped_pixels);
        fprintf(stderr, "   Grid: %dx%d = %zu candidates\n",
                grid_width, grid_height, total_candidates);
        fprintf(stderr, "   Pool capacity: %zu\n", max_pool_points);
        fprintf(stderr, "   Shortfall: %zu candidates\n", total_candidates - max_pool_points);
        fprintf(stderr, "\n   FIX: Increase pool size in example3.c:\n");
        fprintf(stderr, "        size_t max_candidates = %zu;  // Add 20%% margin\n",
                (total_candidates * 12) / 10);
        fprintf(stderr, "        GPU_InitMemoryPool(ncols, nrows, max_candidates, ...);\n\n");
        *pointlist_out = NULL;
        *npoints_out = 0;
        return;
    }

    size_t n_points_to_compute = total_candidates;
    
    printf("[GPU] Feature selection grid:\n");
    printf("      Image: %dx%d, Window: %dx%d\n", ncols, nrows, window_width, window_height);
    printf("      Border: (%d,%d), Skip: %d\n", borderx, bordery, n_skipped_pixels);
    printf("      Grid: %dx%d = %zu candidates\n", grid_width, grid_height, n_points_to_compute);

    size_t img_size = (size_t)ncols * (size_t)nrows * sizeof(float);

    float *d_gradx = GPU_GetWorkInput();
    float *d_grady = GPU_GetWorkOutput();
    int *d_pointlist = GPU_GetPointlist();
    cudaStream_t stream = GPU_GetFeatureStream();

    cudaEvent_t h2d_start, h2d_end, k_start, k_end, d2h_start, d2h_end;
    CUDA_CHECK(cudaEventCreate(&h2d_start));
    CUDA_CHECK(cudaEventCreate(&h2d_end));
    CUDA_CHECK(cudaEventCreate(&k_start));
    CUDA_CHECK(cudaEventCreate(&k_end));
    CUDA_CHECK(cudaEventCreate(&d2h_start));
    CUDA_CHECK(cudaEventCreate(&d2h_end));

    // H2D Transfer (async)
    CUDA_CHECK(cudaEventRecord(h2d_start, stream));
    CUDA_CHECK(cudaMemcpyAsync(d_gradx, gradx->data, img_size, cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaMemcpyAsync(d_grady, grady->data, img_size, cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaEventRecord(h2d_end, stream));

    // Kernel launch
    dim3 blockSize(16, 16);
    dim3 gridSize((grid_width + blockSize.x - 1) / blockSize.x,
                  (grid_height + blockSize.y - 1) / blockSize.y);

    CUDA_CHECK(cudaEventRecord(k_start, stream));
    computeMinEigenvalueKernel<<<gridSize, blockSize, 0, stream>>>(
        d_gradx, d_grady, d_pointlist,
        ncols, nrows, window_hw, window_hh,
        borderx, bordery, n_skipped_pixels,
        grid_width, grid_height, (int)n_points_to_compute);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaEventRecord(k_end, stream));

    // D2H Transfer (async)
    size_t pointlist_size = n_points_to_compute * 3 * sizeof(int);
    int *h_pointlist = (int*)malloc(pointlist_size);
    if (!h_pointlist) {
        fprintf(stderr, "[GPU ERROR] malloc failed for pointlist of size %zu\n", pointlist_size);
        *pointlist_out = NULL;
        *npoints_out = 0;
        return;
    }

    CUDA_CHECK(cudaEventRecord(d2h_start, stream));
    CUDA_CHECK(cudaMemcpyAsync(h_pointlist, d_pointlist, pointlist_size, cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaEventRecord(d2h_end, stream));

    // CONDITIONAL SYNC
   // ALWAYS sync events for accurate timing
// ✅ ONLY sync events for timing
    // ✅ ONLY sync if explicitly requested (for functional correctness)
// 🔥 KEY FIX: Always sync events for timing AND record stats
CUDA_CHECK(cudaEventSynchronize(d2h_end));
    
float h2d_ms = 0.0f, kernel_ms = 0.0f, d2h_ms = 0.0f;
CUDA_CHECK(cudaEventElapsedTime(&h2d_ms, h2d_start, h2d_end));
CUDA_CHECK(cudaEventElapsedTime(&kernel_ms, k_start, k_end));
CUDA_CHECK(cudaEventElapsedTime(&d2h_ms, d2h_start, d2h_end));

// Always record stats
record_select_stats(h2d_ms / 1000.0, kernel_ms / 1000.0, d2h_ms / 1000.0);

// Only sync stream/device if explicitly requested
if (sync == GPU_SYNC_STREAM) {
    CUDA_CHECK(cudaStreamSynchronize(stream));
} else if (sync == GPU_SYNC_ALL) {
    CUDA_CHECK(cudaDeviceSynchronize());
}
// GPU_SYNC_NONE: events synced for timing, stream continues async
// If GPU_SYNC_NONE, we already synced events for timing, but don't sync stream

    CUDA_CHECK(cudaEventDestroy(h2d_start));
    CUDA_CHECK(cudaEventDestroy(h2d_end));
    CUDA_CHECK(cudaEventDestroy(k_start));
    CUDA_CHECK(cudaEventDestroy(k_end));
    CUDA_CHECK(cudaEventDestroy(d2h_start));
    CUDA_CHECK(cudaEventDestroy(d2h_end));

    *pointlist_out = h_pointlist;
    *npoints_out = (int)n_points_to_compute;
}

} // extern "C"
