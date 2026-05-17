// feature_ops_wrapper.c - C wrapper for GPU-accelerated feature operations
#include "klt.h"
#include <stdlib.h>
#include <math.h>
#include <stdio.h>
#include <sys/time.h>

// 🔥 ADD THIS: Include GPU headers when USE_GPU is defined
#ifdef USE_GPU
#include "gpu_memory_pool.h"
// #include <nvToolsExt.h>
#endif


//=============================================================================
// TIMING UTILITY (CPU only)
//=============================================================================
#ifndef USE_GPU
typedef struct {
    double interpolate_time;
    double store_time;
    double extract_time;
    double select_time;
    int interpolate_calls;
    int store_calls;
    int extract_calls;
    int select_calls;
} CPUFeatureStats;

static CPUFeatureStats cpu_stats = {0.0, 0.0, 0.0, 0.0, 0, 0, 0, 0};

static double get_wall_time() {
    struct timeval time;
    gettimeofday(&time, NULL);
    return (double)time.tv_sec + (double)time.tv_usec * 1e-6;
}
#endif

//=============================================================================
// GPU FUNCTION DECLARATIONS
//=============================================================================
#ifdef USE_GPU
// 🔥 FIXED: Add GPUSyncMode parameter to declaration
extern void selectGoodFeatures_GPU(
    _KLT_FloatImage gradx,
    _KLT_FloatImage grady,
    int **pointlist_out,
    int *npoints_out,
    int window_width,
    int window_height,
    int borderx,
    int bordery,
    int n_skipped_pixels,
    GPUSyncMode sync);  // 🔥 NOW THIS TYPE IS KNOWN

extern void KLTStoreFeatureList_GPU(
    const float *feat_x,
    const float *feat_y,
    const int *feat_val,
    float *table_x,
    float *table_y,
    int *table_val,
    int frame,
    int n_features);

extern void KLTExtractFeatureList_GPU(
    float *feat_x,
    float *feat_y,
    int *feat_val,
    const float *table_x,
    const float *table_y,
    const int *table_val,
    int frame,
    int n_features);
#endif

//=============================================================================
// CPU IMPLEMENTATIONS
//=============================================================================

static float _interpolate_CPU(
    float x, 
    float y, 
    _KLT_FloatImage img)
{
    int xt = (int)x;
    int yt = (int)y;
    float ax = x - xt;
    float ay = y - yt;
    
    if (xt < 0 || yt < 0 || xt >= img->ncols - 1 || yt >= img->nrows - 1) {
        return 0.0f;
    }
    
    float *ptr = img->data + (img->ncols * yt) + xt;
    
    return ((1 - ax) * (1 - ay) * *ptr +
            ax * (1 - ay) * *(ptr + 1) +
            (1 - ax) * ay * *(ptr + (img->ncols)) +
            ax * ay * *(ptr + (img->ncols) + 1));
}

// 🔥 ONLY DEFINE CPU VERSIONS WHEN NOT USING GPU
#ifndef USE_GPU
static void KLTStoreFeatureList_CPU(
    const float *feat_x,
    const float *feat_y,
    const int *feat_val,
    float *table_x,
    float *table_y,
    int *table_val,
    int frame,
    int n_features)
{
    for (int feat = 0; feat < n_features; feat++) {
        int idx = frame * n_features + feat;
        table_x[idx] = feat_x[feat];
        table_y[idx] = feat_y[feat];
        table_val[idx] = feat_val[feat];
    }
}

static void KLTExtractFeatureList_CPU(
    float *feat_x,
    float *feat_y,
    int *feat_val,
    const float *table_x,
    const float *table_y,
    const int *table_val,
    int frame,
    int n_features)
{
    for (int feat = 0; feat < n_features; feat++) {
        int idx = frame * n_features + feat;
        feat_x[feat] = table_x[idx];
        feat_y[feat] = table_y[idx];
        feat_val[feat] = table_val[idx];
    }
}

static float _minEigenvalue_CPU(float gxx, float gxy, float gyy)
{
    return (float)((gxx + gyy - sqrt((gxx - gyy) * (gxx - gyy) + 4 * gxy * gxy)) / 2.0f);
}

static void selectGoodFeatures_CPU(
    _KLT_FloatImage gradx,
    _KLT_FloatImage grady,
    int **pointlist_out,
    int *npoints_out,
    int window_width,
    int window_height,
    int borderx,
    int bordery,
    int n_skipped_pixels)
{
    int ncols = gradx->ncols;
    int nrows = gradx->nrows;
    int window_hw = window_width / 2;
    int window_hh = window_height / 2;
    
    int *pointlist = (int*)malloc(ncols * nrows * 3 * sizeof(int));
    int *ptr = pointlist;
    int npoints = 0;
    
    for (int y = bordery; y < nrows - bordery; y += n_skipped_pixels + 1) {
        for (int x = borderx; x < ncols - borderx; x += n_skipped_pixels + 1) {
            float gxx = 0.0f, gxy = 0.0f, gyy = 0.0f;
            
            for (int yy = y - window_hh; yy <= y + window_hh; yy++) {
                for (int xx = x - window_hw; xx <= x + window_hw; xx++) {
                    float gx = *(gradx->data + ncols * yy + xx);
                    float gy = *(grady->data + ncols * yy + xx);
                    gxx += gx * gx;
                    gxy += gx * gy;
                    gyy += gy * gy;
                }
            }
            
            *ptr++ = x;
            *ptr++ = y;
            *ptr++ = (int)_minEigenvalue_CPU(gxx, gxy, gyy);
            npoints++;
        }
    }
    
    *pointlist_out = pointlist;
    *npoints_out = npoints;
}
#endif  // !USE_GPU

//=============================================================================
// PUBLIC WRAPPER FUNCTIONS
//=============================================================================

/**
 * Interpolate wrapper - always uses CPU (GPU overhead too high for single points)
 */
float interpolate_Wrapper(float x, float y, _KLT_FloatImage img)
{
    // Note: Interpolation is called thousands of times per frame
    // GPU memory transfer overhead makes it slower than CPU for single points
#ifdef USE_GPU
    // Even in GPU mode, interpolation uses CPU due to high overhead
    return _interpolate_CPU(x, y, img);
#else
    double start = get_wall_time();
    cpu_stats.interpolate_calls++;
    float result = _interpolate_CPU(x, y, img);
    cpu_stats.interpolate_time += (get_wall_time() - start);
    return result;
#endif
}

/**
 * Store feature list wrapper
 */
void KLTStoreFeatureList_Wrapper(
    const float *feat_x,
    const float *feat_y,
    const int *feat_val,
    float *table_x,
    float *table_y,
    int *table_val,
    int frame,
    int n_features)
{
#ifdef USE_OPENACC
    printf("[WRAPPER] KLTStoreFeatureList using OpenACC (frame=%d, n_features=%d)\n", 
           frame, n_features);
    fflush(stdout);
    
    extern void KLTStoreFeatureList_OpenACC(
        const float *feat_x,
        const float *feat_y,
        const int *feat_val,
        float *table_x,
        float *table_y,
        int *table_val,
        int frame,
        int n_features);
    
    KLTStoreFeatureList_OpenACC(feat_x, feat_y, feat_val,
                                table_x, table_y, table_val,
                                frame, n_features);
#elif defined(USE_GPU)
    printf("[WRAPPER] KLTStoreFeatureList using GPU (frame=%d, n_features=%d)\n", 
           frame, n_features);
    fflush(stdout);
    
    KLTStoreFeatureList_GPU(feat_x, feat_y, feat_val,
                           table_x, table_y, table_val,
                           frame, n_features);
#else
    printf("[WRAPPER] KLTStoreFeatureList using CPU (frame=%d, n_features=%d)\n", 
           frame, n_features);
    fflush(stdout);
    
    double start = get_wall_time();
    cpu_stats.store_calls++;
    
    KLTStoreFeatureList_CPU(feat_x, feat_y, feat_val,
                           table_x, table_y, table_val,
                           frame, n_features);
    
    cpu_stats.store_time += (get_wall_time() - start);
#endif
}

/**
 * Extract feature list wrapper
 */
void KLTExtractFeatureList_Wrapper(
    float *feat_x,
    float *feat_y,
    int *feat_val,
    const float *table_x,
    const float *table_y,
    const int *table_val,
    int frame,
    int n_features)
{
  #ifdef USE_OPENACC
    printf("[WRAPPER] KLTExtractFeatureList using OpenACC (frame=%d, n_features=%d)\n", 
           frame, n_features);
    fflush(stdout);
    
    extern void KLTExtractFeatureList_OpenACC(
        float *feat_x,
        float *feat_y,
        int *feat_val,
        const float *table_x,
        const float *table_y,
        const int *table_val,
        int frame,
        int n_features);
    
    KLTExtractFeatureList_OpenACC(feat_x, feat_y, feat_val,
                                  table_x, table_y, table_val,
                                  frame, n_features);
#elif defined(USE_GPU)
    printf("[WRAPPER] KLTExtractFeatureList using GPU (frame=%d, n_features=%d)\n", 
           frame, n_features);
    fflush(stdout);
    
    KLTExtractFeatureList_GPU(feat_x, feat_y, feat_val,
                             table_x, table_y, table_val,
                             frame, n_features);
#else
    printf("[WRAPPER] KLTExtractFeatureList using CPU (frame=%d, n_features=%d)\n", 
           frame, n_features);
    fflush(stdout);
    
    double start = get_wall_time();
    cpu_stats.extract_calls++;
    
    KLTExtractFeatureList_CPU(feat_x, feat_y, feat_val,
                             table_x, table_y, table_val,
                             frame, n_features);
    
    cpu_stats.extract_time += (get_wall_time() - start);
#endif
}
/**
 * Select good features wrapper (eigenvalue computation)
 */
void selectGoodFeatures_Wrapper(
    _KLT_FloatImage gradx,
    _KLT_FloatImage grady,
    int **pointlist_out,
    int *npoints_out,
    int window_width,
    int window_height,
    int borderx,
    int bordery,
    int n_skipped_pixels)
{
#ifdef USE_OPENACC
    printf("[WRAPPER] selectGoodFeatures using OpenACC\n");
    selectGoodFeatures_OpenACC(gradx, grady, pointlist_out, npoints_out,
                               window_width, window_height, borderx, bordery,
                               n_skipped_pixels);
#elif defined(USE_GPU)
    printf("[WRAPPER] selectGoodFeatures using GPU\n");
    selectGoodFeatures_GPU(gradx, grady, pointlist_out, npoints_out,
                          window_width, window_height, borderx, bordery,
                          n_skipped_pixels, GPU_SYNC_ALL);
#else
    printf("[WRAPPER] selectGoodFeatures using CPU\n");
    double start = get_wall_time();
    selectGoodFeatures_CPU(gradx, grady, pointlist_out, npoints_out,
                          window_width, window_height, borderx, bordery,
                          n_skipped_pixels);
    cpu_stats.select_time += (get_wall_time() - start);
    cpu_stats.select_calls++;
#endif
}

//=============================================================================
// STATISTICS PRINTING
//=============================================================================

void print_feature_operations_stats() {
#ifdef USE_GPU
    printf("\n[INFO] GPU feature operation stats will be shown in unified report\n");
    fflush(stdout);
#else
    printf("\n");
    printf("==========================================================\n");
    printf("        FEATURE OPERATIONS CPU PERFORMANCE               \n");
    printf("==========================================================\n");
    
    int total_calls = cpu_stats.interpolate_calls + cpu_stats.store_calls + 
                      cpu_stats.extract_calls + cpu_stats.select_calls;
    
    printf("Function Calls:\n");
    printf("  Interpolate:             %d calls\n", cpu_stats.interpolate_calls);
    printf("  Store Feature Lists:     %d calls\n", cpu_stats.store_calls);
    printf("  Extract Feature Lists:   %d calls\n", cpu_stats.extract_calls);
    printf("  Select Good Features:    %d calls\n", cpu_stats.select_calls);
    printf("  Total Operations:        %d calls\n", total_calls);
    printf("----------------------------------------------------------\n");
    
    double total_time = cpu_stats.interpolate_time + cpu_stats.store_time + 
                        cpu_stats.extract_time + cpu_stats.select_time;
    
    printf("Time Breakdown:\n");
    if (total_time > 0.0) {
        printf("  Interpolate:             %.4f s  (%.1f%%)\n", 
               cpu_stats.interpolate_time, 100.0 * cpu_stats.interpolate_time / total_time);
        printf("  Store Features:          %.4f s  (%.1f%%)\n", 
               cpu_stats.store_time, 100.0 * cpu_stats.store_time / total_time);
        printf("  Extract Features:        %.4f s  (%.1f%%)\n", 
               cpu_stats.extract_time, 100.0 * cpu_stats.extract_time / total_time);
        printf("  Select Good Features:    %.4f s  (%.1f%%)\n", 
               cpu_stats.select_time, 100.0 * cpu_stats.select_time / total_time);
        printf("  --------------------------------------------------\n");
        printf("  Total Feature Ops:       %.4f s  (100.0%%)\n", total_time);
    } else {
        printf("  No feature operations recorded.\n");
    }
    
    printf("----------------------------------------------------------\n");
    
    if (total_calls > 0 && total_time > 0.0) {
        printf("Average Time per Operation:\n");
        printf("  Per Interpolate:         %.4f ms\n", 
               1000.0 * cpu_stats.interpolate_time / (cpu_stats.interpolate_calls > 0 ? cpu_stats.interpolate_calls : 1));
        printf("  Per Store:               %.4f ms\n", 
               1000.0 * cpu_stats.store_time / (cpu_stats.store_calls > 0 ? cpu_stats.store_calls : 1));
        printf("  Per Extract:             %.4f ms\n", 
               1000.0 * cpu_stats.extract_time / (cpu_stats.extract_calls > 0 ? cpu_stats.extract_calls : 1));
        printf("  Per Select:              %.4f ms\n", 
               1000.0 * cpu_stats.select_time / (cpu_stats.select_calls > 0 ? cpu_stats.select_calls : 1));
        printf("  Per Complete Operation:  %.4f ms\n", 1000.0 * total_time / total_calls);
    }
    
    printf("==========================================================\n\n");
    fflush(stdout);
#endif
}
