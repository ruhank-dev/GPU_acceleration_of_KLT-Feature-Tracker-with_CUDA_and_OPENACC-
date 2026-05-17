// gpu_stats_unified.c - Stats recording compatible with both CUDA and OpenACC
#include <stdio.h>

//=============================================================================
// UNIFIED GPU STATISTICS STRUCTURE
//=============================================================================

typedef struct {
    // Convolution operations
    double convolve_h2d;
    double convolve_kernel;
    double convolve_d2h;
    double convolve_total;
    int vert_calls;
    int horiz_calls;

    double pyramid_gradient_time;
    int pyramid_gradient_calls;
    double pyramid_build_time;
    int pyramid_build_calls;
    
    // Feature operations
    double interpolate_h2d;
    double interpolate_kernel;
    double interpolate_d2h;
    double interpolate_total;
    int interpolate_calls;
    
    double store_h2d;
    double store_kernel;
    double store_d2h;
    double store_total;
    int store_calls;
    
    double extract_h2d;
    double extract_kernel;
    double extract_d2h;
    double extract_total;
    int extract_calls;
    
    double select_h2d;
    double select_kernel;
    double select_d2h;
    double select_total;
    int select_calls;
} UnifiedGPUStats;

// Global instance
static UnifiedGPUStats unified_stats = {0};

//=============================================================================
// RECORDING FUNCTIONS
//=============================================================================

void record_convolve_stats(double h2d, double kernel, double d2h, int is_vert) {
    unified_stats.convolve_h2d += h2d;
    unified_stats.convolve_kernel += kernel;
    unified_stats.convolve_d2h += d2h;
    unified_stats.convolve_total += (h2d + kernel + d2h);
    if (is_vert) unified_stats.vert_calls++;
    else unified_stats.horiz_calls++;
}

void record_interpolate_stats(double h2d, double kernel, double d2h) {
    unified_stats.interpolate_h2d += h2d;
    unified_stats.interpolate_kernel += kernel;
    unified_stats.interpolate_d2h += d2h;
    unified_stats.interpolate_total += (h2d + kernel + d2h);
    unified_stats.interpolate_calls++;
}

void record_store_stats(double h2d, double kernel, double d2h) {
    unified_stats.store_h2d += h2d;
    unified_stats.store_kernel += kernel;
    unified_stats.store_d2h += d2h;
    unified_stats.store_total += (h2d + kernel + d2h);
    unified_stats.store_calls++;
}

void record_extract_stats(double h2d, double kernel, double d2h) {
    unified_stats.extract_h2d += h2d;
    unified_stats.extract_kernel += kernel;
    unified_stats.extract_d2h += d2h;
    unified_stats.extract_total += (h2d + kernel + d2h);
    unified_stats.extract_calls++;
}

void record_select_stats(double h2d, double kernel, double d2h) {
    unified_stats.select_h2d += h2d;
    unified_stats.select_kernel += kernel;
    unified_stats.select_d2h += d2h;
    unified_stats.select_total += (h2d + kernel + d2h);
    unified_stats.select_calls++;
}

void record_pyramid_gradient_stats(double time) {
    unified_stats.pyramid_gradient_time += time;
    unified_stats.pyramid_gradient_calls++;
}

void record_pyramid_build_stats(double time) {
    unified_stats.pyramid_build_time += time;
    unified_stats.pyramid_build_calls++;
}

//=============================================================================
// STATISTICS PRINTING
//=============================================================================

void print_unified_gpu_stats(void) {
    printf("\n");
    printf("╔═══════════════════════════════════════════════════════════╗\n");
    printf("║          OpenACC PERFORMANCE BREAKDOWN                   ║\n");
    printf("╚═══════════════════════════════════════════════════════════╝\n\n");
    
    double total_h2d = unified_stats.convolve_h2d + unified_stats.interpolate_h2d +
                    unified_stats.store_h2d + unified_stats.extract_h2d +
                    unified_stats.select_h2d;

    double total_kernel = unified_stats.convolve_kernel + unified_stats.interpolate_kernel +
                        unified_stats.store_kernel + unified_stats.extract_kernel +
                        unified_stats.select_kernel +
                        unified_stats.pyramid_build_time + unified_stats.pyramid_gradient_time;

    double total_d2h = unified_stats.convolve_d2h + unified_stats.interpolate_d2h +
                    unified_stats.store_d2h + unified_stats.extract_d2h +
                    unified_stats.select_d2h;

    double total_time = total_h2d + total_kernel + total_d2h;

    printf("  Convolution operations:  %.4fs  (%.1f%%)\n", 
           unified_stats.convolve_kernel, 
           100.0 * unified_stats.convolve_kernel / total_kernel);
    printf("  Pyramid operations:      %.4fs  (%.1f%%)\n", 
           unified_stats.pyramid_build_time + unified_stats.pyramid_gradient_time,
           100.0 * (unified_stats.pyramid_build_time + unified_stats.pyramid_gradient_time) / total_kernel);
    printf("  Feature operations:      %.4fs  (%.1f%%)\n", 
           unified_stats.interpolate_kernel + unified_stats.store_kernel + 
           unified_stats.extract_kernel + unified_stats.select_kernel,
           100.0 * (unified_stats.interpolate_kernel + unified_stats.store_kernel + 
                   unified_stats.extract_kernel + unified_stats.select_kernel) / total_kernel);
    printf("  ────────────────────────────────────────────\n");
    printf("  Total:                   %.4fs  (100.0%%)\n\n", total_kernel);
    
    printf("📌 FOR SPEEDUP CALCULATION:\n");
    printf("   OpenACC KERNEL EXECUTION TIME: %.4fs\n", total_kernel);
    printf("\n");
}