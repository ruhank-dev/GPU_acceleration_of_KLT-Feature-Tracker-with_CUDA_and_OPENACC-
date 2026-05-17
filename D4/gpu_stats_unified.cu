// gpu_stats_unified.cu - Enhanced with CPU vs GPU vs OpenACC comparison
#include <stdio.h>
#include <cuda_runtime.h>
#include "gpu_memory_pool.h"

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

#ifdef USE_OPENACC
typedef struct {
    double convolve_time;
    double pyramid_time;
    double feature_time;
    int total_calls;
} OpenACCStats;

static OpenACCStats openacc_stats = {0};

void record_convolve_stats(double h2d, double kernel, double d2h, int is_vert) {
    openacc_stats.convolve_time += kernel;
    openacc_stats.total_calls++;
}

void record_pyramid_build_stats(double time) {
    openacc_stats.pyramid_time += time;
}

void record_pyramid_gradient_stats(double time) {
    openacc_stats.pyramid_time += time;
}

void record_select_stats(double h2d, double kernel, double d2h) {
    openacc_stats.feature_time += kernel;
}

void record_interpolate_stats(double h2d, double kernel, double d2h) {
    openacc_stats.feature_time += kernel;
}

void record_store_stats(double h2d, double kernel, double d2h) {
    openacc_stats.feature_time += kernel;
}

void record_extract_stats(double h2d, double kernel, double d2h) {
    openacc_stats.feature_time += kernel;
}

void print_unified_gpu_stats() {
    double total = openacc_stats.convolve_time + 
                   openacc_stats.pyramid_time + 
                   openacc_stats.feature_time;
    
    printf("\n");
    printf("╔═══════════════════════════════════════════════════════════╗\n");
    printf("║          OpenACC PERFORMANCE BREAKDOWN                   ║\n");
    printf("╚═══════════════════════════════════════════════════════════╝\n\n");
    printf("  Convolution operations:  %.4fs  (%.1f%%)\n", 
           openacc_stats.convolve_time, 
           100.0 * openacc_stats.convolve_time / total);
    printf("  Pyramid operations:      %.4fs  (%.1f%%)\n", 
           openacc_stats.pyramid_time,
           100.0 * openacc_stats.pyramid_time / total);
    printf("  Feature operations:      %.4fs  (%.1f%%)\n", 
           openacc_stats.feature_time,
           100.0 * openacc_stats.feature_time / total);
    printf("  ────────────────────────────────────────────────────────\n");
    printf("  Total:                   %.4fs  (100.0%%)\n\n", total);
}
#endif

//=============================================================================
// ACCESSOR FUNCTIONS
//=============================================================================
extern "C" {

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
// ENHANCED STATISTICS PRINTING WITH THREE-WAY COMPARISON
//=============================================================================
void print_unified_gpu_stats() {
    printf("\n");
    printf("╔═══════════════════════════════════════════════════════════════╗\n");
    printf("║           UNIFIED GPU PERFORMANCE ANALYSIS                     ║\n");
    printf("╚═══════════════════════════════════════════════════════════════╝\n\n");
    
    // Calculate totals
    int total_calls = unified_stats.vert_calls + unified_stats.horiz_calls +
                    unified_stats.interpolate_calls + unified_stats.store_calls +
                    unified_stats.extract_calls + unified_stats.select_calls +
                    unified_stats.pyramid_build_calls + unified_stats.pyramid_gradient_calls;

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

    //=========================================================================
    // FAIR COMPARISON METRICS
    //=========================================================================
    printf("┌──────────────────────────────────────────────────────────────┐\n");
    printf("│ 📊 FAIR COMPARISON METRICS (For CPU vs GPU Comparison)        │\n");
    printf("├──────────────────────────────────────────────────────────────┤\n");
    printf("│                                                                │\n");
    printf("│ These metrics should be compared against CPU computation time:│\n");
    printf("│                                                                │\n");
    printf("│   GPU KERNEL EXECUTION TIME:   %8.4fs                      │\n", total_kernel);
    printf("│   (Pure computational work on GPU - comparable to CPU)        │\n");
    printf("│                                                                │\n");
    printf("│ These metrics are GPU-specific overhead (NOT in CPU version): │\n");
    printf("│                                                                │\n");
    printf("│   Host→Device Transfers:       %8.4fs                      │\n", total_h2d);
    printf("│   Device→Host Transfers:       %8.4fs                      │\n", total_d2h);
    printf("│   Total Transfer Overhead:     %8.4fs                      │\n", total_h2d + total_d2h);
    printf("│                                                                │\n");
    printf("│ SPEEDUP CALCULATION:                                           │\n");
    printf("│   Speedup = CPU_Time / GPU_Kernel_Time                        │\n");
    printf("│   (Compare CPU wall time against GPU kernel time only)        │\n");
    printf("│                                                                │\n");
    printf("└──────────────────────────────────────────────────────────────┘\n\n");
    
    //=========================================================================
    // OPERATION SUMMARY
    //=========================================================================
    printf("┌──────────────────────────────────────────────────────────────┐\n");
    printf("│ OPERATION SUMMARY                                               │\n");
    printf("├─────────────────────────────┬───────┬────────────┬────────────┤\n");
    printf("│ Operation Type              │ Calls │ Total Time │ Avg Time   │\n");
    printf("├─────────────────────────────┼───────┼────────────┼────────────┤\n");
    
    int conv_calls = unified_stats.vert_calls + unified_stats.horiz_calls;
    if (conv_calls > 0) {
        printf("│ Convolution (V+H)           │ %5d │  %8.4fs │ %8.2fms │\n",
               conv_calls, unified_stats.convolve_total,
               1000.0 * unified_stats.convolve_total / conv_calls);
        printf("│   - Vertical                │ %5d │            │             │\n", 
               unified_stats.vert_calls);
        printf("│   - Horizontal              │ %5d │            │             │\n",
               unified_stats.horiz_calls);
    }
    
    printf("├─────────────────────────────┼───────┼────────────┼────────────┤\n");
    
    if (unified_stats.interpolate_calls > 0) {
        printf("│ Interpolate                 │ %5d │  %8.4fs │ %8.2fms │\n",
               unified_stats.interpolate_calls, unified_stats.interpolate_total,
               1000.0 * unified_stats.interpolate_total / unified_stats.interpolate_calls);
    }
    
    if (unified_stats.store_calls > 0) {
        printf("│ Store Features              │ %5d │  %8.4fs │ %8.2fms │\n",
               unified_stats.store_calls, unified_stats.store_total,
               1000.0 * unified_stats.store_total / unified_stats.store_calls);
    }
    
    if (unified_stats.extract_calls > 0) {
        printf("│ Extract Features            │ %5d │  %8.4fs │ %8.2fms │\n",
               unified_stats.extract_calls, unified_stats.extract_total,
               1000.0 * unified_stats.extract_total / unified_stats.extract_calls);
    }
    
    if (unified_stats.select_calls > 0) {
        printf("│ Select Good Features        │ %5d │  %8.4fs │ %8.2fms │\n",
               unified_stats.select_calls, unified_stats.select_total,
               1000.0 * unified_stats.select_total / unified_stats.select_calls);
    }

    printf("├─────────────────────────────┼───────┼────────────┼────────────┤\n");

    if (unified_stats.pyramid_build_calls > 0) {
        printf("│ Pyramid Build               │ %5d │  %8.4fs │ %8.2fms │\n",
            unified_stats.pyramid_build_calls, unified_stats.pyramid_build_time,
            1000.0 * unified_stats.pyramid_build_time / unified_stats.pyramid_build_calls);
    }

    if (unified_stats.pyramid_gradient_calls > 0) {
        printf("│ Pyramid Gradients           │ %5d │  %8.4fs │ %8.2fms │\n",
            unified_stats.pyramid_gradient_calls, unified_stats.pyramid_gradient_time,
            1000.0 * unified_stats.pyramid_gradient_time / unified_stats.pyramid_gradient_calls);
    }

    printf("├─────────────────────────────┼───────┼────────────┼────────────┤\n");
    printf("│ TOTAL                       │ %5d │  %8.4fs │ %8.2fms │\n",
           total_calls, total_time, 
           total_calls > 0 ? 1000.0 * total_time / total_calls : 0.0);
    printf("└─────────────────────────────┴───────┴────────────┴────────────┘\n\n");

    //=========================================================================
    // TIME BREAKDOWN
    //=========================================================================
    if (total_time > 0.0) {
        printf("┌──────────────────────────────────────────────────────────────┐\n");
        printf("│ TIME BREAKDOWN                                                  │\n");
        printf("├──────────────────────────────────────────────────────────────┤\n");
        printf("│ Host→Device Transfer:    %8.4fs  (%5.1f%%)                   │\n",
               total_h2d, 100.0 * total_h2d / total_time);
        printf("│ GPU Kernel Execution:    %8.4fs  (%5.1f%%) ← COMPARE TO CPU │\n",
               total_kernel, 100.0 * total_kernel / total_time);
        printf("│ Device→Host Transfer:    %8.4fs  (%5.1f%%)                   │\n",
               total_d2h, 100.0 * total_d2h / total_time);
        printf("├──────────────────────────────────────────────────────────────┤\n");
        printf("│ TOTAL GPU TIME:          %8.4fs  (100.0%%)                   │\n",
               total_time);
        printf("└──────────────────────────────────────────────────────────────┘\n\n");
    }
    
    //=========================================================================
    // BREAKDOWN BY OPERATION (KERNEL TIME ONLY)
    //=========================================================================
    printf("┌──────────────────────────────────────────────────────────────┐\n");
    printf("│ KERNEL TIME BREAKDOWN (Pure Computation)                       │\n");
    printf("├──────────────────────────────────────────────────────────────┤\n");
    printf("│                                                                │\n");
    
    double conv_kernel = unified_stats.convolve_kernel;
    double pyramid_kernel = unified_stats.pyramid_build_time + unified_stats.pyramid_gradient_time;
    double feature_kernel = unified_stats.interpolate_kernel + unified_stats.store_kernel +
                           unified_stats.extract_kernel + unified_stats.select_kernel;
    
    if (total_kernel > 0) {
        printf("│   Convolution Operations:     %8.4fs  (%5.1f%%)              │\n",
               conv_kernel, 100.0 * conv_kernel / total_kernel);
        printf("│   Pyramid Operations:         %8.4fs  (%5.1f%%)              │\n",
               pyramid_kernel, 100.0 * pyramid_kernel / total_kernel);
        printf("│   Feature Operations:         %8.4fs  (%5.1f%%)              │\n",
               feature_kernel, 100.0 * feature_kernel / total_kernel);
        printf("│   ─────────────────────────────────────────                │\n");
        printf("│   Total Kernel Time:          %8.4fs  (100.0%%)             │\n",
               total_kernel);
    }
    
    printf("│                                                                │\n");
    printf("└──────────────────────────────────────────────────────────────┘\n\n");
    
    //=========================================================================
    // PERFORMANCE INSIGHTS
    //=========================================================================
    if (total_time > 0.0) {
        printf("┌──────────────────────────────────────────────────────────────┐\n");
        printf("│ PERFORMANCE INSIGHTS                                            │\n");
        printf("├──────────────────────────────────────────────────────────────┤\n");
        
        double transfer_pct = 100.0 * (total_h2d + total_d2h) / total_time;
        double compute_pct = 100.0 * total_kernel / total_time;
        
        printf("│ Memory Transfer: %.1f%% | Computation: %.1f%%\n",
               transfer_pct, compute_pct);
        
        if (transfer_pct > 70.0) {
            printf("│ ⚠️  WARNING: Memory transfers dominate (>70%%)                  │\n");
            printf("│    → Consider keeping data on GPU between operations          │\n");
        } else if (transfer_pct > 50.0) {
            printf("│ ℹ️  Memory transfer overhead is significant (>50%%)            │\n");
        } else {
            printf("│ ✅ Good compute-to-transfer ratio                              │\n");
        }
        
        printf("│                                                                 │\n");
        printf("│ 📌 FOR SPEEDUP CALCULATION:                                     │\n");
        printf("│    Use kernel time only: %8.4fs                             │\n", total_kernel);
        printf("│    Speedup = CPU_time / %8.4fs                             │\n", total_kernel);
        printf("│                                                                 │\n");
        printf("└──────────────────────────────────────────────────────────────┘\n\n");
    }
    
    fflush(stdout);
}

} // extern "C"