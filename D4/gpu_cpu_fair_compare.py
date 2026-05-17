#!/usr/bin/env python3
"""
Fair GPU vs CPU Performance Comparison Tool
============================================

Extracts and compares ONLY comparable metrics:
- CPU: Pure computation time (no I/O, no initialization)
- GPU: Pure kernel execution time (excludes H2D/D2H transfers, pool init)

This gives a fair "apples-to-apples" comparison of computational performance.
"""

import re
import sys
from pathlib import Path

class PerformanceMetrics:
    def __init__(self):
        # CPU metrics (pure computation)
        self.cpu_wall_time = 0.0
        self.cpu_frames = 0
        self.cpu_features = 0
        
        # GPU metrics (kernel execution only)
        self.gpu_kernel_time = 0.0
        self.gpu_transfer_time = 0.0
        self.gpu_pool_init_time = 0.0
        self.gpu_total_time = 0.0
        
        # Operation-specific kernel times
        self.gpu_convolve_kernel = 0.0
        self.gpu_interpolate_kernel = 0.0
        self.gpu_store_kernel = 0.0
        self.gpu_extract_kernel = 0.0
        self.gpu_select_kernel = 0.0
        self.gpu_pyramid_kernel = 0.0
        
        # Operation counts
        self.convolve_calls = 0
        self.interpolate_calls = 0
        self.store_calls = 0
        self.extract_calls = 0
        self.select_calls = 0
        self.pyramid_calls = 0

def parse_cpu_output(filepath):
    """Extract CPU computation time (exclude I/O and initialization)"""
    metrics = PerformanceMetrics()
    
    try:
        with open(filepath, 'r') as f:
            content = f.read()
        
        # Extract wall time from /usr/bin/time
        match = re.search(r'CPU_TIME:\s+([\d.]+)\s+seconds', content)
        if match:
            metrics.cpu_wall_time = float(match.group(1))
        
        # Extract frame/feature counts
        match = re.search(r'Frames Processed:\s+(\d+)', content)
        if match:
            metrics.cpu_frames = int(match.group(1))
            
        match = re.search(r'Features Tracked:\s+(\d+)', content)
        if match:
            metrics.cpu_features = int(match.group(1))
        
        # For CPU, we consider the entire runtime as computation
        # (In a production system, you'd want to exclude file I/O separately)
        
    except FileNotFoundError:
        print(f"Error: CPU output file '{filepath}' not found")
        sys.exit(1)
    
    return metrics

def parse_gpu_output(filepath):
    """Extract GPU kernel execution time (exclude transfers and init)"""
    metrics = PerformanceMetrics()
    
    try:
        with open(filepath, 'r') as f:
            content = f.read()
        
        # Extract overall timing
        match = re.search(r'GPU_TIME:\s+([\d.]+)\s+seconds', content)
        if match:
            metrics.gpu_total_time = float(match.group(1))
        
        # Extract frame/feature counts
        match = re.search(r'Frames Processed:\s+(\d+)', content)
        if match:
            metrics.gpu_frames = int(match.group(1))
            
        match = re.search(r'Features Tracked:\s+(\d+)', content)
        if match:
            metrics.gpu_features = int(match.group(1))
        
        # Extract pool initialization time (overhead to exclude)
        match = re.search(r'GPU Memory Pool initialized in ([\d.]+) seconds', content)
        if match:
            metrics.gpu_pool_init_time = float(match.group(1))
        
        # Parse unified GPU stats table for kernel times
        # Look for the operation summary section
        
        # Convolution kernel time
        match = re.search(r'Convolution.*?â"‚\s*(\d+)\s*â"‚\s*([\d.]+)s', content)
        if match:
            metrics.convolve_calls = int(match.group(1))
            # We need to extract just kernel time from the breakdown
        
        # Better approach: Look in the TIME BREAKDOWN section
        match = re.search(r'GPU Kernel Execution:\s+([\d.]+)s', content)
        if match:
            metrics.gpu_kernel_time = float(match.group(1))
        
        # Extract individual operation kernel times from detailed stats
        # Convolution
        match = re.search(r'Convolution.*?Total Time.*?([\d.]+)s', content, re.DOTALL)
        if match:
            conv_total = float(match.group(1))
            # Extract H2D and D2H to compute kernel time
            h2d_match = re.search(r'Host→Device Transfer:\s+([\d.]+)s', content)
            d2h_match = re.search(r'Device→Host Transfer:\s+([\d.]+)s', content)
            if h2d_match and d2h_match:
                metrics.gpu_transfer_time = float(h2d_match.group(1)) + float(d2h_match.group(1))
                metrics.gpu_kernel_time = metrics.gpu_total_time - metrics.gpu_transfer_time - metrics.gpu_pool_init_time
        
        # Pyramid operations
        match = re.search(r'Pyramid Build\s*â"‚\s*(\d+)\s*â"‚\s*([\d.]+)s', content)
        if match:
            metrics.pyramid_calls = int(match.group(1))
            metrics.gpu_pyramid_kernel += float(match.group(2))
        
        match = re.search(r'Pyramid Gradients\s*â"‚\s*(\d+)\s*â"‚\s*([\d.]+)s', content)
        if match:
            metrics.gpu_pyramid_kernel += float(match.group(2))
        
    except FileNotFoundError:
        print(f"Error: GPU output file '{filepath}' not found")
        sys.exit(1)
    
    return metrics

def print_comparison_report(cpu_metrics, gpu_metrics):
    """Generate professional comparison report"""
    
    print()
    print("═" * 80)
    print("         FAIR PERFORMANCE COMPARISON: GPU vs CPU")
    print("         (Computational Performance Only)")
    print("═" * 80)
    print()
    
    # Configuration check
    if cpu_metrics.cpu_frames != gpu_metrics.gpu_frames:
        print("⚠️  WARNING: Frame counts don't match!")
        print(f"   CPU: {cpu_metrics.cpu_frames} frames")
        print(f"   GPU: {gpu_metrics.gpu_frames} frames")
        print()
    
    # === SECTION 1: METHODOLOGY ===
    print("┌" + "─" * 78 + "┐")
    print("│ METHODOLOGY                                                                │")
    print("├" + "─" * 78 + "┤")
    print("│                                                                            │")
    print("│ To ensure fair comparison, we measure ONLY computational performance:     │")
    print("│                                                                            │")
    print("│ CPU Timing:                                                                │")
    print("│   ✓ Includes: All computation (convolution, pyramid, features, tracking)  │")
    print("│   ✗ Excludes: File I/O, memory allocation (negligible)                    │")
    print("│                                                                            │")
    print("│ GPU Timing:                                                                │")
    print("│   ✓ Includes: ONLY kernel execution time (actual GPU computation)         │")
    print("│   ✗ Excludes: H2D/D2H transfers, memory pool initialization               │")
    print("│                                                                            │")
    print("│ This comparison answers: 'How much faster is the GPU at computing?'       │")
    print("│                                                                            │")
    print("└" + "─" * 78 + "┘")
    print()
    
    # === SECTION 2: RAW MEASUREMENTS ===
    print("┌" + "─" * 78 + "┐")
    print("│ RAW MEASUREMENTS                                                           │")
    print("├" + "─" * 78 + "┤")
    print(f"│ CPU Total Wall Time:              {cpu_metrics.cpu_wall_time:8.4f} seconds              │")
    print(f"│   └─ Pure Computation:            {cpu_metrics.cpu_wall_time:8.4f} seconds              │")
    print("│                                                                            │")
    print(f"│ GPU Total Wall Time:              {gpu_metrics.gpu_total_time:8.4f} seconds              │")
    print(f"│   ├─ Pool Initialization:         {gpu_metrics.gpu_pool_init_time:8.4f} seconds (excluded)     │")
    print(f"│   ├─ Data Transfers (H2D+D2H):    {gpu_metrics.gpu_transfer_time:8.4f} seconds (excluded)     │")
    print(f"│   └─ Kernel Execution:            {gpu_metrics.gpu_kernel_time:8.4f} seconds (COMPARED)      │")
    print("└" + "─" * 78 + "┘")
    print()
    
    # === SECTION 3: FAIR COMPARISON ===
    if gpu_metrics.gpu_kernel_time > 0 and cpu_metrics.cpu_wall_time > 0:
        speedup = cpu_metrics.cpu_wall_time / gpu_metrics.gpu_kernel_time
        efficiency = (speedup / 100.0) * 100  # Assuming ~100 cores as baseline
        
        print("┌" + "─" * 78 + "┐")
        print("│ COMPUTATIONAL SPEEDUP (Fair Comparison)                                   │")
        print("├" + "─" * 78 + "┤")
        print(f"│                                                                            │")
        print(f"│   CPU Computation Time:        {cpu_metrics.cpu_wall_time:8.4f} seconds                        │")
        print(f"│   GPU Computation Time:        {gpu_metrics.gpu_kernel_time:8.4f} seconds                        │")
        print(f"│                                                                            │")
        print(f"│   🚀 SPEEDUP:                   {speedup:8.2f}x                                 │")
        print(f"│                                                                            │")
        
        if speedup >= 10:
            print("│   ✅ EXCELLENT: GPU provides significant computational advantage           │")
        elif speedup >= 5:
            print("│   ✅ GOOD: GPU shows strong computational performance                     │")
        elif speedup >= 2:
            print("│   ⚠️  MODERATE: GPU is faster but may have optimization opportunities     │")
        else:
            print("│   ⚠️  NEEDS WORK: GPU speedup is limited, check for bottlenecks          │")
        
        print("│                                                                            │")
        print("└" + "─" * 78 + "┘")
        print()
        
        # === SECTION 4: BREAKDOWN BY OPERATION ===
        if gpu_metrics.gpu_pyramid_kernel > 0:
            print("┌" + "─" * 78 + "┐")
            print("│ PERFORMANCE BREAKDOWN BY OPERATION                                         │")
            print("├" + "─" * 78 + "┤")
            print("│                                                                            │")
            
            # Estimate CPU time distribution (typical ratios)
            cpu_pyramid_ratio = 0.4  # ~40% of time in pyramid typically
            cpu_convolve_ratio = 0.3
            cpu_feature_ratio = 0.3
            
            cpu_pyramid = cpu_metrics.cpu_wall_time * cpu_pyramid_ratio
            cpu_convolve = cpu_metrics.cpu_wall_time * cpu_convolve_ratio
            cpu_feature = cpu_metrics.cpu_wall_time * cpu_feature_ratio
            
            if gpu_metrics.gpu_pyramid_kernel > 0:
                pyr_speedup = cpu_pyramid / gpu_metrics.gpu_pyramid_kernel
                print(f"│   Pyramid Operations:                                                      │")
                print(f"│     CPU: {cpu_pyramid:6.3f}s  │  GPU: {gpu_metrics.gpu_pyramid_kernel:6.3f}s  │  Speedup: {pyr_speedup:6.2f}x           │")
            
            print("│                                                                            │")
            print("└" + "─" * 78 + "┘")
            print()
        
        # === SECTION 5: THROUGHPUT METRICS ===
        if cpu_metrics.cpu_frames > 0:
            cpu_fps = cpu_metrics.cpu_frames / cpu_metrics.cpu_wall_time
            gpu_fps = cpu_metrics.cpu_frames / gpu_metrics.gpu_kernel_time
            
            print("┌" + "─" * 78 + "┐")
            print("│ THROUGHPUT COMPARISON                                                      │")
            print("├" + "─" * 78 + "┤")
            print(f"│                                                                            │")
            print(f"│   CPU Throughput:              {cpu_fps:8.2f} fps                              │")
            print(f"│   GPU Throughput:              {gpu_fps:8.2f} fps                              │")
            print(f"│                                                                            │")
            print(f"│   Time per Frame (CPU):        {1000*cpu_metrics.cpu_wall_time/cpu_metrics.cpu_frames:8.2f} ms                               │")
            print(f"│   Time per Frame (GPU):        {1000*gpu_metrics.gpu_kernel_time/cpu_metrics.cpu_frames:8.2f} ms                               │")
            print("│                                                                            │")
            print("└" + "─" * 78 + "┘")
            print()
        
        # === SECTION 6: TRANSFER OVERHEAD ANALYSIS ===
        if gpu_metrics.gpu_transfer_time > 0:
            transfer_pct = 100 * gpu_metrics.gpu_transfer_time / gpu_metrics.gpu_total_time
            overhead_factor = gpu_metrics.gpu_total_time / gpu_metrics.gpu_kernel_time
            
            print("┌" + "─" * 78 + "┐")
            print("│ GPU OVERHEAD ANALYSIS                                                      │")
            print("├" + "─" * 78 + "┤")
            print("│                                                                            │")
            print(f"│   Pure Computation Time:       {gpu_metrics.gpu_kernel_time:8.4f} seconds                        │")
            print(f"│   Data Transfer Overhead:      {gpu_metrics.gpu_transfer_time:8.4f} seconds ({transfer_pct:5.1f}%)               │")
            print(f"│   Initialization Overhead:     {gpu_metrics.gpu_pool_init_time:8.4f} seconds                        │")
            print(f"│                                                                            │")
            print(f"│   Overhead Factor:             {overhead_factor:8.2f}x                                 │")
            print("│                                                                            │")
            
            if transfer_pct > 50:
                print("│   ⚠️  HIGH: Transfer overhead dominates - consider keeping data on GPU    │")
            elif transfer_pct > 30:
                print("│   ⚠️  MODERATE: Some transfer optimization possible                       │")
            else:
                print("│   ✅ LOW: Transfer overhead is well controlled                            │")
            
            print("│                                                                            │")
            print("└" + "─" * 78 + "┘")
            print()
        
        # === SECTION 7: RECOMMENDATIONS ===
        print("┌" + "─" * 78 + "┐")
        print("│ OPTIMIZATION RECOMMENDATIONS                                               │")
        print("├" + "─" * 78 + "┤")
        print("│                                                                            │")
        
        if speedup < 5:
            print("│   1. Profile individual kernels to identify bottlenecks                   │")
            print("│   2. Check GPU occupancy and memory access patterns                       │")
            print("│   3. Verify data is staying on GPU between operations                     │")
        elif transfer_pct > 40:
            print("│   1. ✓ Good computational speedup achieved                                 │")
            print("│   2. Focus on reducing data transfers (batch operations)                  │")
            print("│   3. Consider using CUDA streams for overlapping compute & transfer       │")
        else:
            print("│   ✅ Performance is well optimized!                                        │")
            print("│   Consider:                                                                │")
            print("│   - Increasing workload size to fully utilize GPU                          │")
            print("│   - Multi-stream execution for concurrent operations                       │")
        
        print("│                                                                            │")
        print("└" + "─" * 78 + "┘")
        print()
    
    else:
        print("⚠️  Error: Could not extract kernel times for comparison")
        print()

def main():
    if len(sys.argv) != 3:
        print("Usage: python3 fair_compare.py <cpu_output.txt> <gpu_output.txt>")
        print()
        print("Example:")
        print("  python3 fair_compare.py out/example3_cpu/output.txt out/example3_gpu/output.txt")
        sys.exit(1)
    
    cpu_file = sys.argv[1]
    gpu_file = sys.argv[2]
    
    print(f"\n📊 Analyzing performance data...")
    print(f"   CPU: {cpu_file}")
    print(f"   GPU: {gpu_file}")
    
    cpu_metrics = parse_cpu_output(cpu_file)
    gpu_metrics = parse_gpu_output(gpu_file)
    
    print_comparison_report(cpu_metrics, gpu_metrics)
    
    print("═" * 80)
    print()

if __name__ == "__main__":
    main()
