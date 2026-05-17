#!/usr/bin/env python3
"""
Three-Way Performance Comparison: CPU vs CUDA GPU vs OpenACC
Analyzes both kernel execution times and wall times with detailed breakdowns
"""

import re
import sys
from pathlib import Path

def parse_time(text, pattern):
    """Extract time value from text using regex pattern"""
    match = re.search(pattern, text)
    if match:
        return float(match.group(1))
    return None

def parse_output_file(filepath):
    """Parse output file and extract all timing metrics"""
    try:
        # Use errors='ignore' to skip problematic UTF-8 characters
        with open(filepath, 'r', encoding='utf-8', errors='ignore') as f:
            content = f.read()
        
        stats = {}
        
        # Extract wall time
        wall_match = re.search(r'(\d+\.\d+) seconds \(Wall\)', content)
        if wall_match:
            stats['wall_time'] = float(wall_match.group(1))
        
        # Extract kernel execution time - use LAST occurrence (the summary)
        # For GPU: Find all matches and take the last one
        gpu_matches = list(re.finditer(r'GPU KERNEL EXECUTION TIME:\s*(\d+\.\d+)s', content))
        if gpu_matches:
            stats['kernel_time'] = float(gpu_matches[-1].group(1))
        
        # For OpenACC: Find all matches and take the last one
        acc_matches = list(re.finditer(r'OpenACC KERNEL EXECUTION TIME:\s*(\d+\.\d+)s', content))
        if acc_matches and 'kernel_time' not in stats:
            stats['kernel_time'] = float(acc_matches[-1].group(1))
        
        # For CPU: Extract from "Total execution time"
        cpu_match = re.search(r'⏱️\s*Total execution time:\s*(\d+\.\d+) seconds', content)
        if cpu_match and 'kernel_time' not in stats:
            stats['kernel_time'] = float(cpu_match.group(1))
        
        # Extract detailed operation times from the breakdown section
        # Look for the specific breakdown section
        breakdown_section = re.search(r'KERNEL TIME BREAKDOWN.*?Total Kernel Time:\s*(\d+\.\d+)fs', 
                                     content, re.DOTALL)
        
        if breakdown_section:
            section_text = breakdown_section.group(0)
            stats['convolution'] = parse_time(section_text, r'Convolution Operations:\s*(\d+\.\d+)fs')
            stats['pyramid'] = parse_time(section_text, r'Pyramid Operations:\s*(\d+\.\d+)fs')
            stats['features'] = parse_time(section_text, r'Feature Operations:\s*(\d+\.\d+)fs')
        else:
            # Try alternate format
            stats['convolution'] = parse_time(content, r'Convolution operations:\s*(\d+\.\d+)s')
            stats['pyramid'] = parse_time(content, r'Pyramid operations:\s*(\d+\.\d+)s')
            stats['features'] = parse_time(content, r'Feature operations:\s*(\d+\.\d+)s')
        
        # Extract transfer times (GPU only)
        stats['h2d'] = parse_time(content, r'Host→Device Transfer[s]*:\s*(\d+\.\d+)[fs]s')
        stats['d2h'] = parse_time(content, r'Device→Host Transfer[s]*:\s*(\d+\.\d+)[fs]s')
        
        return stats
    except Exception as e:
        print(f"Error parsing {filepath}: {e}")
        return None

# ... rest of your functions stay the same ...
def print_comparison_header():
    """Print formatted header for comparison"""
    print()
    print("╔" + "═" * 78 + "╗")
    print("║" + " " * 15 + "CPU vs CUDA GPU vs OpenACC COMPARISON" + " " * 25 + "║")
    print("╚" + "═" * 78 + "╝")
    print()

def print_operation_comparison(cpu_stats, gpu_stats, openacc_stats):
    """Print detailed operation-by-operation comparison"""
    print("┌" + "─" * 78 + "┐")
    print("│ OPERATION-BY-OPERATION BREAKDOWN                                          │")
    print("├" + "─" * 78 + "┤")
    print("│ Operation          │ CPU Time │ CUDA Time │ OpenACC Time │ CUDA vs CPU │ OpenACC vs CPU │")
    print("├" + "─" * 78 + "┤")
    
    operations = [
        ('Convolution', 'convolution'),
        ('Pyramid', 'pyramid'),
        ('Features', 'features')
    ]
    
    for op_name, op_key in operations:
        # Handle None values safely
        cpu_time = cpu_stats.get(op_key) if cpu_stats and cpu_stats.get(op_key) is not None else 0
        gpu_time = gpu_stats.get(op_key) if gpu_stats and gpu_stats.get(op_key) is not None else 0
        acc_time = openacc_stats.get(op_key) if openacc_stats and openacc_stats.get(op_key) is not None else 0
        
        # Only show operations that have data
        if cpu_time > 0 or gpu_time > 0 or acc_time > 0:
            gpu_speedup = cpu_time / gpu_time if gpu_time > 0 and cpu_time > 0 else 0
            acc_speedup = cpu_time / acc_time if acc_time > 0 and cpu_time > 0 else 0
            
            # Format with safe handling of zero/missing values
            cpu_str = f"{cpu_time:7.4f}s" if cpu_time > 0 else "   N/A  "
            gpu_str = f"{gpu_time:8.4f}s" if gpu_time > 0 else "    N/A   "
            acc_str = f"{acc_time:11.4f}s" if acc_time > 0 else "      N/A    "
            gpu_sp_str = f"{gpu_speedup:10.2f}x" if gpu_speedup > 0 else "     N/A  "
            acc_sp_str = f"{acc_speedup:13.2f}x" if acc_speedup > 0 else "      N/A     "
            
            print(f"│ {op_name:<18} │ {cpu_str} │ {gpu_str} │ {acc_str} │ {gpu_sp_str} │ {acc_sp_str} │")
    
    print("└" + "─" * 78 + "┘")
    print()

def print_main_comparison(cpu_stats, gpu_stats, openacc_stats):
    """Print main timing comparison"""
    print("┌" + "─" * 78 + "┐")
    print("│ MAIN PERFORMANCE METRICS                                                   │")
    print("├" + "─" * 78 + "┤")
    print()
    
    # Kernel Time Comparison
    print("  📊 KERNEL EXECUTION TIME (Pure Computation)")
    print("  " + "─" * 70)
    
    # Safe extraction with None handling
    cpu_kernel = cpu_stats.get('kernel_time', 0) if cpu_stats and cpu_stats.get('kernel_time') is not None else 0
    gpu_kernel = gpu_stats.get('kernel_time', 0) if gpu_stats and gpu_stats.get('kernel_time') is not None else 0
    acc_kernel = openacc_stats.get('kernel_time', 0) if openacc_stats and openacc_stats.get('kernel_time') is not None else 0
    
    if cpu_kernel > 0:
        print(f"    CPU:           {cpu_kernel:8.4f}s")
    else:
        print(f"    CPU:              N/A")
    
    if gpu_kernel > 0:
        print(f"    CUDA GPU:      {gpu_kernel:8.4f}s", end="")
        if cpu_kernel > 0:
            speedup = cpu_kernel / gpu_kernel
            print(f"  →  {speedup:6.2f}x speedup")
        else:
            print()
    else:
        print(f"    CUDA GPU:         N/A")
    
    if acc_kernel > 0:
        print(f"    OpenACC:       {acc_kernel:8.4f}s", end="")
        if cpu_kernel > 0:
            speedup = cpu_kernel / acc_kernel
            print(f"  →  {speedup:6.2f}x speedup")
        else:
            print()
    else:
        print(f"    OpenACC:          N/A")
    
    print()
    
    # Wall Time Comparison
    print("  ⏱️  WALL TIME (End-to-End)")
    print("  " + "─" * 70)
    
    cpu_wall = cpu_stats.get('wall_time', 0) if cpu_stats and cpu_stats.get('wall_time') is not None else 0
    gpu_wall = gpu_stats.get('wall_time', 0) if gpu_stats and gpu_stats.get('wall_time') is not None else 0
    acc_wall = openacc_stats.get('wall_time', 0) if openacc_stats and openacc_stats.get('wall_time') is not None else 0
    
    if cpu_wall > 0:
        print(f"    CPU:           {cpu_wall:8.4f}s")
    else:
        print(f"    CPU:              N/A")
    
    if gpu_wall > 0:
        print(f"    CUDA GPU:      {gpu_wall:8.4f}s", end="")
        if cpu_wall > 0:
            speedup = cpu_wall / gpu_wall
            print(f"  →  {speedup:6.2f}x speedup")
        else:
            print()
    else:
        print(f"    CUDA GPU:         N/A")
    
    if acc_wall > 0:
        print(f"    OpenACC:       {acc_wall:8.4f}s", end="")
        if cpu_wall > 0:
            speedup = cpu_wall / acc_wall
            print(f"  →  {speedup:6.2f}x speedup")
        else:
            print()
    else:
        print(f"    OpenACC:          N/A")
    
    print()
    print("└" + "─" * 78 + "┘")
    print()
def print_efficiency_analysis(cpu_stats, gpu_stats, openacc_stats):
    """Print efficiency and overhead analysis"""
    print("┌" + "─" * 78 + "┐")
    print("│ EFFICIENCY ANALYSIS                                                        │")
    print("├" + "─" * 78 + "┤")
    print()
    
    # Safe extraction
    cpu_kernel = cpu_stats.get('kernel_time', 0) if cpu_stats and cpu_stats.get('kernel_time') is not None else 0
    gpu_kernel = gpu_stats.get('kernel_time', 0) if gpu_stats and gpu_stats.get('kernel_time') is not None else 0
    acc_kernel = openacc_stats.get('kernel_time', 0) if openacc_stats and openacc_stats.get('kernel_time') is not None else 0
    
    gpu_wall = gpu_stats.get('wall_time', 0) if gpu_stats and gpu_stats.get('wall_time') is not None else 0
    acc_wall = openacc_stats.get('wall_time', 0) if openacc_stats and openacc_stats.get('wall_time') is not None else 0
    
    # GPU Efficiency
    if gpu_kernel > 0 and gpu_wall > 0:
        gpu_overhead = gpu_wall - gpu_kernel
        gpu_efficiency = (gpu_kernel / gpu_wall) * 100
        print(f"  🎯 CUDA GPU Efficiency:")
        print(f"     Kernel Time:    {gpu_kernel:8.4f}s  ({gpu_efficiency:5.1f}% of wall time)")
        print(f"     Overhead:       {gpu_overhead:8.4f}s  ({100-gpu_efficiency:5.1f}% of wall time)")
        
        h2d = gpu_stats.get('h2d', 0) if gpu_stats and gpu_stats.get('h2d') is not None else 0
        d2h = gpu_stats.get('d2h', 0) if gpu_stats and gpu_stats.get('d2h') is not None else 0
        if h2d > 0 or d2h > 0:
            print(f"       ├─ H→D Transfer: {h2d:8.4f}s")
            print(f"       └─ D→H Transfer: {d2h:8.4f}s")
        print()
    
    # OpenACC Efficiency
    if acc_kernel > 0 and acc_wall > 0:
        acc_overhead = acc_wall - acc_kernel
        acc_efficiency = (acc_kernel / acc_wall) * 100
        print(f"  🎯 OpenACC Efficiency:")
        print(f"     Kernel Time:    {acc_kernel:8.4f}s  ({acc_efficiency:5.1f}% of wall time)")
        print(f"     Overhead:       {acc_overhead:8.4f}s  ({100-acc_efficiency:5.1f}% of wall time)")
        print()
    
    # Comparative Analysis
    if cpu_kernel > 0 and gpu_kernel > 0 and acc_kernel > 0:
        gpu_vs_cpu = (cpu_kernel / gpu_kernel)
        acc_vs_cpu = (cpu_kernel / acc_kernel)
        acc_vs_gpu = (gpu_kernel / acc_kernel)
        
        print(f"  🏆 COMPARATIVE SPEEDUPS (Computational):")
        print(f"     CUDA vs CPU:        {gpu_vs_cpu:6.2f}x")
        print(f"     OpenACC vs CPU:     {acc_vs_cpu:6.2f}x")
        print(f"     OpenACC vs CUDA:    {acc_vs_gpu:6.2f}x  ", end="")
        if acc_vs_gpu > 1.0:
            print(f"(OpenACC is {acc_vs_gpu:.2f}x faster)")
        elif acc_vs_gpu < 1.0:
            print(f"(CUDA is {1/acc_vs_gpu:.2f}x faster)")
        else:
            print("(Equal performance)")
        print()
    
    print("└" + "─" * 78 + "┘")
    print()

def print_recommendations(cpu_stats, gpu_stats, openacc_stats):
    """Print performance recommendations"""
    print("┌" + "─" * 78 + "┐")
    print("│ 💡 RECOMMENDATIONS                                                         │")
    print("├" + "─" * 78 + "┤")
    
    # Safe extraction with None handling
    gpu_wall = gpu_stats.get('wall_time', 0) if gpu_stats and gpu_stats.get('wall_time') is not None else 0
    gpu_kernel = gpu_stats.get('kernel_time', 0) if gpu_stats and gpu_stats.get('kernel_time') is not None else 0
    h2d = gpu_stats.get('h2d', 0) if gpu_stats and gpu_stats.get('h2d') is not None else 0
    d2h = gpu_stats.get('d2h', 0) if gpu_stats and gpu_stats.get('d2h') is not None else 0
    
    if gpu_kernel > 0 and gpu_wall > 0 and (h2d > 0 or d2h > 0):
        transfer_pct = ((h2d + d2h) / gpu_wall) * 100
        if transfer_pct > 50:
            print("│  • CUDA: High transfer overhead detected ({:.1f}%)                        │".format(transfer_pct))
            print("│    → Consider keeping more data on GPU between operations                │")
            print("│    → Use pinned memory for faster transfers                              │")
    
    cpu_kernel = cpu_stats.get('kernel_time', 0) if cpu_stats and cpu_stats.get('kernel_time') is not None else 0
    acc_kernel = openacc_stats.get('kernel_time', 0) if openacc_stats and openacc_stats.get('kernel_time') is not None else 0
    
    if cpu_kernel > 0 and gpu_kernel > 0 and acc_kernel > 0:
        gpu_speedup = cpu_kernel / gpu_kernel
        acc_speedup = cpu_kernel / acc_kernel
        
        if gpu_speedup < 2.0:
            print("│  • CUDA speedup is low (<2x)                                              │")
            print("│    → Check for memory transfer bottlenecks                                │")
            print("│    → Consider using shared memory optimizations                          │")
        
        if acc_speedup < 1.0:
            print("│  • OpenACC is slower than CPU                                             │")
            print("│    → Review pragma directives and data clauses                           │")
            print("│    → Check compiler optimization flags (-O3 -fast)                       │")
            print("│    → Verify GPU is being used (check with acc_get_device_type())         │")
        elif acc_speedup < 2.0:
            print("│  • OpenACC speedup is low (<2x)                                           │")
            print("│    → Review pragma directives                                             │")
            print("│    → Check compiler optimization flags                                    │")
        
        if abs(gpu_speedup - acc_speedup) > 0.5:
            if gpu_speedup > acc_speedup:
                ratio = gpu_speedup / acc_speedup if acc_speedup > 0 else gpu_speedup
                print("│  • CUDA significantly outperforms OpenACC ({:.1f}x faster)                │".format(ratio))
                print("│    → CUDA hand-optimizations are effective                               │")
                print("│    → Consider if the extra development time is worth it                 │")
            else:
                ratio = acc_speedup / gpu_speedup if gpu_speedup > 0 else acc_speedup
                print("│  • OpenACC performs better than CUDA ({:.1f}x faster)                     │".format(ratio))
                print("│    → Compiler auto-optimization is very effective                       │")
                print("│    → CUDA implementation may have issues                                │")
    
    # Add analysis of the actual results
    if gpu_kernel > 0 and gpu_wall > 0:
        gpu_efficiency = (gpu_kernel / gpu_wall) * 100
        if gpu_efficiency < 30:
            print("│                                                                            │")
            print("│  ⚠️  CRITICAL: CUDA GPU efficiency is very low ({:.1f}%)                   │".format(gpu_efficiency))
            print("│    → Most time spent on transfers, not computation                        │")
            print("│    → This workload may not benefit from GPU acceleration                  │")
            print("│    → Consider batch processing or keeping data on GPU longer             │")
    
    if acc_kernel > 0 and cpu_kernel > 0:
        if acc_kernel > cpu_kernel:
            slowdown = acc_kernel / cpu_kernel
            print("│                                                                            │")
            print("│  ⚠️  OpenACC is {:.2f}x SLOWER than CPU                                     │".format(slowdown))
            print("│    → GPU may not be properly utilized                                     │")
            print("│    → Check with: nvc -Minfo=accel to see what was parallelized           │")
            print("│    → Small workloads may have too much launch overhead                    │")
    
    print("└" + "─" + "─" * 78 + "┘")
    print()
def main():
    # File paths
    cpu_file = Path("out/example3_cpu/output.txt")
    gpu_file = Path("out/example3_gpu/output.txt")
    openacc_file = Path("out/example3_openacc/output.txt")
    
    # Parse all files
    cpu_stats = parse_output_file(cpu_file) if cpu_file.exists() else None
    gpu_stats = parse_output_file(gpu_file) if gpu_file.exists() else None
    openacc_stats = parse_output_file(openacc_file) if openacc_file.exists() else None
    
    # Check if we have data
    if not cpu_stats and not gpu_stats and not openacc_stats:
        print("❌ No output files found!")
        print("   Please run: make compare")
        return 1
    
    # Print comparison
    print_comparison_header()
    print_main_comparison(cpu_stats, gpu_stats, openacc_stats)
    print_operation_comparison(cpu_stats, gpu_stats, openacc_stats)
    print_efficiency_analysis(cpu_stats, gpu_stats, openacc_stats)
    print_recommendations(cpu_stats, gpu_stats, openacc_stats)
    
    return 0

if __name__ == "__main__":
    sys.exit(main())
