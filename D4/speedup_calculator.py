#!/usr/bin/env python3
"""
Dual Speedup Calculator for KLT GPU Acceleration
=================================================

Calculates TWO types of speedups:
1. Pure Computational Speedup (kernel time only vs CPU time)
2. End-to-End Speedup (total GPU time including transfers vs CPU time)
"""

import re
import sys
from pathlib import Path

def parse_timing_from_output(filepath, is_gpu=False):
    """Extract timing information from output file"""
    try:
        # Try multiple encodings to handle Unicode characters
        content = None
        encodings = ['utf-8', 'latin-1', 'cp1252', 'iso-8859-1']
        
        for encoding in encodings:
            try:
                with open(filepath, 'r', encoding=encoding, errors='replace') as f:
                    content = f.read()
                break  # Success, stop trying other encodings
            except (UnicodeDecodeError, UnicodeError):
                continue
        
        # Fallback: read as binary and decode with error replacement
        if content is None:
            with open(filepath, 'rb') as f:
                content = f.read().decode('utf-8', errors='replace')
        
        # Extract wall time from /usr/bin/time
        if is_gpu:
            match = re.search(r'GPU_TIME:\s+([\d.]+)\s+seconds', content)
        else:
            match = re.search(r'CPU_TIME:\s+([\d.]+)\s+seconds', content)
        
        # Fallback to program's own timing
        if not match:
            match = re.search(r'Total execution time:\s+([\d.]+)\s+seconds', content)
        
        if not match:
            return None
        
        wall_time = float(match.group(1))
        
        if is_gpu:
            # Extract accurate GPU kernel time from frame timing
            kernel_match = re.search(r'GPU KERNEL EXECUTION TIME:\s+([\d.]+)s', content)
            
            if not kernel_match:
                # Fallback: sum individual frame times
                frame_times = re.findall(r'GPU frame \d+ time:\s+([\d.]+)\s+ms', content)
                if frame_times:
                    kernel_time = sum(float(t) for t in frame_times) / 1000.0
                else:
                    kernel_time = None
            else:
                kernel_time = float(kernel_match.group(1))
            
            # Extract breakdown if available
            cpu_io_match = re.search(r'CPU \+ I/O overhead:\s+([\d.]+)\s+seconds', content)
            cpu_io_time = float(cpu_io_match.group(1)) if cpu_io_match else None
            
            # Extract transfer times for speedup_calculator.py
            h2d_match = re.search(r'Host.*Device Transfer:\s+([\d.]+)s', content)
            d2h_match = re.search(r'Device.*Host Transfer:\s+([\d.]+)s', content)
            
            h2d_time = float(h2d_match.group(1)) if h2d_match else 0.0
            d2h_time = float(d2h_match.group(1)) if d2h_match else 0.0
            
            return {
                'wall_time': wall_time,
                'kernel_time': kernel_time,
                'cpu_io_time': cpu_io_time,
                'h2d_time': h2d_time,
                'd2h_time': d2h_time,
                'transfer_time': h2d_time + d2h_time
            }
        else:
            return {
                'wall_time': wall_time
            }
    
    except FileNotFoundError:
        print(f"❌ Error: File '{filepath}' not found")
        return None
    except Exception as e:
        print(f"❌ Error parsing {filepath}: {e}")
        import traceback
        traceback.print_exc()
        return None


def print_speedup_report(cpu_data, gpu_data):
    """Print comprehensive speedup report"""
    
    if not cpu_data or not gpu_data:
        print("❌ Error: Could not extract timing data from one or both files")
        return
    
    cpu_time = cpu_data['wall_time']
    gpu_wall = gpu_data['wall_time']
    gpu_kernel = gpu_data.get('kernel_time')
    gpu_transfer = gpu_data.get('transfer_time', 0.0)
    
    print()
    print("╔" + "═" * 78 + "╗")
    print("║" + " " * 20 + "SPEEDUP ANALYSIS" + " " * 42 + "║")
    print("╚" + "═" * 78 + "╝")
    print()
    
    # === TIMING SUMMARY ===
    print("┌" + "─" * 78 + "┐")
    print("│ TIMING SUMMARY" + " " * 63 + "│")
    print("├" + "─" * 78 + "┤")
    print(f"│                                                                              │")
    print(f"│   CPU Total Time:              {cpu_time:8.4f} seconds                           │")
    print(f"│                                                                              │")
    print(f"│   GPU Total Time (Wall):       {gpu_wall:8.4f} seconds                           │")
    
    if gpu_kernel is not None:
        print(f"│     ├─ Kernel Execution:       {gpu_kernel:8.4f} seconds                           │")
        print(f"│     └─ Data Transfers:         {gpu_transfer:8.4f} seconds                           │")
    
    print(f"│                                                                              │")
    print("└" + "─" * 78 + "┘")
    print()
    
    # === SPEEDUP TYPE 1: Pure Computational ===
    if gpu_kernel is not None and gpu_kernel > 0:
        computational_speedup = cpu_time / gpu_kernel
        
        print("┌" + "─" * 78 + "┐")
        print("│ 🚀 SPEEDUP #1: PURE COMPUTATIONAL (Kernel Time Only)" + " " * 24 + "│")
        print("├" + "─" * 78 + "┤")
        print(f"│                                                                              │")
        print(f"│   CPU Computation:             {cpu_time:8.4f} seconds                           │")
        print(f"│   GPU Kernel Execution:        {gpu_kernel:8.4f} seconds                           │")
        print(f"│                                                                              │")
        print(f"│   📊 COMPUTATIONAL SPEEDUP:     {computational_speedup:8.2f}x" + " " * 37 + "│")
        print(f"│                                                                              │")
        
        # Performance assessment
        if computational_speedup >= 20:
            print("│   ✅ EXCELLENT: Outstanding GPU acceleration!" + " " * 32 + "│")
        elif computational_speedup >= 10:
            print("│   ✅ VERY GOOD: Strong computational advantage" + " " * 29 + "│")
        elif computational_speedup >= 5:
            print("│   ✅ GOOD: Solid performance improvement" + " " * 35 + "│")
        elif computational_speedup >= 2:
            print("│   ⚠️  MODERATE: Some optimization opportunities remain" + " " * 22 + "│")
        else:
            print("│   ⚠️  NEEDS WORK: Check for bottlenecks and optimization issues" + " " * 12 + "│")
        
        print(f"│                                                                              │")
        print(f"│   This measures: Pure computational speedup (GPU vs CPU cores)               │")
        print(f"│   Use for: Algorithm efficiency comparison, kernel optimization              │")
        print(f"│                                                                              │")
        print("└" + "─" * 78 + "┘")
        print()
    
    # === SPEEDUP TYPE 2: End-to-End ===
    end_to_end_speedup = cpu_time / gpu_wall
    
    print("┌" + "─" * 78 + "┐")
    print("│ 🏁 SPEEDUP #2: END-TO-END (Including Transfers)" + " " * 29 + "│")
    print("├" + "─" * 78 + "┤")
    print(f"│                                                                              │")
    print(f"│   CPU Total Time:              {cpu_time:8.4f} seconds                           │")
    print(f"│   GPU Total Time:              {gpu_wall:8.4f} seconds                           │")
    print(f"│                                                                              │")
    print(f"│   📊 END-TO-END SPEEDUP:        {end_to_end_speedup:8.2f}x" + " " * 37 + "│")
    print(f"│                                                                              │")
    
    # Performance assessment
    if end_to_end_speedup >= 10:
        print("│   ✅ EXCELLENT: Great overall performance!" + " " * 33 + "│")
    elif end_to_end_speedup >= 5:
        print("│   ✅ GOOD: Strong end-to-end improvement" + " " * 34 + "│")
    elif end_to_end_speedup >= 2:
        print("│   ⚠️  MODERATE: Transfer overhead may be limiting performance" + " " * 15 + "│")
    elif end_to_end_speedup >= 1:
        print("│   ⚠️  LIMITED: Transfers dominate - consider batching/pipelining" + " " * 12 + "│")
    else:
        print("│   ❌ SLOWER: GPU version is slower than CPU (optimization needed)" + " " * 11 + "│")
    
    print(f"│                                                                              │")
    print(f"│   This measures: Real-world speedup including all overhead                  │")
    print(f"│   Use for: System performance evaluation, production deployment              │")
    print(f"│                                                                              │")
    print("└" + "─" * 78 + "┘")
    print()
    
    # === OVERHEAD ANALYSIS ===
    if gpu_kernel is not None and gpu_kernel > 0:
        overhead_ratio = gpu_transfer / gpu_kernel
        transfer_pct = 100.0 * gpu_transfer / gpu_wall
        
        print("┌" + "─" * 78 + "┐")
        print("│ 📈 OVERHEAD ANALYSIS" + " " * 57 + "│")
        print("├" + "─" * 78 + "┤")
        print(f"│                                                                              │")
        print(f"│   Transfer Overhead:           {gpu_transfer:8.4f}s ({transfer_pct:5.1f}% of GPU time)" + " " * 20 + "│")
        print(f"│   Overhead Ratio:              {overhead_ratio:8.2f}x (transfer/compute)" + " " * 20 + "│")
        print(f"│                                                                              │")
        
        if overhead_ratio > 1.0:
            print("│   ⚠️  HIGH: Transfers cost more than computation!" + " " * 27 + "│")
            print("│   💡 Consider: Batching operations, keeping data on GPU" + " " * 22 + "│")
        elif overhead_ratio > 0.5:
            print("│   ⚠️  MODERATE: Transfer overhead is significant" + " " * 28 + "│")
            print("│   💡 Consider: Using CUDA streams for overlap" + " " * 30 + "│")
        elif overhead_ratio > 0.2:
            print("│   ✅ ACCEPTABLE: Overhead is reasonable" + " " * 37 + "│")
        else:
            print("│   ✅ EXCELLENT: Very low transfer overhead" + " " * 34 + "│")
        
        print(f"│                                                                              │")
        
        # Efficiency metric
        efficiency = (computational_speedup / end_to_end_speedup) * 100 if end_to_end_speedup > 0 else 0
        print(f"│   GPU Efficiency:              {efficiency:5.1f}% (how much speedup is realized)" + " " * 11 + "│")
        print(f"│                                                                              │")
        print("└" + "─" * 78 + "┘")
        print()
    
    # === SUMMARY ===
    print("┌" + "─" * 78 + "┐")
    print("│ 📋 SUMMARY" + " " * 67 + "│")
    print("├" + "─" * 78 + "┤")
    print(f"│                                                                              │")
    
    if gpu_kernel is not None:
        print(f"│   Computational Speedup:       {computational_speedup:8.2f}x (kernel vs CPU)" + " " * 26 + "│")
    print(f"│   End-to-End Speedup:          {end_to_end_speedup:8.2f}x (total GPU vs CPU)" + " " * 23 + "│")
    
    if gpu_kernel is not None and gpu_kernel > 0:
        speedup_loss = ((computational_speedup - end_to_end_speedup) / computational_speedup * 100)
        print(f"│   Speedup Lost to Transfers:   {speedup_loss:5.1f}%" + " " * 44 + "│")
    
    print(f"│                                                                              │")
    print("└" + "─" * 78 + "┘")
    print()
    
    # === RECOMMENDATIONS ===
    print("┌" + "─" * 78 + "┐")
    print("│ 💡 RECOMMENDATIONS" + " " * 59 + "│")
    print("├" + "─" * 78 + "┤")
    print(f"│                                                                              │")
    
    recommendations = []
    
    if gpu_kernel is not None:
        if computational_speedup < 5:
            recommendations.append("Profile kernels to identify computational bottlenecks")
            recommendations.append("Check GPU occupancy and memory access patterns")
        
        if overhead_ratio > 0.5:
            recommendations.append("Reduce data transfers by batching operations")
            recommendations.append("Use CUDA streams to overlap compute and transfer")
            recommendations.append("Consider keeping intermediate data on GPU")
        
        if end_to_end_speedup < 2:
            recommendations.append("Increase workload size to amortize transfer costs")
            recommendations.append("Use pinned memory for faster transfers")
    
    if not recommendations:
        recommendations.append("✅ Performance is well optimized!")
        recommendations.append("Consider scaling to larger datasets")
    
    for i, rec in enumerate(recommendations, 1):
        print(f"│   {i}. {rec:<73}│")
    
    print(f"│                                                                              │")
    print("└" + "─" * 78 + "┘")
    print()

def main():
    if len(sys.argv) != 3:
        print("Usage: python3 speedup.py <cpu_output.txt> <gpu_output.txt>")
        print()
        print("Example:")
        print("  python3 speedup.py out/example3_cpu/output.txt out/example3_gpu/output.txt")
        sys.exit(1)
    
    cpu_file = sys.argv[1]
    gpu_file = sys.argv[2]
    
    print(f"\n📊 Analyzing performance data...")
    print(f"   CPU output: {cpu_file}")
    print(f"   GPU output: {gpu_file}")
    
    cpu_data = parse_timing_from_output(cpu_file, is_gpu=False)
    gpu_data = parse_timing_from_output(gpu_file, is_gpu=True)
    
    print_speedup_report(cpu_data, gpu_data)
    
    print("═" * 80)
    print()

if __name__ == "__main__":
    main()
