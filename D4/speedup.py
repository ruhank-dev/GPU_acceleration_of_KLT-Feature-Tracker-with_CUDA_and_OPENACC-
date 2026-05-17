#!/usr/bin/env python3
"""
Accurate Speedup Calculator for KLT GPU Acceleration
Handles comma-separated numbers from Nsight Systems profiler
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


def parse_nsight_report(nsys_dir):
    """Parse Nsight Systems profiler output for accurate timing"""
    nsys_stdout = Path(nsys_dir) / "nsys_stdout.txt"
    
    if not nsys_stdout.exists():
        print(f"⚠️  Nsight output not found: {nsys_stdout}")
        return None
    
    try:
        with open(nsys_stdout, 'r') as f:
            content = f.read()
        
        print(f"🔍 Parsing Nsight Systems profiler output...")
        
        # Extract GPU kernel execution time
        # Format: "Time (%)  Total Time (ns)  Instances..."
        #         "38.3      2,481,372        53       ..."
        
        kernel_section = re.search(
            r'\[6/8\] Executing \'cuda_gpu_kern_sum\' stats report.*?'
            r'Time \(%\)\s+Total Time \(ns\).*?\n'
            r'\s*-+.*?\n'
            r'((?:.*?\n)+?)(?:\n\[|$)',
            content, re.DOTALL
        )
        
        total_kernel_ns = 0
        kernel_count = 0
        
        if kernel_section:
            # Extract all kernel times (handle commas in numbers)
            # Pattern: whitespace, percentage, whitespace, number-with-commas
            kernel_lines = kernel_section.group(1).strip().split('\n')
            for line in kernel_lines:
                # Match: "  38.3        2,481,372         53  ..."
                match = re.match(r'\s*[\d.]+\s+([\d,]+)\s+\d+', line)
                if match:
                    time_str = match.group(1).replace(',', '')  # Remove commas
                    total_kernel_ns += int(time_str)
                    kernel_count += 1
            
            print(f"   ✓ Found {kernel_count} kernel types")
            print(f"   ✓ Total kernel time: {total_kernel_ns:,} ns ({total_kernel_ns/1e9:.4f}s)")
        else:
            print("   ⚠️  Could not find cuda_gpu_kern_sum section")
        
        # Extract memory transfer times
        mem_section = re.search(
            r'\[7/8\] Executing \'cuda_gpu_mem_time_sum\' stats report.*?'
            r'Time \(%\)\s+Total Time \(ns\).*?\n'
            r'\s*-+.*?\n'
            r'((?:.*?\n)+?)(?:\n\[|$)',
            content, re.DOTALL
        )
        
        h2d_ns = 0
        d2h_ns = 0
        
        if mem_section:
            lines = mem_section.group(1).strip().split('\n')
            for line in lines:
                if 'Device-to-Host' in line:
                    # Match: "  58.6       32,603,716     68  ..."
                    match = re.match(r'\s*[\d.]+\s+([\d,]+)', line)
                    if match:
                        d2h_ns = int(match.group(1).replace(',', ''))
                        print(f"   ✓ Device→Host: {d2h_ns:,} ns ({d2h_ns/1e9:.4f}s)")
                
                elif 'Host-to-Device' in line:
                    match = re.match(r'\s*[\d.]+\s+([\d,]+)', line)
                    if match:
                        h2d_ns = int(match.group(1).replace(',', ''))
                        print(f"   ✓ Host→Device: {h2d_ns:,} ns ({h2d_ns/1e9:.4f}s)")
        else:
            print("   ⚠️  Could not find cuda_gpu_mem_time_sum section")
        
        if total_kernel_ns == 0 and h2d_ns == 0 and d2h_ns == 0:
            print("   ❌ No timing data found in profiler output")
            return None
        
        total_time_ns = total_kernel_ns + h2d_ns + d2h_ns
        print(f"   ✓ Total GPU time: {total_time_ns:,} ns ({total_time_ns/1e9:.4f}s)")
        
        return {
            'kernel_time': total_kernel_ns / 1e9,
            'h2d_time': h2d_ns / 1e9,
            'd2h_time': d2h_ns / 1e9,
            'transfer_time': (h2d_ns + d2h_ns) / 1e9,
            'total_time': total_time_ns / 1e9
        }
    
    except Exception as e:
        print(f"❌ Error parsing Nsight data: {e}")
        import traceback
        traceback.print_exc()
    
    return None

def print_speedup_report(cpu_data, gpu_data, nsight_data=None):
    """Print comprehensive speedup report"""
    
    if not cpu_data or not gpu_data:
        print("❌ Error: Could not extract timing data from one or both files")
        return
    
    cpu_time = cpu_data['wall_time']
    gpu_wall = gpu_data['wall_time']
    gpu_kernel = gpu_data.get('kernel_time')
    
    # Use Nsight data if available for more accuracy
    if nsight_data:
        print()
        gpu_kernel = nsight_data['kernel_time']
        gpu_transfer = nsight_data['transfer_time']
        gpu_total = nsight_data['total_time']
    else:
        gpu_transfer = gpu_wall - gpu_kernel if gpu_kernel else 0
        gpu_total = gpu_wall
    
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
    
    if nsight_data and gpu_data.get('cpu_io_time'):
        cpu_io_time = gpu_data['cpu_io_time']
        
        print("┌" + "─" * 78 + "┐")
        print("│ 🔍 TIME BREAKDOWN (Where did 2.89s go?)                                     │")
        print("├" + "─" * 78 + "┤")
        print(f"│                                                                              │")
        print(f"│   Pure GPU Work:               {gpu_total:8.4f}s  ({100*gpu_total/gpu_wall:5.1f}%)                      │")
        print(f"│     ├─ Kernels:                {gpu_kernel:8.4f}s                                      │")
        print(f"│     └─ Transfers:              {gpu_transfer:8.4f}s                                      │")
        print(f"│                                                                              │")
        print(f"│   CPU + I/O Overhead:          {cpu_io_time:8.4f}s  ({100*cpu_io_time/gpu_wall:5.1f}%)                      │")
        print(f"│     (File I/O, format conversion, CPU post-processing)                        │")
        print(f"│                                                                              │")
        print(f"│   Total Wall Time:             {gpu_wall:8.4f}s  (100.0%)                      │")
        print(f"│                                                                              │")
        print("└" + "─" * 78 + "┘")
        print()
        
    if nsight_data:
        print(f"│   GPU Profiler Breakdown:                                                    │")
        print(f"│     ├─ Kernel Execution:       {gpu_kernel:8.4f} seconds                           │")
        print(f"│     ├─ Host→Device Transfer:   {nsight_data['h2d_time']:8.4f} seconds                           │")
        print(f"│     ├─ Device→Host Transfer:   {nsight_data['d2h_time']:8.4f} seconds                           │")
        print(f"│     └─ Total GPU Time:         {gpu_total:8.4f} seconds                           │")
        print(f"│                                                                              │")
        print(f"│   Wall Clock GPU Time:         {gpu_wall:8.4f} seconds                           │")
    else:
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
        
        if computational_speedup >= 50:
            print("│   ✅ OUTSTANDING: Exceptional GPU acceleration!" + " " * 29 + "│")
        elif computational_speedup >= 20:
            print("│   ✅ EXCELLENT: Outstanding GPU acceleration!" + " " * 32 + "│")
        elif computational_speedup >= 10:
            print("│   ✅ VERY GOOD: Strong computational advantage" + " " * 29 + "│")
        elif computational_speedup >= 5:
            print("│   ✅ GOOD: Solid performance improvement" + " " * 35 + "│")
        elif computational_speedup >= 2:
            print("│   ⚠️  MODERATE: Some optimization opportunities remain" + " " * 22 + "│")
        else:
            print("│   ⚠️  NEEDS WORK: Check for bottlenecks" + " " * 35 + "│")
        
        print(f"│                                                                              │")
        print(f"│   This measures: Pure computational speedup (GPU cores vs CPU cores)        │")
        print(f"│                                                                              │")
        print("└" + "─" * 78 + "┘")
        print()
    
    # === SPEEDUP TYPE 2: End-to-End ===
    # Use profiler total if available, otherwise wall time
    effective_gpu_time = gpu_total if nsight_data else gpu_wall
    end_to_end_speedup = cpu_time / effective_gpu_time
    
    print("┌" + "─" * 78 + "┐")
    print("│ 🏁 SPEEDUP #2: END-TO-END (Including All Overhead)" + " " * 25 + "│")
    print("├" + "─" * 78 + "┤")
    print(f"│                                                                              │")
    print(f"│   CPU Total Time:              {cpu_time:8.4f} seconds                           │")
    print(f"│   GPU Total Time:              {effective_gpu_time:8.4f} seconds                           │")
    print(f"│                                                                              │")
    print(f"│   📊 END-TO-END SPEEDUP:        {end_to_end_speedup:8.2f}x" + " " * 37 + "│")
    print(f"│                                                                              │")
    
    if end_to_end_speedup >= 10:
        print("│   ✅ EXCELLENT: Great overall performance!" + " " * 33 + "│")
    elif end_to_end_speedup >= 5:
        print("│   ✅ GOOD: Strong end-to-end improvement" + " " * 34 + "│")
    elif end_to_end_speedup >= 2:
        print("│   ⚠️  MODERATE: Transfer overhead may limit performance" + " " * 21 + "│")
    elif end_to_end_speedup >= 1:
        print("│   ⚠️  LIMITED: High overhead, optimization needed" + " " * 27 + "│")
    else:
        print("│   ❌ SLOWER: GPU is slower than CPU (investigate!)" + " " * 26 + "│")
    
    print(f"│                                                                              │")
    print(f"│   This measures: Real-world speedup including transfers and overhead        │")
    print(f"│                                                                              │")
    print("└" + "─" * 78 + "┘")
    print()
    
    # === OVERHEAD ANALYSIS ===
    if gpu_kernel is not None and gpu_kernel > 0:
        overhead_ratio = gpu_transfer / gpu_kernel if gpu_kernel > 0 else 0
        transfer_pct = 100.0 * gpu_transfer / effective_gpu_time if effective_gpu_time > 0 else 0
        compute_pct = 100.0 * gpu_kernel / effective_gpu_time if effective_gpu_time > 0 else 0
        
        print("┌" + "─" * 78 + "┐")
        print("│ 📈 OVERHEAD ANALYSIS" + " " * 57 + "│")
        print("├" + "─" * 78 + "┤")
        print(f"│                                                                              │")
        print(f"│   Kernel Time:                 {gpu_kernel:8.4f}s ({compute_pct:5.1f}% of GPU time)" + " " * 20 + "│")
        print(f"│   Transfer Overhead:           {gpu_transfer:8.4f}s ({transfer_pct:5.1f}% of GPU time)" + " " * 20 + "│")
        print(f"│   Overhead Ratio:              {overhead_ratio:8.2f}x (transfer/compute)" + " " * 20 + "│")
        print(f"│                                                                              │")
        
        if overhead_ratio > 5.0:
            print("│   ❌ CRITICAL: Transfers dominate! Needs optimization" + " " * 24 + "│")
            print("│   💡 Suggestions: Batch operations, use pinned memory, keep data on GPU   │")
        elif overhead_ratio > 2.0:
            print("│   ⚠️  HIGH: Transfers cost more than computation!" + " " * 27 + "│")
            print("│   💡 Consider: Using CUDA streams, reducing transfer frequency" + " " * 13 + "│")
        elif overhead_ratio > 0.5:
            print("│   ⚠️  MODERATE: Transfer overhead is significant" + " " * 28 + "│")
            print("│   💡 Consider: Overlapping compute and transfer with streams" + " " * 16 + "│")
        elif overhead_ratio > 0.2:
            print("│   ✅ ACCEPTABLE: Overhead is reasonable" + " " * 37 + "│")
        else:
            print("│   ✅ EXCELLENT: Very low transfer overhead" + " " * 34 + "│")
        
        print(f"│                                                                              │")
        
        # Efficiency metric
        efficiency = (end_to_end_speedup / computational_speedup * 100) if computational_speedup > 0 else 0
        print(f"│   GPU Efficiency:              {efficiency:5.1f}% (speedup actually realized)" + " " * 17 + "│")
        print(f"│                                                                              │")
        print("└" + "─" * 78 + "┘")
        print()
    
    # === SUMMARY ===
    print("┌" + "─" * 78 + "┐")
    print("│ 📋 FINAL SUMMARY" + " " * 61 + "│")
    print("├" + "─" * 78 + "┤")
    print(f"│                                                                              │")
    
    if gpu_kernel is not None:
        print(f"│   Computational Speedup:       {computational_speedup:8.2f}x (GPU cores vs CPU cores)" + " " * 20 + "│")
    print(f"│   End-to-End Speedup:          {end_to_end_speedup:8.2f}x (including all overhead)" + " " * 19 + "│")
    
    if gpu_kernel is not None and gpu_kernel > 0 and computational_speedup > 0:
        speedup_loss = ((computational_speedup - end_to_end_speedup) / computational_speedup * 100)
        print(f"│   Speedup Lost to Overhead:    {speedup_loss:5.1f}%" + " " * 44 + "│")
    
    print(f"│                                                                              │")
    print("└" + "─" * 78 + "┘")
    print()

def main():
    if len(sys.argv) < 3:
        print("Usage: python3 speedup.py <cpu_output.txt> <gpu_output.txt> [nsys_dir]")
        print()
        print("Examples:")
        print("  python3 speedup.py out/example3_cpu/output.txt out/example3_gpu/output.txt")
        print("  python3 speedup.py out/example3_cpu/output.txt out/example3_gpu/output.txt out/example3_nsys_profile")
        sys.exit(1)
    
    cpu_file = sys.argv[1]
    gpu_file = sys.argv[2]
    nsys_dir = sys.argv[3] if len(sys.argv) > 3 else None
    
    print(f"\n📊 Analyzing performance data...")
    print(f"   CPU output: {cpu_file}")
    print(f"   GPU output: {gpu_file}")
    if nsys_dir:
        print(f"   Nsight dir: {nsys_dir}")
    
    cpu_data = parse_timing_from_output(cpu_file, is_gpu=False)
    gpu_data = parse_timing_from_output(gpu_file, is_gpu=True)
    nsight_data = parse_nsight_report(nsys_dir) if nsys_dir else None
    
    print_speedup_report(cpu_data, gpu_data, nsight_data)
    
    print("═" * 80)
    print()

if __name__ == "__main__":
    main()
