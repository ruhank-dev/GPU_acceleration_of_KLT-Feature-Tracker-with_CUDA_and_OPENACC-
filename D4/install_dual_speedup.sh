#!/bin/bash
# Installation script for dual speedup calculator

echo "╔════════════════════════════════════════════════════════════╗"
echo "║     Installing Dual Speedup Calculator                    ║"
echo "╚════════════════════════════════════════════════════════════╝"
echo ""

# Backup existing speedup.py if it exists
if [ -f "speedup.py" ]; then
    echo "📦 Backing up existing speedup.py to speedup.py.backup"
    cp speedup.py speedup.py.backup
fi

# Create the new speedup.py
echo "✍️  Creating new speedup.py..."

cat > speedup.py << 'SPEEDUP_EOF'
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
        with open(filepath, 'r') as f:
            content = f.read()
        
        # Extract wall time from /usr/bin/time command
        if is_gpu:
            match = re.search(r'GPU_TIME:\s+([\d.]+)\s+seconds', content)
        else:
            match = re.search(r'CPU_TIME:\s+([\d.]+)\s+seconds', content)
        
        if not match:
            return None
        
        wall_time = float(match.group(1))
        
        if is_gpu:
            # Extract GPU kernel time from unified stats - try multiple formats
            kernel_time = None
            
            # Format 1: "GPU Kernel Execution:      0.0635s  ( 98.9%)"
            kernel_match = re.search(r'GPU Kernel Execution:\s+([\d.]+)s', content)
            if kernel_match:
                kernel_time = float(kernel_match.group(1))
            
            # Format 2: "GPU KERNEL EXECUTION TIME:   0.0635s"
            if not kernel_time:
                kernel_match = re.search(r'GPU KERNEL EXECUTION TIME:\s+([\d.]+)s', content)
                if kernel_match:
                    kernel_time = float(kernel_match.group(1))
            
            # Format 3: Look in the "Total Kernel Time:" line
            if not kernel_time:
                kernel_match = re.search(r'Total Kernel Time:\s+([\d.]+)s', content)
                if kernel_match:
                    kernel_time = float(kernel_match.group(1))
            
            # Format 4: Calculate from operation breakdown if available
            if not kernel_time:
                # Try to sum up individual kernel times
                conv_match = re.search(r'Convolution Operations:\s+([\d.]+)s', content)
                pyr_match = re.search(r'Pyramid Operations:\s+([\d.]+)s', content)
                feat_match = re.search(r'Feature Operations:\s+([\d.]+)s', content)
                
                if conv_match and pyr_match and feat_match:
                    kernel_time = (float(conv_match.group(1)) + 
                                 float(pyr_match.group(1)) + 
                                 float(feat_match.group(1)))
            
            # Extract transfer times
            h2d_match = re.search(r'Host→Device Transfer:\s+([\d.]+)s', content)
            d2h_match = re.search(r'Device→Host Transfer:\s+([\d.]+)s', content)
            
            h2d_time = float(h2d_match.group(1)) if h2d_match else 0.0
            d2h_time = float(d2h_match.group(1)) if d2h_match else 0.0
            
            return {
                'wall_time': wall_time,
                'kernel_time': kernel_time,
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
        efficiency = (end_to_end_speedup / computational_speedup) * 100 if computational_speedup > 0 else 0
        print(f"│   GPU Efficiency:              {efficiency:5.1f}% (realized vs potential)" + " " * 18 + "│")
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
SPEEDUP_EOF

chmod +x speedup.py

echo "✅ speedup.py created successfully"
echo ""
echo "🧪 Testing the new calculator..."
echo ""

# Try to find existing output files
CPU_OUT=$(find out -name "output.txt" -path "*/example*_cpu/*" | head -1)
GPU_OUT=$(find out -name "output.txt" -path "*/example*_gpu/*" | head -1)

if [ -n "$CPU_OUT" ] && [ -n "$GPU_OUT" ]; then
    echo "   Found: $CPU_OUT"
    echo "   Found: $GPU_OUT"
    echo ""
    python3 speedup.py "$CPU_OUT" "$GPU_OUT"
else
    echo "⚠️  No existing output files found to test with"
    echo ""
    echo "To test, run:"
    echo "  make EXAMPLE=example3 compare"
fi

echo ""
echo "╔════════════════════════════════════════════════════════════╗"
echo "║                  Installation Complete!                   ║"
echo "╚════════════════════════════════════════════════════════════╝"
echo ""
echo "Usage:"
echo "  make EXAMPLE=example3 compare       # Full comparison"
echo "  make EXAMPLE=example3 compare_fast  # Quick comparison"
echo ""
