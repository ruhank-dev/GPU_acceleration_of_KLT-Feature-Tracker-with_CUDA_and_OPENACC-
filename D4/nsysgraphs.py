#!/usr/bin/env python3
"""
Generate performance comparison graphs from profiling data
"""

import matplotlib.pyplot as plt
import numpy as np
import os
import re
from pathlib import Path

# Set style for better-looking graphs
plt.style.use('seaborn-v0_8-darkgrid')
plt.rcParams['figure.figsize'] = (12, 8)
plt.rcParams['font.size'] = 10

def parse_timing(filepath):
    """Extract timing information from output.txt files"""
    try:
        with open(filepath, 'r') as f:
            content = f.read()
            # Look for timing patterns
            wall_match = re.search(r'TIME:\s+([\d.]+)\s+seconds\s+\(Wall\)', content)
            if wall_match:
                return float(wall_match.group(1))
    except FileNotFoundError:
        return None
    return None

def parse_kernel_stats(filepath):
    """Parse kernel execution statistics from nsys reports"""
    kernels = {}
    try:
        with open(filepath, 'r') as f:
            lines = f.readlines()
            # Skip header lines
            data_start = False
            for line in lines:
                if 'Time (%)' in line or 'Total Time' in line:
                    data_start = True
                    continue
                if data_start and line.strip():
                    # Parse kernel data
                    parts = line.split()
                    if len(parts) >= 3:
                        try:
                            time_val = float(parts[1].replace(',', ''))
                            kernel_name = ' '.join(parts[3:])
                            kernels[kernel_name] = time_val
                        except ValueError:
                            continue
    except FileNotFoundError:
        pass
    return kernels

def parse_memory_stats(filepath):
    """Parse memory transfer statistics"""
    memory = {'HtoD': 0, 'DtoH': 0, 'DtoD': 0}
    try:
        with open(filepath, 'r') as f:
            content = f.read()
            # Look for memory operation summaries
            htod = re.findall(r'HtoD.*?([\d.]+)\s+[mk]?s', content, re.IGNORECASE)
            dtoh = re.findall(r'DtoH.*?([\d.]+)\s+[mk]?s', content, re.IGNORECASE)
            
            if htod:
                memory['HtoD'] = sum(float(x) for x in htod)
            if dtoh:
                memory['DtoH'] = sum(float(x) for x in dtoh)
    except FileNotFoundError:
        pass
    return memory

def generate_timing_comparison():
    """Generate CPU vs GPU timing comparison bar chart"""
    examples = ['example1', 'example2', 'example3', 'example4', 'example5']
    cpu_times = []
    gpu_times = []
    speedups = []
    
    print("📊 Collecting timing data...")
    for ex in examples:
        cpu_time = parse_timing(f'out/{ex}_cpu/output.txt')
        gpu_time = parse_timing(f'out/{ex}_gpu/output.txt')
        
        if cpu_time and gpu_time:
            cpu_times.append(cpu_time)
            gpu_times.append(gpu_time)
            speedups.append(cpu_time / gpu_time)
            print(f"  {ex}: CPU={cpu_time:.3f}s, GPU={gpu_time:.3f}s, Speedup={cpu_time/gpu_time:.2f}x")
        else:
            cpu_times.append(0)
            gpu_times.append(0)
            speedups.append(0)
            print(f"  {ex}: No timing data found")
    
    # Create figure with subplots
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 10))
    
    # Plot 1: CPU vs GPU execution time
    x = np.arange(len(examples))
    width = 0.35
    
    bars1 = ax1.bar(x - width/2, cpu_times, width, label='CPU', color='#e74c3c', alpha=0.8)
    bars2 = ax1.bar(x + width/2, gpu_times, width, label='GPU', color='#3498db', alpha=0.8)
    
    ax1.set_ylabel('Execution Time (seconds)', fontsize=12, fontweight='bold')
    ax1.set_title('CPU vs GPU Execution Time Comparison', fontsize=14, fontweight='bold')
    ax1.set_xticks(x)
    ax1.set_xticklabels(examples)
    ax1.legend(fontsize=11)
    ax1.grid(axis='y', alpha=0.3)
    
    # Add value labels on bars
    for bars in [bars1, bars2]:
        for bar in bars:
            height = bar.get_height()
            if height > 0:
                ax1.text(bar.get_x() + bar.get_width()/2., height,
                        f'{height:.3f}s',
                        ha='center', va='bottom', fontsize=9)
    
    # Plot 2: Speedup
    bars3 = ax2.bar(x, speedups, color='#2ecc71', alpha=0.8)
    ax2.set_ylabel('Speedup Factor', fontsize=12, fontweight='bold')
    ax2.set_xlabel('Examples', fontsize=12, fontweight='bold')
    ax2.set_title('GPU Speedup over CPU', fontsize=14, fontweight='bold')
    ax2.set_xticks(x)
    ax2.set_xticklabels(examples)
    ax2.axhline(y=1.0, color='r', linestyle='--', alpha=0.5, label='No speedup')
    ax2.legend(fontsize=11)
    ax2.grid(axis='y', alpha=0.3)
    
    # Add value labels
    for bar in bars3:
        height = bar.get_height()
        if height > 0:
            ax2.text(bar.get_x() + bar.get_width()/2., height,
                    f'{height:.2f}x',
                    ha='center', va='bottom', fontsize=10, fontweight='bold')
    
    plt.tight_layout()
    output_file = 'performance_comparison.png'
    plt.savefig(output_file, dpi=300, bbox_inches='tight')
    print(f"\n✅ Saved: {output_file}")
    plt.close()

def generate_kernel_breakdown(example='example1'):
    """Generate kernel execution time breakdown pie chart"""
    kernel_file = f'out/{example}_gpu/{example}_kernel_sum.txt'
    kernels = parse_kernel_stats(kernel_file)
    
    if not kernels:
        print(f"⚠️  No kernel data found for {example}")
        return
    
    # Sort by time and take top kernels
    sorted_kernels = sorted(kernels.items(), key=lambda x: x[1], reverse=True)[:10]
    
    if not sorted_kernels:
        return
    
    labels = [k[0][:40] + '...' if len(k[0]) > 40 else k[0] for k in sorted_kernels]
    sizes = [k[1] for k in sorted_kernels]
    
    # Create pie chart
    fig, ax = plt.subplots(figsize=(12, 8))
    colors = plt.cm.Set3(np.linspace(0, 1, len(labels)))
    
    wedges, texts, autotexts = ax.pie(sizes, labels=labels, autopct='%1.1f%%',
                                        colors=colors, startangle=90)
    
    # Improve text readability
    for text in texts:
        text.set_fontsize(9)
    for autotext in autotexts:
        autotext.set_color('white')
        autotext.set_fontweight('bold')
        autotext.set_fontsize(9)
    
    ax.set_title(f'{example} - GPU Kernel Execution Time Breakdown', 
                 fontsize=14, fontweight='bold', pad=20)
    
    plt.tight_layout()
    output_file = f'{example}_kernel_breakdown.png'
    plt.savefig(output_file, dpi=300, bbox_inches='tight')
    print(f"✅ Saved: {output_file}")
    plt.close()

def generate_memory_overview():
    """Generate memory transfer overview for all examples"""
    examples = ['example1', 'example2', 'example3', 'example4', 'example5']
    htod_times = []
    dtoh_times = []
    
    print("\n📊 Collecting memory transfer data...")
    for ex in examples:
        mem_file = f'out/{ex}_gpu/{ex}_memory.txt'
        mem_stats = parse_memory_stats(mem_file)
        htod_times.append(mem_stats['HtoD'])
        dtoh_times.append(mem_stats['DtoH'])
        print(f"  {ex}: HtoD={mem_stats['HtoD']:.3f}, DtoH={mem_stats['DtoH']:.3f}")
    
    if not any(htod_times) and not any(dtoh_times):
        print("⚠️  No memory transfer data found")
        return
    
    # Create stacked bar chart
    fig, ax = plt.subplots(figsize=(12, 6))
    x = np.arange(len(examples))
    width = 0.6
    
    p1 = ax.bar(x, htod_times, width, label='Host to Device', color='#e67e22', alpha=0.8)
    p2 = ax.bar(x, dtoh_times, width, bottom=htod_times, label='Device to Host', 
                color='#9b59b6', alpha=0.8)
    
    ax.set_ylabel('Transfer Time (ms)', fontsize=12, fontweight='bold')
    ax.set_xlabel('Examples', fontsize=12, fontweight='bold')
    ax.set_title('GPU Memory Transfer Times', fontsize=14, fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels(examples)
    ax.legend(fontsize=11)
    ax.grid(axis='y', alpha=0.3)
    
    plt.tight_layout()
    output_file = 'memory_transfers.png'
    plt.savefig(output_file, dpi=300, bbox_inches='tight')
    print(f"✅ Saved: {output_file}")
    plt.close()

def main():
    """Main function to generate all graphs"""
    print("🎨 Generating Performance Graphs")
    print("=" * 50)
    
    # Check if output directories exist
    if not os.path.exists('out'):
        print("❌ No 'out' directory found!")
        print("Run profiling first: make profile_all")
        return
    
    # Generate graphs
    try:
        generate_timing_comparison()
        generate_memory_overview()
        
        # Generate kernel breakdown for each example
        print("\n📊 Generating kernel breakdowns...")
        for ex in ['example1', 'example2', 'example3', 'example4', 'example5']:
            if os.path.exists(f'out/{ex}_gpu/{ex}_kernel_sum.txt'):
                generate_kernel_breakdown(ex)
        
        print("\n" + "=" * 50)
        print("✅ All graphs generated successfully!")
        print("\nGenerated files:")
        print("  📈 performance_comparison.png")
        print("  📊 memory_transfers.png")
        for ex in ['example1', 'example2', 'example3', 'example4', 'example5']:
            if os.path.exists(f'{ex}_kernel_breakdown.png'):
                print(f"  🥧 {ex}_kernel_breakdown.png")
        
    except Exception as e:
        print(f"\n❌ Error generating graphs: {e}")
        import traceback
        traceback.print_exc()

if __name__ == '__main__':
    main()
