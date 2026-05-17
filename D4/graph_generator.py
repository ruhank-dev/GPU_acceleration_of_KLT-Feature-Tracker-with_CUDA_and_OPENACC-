#!/usr/bin/env python3
"""
Generate comprehensive performance graphs from CPU/GPU profiling data
"""

import os
import re
import sys
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
from pathlib import Path

# All examples
EXAMPLES = ['example1', 'example2', 'example3', 'example4', 'example5']

def parse_timing(filepath):
    """Extract timing information from output file"""
    try:
        with open(filepath, 'r') as f:
            content = f.read()
        
        # Look for timing patterns
        wall_match = re.search(r'(\d+\.\d+)\s+seconds\s+\(Wall\)', content)
        cpu_match = re.search(r'(\d+\.\d+)\s+seconds\s+\(CPU\)', content)
        mem_match = re.search(r'(\d+)\s+KB\s+\(Memory\)', content)
        
        return {
            'wall_time': float(wall_match.group(1)) if wall_match else None,
            'cpu_time': float(cpu_match.group(1)) if cpu_match else None,
            'memory': float(mem_match.group(1)) / 1024 if mem_match else None  # Convert to MB
        }
    except:
        return {'wall_time': None, 'cpu_time': None, 'memory': None}

def parse_nvprof_metrics(nvprof_dir):
    """Parse nvprof metric files"""
    metrics = {}
    
    # Parse trace file for kernel times
    trace_file = os.path.join(nvprof_dir, 'nvprof_trace.txt')
    if os.path.exists(trace_file):
        with open(trace_file, 'r') as f:
            content = f.read()
            # Extract kernel execution times
            kernel_pattern = r'(\d+\.\d+)%\s+(\d+\.\d+)(us|ms|s)\s+\d+\s+(\d+\.\d+)(us|ms|s)\s+(\d+\.\d+)(us|ms|s)\s+(\d+\.\d+)(us|ms|s)\s+([\w:]+)'
            for match in re.finditer(kernel_pattern, content):
                kernel_name = match.group(10)
                avg_time_val = float(match.group(4))
                avg_time_unit = match.group(5)
                
                # Convert to milliseconds
                if avg_time_unit == 'us':
                    avg_time_ms = avg_time_val / 1000
                elif avg_time_unit == 's':
                    avg_time_ms = avg_time_val * 1000
                else:
                    avg_time_ms = avg_time_val
                
                if kernel_name not in metrics:
                    metrics[kernel_name] = {}
                metrics[kernel_name]['avg_time_ms'] = avg_time_ms
    
    # Parse metrics file for efficiency
    metrics_file = os.path.join(nvprof_dir, 'nvprof_metrics.txt')
    if os.path.exists(metrics_file):
        with open(metrics_file, 'r') as f:
            content = f.read()
            # Extract occupancy and efficiency metrics
            for line in content.split('\n'):
                if 'achieved_occupancy' in line:
                    match = re.search(r'([\w:]+)\s+(\d+\.\d+)', line)
                    if match:
                        kernel = match.group(1)
                        if kernel in metrics:
                            metrics[kernel]['occupancy'] = float(match.group(2))
                elif 'sm_efficiency' in line:
                    match = re.search(r'([\w:]+)\s+(\d+\.\d+)%', line)
                    if match:
                        kernel = match.group(1)
                        if kernel in metrics:
                            metrics[kernel]['sm_efficiency'] = float(match.group(2))
    
    return metrics

def generate_single_example_graphs(example):
    """Generate graphs for a single example"""
    print(f"📊 Generating graphs for {example}...")
    
    # Directories
    cpu_dir = f'out/{example}_cpu'
    gpu_dir = f'out/{example}_gpu'
    nvprof_dir = f'out/{example}_nvprof_profile'
    graph_dir = f'out/{example}_graphs'
    
    os.makedirs(graph_dir, exist_ok=True)
    
    # Parse timing data
    cpu_data = parse_timing(os.path.join(cpu_dir, 'output.txt'))
    gpu_data = parse_timing(os.path.join(gpu_dir, 'output.txt'))
    
    # 1. CPU vs GPU Execution Time
    if cpu_data['wall_time'] and gpu_data['wall_time']:
        fig, ax = plt.subplots(figsize=(10, 6))
        bars = ax.bar(['CPU', 'GPU'], 
                      [cpu_data['wall_time'], gpu_data['wall_time']],
                      color=['#3498db', '#2ecc71'])
        ax.set_ylabel('Execution Time (seconds)', fontsize=12)
        ax.set_title(f'{example} - CPU vs GPU Execution Time', fontsize=14, fontweight='bold')
        ax.grid(axis='y', alpha=0.3)
        
        # Add value labels on bars
        for bar in bars:
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2., height,
                   f'{height:.3f}s',
                   ha='center', va='bottom', fontweight='bold')
        
        # Calculate and display speedup
        speedup = cpu_data['wall_time'] / gpu_data['wall_time']
        ax.text(0.5, 0.95, f'Speedup: {speedup:.2f}x', 
               transform=ax.transAxes, ha='center', va='top',
               bbox=dict(boxstyle='round', facecolor='yellow', alpha=0.5),
               fontsize=12, fontweight='bold')
        
        plt.tight_layout()
        plt.savefig(os.path.join(graph_dir, 'execution_time.png'), dpi=150)
        plt.savefig(os.path.join(graph_dir, 'execution_time.pdf'), dpi=150, bbox_inches='tight')
        plt.close()
        print(f"  ✓ Generated execution_time.png/pdf (Speedup: {speedup:.2f}x)")
    
    # 2. Memory Usage Comparison
    if cpu_data['memory'] and gpu_data['memory']:
        fig, ax = plt.subplots(figsize=(10, 6))
        bars = ax.bar(['CPU', 'GPU'], 
                      [cpu_data['memory'], gpu_data['memory']],
                      color=['#e74c3c', '#9b59b6'])
        ax.set_ylabel('Memory Usage (MB)', fontsize=12)
        ax.set_title(f'{example} - Memory Usage Comparison', fontsize=14, fontweight='bold')
        ax.grid(axis='y', alpha=0.3)
        
        for bar in bars:
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2., height,
                   f'{height:.1f} MB',
                   ha='center', va='bottom', fontweight='bold')
        
        plt.tight_layout()
        plt.savefig(os.path.join(graph_dir, 'memory_usage.png'), dpi=150)
        plt.savefig(os.path.join(graph_dir, 'memory_usage.pdf'), dpi=150, bbox_inches='tight')
        plt.close()
        print(f"  ✓ Generated memory_usage.png/pdf")
    
    # 3. GPU Kernel Performance (from nvprof)
    if os.path.exists(nvprof_dir):
        metrics = parse_nvprof_metrics(nvprof_dir)
        
        if metrics:
            # Kernel execution times
            kernel_names = list(metrics.keys())
            kernel_times = [metrics[k].get('avg_time_ms', 0) for k in kernel_names]
            
            if kernel_times and any(kernel_times):
                fig, ax = plt.subplots(figsize=(12, 6))
                bars = ax.barh(kernel_names, kernel_times, color='#1abc9c')
                ax.set_xlabel('Average Execution Time (ms)', fontsize=12)
                ax.set_title(f'{example} - GPU Kernel Performance', fontsize=14, fontweight='bold')
                ax.grid(axis='x', alpha=0.3)
                
                for i, bar in enumerate(bars):
                    width = bar.get_width()
                    if width > 0:
                        ax.text(width, bar.get_y() + bar.get_height()/2.,
                               f' {width:.3f} ms',
                               va='center', fontweight='bold')
                
                plt.tight_layout()
                plt.savefig(os.path.join(graph_dir, 'kernel_times.png'), dpi=150)
                plt.savefig(os.path.join(graph_dir, 'kernel_times.pdf'), dpi=150, bbox_inches='tight')
                plt.close()
                print(f"  ✓ Generated kernel_times.png/pdf")
            
            # GPU Utilization metrics
            occupancies = [metrics[k].get('occupancy', 0) for k in kernel_names]
            sm_effs = [metrics[k].get('sm_efficiency', 0) for k in kernel_names]
            
            if any(occupancies) or any(sm_effs):
                fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))
                
                # Occupancy
                if any(occupancies):
                    bars1 = ax1.barh(kernel_names, occupancies, color='#f39c12')
                    ax1.set_xlabel('Achieved Occupancy', fontsize=12)
                    ax1.set_title('GPU Occupancy', fontsize=12, fontweight='bold')
                    ax1.set_xlim(0, 1.0)
                    ax1.grid(axis='x', alpha=0.3)
                    
                    for i, bar in enumerate(bars1):
                        width = bar.get_width()
                        if width > 0:
                            ax1.text(width, bar.get_y() + bar.get_height()/2.,
                                   f' {width:.2f}',
                                   va='center', fontweight='bold')
                
                # SM Efficiency
                if any(sm_effs):
                    bars2 = ax2.barh(kernel_names, sm_effs, color='#e67e22')
                    ax2.set_xlabel('SM Efficiency (%)', fontsize=12)
                    ax2.set_title('Streaming Multiprocessor Efficiency', fontsize=12, fontweight='bold')
                    ax2.set_xlim(0, 100)
                    ax2.grid(axis='x', alpha=0.3)
                    
                    for i, bar in enumerate(bars2):
                        width = bar.get_width()
                        if width > 0:
                            ax2.text(width, bar.get_y() + bar.get_height()/2.,
                                   f' {width:.1f}%',
                                   va='center', fontweight='bold')
                
                plt.suptitle(f'{example} - GPU Utilization Metrics', fontsize=14, fontweight='bold')
                plt.tight_layout()
                plt.savefig(os.path.join(graph_dir, 'gpu_utilization.png'), dpi=150)
                plt.savefig(os.path.join(graph_dir, 'gpu_utilization.pdf'), dpi=150, bbox_inches='tight')
                plt.close()
                print(f"  ✓ Generated gpu_utilization.png/pdf")

def generate_comparison_graphs():
    """Generate comparison graphs across all examples"""
    print("📊 Generating comparison graphs across all examples...")
    
    graph_dir = 'out/all_examples_comparison'
    os.makedirs(graph_dir, exist_ok=True)
    
    # Collect data from all examples
    data = {}
    for example in EXAMPLES:
        cpu_file = f'out/{example}_cpu/output.txt'
        gpu_file = f'out/{example}_gpu/output.txt'
        
        if os.path.exists(cpu_file) and os.path.exists(gpu_file):
            cpu_data = parse_timing(cpu_file)
            gpu_data = parse_timing(gpu_file)
            data[example] = {
                'cpu': cpu_data,
                'gpu': gpu_data,
                'speedup': cpu_data['wall_time'] / gpu_data['wall_time'] if cpu_data['wall_time'] and gpu_data['wall_time'] else None
            }
    
    if not data:
        print("  ⚠️  No data found for comparison")
        return
    
    # 1. Execution Time Comparison
    fig, ax = plt.subplots(figsize=(12, 7))
    x = np.arange(len(data))
    width = 0.35
    
    cpu_times = [data[ex]['cpu']['wall_time'] for ex in data.keys()]
    gpu_times = [data[ex]['gpu']['wall_time'] for ex in data.keys()]
    
    bars1 = ax.bar(x - width/2, cpu_times, width, label='CPU', color='#3498db')
    bars2 = ax.bar(x + width/2, gpu_times, width, label='GPU', color='#2ecc71')
    
    ax.set_ylabel('Execution Time (seconds)', fontsize=12)
    ax.set_title('Execution Time Comparison Across All Examples', fontsize=14, fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels(data.keys(), rotation=45, ha='right')
    ax.legend(fontsize=11)
    ax.grid(axis='y', alpha=0.3)
    
    # Add value labels
    for bars in [bars1, bars2]:
        for bar in bars:
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2., height,
                   f'{height:.3f}',
                   ha='center', va='bottom', fontsize=9)
    
    plt.tight_layout()
    plt.savefig(os.path.join(graph_dir, 'all_execution_times.png'), dpi=150)
    plt.savefig(os.path.join(graph_dir, 'all_execution_times.pdf'), dpi=150, bbox_inches='tight')
    plt.close()
    print("  ✓ Generated all_execution_times.png/pdf")
    
    # 2. Speedup Comparison
    fig, ax = plt.subplots(figsize=(12, 7))
    speedups = [data[ex]['speedup'] for ex in data.keys()]
    colors = ['#2ecc71' if s > 1 else '#e74c3c' for s in speedups]
    
    bars = ax.bar(data.keys(), speedups, color=colors)
    ax.axhline(y=1, color='black', linestyle='--', linewidth=2, label='No speedup (1x)')
    ax.set_ylabel('Speedup (CPU time / GPU time)', fontsize=12)
    ax.set_title('GPU Speedup Across All Examples', fontsize=14, fontweight='bold')
    ax.legend(fontsize=11)
    ax.grid(axis='y', alpha=0.3)
    plt.xticks(rotation=45, ha='right')
    
    for bar in bars:
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., height,
               f'{height:.2f}x',
               ha='center', va='bottom', fontweight='bold', fontsize=10)
    
    plt.tight_layout()
    plt.savefig(os.path.join(graph_dir, 'speedup_comparison.png'), dpi=150)
    plt.savefig(os.path.join(graph_dir, 'speedup_comparison.pdf'), dpi=150, bbox_inches='tight')
    plt.close()
    print("  ✓ Generated speedup_comparison.png/pdf")
    
    # 3. Memory Usage Comparison
    cpu_mem = [data[ex]['cpu']['memory'] for ex in data.keys() if data[ex]['cpu']['memory']]
    gpu_mem = [data[ex]['gpu']['memory'] for ex in data.keys() if data[ex]['gpu']['memory']]
    
    if cpu_mem and gpu_mem:
        fig, ax = plt.subplots(figsize=(12, 7))
        x = np.arange(len(data))
        width = 0.35
        
        bars1 = ax.bar(x - width/2, cpu_mem, width, label='CPU', color='#e74c3c')
        bars2 = ax.bar(x + width/2, gpu_mem, width, label='GPU', color='#9b59b6')
        
        ax.set_ylabel('Memory Usage (MB)', fontsize=12)
        ax.set_title('Memory Usage Comparison Across All Examples', fontsize=14, fontweight='bold')
        ax.set_xticks(x)
        ax.set_xticklabels(data.keys(), rotation=45, ha='right')
        ax.legend(fontsize=11)
        ax.grid(axis='y', alpha=0.3)
        
        for bars in [bars1, bars2]:
            for bar in bars:
                height = bar.get_height()
                ax.text(bar.get_x() + bar.get_width()/2., height,
                       f'{height:.1f}',
                       ha='center', va='bottom', fontsize=9)
        
        plt.tight_layout()
        plt.savefig(os.path.join(graph_dir, 'memory_comparison.png'), dpi=150)
        plt.savefig(os.path.join(graph_dir, 'memory_comparison.pdf'), dpi=150, bbox_inches='tight')
        plt.close()
        print("  ✓ Generated memory_comparison.png/pdf")
    
    # 4. Performance Summary Table
    fig, ax = plt.subplots(figsize=(14, 8))
    ax.axis('tight')
    ax.axis('off')
    
    table_data = []
    headers = ['Example', 'CPU Time (s)', 'GPU Time (s)', 'Speedup', 'CPU Mem (MB)', 'GPU Mem (MB)']
    
    for ex in data.keys():
        row = [
            ex,
            f"{data[ex]['cpu']['wall_time']:.3f}" if data[ex]['cpu']['wall_time'] else 'N/A',
            f"{data[ex]['gpu']['wall_time']:.3f}" if data[ex]['gpu']['wall_time'] else 'N/A',
            f"{data[ex]['speedup']:.2f}x" if data[ex]['speedup'] else 'N/A',
            f"{data[ex]['cpu']['memory']:.1f}" if data[ex]['cpu']['memory'] else 'N/A',
            f"{data[ex]['gpu']['memory']:.1f}" if data[ex]['gpu']['memory'] else 'N/A'
        ]
        table_data.append(row)
    
    table = ax.table(cellText=table_data, colLabels=headers, 
                    cellLoc='center', loc='center',
                    colColours=['#f0f0f0']*6)
    table.auto_set_font_size(False)
    table.set_fontsize(10)
    table.scale(1, 2)
    
    # Style header
    for i in range(len(headers)):
        table[(0, i)].set_facecolor('#3498db')
        table[(0, i)].set_text_props(weight='bold', color='white')
    
    # Color speedup column
    for i, ex in enumerate(data.keys(), start=1):
        if data[ex]['speedup']:
            color = '#d5f4e6' if data[ex]['speedup'] > 1 else '#fadbd8'
            table[(i, 3)].set_facecolor(color)
    
    plt.title('Performance Summary - All Examples', fontsize=16, fontweight='bold', pad=20)
    plt.savefig(os.path.join(graph_dir, 'summary_table.png'), dpi=150, bbox_inches='tight')
    plt.savefig(os.path.join(graph_dir, 'summary_table.pdf'), dpi=150, bbox_inches='tight')
    plt.close()
    print("  ✓ Generated summary_table.png/pdf")
    
    print(f"\n✅ All comparison graphs saved to: {graph_dir}/")

def main():
    if len(sys.argv) > 1:
        # Generate graphs for specific example
        example = sys.argv[1]
        generate_single_example_graphs(example)
    else:
        # Generate graphs for all examples
        for example in EXAMPLES:
            if os.path.exists(f'out/{example}_cpu') and os.path.exists(f'out/{example}_gpu'):
                generate_single_example_graphs(example)
        
        # Generate comparison graphs
        generate_comparison_graphs()

if __name__ == '__main__':
    main()