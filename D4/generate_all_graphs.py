#!/usr/bin/env python3
"""
Generate PDF performance graphs from output.txt files in CPU/GPU folders
Usage: python3 generate_all_graphs.py
"""

import os
import re
import sys

try:
    import matplotlib.pyplot as plt
    import matplotlib.patches as mpatches
    from matplotlib.backends.backend_pdf import PdfPages
    import numpy as np
except ImportError as e:
    print(f"❌ Missing required library: {e}")
    print("   Install with: pip3 install matplotlib numpy")
    sys.exit(1)

# All examples to process
EXAMPLES = ['example1', 'example2', 'example3', 'example4', 'example5']

def parse_output_file(filepath):
    """Extract timing and GPU metrics from output.txt"""
    data = {
        'wall_time': None,
        'cpu_time': None,
        'memory_kb': None,
        'gpu_stats': {}
    }
    
    try:
        with open(filepath, 'r') as f:
            content = f.read()
        
        # Parse timing line: CPU_TIME: 0.05 seconds (Wall) | 0.04 seconds (CPU) | 5688 KB (Memory)
        time_match = re.search(r'(CPU|GPU)_TIME:\s*(\d+\.?\d*)\s*seconds\s*\(Wall\)\s*\|\s*(\d+\.?\d*)\s*seconds\s*\(CPU\)\s*\|\s*(\d+)\s*KB\s*\(Memory\)', content)
        
        if time_match:
            data['wall_time'] = float(time_match.group(2))
            data['cpu_time'] = float(time_match.group(3))
            data['memory_kb'] = int(time_match.group(4))
        
        # Parse GPU breakdown (if exists)
        if 'GPU PERFORMANCE BREAKDOWN' in content:
            # Extract GPU operation counts
            v_conv = re.search(r'Vertical Convolutions:\s*(\d+)', content)
            h_conv = re.search(r'Horizontal Convolutions:\s*(\d+)', content)
            
            if v_conv:
                data['gpu_stats']['vertical_conv'] = int(v_conv.group(1))
            if h_conv:
                data['gpu_stats']['horizontal_conv'] = int(h_conv.group(1))
            
            # Extract timing breakdown
            h2d = re.search(r'Host->Device Transfer:\s*(\d+\.?\d*)\s*s', content)
            kernel = re.search(r'GPU Kernel Execution:\s*(\d+\.?\d*)\s*s', content)
            d2h = re.search(r'Device->Host Transfer:\s*(\d+\.?\d*)\s*s', content)
            total_gpu = re.search(r'Total GPU Time:\s*(\d+\.?\d*)\s*s', content)
            
            if h2d:
                data['gpu_stats']['h2d_time'] = float(h2d.group(1))
            if kernel:
                data['gpu_stats']['kernel_time'] = float(kernel.group(1))
            if d2h:
                data['gpu_stats']['d2h_time'] = float(d2h.group(1))
            if total_gpu:
                data['gpu_stats']['total_gpu_time'] = float(total_gpu.group(1))
                
    except Exception as e:
        print(f"  ⚠️  Error parsing {filepath}: {e}")
    
    return data

def collect_all_data():
    """Collect data from all examples"""
    all_data = {}
    
    for example in EXAMPLES:
        cpu_file = f'out/{example}_cpu/output.txt'
        gpu_file = f'out/{example}_gpu/output.txt'
        
        if os.path.exists(cpu_file) and os.path.exists(gpu_file):
            cpu_data = parse_output_file(cpu_file)
            gpu_data = parse_output_file(gpu_file)
            
            if cpu_data['wall_time'] and gpu_data['wall_time']:
                all_data[example] = {
                    'cpu': cpu_data,
                    'gpu': gpu_data,
                    'speedup': cpu_data['wall_time'] / gpu_data['wall_time']
                }
                print(f"  ✓ Loaded data for {example}")
            else:
                print(f"  ⚠️  Missing timing data for {example}")
        else:
            print(f"  ⚠️  Output files not found for {example}")
    
    return all_data

def create_comprehensive_pdf(data, output_file='performance_analysis.pdf'):
    """Create a comprehensive PDF with all performance graphs"""
    
    print(f"\n📊 Creating comprehensive PDF report...")
    
    with PdfPages(output_file) as pdf:
        
        # Page 1: Execution Time Comparison
        fig, ax = plt.subplots(figsize=(12, 7))
        examples = list(data.keys())
        x = np.arange(len(examples))
        width = 0.35
        
        cpu_times = [data[ex]['cpu']['wall_time'] for ex in examples]
        gpu_times = [data[ex]['gpu']['wall_time'] for ex in examples]
        
        bars1 = ax.bar(x - width/2, cpu_times, width, label='CPU', color='#3498db', edgecolor='black', linewidth=1.2)
        bars2 = ax.bar(x + width/2, gpu_times, width, label='GPU', color='#2ecc71', edgecolor='black', linewidth=1.2)
        
        ax.set_ylabel('Execution Time (seconds)', fontsize=13, fontweight='bold')
        ax.set_xlabel('Examples', fontsize=13, fontweight='bold')
        ax.set_title('CPU vs GPU Execution Time Comparison', fontsize=16, fontweight='bold', pad=20)
        ax.set_xticks(x)
        ax.set_xticklabels(examples, fontsize=11)
        ax.legend(fontsize=12, loc='upper left')
        ax.grid(axis='y', alpha=0.3, linestyle='--')
        
        # Add value labels
        for bars in [bars1, bars2]:
            for bar in bars:
                height = bar.get_height()
                ax.text(bar.get_x() + bar.get_width()/2., height,
                       f'{height:.3f}s',
                       ha='center', va='bottom', fontsize=9, fontweight='bold')
        
        plt.tight_layout()
        pdf.savefig(fig, dpi=300)
        plt.close()
        print("  ✓ Page 1: Execution Time Comparison")
        
        # Page 2: Speedup Analysis
        fig, ax = plt.subplots(figsize=(12, 7))
        speedups = [data[ex]['speedup'] for ex in examples]
        colors = ['#2ecc71' if s > 1 else '#e74c3c' for s in speedups]
        
        bars = ax.bar(examples, speedups, color=colors, edgecolor='black', linewidth=1.2, alpha=0.8)
        ax.axhline(y=1, color='red', linestyle='--', linewidth=2.5, label='No speedup (1x)', zorder=5)
        
        ax.set_ylabel('Speedup Factor (CPU time / GPU time)', fontsize=13, fontweight='bold')
        ax.set_xlabel('Examples', fontsize=13, fontweight='bold')
        ax.set_title('GPU Speedup Analysis', fontsize=16, fontweight='bold', pad=20)
        ax.legend(fontsize=12, loc='upper right')
        ax.grid(axis='y', alpha=0.3, linestyle='--')
        
        for bar in bars:
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2., height,
                   f'{height:.2f}x',
                   ha='center', va='bottom', fontweight='bold', fontsize=11)
        
        # Add average speedup
        avg_speedup = np.mean(speedups)
        ax.text(0.98, 0.98, f'Average Speedup: {avg_speedup:.2f}x', 
               transform=ax.transAxes, ha='right', va='top',
               bbox=dict(boxstyle='round', facecolor='yellow', alpha=0.7),
               fontsize=12, fontweight='bold')
        
        plt.tight_layout()
        pdf.savefig(fig, dpi=300)
        plt.close()
        print("  ✓ Page 2: Speedup Analysis")
        
        # Page 3: Memory Usage Comparison
        fig, ax = plt.subplots(figsize=(12, 7))
        cpu_mem = [data[ex]['cpu']['memory_kb'] / 1024 for ex in examples]  # Convert to MB
        gpu_mem = [data[ex]['gpu']['memory_kb'] / 1024 for ex in examples]
        
        x = np.arange(len(examples))
        width = 0.35
        
        bars1 = ax.bar(x - width/2, cpu_mem, width, label='CPU', color='#e74c3c', edgecolor='black', linewidth=1.2)
        bars2 = ax.bar(x + width/2, gpu_mem, width, label='GPU', color='#9b59b6', edgecolor='black', linewidth=1.2)
        
        ax.set_ylabel('Memory Usage (MB)', fontsize=13, fontweight='bold')
        ax.set_xlabel('Examples', fontsize=13, fontweight='bold')
        ax.set_title('Memory Usage Comparison', fontsize=16, fontweight='bold', pad=20)
        ax.set_xticks(x)
        ax.set_xticklabels(examples, fontsize=11)
        ax.legend(fontsize=12, loc='upper left')
        ax.grid(axis='y', alpha=0.3, linestyle='--')
        
        for bars in [bars1, bars2]:
            for bar in bars:
                height = bar.get_height()
                ax.text(bar.get_x() + bar.get_width()/2., height,
                       f'{height:.1f}',
                       ha='center', va='bottom', fontsize=9, fontweight='bold')
        
        plt.tight_layout()
        pdf.savefig(fig, dpi=300)
        plt.close()
        print("  ✓ Page 3: Memory Usage Comparison")
        
        # Page 4: GPU Performance Breakdown (if available)
        gpu_examples = [ex for ex in examples if data[ex]['gpu']['gpu_stats']]
        
        if gpu_examples:
            fig, ax = plt.subplots(figsize=(12, 7))
            
            categories = ['H2D Transfer', 'Kernel Exec', 'D2H Transfer']
            colors_pie = ['#3498db', '#2ecc71', '#e74c3c']
            
            # Use first example with GPU stats for breakdown
            ex = gpu_examples[0]
            stats = data[ex]['gpu']['gpu_stats']
            
            if all(k in stats for k in ['h2d_time', 'kernel_time', 'd2h_time']):
                times = [
                    stats['h2d_time'],
                    stats['kernel_time'],
                    stats['d2h_time']
                ]
                
                wedges, texts, autotexts = ax.pie(times, labels=categories, colors=colors_pie,
                                                   autopct='%1.1f%%', startangle=90,
                                                   textprops={'fontsize': 12, 'fontweight': 'bold'},
                                                   explode=(0.05, 0.05, 0.05))
                
                for autotext in autotexts:
                    autotext.set_color('white')
                    autotext.set_fontsize(11)
                    autotext.set_fontweight('bold')
                
                ax.set_title(f'GPU Time Breakdown - {ex.upper()}', fontsize=16, fontweight='bold', pad=20)
                
                # Add legend with actual times
                legend_labels = [f'{cat}: {time*1000:.2f} ms' for cat, time in zip(categories, times)]
                ax.legend(legend_labels, loc='upper left', bbox_to_anchor=(1, 1), fontsize=11)
                
                plt.tight_layout()
                pdf.savefig(fig, dpi=300)
                plt.close()
                print("  ✓ Page 4: GPU Performance Breakdown")
        
        # Page 5: Detailed Performance Table
        fig, ax = plt.subplots(figsize=(14, 10))
        ax.axis('tight')
        ax.axis('off')
        
        table_data = []
        headers = ['Example', 'CPU Time (s)', 'GPU Time (s)', 'Speedup', 'CPU Mem (MB)', 'GPU Mem (MB)', 'Improvement']
        
        for ex in examples:
            cpu_t = data[ex]['cpu']['wall_time']
            gpu_t = data[ex]['gpu']['wall_time']
            speedup = data[ex]['speedup']
            cpu_m = data[ex]['cpu']['memory_kb'] / 1024
            gpu_m = data[ex]['gpu']['memory_kb'] / 1024
            improvement = ((cpu_t - gpu_t) / cpu_t) * 100
            
            row = [
                ex.upper(),
                f"{cpu_t:.3f}",
                f"{gpu_t:.3f}",
                f"{speedup:.2f}x",
                f"{cpu_m:.1f}",
                f"{gpu_m:.1f}",
                f"{improvement:.1f}%"
            ]
            table_data.append(row)
        
        # Add summary row
        avg_cpu = np.mean([data[ex]['cpu']['wall_time'] for ex in examples])
        avg_gpu = np.mean([data[ex]['gpu']['wall_time'] for ex in examples])
        avg_speedup = np.mean([data[ex]['speedup'] for ex in examples])
        avg_cpu_mem = np.mean([data[ex]['cpu']['memory_kb'] / 1024 for ex in examples])
        avg_gpu_mem = np.mean([data[ex]['gpu']['memory_kb'] / 1024 for ex in examples])
        avg_improvement = ((avg_cpu - avg_gpu) / avg_cpu) * 100
        
        table_data.append([
            'AVERAGE',
            f"{avg_cpu:.3f}",
            f"{avg_gpu:.3f}",
            f"{avg_speedup:.2f}x",
            f"{avg_cpu_mem:.1f}",
            f"{avg_gpu_mem:.1f}",
            f"{avg_improvement:.1f}%"
        ])
        
        table = ax.table(cellText=table_data, colLabels=headers, 
                        cellLoc='center', loc='center',
                        colColours=['#34495e']*7)
        table.auto_set_font_size(False)
        table.set_fontsize(11)
        table.scale(1, 2.5)
        
        # Style header
        for i in range(len(headers)):
            table[(0, i)].set_facecolor('#34495e')
            table[(0, i)].set_text_props(weight='bold', color='white', size=12)
        
        # Style data rows
        for i in range(1, len(table_data)):
            for j in range(len(headers)):
                if i == len(table_data) - 1:  # Summary row
                    table[(i, j)].set_facecolor('#f39c12')
                    table[(i, j)].set_text_props(weight='bold', size=11)
                else:
                    if j == 3:  # Speedup column
                        speedup_val = float(table_data[i-1][3].replace('x', ''))
                        color = '#d5f4e6' if speedup_val > 1 else '#fadbd8'
                        table[(i, j)].set_facecolor(color)
                    elif j == 6:  # Improvement column
                        table[(i, j)].set_facecolor('#e8f8f5')
        
        plt.title('Performance Summary - All Examples', fontsize=18, fontweight='bold', pad=30)
        pdf.savefig(fig, dpi=300, bbox_inches='tight')
        plt.close()
        print("  ✓ Page 5: Detailed Performance Table")
        
        # Add metadata
        d = pdf.infodict()
        d['Title'] = 'KLT GPU Performance Analysis'
        d['Author'] = 'Performance Profiling System'
        d['Subject'] = 'CPU vs GPU Performance Comparison'
        d['Keywords'] = 'KLT, GPU, CUDA, Performance, Profiling'
        d['Creator'] = 'Matplotlib PDF Backend'
    
    print(f"\n✅ PDF report generated: {output_file}")
    print(f"   Total pages: 5")
    print(f"   Examples analyzed: {len(data)}")

def main():
    print("=" * 60)
    print("  KLT Performance Graph Generator")
    print("=" * 60)
    print("\n📂 Scanning output directories...")
    
    data = collect_all_data()
    
    if not data:
        print("\n❌ No valid data found!")
        print("   Make sure you have run the examples and generated output.txt files")
        print("   Expected locations:")
        for ex in EXAMPLES:
            print(f"     - out/{ex}_cpu/output.txt")
            print(f"     - out/{ex}_gpu/output.txt")
        return
    
    print(f"\n✅ Found data for {len(data)} examples")
    print("\n📊 Summary:")
    for ex, d in data.items():
        print(f"  {ex}: CPU={d['cpu']['wall_time']:.3f}s, GPU={d['gpu']['wall_time']:.3f}s, Speedup={d['speedup']:.2f}x")
    
    # Create PDF
    create_comprehensive_pdf(data)
    
    print("\n" + "=" * 60)
    print("  🎉 COMPLETE!")
    print("=" * 60)
    print(f"\n  View PDF: evince performance_analysis.pdf")
    print(f"           or: xdg-open performance_analysis.pdf\n")

if __name__ == '__main__':
    main()
