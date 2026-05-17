#!/usr/bin/env python3
"""
NSight Profiler Analysis for KLT Feature Tracking - FIXED VERSION
"""

import re
import json
import statistics
from pathlib import Path
from datetime import datetime
import subprocess
import sys
import os

class NSightAnalyzer:
    def __init__(self, nsys_directory, cpu_output_file, gpu_output_file):
        self.nsys_dir = Path(nsys_directory)
        self.cpu_output = Path(cpu_output_file)
        self.gpu_output = Path(gpu_output_file)
        self.results = {}
    
    def parse_nsys_report(self):
        """Parse nsys profile report for accurate timing data"""
        print("📊 Parsing NSight profiler data...")
        
        # Look for the nsys report file
        report_files = list(self.nsys_dir.glob("*.nsys-rep"))
        if not report_files:
            print("❌ No nsys report files found in", self.nsys_dir)
            return False
        
        report_file = report_files[0]
        print(f"   Found report: {report_file}")
        
        # Extract metrics from nsys report using command line
        try:
            # First check if nsys is available
            result = subprocess.run(["nsys", "--version"], capture_output=True, text=True)
            if result.returncode != 0:
                print("❌ nsys command not available")
                return False
            
            # Get GPU kernel times
            print("   Running nsys stats...")
            result = subprocess.run([
                "nsys", "stats", "--report", "cudaapisum", 
                "--report", "gpukernsum", str(report_file)
            ], capture_output=True, text=True, timeout=30)
            
            if result.returncode == 0:
                self.parse_nsys_stats(result.stdout)
                return True
            else:
                print("❌ Failed to extract nsys stats")
                print("   Error:", result.stderr[:200])  # First 200 chars of error
                return False
                
        except subprocess.TimeoutExpired:
            print("❌ nsys stats timed out")
            return False
        except Exception as e:
            print(f"❌ Error running nsys stats: {e}")
            return False
    
    def parse_nsys_stats(self, stats_output):
        """Parse the nsys stats output"""
        lines = stats_output.split('\n')
        
        # Initialize metrics
        self.results['gpu_metrics'] = {
            'total_kernel_time': 0.0,
            'memory_transfer_time': 0.0,
            'api_calls_time': 0.0,
            'kernels': []
        }
        
        current_section = None
        
        for line in lines:
            # Section headers
            if "CUDA Kernel Summary" in line:
                current_section = 'kernels'
            elif "CUDA API Summary" in line:
                current_section = 'api'
            elif "Time(%)" in line and "Total Time (ns)" in line:
                continue  # Skip header
            elif current_section == 'kernels' and line.strip() and not line.startswith('==='):
                # Parse kernel lines
                parts = line.split()
                if len(parts) >= 4:
                    try:
                        time_ns = float(parts[2].replace(',', ''))
                        kernel_name = ' '.join(parts[5:]) if len(parts) > 5 else parts[4]
                        self.results['gpu_metrics']['total_kernel_time'] += time_ns
                        self.results['gpu_metrics']['kernels'].append({
                            'name': kernel_name,
                            'time_ns': time_ns,
                            'time_ms': time_ns / 1e6
                        })
                    except ValueError:
                        continue
    
    def parse_program_output(self, file_path, mode):
        """Parse the program output files for timing information"""
        print(f"📄 Parsing {mode.upper()} output: {file_path}")
        
        if not file_path.exists():
            print(f"❌ {mode.upper()} output file not found: {file_path}")
            # Try to find the file in alternative locations
            alt_paths = [
                f"out/{mode}/output.txt",
                f"output_{mode}.txt", 
                f"{mode}_output.txt"
            ]
            for alt_path in alt_paths:
                if Path(alt_path).exists():
                    print(f"   Found alternative: {alt_path}")
                    file_path = Path(alt_path)
                    break
            else:
                return False
        
        content = file_path.read_text()
        metrics = {}
        
        # Parse different timing patterns
        lines = content.split('\n')
        
        # Wall time
        wall_time_match = re.search(r'Total execution time:\s+([\d.]+)\s+seconds', content)
        if wall_time_match:
            metrics['wall_time'] = float(wall_time_match.group(1))
        else:
            # Alternative pattern
            wall_time_match = re.search(r'⏱️\s+Total execution time:\s+([\d.]+)\s+seconds', content)
            if wall_time_match:
                metrics['wall_time'] = float(wall_time_match.group(1))
        
        # GPU kernel time (for GPU mode)
        if mode == 'gpu':
            gpu_kernel_match = re.search(r'GPU KERNEL EXECUTION TIME:\s+([\d.]+)s', content)
            if gpu_kernel_match:
                metrics['gpu_kernel_time'] = float(gpu_kernel_match.group(1))
            
            # Also look for the unified GPU timing
            unified_gpu_match = re.search(r'GPU KERNEL EXECUTION TIME:\s+([\d.]+)s', content)
            if unified_gpu_match and 'gpu_kernel_time' not in metrics:
                metrics['gpu_kernel_time'] = float(unified_gpu_match.group(1))
        
        # Performance metrics
        fps_match = re.search(r'Processing rate:\s+([\d.]+)\s+fps', content)
        if fps_match:
            metrics['fps'] = float(fps_match.group(1))
        
        throughput_match = re.search(r'Throughput:\s+([\d.]+)\s+Mpixels/sec', content)
        if throughput_match:
            metrics['throughput'] = float(throughput_match.group(1))
        
        # Time breakdown
        time_breakdown = {}
        breakdown_patterns = {
            'image_loading': r'Image loading:\s+([\d.]+)\s+seconds',
            'feature_tracking': r'Feature tracking:\s+([\d.]+)\s+seconds', 
            'writing_results': r'Writing results:\s+([\d.]+)\s+seconds',
            'other_time': r'Other \(init, etc\):\s+([\d.]+)\s+seconds'
        }
        
        for key, pattern in breakdown_patterns.items():
            match = re.search(pattern, content)
            if match:
                time_breakdown[key] = float(match.group(1))
        
        metrics['breakdown'] = time_breakdown
        
        self.results[f'{mode}_metrics'] = metrics
        print(f"   ✓ Successfully parsed {mode} metrics")
        return True
    
    def calculate_performance_metrics(self):
        """Calculate performance comparison metrics"""
        print("🧮 Calculating performance metrics...")
        
        cpu_metrics = self.results.get('cpu_metrics', {})
        gpu_metrics = self.results.get('gpu_metrics', {})
        gpu_program = self.results.get('gpu_metrics', {})
        
        # Basic timing comparison
        cpu_time = cpu_metrics.get('wall_time', 0)
        gpu_time = gpu_program.get('wall_time', 0)
        
        if cpu_time > 0 and gpu_time > 0:
            speedup = cpu_time / gpu_time
            self.results['speedup'] = speedup
            print(f"   ✓ Speedup calculated: {speedup:.2f}x")
        
        # GPU efficiency analysis
        if 'gpu_kernel_time' in gpu_program:
            gpu_kernel_time = gpu_program['gpu_kernel_time']
            gpu_total_time = gpu_program.get('wall_time', 0)
            
            if gpu_total_time > 0:
                gpu_efficiency = (gpu_kernel_time / gpu_total_time) * 100
                self.results['gpu_efficiency'] = gpu_efficiency
                
                # Calculate overhead
                gpu_overhead = gpu_total_time - gpu_kernel_time
                self.results['gpu_overhead'] = gpu_overhead
                print(f"   ✓ GPU efficiency: {gpu_efficiency:.1f}%")
        
        # FPS comparison
        cpu_fps = cpu_metrics.get('fps', 0)
        gpu_fps = gpu_program.get('fps', 0)
        
        if cpu_fps > 0 and gpu_fps > 0:
            fps_speedup = gpu_fps / cpu_fps
            self.results['fps_speedup'] = fps_speedup
    
    def generate_report(self):
        """Generate comprehensive performance report"""
        print("📈 Generating performance report...")
        
        report = {
            'timestamp': datetime.now().isoformat(),
            'analysis': 'NSight Profiler Based Performance Analysis',
            'summary': {},
            'detailed_metrics': self.results,
            'recommendations': []
        }
        
        # Summary metrics
        cpu_time = self.results.get('cpu_metrics', {}).get('wall_time', 0)
        gpu_time = self.results.get('gpu_metrics', {}).get('wall_time', 0)
        speedup = self.results.get('speedup', 0)
        
        report['summary'] = {
            'cpu_execution_time': cpu_time,
            'gpu_execution_time': gpu_time,
            'speedup': speedup,
            'gpu_efficiency': self.results.get('gpu_efficiency', 0),
            'performance_rating': self.get_performance_rating(speedup)
        }
        
        # Generate recommendations
        self.generate_recommendations(report)
        
        return report
    
    def get_performance_rating(self, speedup):
        """Get performance rating based on speedup"""
        if speedup > 3:
            return "Excellent 🚀"
        elif speedup > 2:
            return "Very Good 👍" 
        elif speedup > 1.2:
            return "Good ✅"
        elif speedup > 0.8:
            return "Moderate ⚠️"
        else:
            return "Needs Improvement ❌"
    
    def generate_recommendations(self, report):
        """Generate performance optimization recommendations"""
        speedup = report['summary']['speedup']
        gpu_efficiency = report['summary']['gpu_efficiency']
        
        if speedup < 1:
            report['recommendations'].append("❌ GPU implementation is slower than CPU. Consider optimizing kernel launches or reducing transfer overhead.")
        elif speedup < 1.5:
            report['recommendations'].append("⚠️ Moderate speedup achieved. Look for bottlenecks in memory transfers or kernel optimization.")
        else:
            report['recommendations'].append("✅ Good speedup achieved! Consider further optimization for even better performance.")
        
        if gpu_efficiency < 50:
            report['recommendations'].append("🔍 Low GPU efficiency detected. High overhead suggests optimization opportunities in data transfers.")
        
        if 'gpu_metrics' in self.results and self.results['gpu_metrics']['kernels']:
            kernel_times = [k['time_ms'] for k in self.results['gpu_metrics']['kernels']]
            if len(kernel_times) > 0 and max(kernel_times) > 100:  # If any kernel takes >100ms
                report['recommendations'].append("🎯 Some kernels are taking significant time. Consider profiling individual kernels for optimization.")
    
    def save_report(self, report, output_file="profiler_analysis_report.json"):
        """Save the report to JSON file"""
        with open(output_file, 'w') as f:
            json.dump(report, f, indent=2)
        print(f"💾 Report saved to: {output_file}")
        return output_file
    
    def print_console_report(self, report):
        """Print a formatted console report"""
        print("\n" + "="*80)
        print("🎯 NSIGHT PROFILER PERFORMANCE ANALYSIS REPORT")
        print("="*80)
        
        summary = report['summary']
        print(f"\n📊 EXECUTIVE SUMMARY")
        print(f"   CPU Execution Time:    {summary['cpu_execution_time']:.4f}s")
        print(f"   GPU Execution Time:    {summary['gpu_execution_time']:.4f}s")
        print(f"   Speedup:               {summary['speedup']:.2f}x")
        print(f"   GPU Efficiency:        {summary['gpu_efficiency']:.1f}%")
        print(f"   Performance Rating:    {summary['performance_rating']}")
        
        # Recommendations
        print(f"\n💡 OPTIMIZATION RECOMMENDATIONS")
        for rec in report['recommendations']:
            print(f"   • {rec}")
        
        print(f"\n" + "="*80)

def main():
    """Main function"""
    import sys
    
    if len(sys.argv) != 4:
        print("Usage: python profiler_analyzer.py <nsys_dir> <cpu_output> <gpu_output>")
        print("Example: python profiler_analyzer.py out/example3_nsys_profile out/cpu/output.txt out/gpu/output.txt")
        sys.exit(1)
    
    nsys_dir = sys.argv[1]
    cpu_output = sys.argv[2] 
    gpu_output = sys.argv[3]
    
    print("NSight Profiler Analyzer - FIXED VERSION")
    print("=" * 50)
    
    # Initialize analyzer
    analyzer = NSightAnalyzer(nsys_dir, cpu_output, gpu_output)
    
    # Parse all data sources
    print("\n1. COLLECTING DATA...")
    success = True
    
    nsys_success = analyzer.parse_nsys_report()
    if not nsys_success:
        print("⚠️  Continuing without NSight report data...")
    
    cpu_success = analyzer.parse_program_output(analyzer.cpu_output, 'cpu')
    gpu_success = analyzer.parse_program_output(analyzer.gpu_output, 'gpu')
    
    if not cpu_success and not gpu_success:
        print("❌ No valid data sources found!")
        sys.exit(1)
    
    # Calculate metrics
    print("\n2. ANALYZING PERFORMANCE...")
    analyzer.calculate_performance_metrics()
    
    # Generate and display report
    print("\n3. GENERATING REPORT...")
    report = analyzer.generate_report()
    analyzer.print_console_report(report)
    
    # Save detailed report
    report_file = analyzer.save_report(report)
    print(f"\n📄 Detailed report saved to: {report_file}")

if __name__ == "__main__":
    main()
