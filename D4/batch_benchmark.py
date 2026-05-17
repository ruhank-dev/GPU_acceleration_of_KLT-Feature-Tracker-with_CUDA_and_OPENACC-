#!/usr/bin/env python3
"""
Batch Benchmark Runner - FIXED VERSION
"""

import subprocess
import re
import statistics
import numpy as np
from datetime import datetime
import json
import sys
from pathlib import Path

class BatchBenchmark:
    def __init__(self, num_runs=10):
        self.num_runs = num_runs
        self.gpu_results = []
        self.cpu_results = []
        self.config = {
            'image_size': '320x240',
            'features': 150,
            'frames': 10,
            'window_size': '7x7',
            'pyramid_levels': 2
        }
    
    def run_benchmarks(self):
        """Run both GPU and CPU benchmarks multiple times"""
        print("🚀 Running Batch Benchmarks...")
        
        # Check if binaries exist
        if not Path("example3_gpu").exists():
            print("❌ example3_gpu not found. Run 'make build_both EXAMPLE=example3' first.")
            return False
        
        if not Path("example3_cpu").exists():
            print("❌ example3_cpu not found. Run 'make build_both EXAMPLE=example3' first.")
            return False
        
        # Run GPU benchmarks
        print(f"\n1. Running {self.num_runs} GPU iterations...")
        self.gpu_results = self._run_single_benchmark('gpu')
        
        # Run CPU benchmarks  
        print(f"\n2. Running {self.num_runs} CPU iterations...")
        self.cpu_results = self._run_single_benchmark('cpu')
        
        return len(self.gpu_results) > 0 and len(self.cpu_results) > 0
    
    def _run_single_benchmark(self, mode):
        """Run benchmark for a single mode"""
        results = []
        executable = f"./example3_{mode}"
        
        for i in range(self.num_runs):
            print(f"   Run {i+1}/{self.num_runs}...", end=" ")
            
            try:
                # Run with timeout to prevent hanging
                result = subprocess.run(
                    [executable], 
                    capture_output=True, 
                    text=True,
                    timeout=60  # 60 second timeout
                )
                
                if result.returncode == 0:
                    timing = self._extract_timing(result.stdout, mode)
                    if timing:
                        results.append(timing)
                        print(f"✓ {timing:.3f}s")
                    else:
                        print("✗ No timing data in output")
                else:
                    print(f"✗ Execution failed (code: {result.returncode})")
                    if result.stderr:
                        print(f"   Error: {result.stderr[:100]}...")
                    
            except subprocess.TimeoutExpired:
                print("✗ Timeout (60s)")
            except Exception as e:
                print(f"✗ Error: {e}")
        
        return results
    
    def _extract_timing(self, output, mode):
        """Extract timing from program output"""
        # Look for total execution time
        match = re.search(r'Total execution time:\s+([\d.]+)\s+seconds', output)
        if match:
            return float(match.group(1))
        
        # Alternative patterns
        match = re.search(r'⏱️\s+Total execution time:\s+([\d.]+)\s+seconds', output)
        if match:
            return float(match.group(1))
        
        # For GPU, look for GPU_TIME line
        if mode == 'gpu':
            match = re.search(r'GPU_TIME:\s+([\d.]+)\s+seconds', output)
            if match:
                return float(match.group(1))
        
        return None
    
    def generate_report(self):
        """Generate statistical performance report"""
        if not self.gpu_results or not self.cpu_results:
            print("❌ Not enough data for analysis")
            return None
        
        # Calculate statistics
        gpu_stats = self._calculate_stats(self.gpu_results, 'GPU')
        cpu_stats = self._calculate_stats(self.cpu_results, 'CPU')
        
        # Calculate speedup
        speedup = cpu_stats['mean'] / gpu_stats['mean'] if gpu_stats['mean'] > 0 else 0
        
        report = {
            'timestamp': datetime.now().isoformat(),
            'config': self.config,
            'runs': self.num_runs,
            'gpu_stats': gpu_stats,
            'cpu_stats': cpu_stats,
            'speedup_analysis': {
                'speedup': speedup,
                'performance_rating': self._get_rating(speedup),
                'confidence': self._get_confidence(gpu_stats, cpu_stats)
            }
        }
        
        return report
    
    def _calculate_stats(self, data, name):
        """Calculate statistics for a dataset"""
        if len(data) == 0:
            return {'name': name, 'mean': 0, 'stdev': 0, 'min': 0, 'max': 0, 'cv': 0, 'data': []}
        
        return {
            'name': name,
            'mean': statistics.mean(data),
            'stdev': statistics.stdev(data) if len(data) > 1 else 0,
            'min': min(data),
            'max': max(data),
            'cv': (statistics.stdev(data) / statistics.mean(data) * 100) if len(data) > 1 and statistics.mean(data) > 0 else 0,
            'data': data
        }
    
    def _get_rating(self, speedup):
        """Get performance rating"""
        if speedup > 3: return "Excellent 🚀"
        elif speedup > 2: return "Very Good 👍"
        elif speedup > 1.2: return "Good ✅"
        elif speedup > 0.8: return "Moderate ⚠️"
        else: return "Poor ❌"
    
    def _get_confidence(self, gpu_stats, cpu_stats):
        """Calculate confidence in results"""
        avg_cv = (gpu_stats['cv'] + cpu_stats['cv']) / 2
        if avg_cv < 5: return "High"
        elif avg_cv < 10: return "Medium"
        else: return "Low"
    
    def print_report(self, report):
        """Print formatted report to console"""
        print("\n" + "="*80)
        print("📊 BATCH BENCHMARK REPORT - STATISTICAL ANALYSIS")
        print("="*80)
        
        gpu = report['gpu_stats']
        cpu = report['cpu_stats']
        speedup = report['speedup_analysis']
        
        print(f"\n⚙️  CONFIGURATION")
        print(f"   Runs: {report['runs']} | Features: {report['config']['features']} | Frames: {report['config']['frames']}")
        
        print(f"\n⏱️  PERFORMANCE RESULTS")
        print(f"   {'Metric':<20} {'GPU':<15} {'CPU':<15} {'Units':<10}")
        print(f"   {'-'*20} {'-'*15} {'-'*15} {'-'*10}")
        print(f"   {'Mean Time':<20} {gpu['mean']:<15.4f} {cpu['mean']:<15.4f} seconds")
        print(f"   {'Standard Dev':<20} {gpu['stdev']:<15.4f} {cpu['stdev']:<15.4f} seconds")
        print(f"   {'Coefficient Var':<20} {gpu['cv']:<15.1f} {cpu['cv']:<15.1f} %")
        print(f"   {'Min Time':<20} {gpu['min']:<15.4f} {cpu['min']:<15.4f} seconds")
        print(f"   {'Max Time':<20} {gpu['max']:<15.4f} {cpu['max']:<15.4f} seconds")
        
        print(f"\n🚀 SPEEDUP ANALYSIS")
        print(f"   Speedup (CPU/GPU):    {speedup['speedup']:.2f}x")
        print(f"   Performance Rating:   {speedup['performance_rating']}")
        print(f"   Confidence:           {speedup['confidence']}")
        
        print(f"\n💡 INTERPRETATION")
        if speedup['speedup'] > 1:
            print(f"   ✅ GPU is {speedup['speedup']:.2f}x faster than CPU")
        else:
            print(f"   ❌ CPU is {1/speedup['speedup']:.2f}x faster than GPU")
        
        print(f"\n" + "="*80)
    
    def save_report(self, report, filename="batch_benchmark_report.json"):
        """Save report to JSON file"""
        with open(filename, 'w') as f:
            json.dump(report, f, indent=2)
        print(f"💾 Batch report saved to: {filename}")
        return filename

def main():
    """Main function"""
    import sys
    
    num_runs = 10
    if len(sys.argv) > 1:
        try:
            num_runs = int(sys.argv[1])
        except ValueError:
            print("Usage: python batch_benchmark.py [num_runs]")
            sys.exit(1)
    
    print(f"Batch Benchmark Runner - {num_runs} iterations")
    print("="*50)
    
    # Initialize and run benchmark
    benchmark = BatchBenchmark(num_runs=num_runs)
    
    if benchmark.run_benchmarks():
        report = benchmark.generate_report()
        if report:
            benchmark.print_report(report)
            benchmark.save_report(report)
            print("✅ Batch benchmark completed successfully!")
        else:
            print("❌ Failed to generate report")
    else:
        print("❌ Benchmark execution failed")

if __name__ == "__main__":
    main()
