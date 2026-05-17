#!/usr/bin/env python3
"""
Hybrid Performance Analysis Tool for KLT Feature Tracker
Generates comprehensive comparison tables showing:
1. Kernel execution time vs End-to-End GPU time
2. CPU vs GPU breakdown (Data Prep, Computation, Transfers, Total)
"""

import re
import sys
from pathlib import Path
from typing import Dict, List, Tuple
from dataclasses import dataclass, field

@dataclass
class OperationStats:
    """Statistics for a single operation type"""
    name: str
    calls: int = 0
    
    # GPU timing breakdown
    gpu_h2d: float = 0.0
    gpu_kernel: float = 0.0
    gpu_d2h: float = 0.0
    
    # CPU timing
    cpu_time: float = 0.0
    
    @property
    def gpu_total(self) -> float:
        """Total GPU time (end-to-end including transfers)"""
        return self.gpu_h2d + self.gpu_kernel + self.gpu_d2h
    
    @property
    def gpu_computation(self) -> float:
        """Pure computation time (kernel only)"""
        return self.gpu_kernel
    
    @property
    def gpu_transfers(self) -> float:
        """Total transfer time"""
        return self.gpu_h2d + self.gpu_d2h
    
    @property
    def speedup_kernel_only(self) -> float:
        """Speedup based on kernel time only"""
        if self.cpu_time > 0 and self.gpu_kernel > 0:
            return self.cpu_time / self.gpu_kernel
        return 0.0
    
    @property
    def speedup_end_to_end(self) -> float:
        """Speedup based on total GPU time"""
        if self.cpu_time > 0 and self.gpu_total > 0:
            return self.cpu_time / self.gpu_total
        return 0.0


class PerformanceAnalyzer:
    """Analyzes CPU and GPU performance from output files"""
    
    def __init__(self):
        self.operations: Dict[str, OperationStats] = {}
        
    def parse_gpu_output(self, filepath: str) -> None:
        """Parse GPU output file for timing statistics"""
        try:
            with open(filepath, 'r') as f:
                content = f.read()
            
            # Parse unified GPU stats table
            self._parse_gpu_unified_stats(content)
            
        except Exception as e:
            print(f"Warning: Could not parse GPU file {filepath}: {e}")
    
    def parse_cpu_output(self, filepath: str) -> None:
        """Parse CPU output file for timing statistics"""
        try:
            with open(filepath, 'r') as f:
                content = f.read()
            
            # Parse CPU feature operations stats
            self._parse_cpu_feature_stats(content)
            
        except Exception as e:
            print(f"Warning: Could not parse CPU file {filepath}: {e}")
    
    def _parse_gpu_unified_stats(self, content: str) -> None:
        """Parse the unified GPU performance table"""
        # Pattern for operation rows in the stats table
        # Example: "│ Convolution (V+H)           │   123 │  0.1234s │   1.23ms │"
        pattern = r'│\s*([^│]+?)\s*│\s*(\d+)\s*│\s*([\d.]+)s\s*│\s*([\d.]+)ms\s*│'
        
        matches = re.finditer(pattern, content)
        
        for match in matches:
            op_name = match.group(1).strip()
            calls = int(match.group(2))
            total_time = float(match.group(3))
            
            # Skip sub-entries (Vertical/Horizontal)
            if op_name.startswith('-'):
                continue
            
            # Map operation names
            if 'Convolution' in op_name:
                op_key = 'Convolution'
            elif 'Interpolate' in op_name:
                op_key = 'Interpolate'
            elif 'Store' in op_name:
                op_key = 'Store Features'
            elif 'Extract' in op_name:
                op_key = 'Extract Features'
            elif 'Select' in op_name:
                op_key = 'Select Features'
            else:
                continue
            
            if op_key not in self.operations:
                self.operations[op_key] = OperationStats(op_key)
            
            self.operations[op_key].calls = calls
        
        # Parse time breakdown section
        breakdown_pattern = r'Host→Device Transfer:\s+([\d.]+)s.*?\n.*?GPU Kernel Execution:\s+([\d.]+)s.*?\n.*?Device→Host Transfer:\s+([\d.]+)s'
        breakdown_match = re.search(breakdown_pattern, content, re.DOTALL)
        
        if breakdown_match:
            total_h2d = float(breakdown_match.group(1))
            total_kernel = float(breakdown_match.group(2))
            total_d2h = float(breakdown_match.group(3))
            
            # Distribute to operations proportionally based on calls
            total_calls = sum(op.calls for op in self.operations.values())
            if total_calls > 0:
                for op in self.operations.values():
                    weight = op.calls / total_calls
                    op.gpu_h2d = total_h2d * weight
                    op.gpu_kernel = total_kernel * weight
                    op.gpu_d2h = total_d2h * weight
    
    def _parse_cpu_feature_stats(self, content: str) -> None:
        """Parse CPU feature operations statistics"""
        # Pattern for CPU timing
        # Example: "  Interpolate:             0.1234 s  (12.3%)"
        pattern = r'([^:]+):\s+([\d.]+)\s*s\s*\(([\d.]+)%\)'
        
        matches = re.finditer(pattern, content)
        
        for match in matches:
            op_name = match.group(1).strip()
            time_sec = float(match.group(2))
            
            # Map operation names
            if 'Interpolate' in op_name:
                op_key = 'Interpolate'
            elif 'Store' in op_name:
                op_key = 'Store Features'
            elif 'Extract' in op_name:
                op_key = 'Extract Features'
            elif 'Select' in op_name:
                op_key = 'Select Features'
            elif 'Convolve' in op_name or 'Convolution' in op_name:
                op_key = 'Convolution'
            else:
                continue
            
            if op_key not in self.operations:
                self.operations[op_key] = OperationStats(op_key)
            
            self.operations[op_key].cpu_time = time_sec
    
    def generate_hybrid_table(self) -> str:
        """Generate comprehensive comparison table"""
        output = []
        
        output.append("\n" + "="*100)
        output.append("HYBRID PERFORMANCE ANALYSIS: CPU vs GPU")
        output.append("Breakdown: Data Preparation | Computation | Transfers | Total")
        output.append("="*100)
        
        # Header
        output.append("\n┌─────────────────────┬────────┬─────────────────────────────────────────────────────────────────────┐")
        output.append("│ Operation           │ Calls  │                    Timing Breakdown (seconds)                      │")
        output.append("├─────────────────────┼────────┼──────────────┬──────────────┬──────────────┬──────────────────────┤")
        output.append("│                     │        │  Data Prep   │ Computation  │  Transfers   │       Total          │")
        output.append("├─────────────────────┼────────┼──────────────┼──────────────┼──────────────┼──────────────────────┤")
        
        total_cpu_time = 0.0
        total_gpu_time = 0.0
        total_gpu_kernel = 0.0
        total_gpu_transfers = 0.0
        
        # Data rows for each operation
        for op_name in sorted(self.operations.keys()):
            op = self.operations[op_name]
            
            if op.calls == 0:
                continue
            
            # GPU row
            output.append(f"│ {op_name:19s} │ {op.calls:6d} │              │              │              │                      │")
            output.append(f"│   GPU               │        │      -       │   {op.gpu_kernel:8.4f}s │   {op.gpu_transfers:8.4f}s │   {op.gpu_total:8.4f}s (100%)│")
            
            # CPU row
            cpu_pct = ""
            if op.cpu_time > 0:
                cpu_pct = f"(CPU only)"
            output.append(f"│   CPU               │        │      -       │   {op.cpu_time:8.4f}s │       -      │   {op.cpu_time:8.4f}s {cpu_pct:8s}│")
            
            # Speedup row
            speedup_kernel = op.speedup_kernel_only
            speedup_e2e = op.speedup_end_to_end
            
            if speedup_e2e > 0:
                output.append(f"│   Speedup           │        │      -       │   {speedup_kernel:6.2f}x     │       -      │   {speedup_e2e:6.2f}x (E2E)     │")
            else:
                output.append(f"│   Speedup           │        │      -       │       -      │       -      │       N/A            │")
            
            output.append("├─────────────────────┼────────┼──────────────┼──────────────┼──────────────┼──────────────────────┤")
            
            total_cpu_time += op.cpu_time
            total_gpu_time += op.gpu_total
            total_gpu_kernel += op.gpu_kernel
            total_gpu_transfers += op.gpu_transfers
        
        # Summary totals
        output.append(f"│ TOTAL               │        │              │              │              │                      │")
        output.append(f"│   GPU               │        │      -       │   {total_gpu_kernel:8.4f}s │   {total_gpu_transfers:8.4f}s │   {total_gpu_time:8.4f}s      │")
        output.append(f"│   CPU               │        │      -       │   {total_cpu_time:8.4f}s │       -      │   {total_cpu_time:8.4f}s      │")
        
        overall_speedup_kernel = total_cpu_time / total_gpu_kernel if total_gpu_kernel > 0 else 0
        overall_speedup_e2e = total_cpu_time / total_gpu_time if total_gpu_time > 0 else 0
        
        output.append(f"│   Overall Speedup   │        │      -       │   {overall_speedup_kernel:6.2f}x     │       -      │   {overall_speedup_e2e:6.2f}x (E2E)     │")
        output.append("└─────────────────────┴────────┴──────────────┴──────────────┴──────────────┴──────────────────────┘")
        
        # Analysis section
        output.append("\n" + "="*100)
        output.append("ANALYSIS & INSIGHTS")
        output.append("="*100)
        
        # Kernel vs E2E comparison
        output.append("\n📊 Kernel-Only vs End-to-End Speedup:")
        output.append(f"   Kernel-Only Speedup: {overall_speedup_kernel:.2f}x (Pure computation power)")
        output.append(f"   End-to-End Speedup:  {overall_speedup_e2e:.2f}x (Including data transfers)")
        
        if total_gpu_time > 0:
            transfer_overhead_pct = (total_gpu_transfers / total_gpu_time) * 100
            output.append(f"   Transfer Overhead:   {transfer_overhead_pct:.1f}% of total GPU time")
        
        # Transfer impact analysis
        output.append("\n🔄 Transfer Overhead Impact:")
        if total_gpu_transfers > 0 and total_gpu_kernel > 0:
            overhead_ratio = total_gpu_transfers / total_gpu_kernel
            output.append(f"   Transfer/Compute Ratio: {overhead_ratio:.2f}:1")
            
            if overhead_ratio > 1.0:
                output.append("   ⚠️  WARNING: Transfers take MORE time than computation!")
                output.append("       → Consider keeping data on GPU between operations")
                output.append("       → Use pinned memory for faster transfers")
                output.append("       → Batch multiple operations together")
            elif overhead_ratio > 0.5:
                output.append("   ⚠️  Transfers are significant (>50% of compute time)")
                output.append("       → Some optimization potential exists")
            else:
                output.append("   ✅ Transfer overhead is acceptable (<50% of compute time)")
        
        # Per-operation insights
        output.append("\n🎯 Per-Operation Analysis:")
        for op_name in sorted(self.operations.keys()):
            op = self.operations[op_name]
            
            if op.calls == 0 or op.speedup_end_to_end == 0:
                continue
            
            speedup_loss = op.speedup_kernel_only - op.speedup_end_to_end
            speedup_loss_pct = (speedup_loss / op.speedup_kernel_only * 100) if op.speedup_kernel_only > 0 else 0
            
            output.append(f"\n   {op_name}:")
            output.append(f"      Kernel Speedup: {op.speedup_kernel_only:.2f}x")
            output.append(f"      E2E Speedup:    {op.speedup_end_to_end:.2f}x")
            output.append(f"      Speedup Loss:   {speedup_loss:.2f}x ({speedup_loss_pct:.1f}% due to transfers)")
            
            if op.gpu_transfers > 0 and op.gpu_kernel > 0:
                op_overhead = (op.gpu_transfers / op.gpu_kernel) * 100
                output.append(f"      Transfer Cost:  {op_overhead:.1f}% of kernel time")
        
        # Recommendations
        output.append("\n💡 OPTIMIZATION RECOMMENDATIONS:")
        output.append("="*100)
        
        recommendations = []
        
        # Check overall transfer overhead
        if total_gpu_transfers / total_gpu_time > 0.5:
            recommendations.append(
                "1. HIGH PRIORITY - Reduce Transfer Overhead:\n"
                "   • Keep data on GPU between operations (use persistent buffers)\n"
                "   • Implement double-buffering for overlapping transfer + compute\n"
                "   • Use CUDA streams for concurrent operations"
            )
        
        # Check if kernel speedup is good but E2E is not
        if overall_speedup_kernel > 5.0 and overall_speedup_e2e < 2.0:
            recommendations.append(
                "2. CRITICAL - Kernel is fast but transfers kill performance:\n"
                "   • Consider CPU execution for small data sizes\n"
                "   • Batch multiple small operations into single kernel\n"
                "   • Use unified memory (if available)"
            )
        
        # Check individual operations
        worst_ops = [(name, op) for name, op in self.operations.items() 
                     if op.speedup_end_to_end > 0 and op.speedup_end_to_end < 1.0]
        
        if worst_ops:
            op_list = ", ".join([name for name, _ in worst_ops])
            recommendations.append(
                f"3. ATTENTION - These operations are SLOWER on GPU:\n"
                f"   Operations: {op_list}\n"
                "   • Consider keeping these on CPU\n"
                "   • Or optimize to use persistent GPU buffers"
            )
        
        if recommendations:
            for rec in recommendations:
                output.append(rec)
        else:
            output.append("✅ Performance looks good! Transfers are well-balanced with computation.")
        
        output.append("\n" + "="*100)
        
        return "\n".join(output)


def main():
    if len(sys.argv) < 3:
        print("Usage: python hybrid_analysis.py <cpu_output.txt> <gpu_output.txt>")
        print("\nExample:")
        print("  python hybrid_analysis.py out/example3_cpu/output.txt out/example3_gpu/output.txt")
        sys.exit(1)
    
    cpu_file = sys.argv[1]
    gpu_file = sys.argv[2]
    
    # Check files exist
    if not Path(cpu_file).exists():
        print(f"Error: CPU output file not found: {cpu_file}")
        sys.exit(1)
    
    if not Path(gpu_file).exists():
        print(f"Error: GPU output file not found: {gpu_file}")
        sys.exit(1)
    
    # Analyze
    analyzer = PerformanceAnalyzer()
    analyzer.parse_cpu_output(cpu_file)
    analyzer.parse_gpu_output(gpu_file)
    
    # Generate report
    report = analyzer.generate_hybrid_table()
    print(report)
    
    # Save to file
    output_dir = Path(gpu_file).parent
    report_file = output_dir / "hybrid_performance_analysis.txt"
    
    with open(report_file, 'w') as f:
        f.write(report)
    
    print(f"\n📄 Report saved to: {report_file}")


if __name__ == "__main__":
    main()
