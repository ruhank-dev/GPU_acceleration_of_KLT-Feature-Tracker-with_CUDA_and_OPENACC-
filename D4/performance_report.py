#!/usr/bin/env python3
"""
Performance Report Generator
Combines data from multiple analysis tools into a final report
"""

import json
from datetime import datetime
from pathlib import Path

class ReportGenerator:
    def __init__(self):
        self.reports = {}
    
    def load_reports(self, profiler_report="profiler_analysis_report.json", 
                    batch_report="batch_benchmark_report.json"):
        """Load analysis reports"""
        reports_loaded = 0
        
        if Path(profiler_report).exists():
            with open(profiler_report, 'r') as f:
                self.reports['profiler'] = json.load(f)
            reports_loaded += 1
            print(f"✅ Loaded profiler report: {profiler_report}")
        
        if Path(batch_report).exists():
            with open(batch_report, 'r') as f:
                self.reports['batch'] = json.load(f)
            reports_loaded += 1
            print(f"✅ Loaded batch report: {batch_report}")
        
        return reports_loaded > 0
    
    def generate_final_report(self):
        """Generate final combined report"""
        print("\n📈 Generating Final Performance Report...")
        
        final_report = {
            'timestamp': datetime.now().isoformat(),
            'report_type': 'Final Performance Analysis',
            'summary': {},
            'methodology': {},
            'conclusions': [],
            'recommendations': []
        }
        
        # Combine data from available reports
        if 'profiler' in self.reports:
            profiler_data = self.reports['profiler']
            final_report['profiler_analysis'] = profiler_data['summary']
            final_report['methodology']['profiler'] = "NSight Profiler - Accurate GPU timing"
        
        if 'batch' in self.reports:
            batch_data = self.reports['batch']
            final_report['batch_analysis'] = batch_data
            final_report['methodology']['batch'] = f"Statistical - {batch_data['runs']} iterations"
        
        # Generate conclusions
        self._generate_conclusions(final_report)
        
        return final_report
    
    def _generate_conclusions(self, report):
        """Generate conclusions based on analysis"""
        conclusions = []
        
        if 'profiler_analysis' in report:
            profiler = report['profiler_analysis']
            speedup = profiler.get('speedup', 0)
            
            if speedup > 1:
                conclusions.append(f"GPU provides {speedup:.2f}x speedup over CPU implementation")
                conclusions.append(f"GPU efficiency: {profiler.get('gpu_efficiency', 0):.1f}%")
            else:
                conclusions.append(f"CPU outperforms GPU by {1/speedup:.2f}x")
        
        if 'batch_analysis' in report:
            batch = report['batch_analysis']
            speedup = batch['speedup_analysis']['speedup']
            confidence = batch['speedup_analysis']['confidence']
            
            conclusions.append(f"Statistical analysis confirms {speedup:.2f}x speedup ({confidence} confidence)")
        
        report['conclusions'] = conclusions
        report['recommendations'] = [
            "Use GPU implementation for production workloads",
            "Monitor GPU memory usage for larger datasets",
            "Consider async data transfers for further optimization"
        ]
    
    def save_final_report(self, report, filename="final_performance_report.json"):
        """Save final report"""
        with open(filename, 'w') as f:
            json.dump(report, f, indent=2)
        print(f"💾 Final report saved to: {filename}")
        
        # Also create a summary text file
        self._create_summary_txt(report, "performance_summary.txt")
        
        return filename
    
    def _create_summary_txt(self, report, filename):
        """Create a human-readable summary"""
        with open(filename, 'w') as f:
            f.write("FINAL PERFORMANCE SUMMARY\n")
            f.write("=" * 50 + "\n\n")
            
            if 'profiler_analysis' in report:
                profiler = report['profiler_analysis']
                f.write("NSight Profiler Analysis:\n")
                f.write(f"  Speedup: {profiler.get('speedup', 0):.2f}x\n")
                f.write(f"  GPU Efficiency: {profiler.get('gpu_efficiency', 0):.1f}%\n")
                f.write(f"  Rating: {profiler.get('performance_rating', 'N/A')}\n\n")
            
            f.write("Conclusions:\n")
            for conclusion in report.get('conclusions', []):
                f.write(f"  • {conclusion}\n")
            
            f.write("\nRecommendations:\n")
            for recommendation in report.get('recommendations', []):
                f.write(f"  • {recommendation}\n")
        
        print(f"📄 Summary saved to: {filename}")

def main():
    """Main function"""
    print("Final Performance Report Generator")
    print("=" * 40)
    
    generator = ReportGenerator()
    
    if generator.load_reports():
        final_report = generator.generate_final_report()
        generator.save_final_report(final_report)
        print("\n✅ Final report generation complete!")
    else:
        print("❌ No analysis reports found. Run profiler_analyzer.py or batch_benchmark.py first.")

if __name__ == "__main__":
    main()