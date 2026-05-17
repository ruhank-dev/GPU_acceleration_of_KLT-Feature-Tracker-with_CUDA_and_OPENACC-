#!/bin/bash
######################################################################
# Profile All Examples with Nsight Systems and nvprof
# Automatically generates comprehensive performance graphs
######################################################################

set -e

EXAMPLES="example1 example2 example3 example4 example5"
TIMESTAMP=$(date +%Y%m%d_%H%M%S)
REPORT_DIR="out/profiling_report_${TIMESTAMP}"

echo "════════════════════════════════════════════════════════"
echo "🔬 KLT GPU Performance Profiling Suite"
echo "════════════════════════════════════════════════════════"
echo ""
echo "This script will:"
echo "  1. Run all 5 examples on CPU and GPU"
echo "  2. Profile with Nsight Systems"
echo "  3. Profile with nvprof (detailed metrics)"
echo "  4. Generate performance graphs"
echo "  5. Create comprehensive HTML report"
echo ""
echo "Started at: $(date)"
echo "════════════════════════════════════════════════════════"
echo ""

# Step 1: Run all examples normally
echo "📊 Step 1/4: Running all examples (CPU and GPU)..."
echo "─────────────────────────────────────────────────────────"
for ex in $EXAMPLES; do
    echo ""
    echo "  Running $ex..."
    make EXAMPLE=$ex compare > /dev/null 2>&1 || echo "  ⚠️  $ex failed"
done
echo "✅ Completed execution of all examples"
echo ""

# Step 2: Profile with Nsight Systems
echo "📊 Step 2/4: Profiling with Nsight Systems..."
echo "─────────────────────────────────────────────────────────"
for ex in $EXAMPLES; do
    echo ""
    echo "  Profiling $ex with Nsight Systems..."
    make EXAMPLE=$ex profile_nsys > /dev/null 2>&1 || echo "  ⚠️  Nsight profiling failed for $ex"
done
echo "✅ Completed Nsight Systems profiling"
echo ""

# Step 3: Profile with nvprof
echo "📊 Step 3/4: Profiling with nvprof (detailed metrics)..."
echo "─────────────────────────────────────────────────────────"
for ex in $EXAMPLES; do
    echo ""
    echo "  Profiling $ex with nvprof..."
    make EXAMPLE=$ex profile_nvprof > /dev/null 2>&1 || echo "  ⚠️  nvprof failed for $ex"
done
echo "✅ Completed nvprof profiling"
echo ""

# Step 4: Generate graphs
echo "📊 Step 4/4: Generating performance graphs..."
echo "─────────────────────────────────────────────────────────"
python3 generate_all_graphs.py
echo "✅ Completed graph generation"
echo ""

# Create summary report
echo "════════════════════════════════════════════════════════"
echo "📈 PROFILING SUMMARY"
echo "════════════════════════════════════════════════════════"
echo ""

mkdir -p "$REPORT_DIR"

# Copy all graphs to report directory
echo "📁 Collecting results..."
for ex in $EXAMPLES; do
    if [ -d "out/${ex}_graphs" ]; then
        cp -r "out/${ex}_graphs" "$REPORT_DIR/"
        echo "  ✓ Copied ${ex} graphs"
    fi
done

if [ -d "out/all_examples_comparison" ]; then
    cp -r "out/all_examples_comparison" "$REPORT_DIR/"
    echo "  ✓ Copied comparison graphs"
fi

# Generate HTML report
cat > "$REPORT_DIR/index.html" << 'EOF'
<!DOCTYPE html>
<html>
<head>
    <title>KLT GPU Profiling Report</title>
    <style>
        body {
            font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
            margin: 0;
            padding: 20px;
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        }
        .container {
            max-width: 1400px;
            margin: 0 auto;
            background: white;
            padding: 30px;
            border-radius: 10px;
            box-shadow: 0 10px 40px rgba(0,0,0,0.3);
        }
        h1 {
            color: #2c3e50;
            border-bottom: 4px solid #3498db;
            padding-bottom: 10px;
        }
        h2 {
            color: #34495e;
            margin-top: 40px;
            border-left: 5px solid #3498db;
            padding-left: 15px;
        }
        h3 {
            color: #7f8c8d;
            margin-top: 30px;
        }
        .summary {
            background: #ecf0f1;
            padding: 20px;
            border-radius: 8px;
            margin: 20px 0;
        }
        .graph-grid {
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(600px, 1fr));
            gap: 20px;
            margin: 20px 0;
        }
        .graph-item {
            background: #f8f9fa;
            padding: 15px;
            border-radius: 8px;
            box-shadow: 0 2px 10px rgba(0,0,0,0.1);
        }
        .graph-item img {
            width: 100%;
            height: auto;
            border-radius: 5px;
        }
        .graph-title {
            font-weight: bold;
            color: #2c3e50;
            margin-bottom: 10px;
            font-size: 16px;
        }
        .metric {
            display: inline-block;
            background: #3498db;
            color: white;
            padding: 10px 20px;
            border-radius: 5px;
            margin: 5px;
            font-weight: bold;
        }
        .timestamp {
            color: #7f8c8d;
            font-size: 14px;
            text-align: right;
        }
        .file-list {
            background: #2c3e50;
            color: #ecf0f1;
            padding: 15px;
            border-radius: 5px;
            font-family: 'Courier New', monospace;
            font-size: 13px;
        }
        .success { color: #27ae60; font-weight: bold; }
        .warning { color: #f39c12; font-weight: bold; }
        a {
            color: #3498db;
            text-decoration: none;
        }
        a:hover {
            text-decoration: underline;
        }
    </style>
</head>
<body>
    <div class="container">
        <h1>🔬 KLT GPU Performance Profiling Report</h1>
        <p class="timestamp">Generated: TIMESTAMP_PLACEHOLDER</p>
        
        <div class="summary">
            <h2>📊 Overview</h2>
            <p>This report contains comprehensive profiling results for all 5 KLT examples:</p>
            <ul>
                <li><strong>CPU vs GPU execution time comparisons</strong></li>
                <li><strong>Memory usage analysis</strong></li>
                <li><strong>GPU kernel performance breakdown</strong></li>
                <li><strong>GPU utilization metrics (occupancy, SM efficiency)</strong></li>
                <li><strong>Cross-example performance comparison</strong></li>
            </ul>
        </div>

        <h2>🎯 Overall Performance Comparison</h2>
        <div class="graph-grid">
            <div class="graph-item">
                <div class="graph-title">Execution Time Across All Examples</div>
                <img src="all_examples_comparison/all_execution_times.png" alt="Execution Times">
            </div>
            <div class="graph-item">
                <div class="graph-title">GPU Speedup Analysis</div>
                <img src="all_examples_comparison/speedup_comparison.png" alt="Speedup">
            </div>
            <div class="graph-item">
                <div class="graph-title">Memory Usage Comparison</div>
                <img src="all_examples_comparison/memory_comparison.png" alt="Memory">
            </div>
            <div class="graph-item">
                <div class="graph-title">Performance Summary Table</div>
                <img src="all_examples_comparison/summary_table.png" alt="Summary">
            </div>
        </div>

        <h2>📈 Individual Example Results</h2>
        
        EXAMPLES_PLACEHOLDER

        <h2>📂 Profiling Data Files</h2>
        <div class="summary">
            <h3>Nsight Systems Profiles</h3>
            <ul>
                NSYS_FILES_PLACEHOLDER
            </ul>
            
            <h3>nvprof Results</h3>
            <ul>
                NVPROF_FILES_PLACEHOLDER
            </ul>
            
            <p><strong>To view Nsight profiles:</strong></p>
            <div class="file-list">
nsys-ui out/example1_nsys_profile/example1_nsys.qdrep
            </div>
        </div>

        <h2>🔧 Commands Used</h2>
        <div class="file-list">
# Run all examples with profiling
make profile_all_examples

# View specific example profile
make EXAMPLE=example1 view_nsys
make EXAMPLE=example1 view_nvprof

# Open profile in GUI
make EXAMPLE=example1 open_nsys

# Generate graphs
python3 generate_all_graphs.py
        </div>
    </div>
</body>
</html>
EOF

# Build examples section
EXAMPLES_HTML=""
for ex in $EXAMPLES; do
    EXAMPLES_HTML+="
        <h3>🔷 $ex</h3>
        <div class=\"graph-grid\">
            <div class=\"graph-item\">
                <div class=\"graph-title\">Execution Time</div>
                <img src=\"${ex}_graphs/execution_time.png\" alt=\"$ex Execution Time\">
            </div>
            <div class=\"graph-item\">
                <div class=\"graph-title\">Memory Usage</div>
                <img src=\"${ex}_graphs/memory_usage.png\" alt=\"$ex Memory\">
            </div>
            <div class=\"graph-item\">
                <div class=\"graph-title\">GPU Kernel Performance</div>
                <img src=\"${ex}_graphs/kernel_times.png\" alt=\"$ex Kernels\">
            </div>
            <div class=\"graph-item\">
                <div class=\"graph-title\">GPU Utilization</div>
                <img src=\"${ex}_graphs/gpu_utilization.png\" alt=\"$ex Utilization\">
            </div>
        </div>
    "
done

# Build file lists
NSYS_FILES=""
NVPROF_FILES=""
for ex in $EXAMPLES; do
    if [ -f "out/${ex}_nsys_profile/${ex}_nsys.qdrep" ]; then
        NSYS_FILES+="<li class=\"success\">✓ out/${ex}_nsys_profile/${ex}_nsys.qdrep</li>\n"
    else
        NSYS_FILES+="<li class=\"warning\">⚠️ ${ex} profile not found</li>\n"
    fi
    
    if [ -f "out/${ex}_nvprof_profile/nvprof_trace.txt" ]; then
        NVPROF_FILES+="<li class=\"success\">✓ out/${ex}_nvprof_profile/nvprof_trace.txt</li>\n"
    else
        NVPROF_FILES+="<li class=\"warning\">⚠️ ${ex} nvprof results not found</li>\n"
    fi
done

# Replace placeholders
sed -i "s|TIMESTAMP_PLACEHOLDER|$(date)|g" "$REPORT_DIR/index.html"
sed -i "s|EXAMPLES_PLACEHOLDER|$EXAMPLES_HTML|g" "$REPORT_DIR/index.html"
echo -e "$NSYS_FILES" | sed -i '/NSYS_FILES_PLACEHOLDER/r /dev/stdin' "$REPORT_DIR/index.html"
sed -i 's|NSYS_FILES_PLACEHOLDER||g' "$REPORT_DIR/index.html"
echo -e "$NVPROF_FILES" | sed -i '/NVPROF_FILES_PLACEHOLDER/r /dev/stdin' "$REPORT_DIR/index.html"
sed -i 's|NVPROF_FILES_PLACEHOLDER||g' "$REPORT_DIR/index.html"

echo ""
echo "════════════════════════════════════════════════════════"
echo "✅ PROFILING COMPLETE!"
echo "════════════════════════════════════════════════════════"
echo ""
echo "📁 Report saved to: $REPORT_DIR/"
echo ""
echo "🌐 View HTML report:"
echo "   firefox $REPORT_DIR/index.html"
echo "   (or open index.html in any browser)"
echo ""
echo "📊 Individual result directories:"
for ex in $EXAMPLES; do
    echo "   • out/${ex}_graphs/"
done
echo "   • out/all_examples_comparison/"
echo ""
echo "🔬 Raw profiling data:"
for ex in $EXAMPLES; do
    echo "   • out/${ex}_nsys_profile/"
    echo "   • out/${ex}_nvprof_profile/"
done
echo ""
echo "Finished at: $(date)"
echo "════════════════════════════════════════════════════════"
