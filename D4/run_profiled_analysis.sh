#!/bin/bash
# run_profiled_analysis.sh - Run profiled analysis with warmup iterations

NUM_RUNS=5
NSYS_DIR="out/example3_nsys_profile"
CPU_OUTPUT="out/cpu/output.txt"
GPU_OUTPUT="out/gpu/output.txt"

echo "🔬 Profiled Performance Analysis"
echo "================================"

# Clean and build
make clean_all > /dev/null 2>&1
echo "1. Building versions..."
make build_both EXAMPLE=example3 > /dev/null 2>&1

# Run with profiler
echo "2. Running with NSight profiler..."
make profile_nsys EXAMPLE=example3 > /dev/null 2>&1

# Run analysis
echo "3. Analyzing profiler data..."
python3 profiler_analyzer.py "$NSYS_DIR" "$CPU_OUTPUT" "$GPU_OUTPUT"

echo ""
echo "✅ Profiled analysis complete!"