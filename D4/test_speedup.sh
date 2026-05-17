#!/bin/bash
# Test script to verify speedup calculation

echo "🧪 Testing Speedup Calculator"
echo "=============================="
echo ""

# Check if output files exist
CPU_OUT="out/example3_cpu/output.txt"
GPU_OUT="out/example3_gpu/output.txt"

if [ ! -f "$CPU_OUT" ]; then
    echo "❌ CPU output not found: $CPU_OUT"
    echo "   Run: make EXAMPLE=example3 run_cpu"
    exit 1
fi

if [ ! -f "$GPU_OUT" ]; then
    echo "❌ GPU output not found: $GPU_OUT"
    echo "   Run: make EXAMPLE=example3 run_gpu"
    exit 1
fi

echo "✅ Found output files"
echo ""

# Extract key metrics
echo "📊 Extracting metrics..."
echo ""

CPU_TIME=$(grep "CPU_TIME:" "$CPU_OUT" | awk '{print $2}')
GPU_TIME=$(grep "GPU_TIME:" "$GPU_OUT" | awk '{print $2}')
GPU_KERNEL=$(grep "GPU KERNEL EXECUTION TIME:" "$GPU_OUT" | awk '{print $5}' | sed 's/s//')

echo "CPU Wall Time:    $CPU_TIME seconds"
echo "GPU Wall Time:    $GPU_TIME seconds"
echo "GPU Kernel Time:  $GPU_KERNEL seconds"
echo ""

# Check if we got all values
if [ -z "$CPU_TIME" ]; then
    echo "⚠️  Warning: Could not extract CPU time from $CPU_OUT"
    echo ""
    echo "Expected format: CPU_TIME: X.XXXX seconds"
    echo ""
    echo "Last 10 lines of CPU output:"
    tail -10 "$CPU_OUT"
    exit 1
fi

if [ -z "$GPU_TIME" ]; then
    echo "⚠️  Warning: Could not extract GPU time from $GPU_OUT"
    echo ""
    echo "Expected format: GPU_TIME: X.XXXX seconds"
    echo ""
    echo "Last 10 lines of GPU output:"
    tail -10 "$GPU_OUT"
    exit 1
fi

if [ -z "$GPU_KERNEL" ]; then
    echo "⚠️  Warning: Could not extract GPU kernel time from $GPU_OUT"
    echo "   This is okay - speedup.py will extract it differently"
    echo ""
fi

# Run speedup calculator
echo "🚀 Running speedup calculator..."
echo "================================"
echo ""

python3 speedup.py "$CPU_OUT" "$GPU_OUT"

echo ""
echo "✅ Test complete!"
