#!/bin/bash
NUM_RUNS=10
> results_cold.txt
> results_warm.txt

echo "╔════════════════════════════════════════════════════════════╗"
echo "║         KLT FEATURE TRACKER - COLD/WARM BENCHMARK          ║"
echo "╚════════════════════════════════════════════════════════════╝"
echo ""

echo "Building once..."
make clean_all > /dev/null 2>&1
make EXAMPLE=example3 build_both > /dev/null 2>&1

if [ ! -f "example3_gpu" ]; then
    echo "❌ ERROR: example3_gpu not built!"
    exit 1
fi
echo "✅ Build successful"
echo ""

# ============================================================================
# Phase 1: COLD START
# ============================================================================
echo "Phase 1: Cold start measurements (GPU context reset each run)..."
for ((i=1; i<=NUM_RUNS; i++)); do
    echo -n "  Cold run #$i... "
    
    # Kill GPU processes to force fresh context
    pkill -9 example3_gpu 2>/dev/null || true
    sleep 0.5
    
    # Clean output directory
    rm -rf out/example3_gpu
    
    # Run GPU version
    make EXAMPLE=example3 run_only_gpu > /dev/null 2>&1
    
    # Extract timing from the actual output file
    if [ -f "out/example3_gpu/output.txt" ]; then
        TIMING=$(grep "GPU_TIME:" out/example3_gpu/output.txt)
        if [ -n "$TIMING" ]; then
            echo "$TIMING" >> results_cold.txt
            echo "✓ $(echo $TIMING | awk '{print $2, $3}')"
        else
            echo "⚠️  No timing found"
        fi
    else
        echo "❌ Output file not found!"
    fi
done

echo ""

# ============================================================================
# Phase 2: WARM START
# ============================================================================
echo "Phase 2: Warm start measurements (GPU context reused)..."
for ((i=1; i<=NUM_RUNS; i++)); do
    echo -n "  Warm run #$i... "
    
    # Clean output directory (but don't kill process)
    rm -rf out/example3_gpu
    
    # Run GPU version
    make EXAMPLE=example3 run_only_gpu > /dev/null 2>&1
    
    # Extract timing
    if [ -f "out/example3_gpu/output.txt" ]; then
        TIMING=$(grep "GPU_TIME:" out/example3_gpu/output.txt)
        if [ -n "$TIMING" ]; then
            echo "$TIMING" >> results_warm.txt
            echo "✓ $(echo $TIMING | awk '{print $2, $3}')"
        else
            echo "⚠️  No timing found"
        fi
    else
        echo "❌ Output file not found!"
    fi
done

echo ""
echo "╔════════════════════════════════════════════════════════════╗"
echo "║                    ANALYSIS                                ║"
echo "╚════════════════════════════════════════════════════════════╝"
echo ""

# ============================================================================
# COLD START ANALYSIS
# ============================================================================
echo "╔════════════════════════════════════════════════════════════╗"
echo "║              COLD START STATISTICS                         ║"
echo "╚════════════════════════════════════════════════════════════╝"

if [ -s results_cold.txt ]; then
    awk '{print $2}' results_cold.txt | \
    awk 'BEGIN {count=0; sum=0; sumsq=0}
    {
        count++
        sum += $1
        sumsq += $1*$1
        times[count] = $1
        if(count==1) {min=max=$1}
        if($1 < min) min=$1
        if($1 > max) max=$1
    }
    END {
        if(count > 0) {
            avg = sum/count
            variance = (sumsq/count) - (avg*avg)
            stddev = sqrt(variance > 0 ? variance : 0)
            
            printf "  Runs:      %d\n", count
            printf "  Mean:      %.4f seconds\n", avg
            printf "  Stddev:    %.4f seconds\n", stddev
            printf "  Min:       %.4f seconds\n", min
            printf "  Max:       %.4f seconds\n", max
            printf "  CV:        %.2f%%\n", (avg > 0 ? (stddev/avg*100) : 0)
            printf "\n  Individual timings:\n"
            for(i=1; i<=count; i++) {
                printf "    Run %2d: %.4f s", i, times[i]
                if(i==1) printf " (coldest)"
                printf "\n"
            }
        } else {
            print "  ❌ No data collected"
        }
    }'
else
    echo "  ❌ ERROR: No cold start data!"
    echo "  File: results_cold.txt is empty or missing"
fi

echo ""

# ============================================================================
# WARM START ANALYSIS
# ============================================================================
echo "╔════════════════════════════════════════════════════════════╗"
echo "║              WARM START STATISTICS                         ║"
echo "╚════════════════════════════════════════════════════════════╝"

if [ -s results_warm.txt ]; then
    awk '{print $2}' results_warm.txt | \
    awk 'BEGIN {count=0; sum=0; sumsq=0}
    {
        count++
        sum += $1
        sumsq += $1*$1
        times[count] = $1
        if(count==1) {min=max=$1}
        if($1 < min) min=$1
        if($1 > max) max=$1
    }
    END {
        if(count > 0) {
            avg = sum/count
            variance = (sumsq/count) - (avg*avg)
            stddev = sqrt(variance > 0 ? variance : 0)
            
            printf "  Runs:      %d\n", count
            printf "  Mean:      %.4f seconds\n", avg
            printf "  Stddev:    %.4f seconds\n", stddev
            printf "  Min:       %.4f seconds\n", min
            printf "  Max:       %.4f seconds\n", max
            printf "  CV:        %.2f%%\n", (avg > 0 ? (stddev/avg*100) : 0)
            printf "\n  Individual timings:\n"
            for(i=1; i<=count; i++) {
                printf "    Run %2d: %.4f s\n", i, times[i]
            }
        } else {
            print "  ❌ No data collected"
        }
    }'
else
    echo "  ❌ ERROR: No warm start data!"
    echo "  File: results_warm.txt is empty or missing"
fi

echo ""

# ============================================================================
# COMPARATIVE ANALYSIS
# ============================================================================
echo "╔════════════════════════════════════════════════════════════╗"
echo "║              COMPARATIVE ANALYSIS                          ║"
echo "╚════════════════════════════════════════════════════════════╝"

if [ -s results_cold.txt ] && [ -s results_warm.txt ]; then
    COLD_AVG=$(awk '{print $2}' results_cold.txt | awk '{sum+=$1; count++} END {if(count>0) print sum/count; else print 0}')
    WARM_AVG=$(awk '{print $2}' results_warm.txt | awk '{sum+=$1; count++} END {if(count>0) print sum/count; else print 0}')
    
    echo "  Cold Start Average: $COLD_AVG seconds"
    echo "  Warm Start Average: $WARM_AVG seconds"
    echo ""
    
    # Calculate overhead (requires bc)
    if command -v bc &> /dev/null; then
        OVERHEAD=$(echo "scale=4; $COLD_AVG - $WARM_AVG" | bc -l)
        OVERHEAD_PCT=$(echo "scale=2; if($COLD_AVG > 0) ($OVERHEAD / $COLD_AVG) * 100 else 0" | bc -l)
        echo "  Initialization Overhead: $OVERHEAD seconds ($OVERHEAD_PCT%)"
        echo ""
        echo "  💡 The first run is ${OVERHEAD}s slower due to:"
        echo "     • GPU driver initialization"
        echo "     • CUDA context creation"
        echo "     • Memory pool allocation"
        echo "     • Kernel compilation/loading"
    fi
else
    echo "  ⚠️  Insufficient data for comparison"
fi

echo ""
echo "╔════════════════════════════════════════════════════════════╗"
echo "║              RECOMMENDATIONS                               ║"
echo "╚════════════════════════════════════════════════════════════╝"
echo "  📊 For CCP Report:"
echo "     • Report WARM START performance (steady-state)"
echo "     • Mention cold start overhead in methodology"
echo "     • Use CV (Coefficient of Variation) to show consistency"
echo ""
echo "  📁 Raw data saved in:"
echo "     • results_cold.txt"
echo "     • results_warm.txt"
echo ""
