#!/usr/bin/env python3
"""
Compare KLT feature tracking results with tolerance for numerical differences
"""
import sys
import re

def parse_feature_file(filename):
    """Parse KLT feature file and extract feature positions"""
    features = {}
    
    with open(filename, 'r') as f:
        lines = f.readlines()
    
    # Find the start of feature data
    data_start = False
    for i, line in enumerate(lines):
        if line.strip().startswith('--------+'):
            data_start = True
            continue
        
        if not data_start:
            continue
            
        # Parse feature lines
        match = re.match(r'\s*(\d+)\s+\|(.+)', line)
        if match:
            feature_id = int(match.group(1))
            data = match.group(2)
            
            # Extract (x, y) positions for each frame
            positions = re.findall(r'\(\s*([-\d.]+),\s*([-\d.]+)\)', data)
            features[feature_id] = [(float(x), float(y)) for x, y in positions]
    
    return features

def compare_features(cpu_features, gpu_features, tolerance=0.5):
    """
    Compare CPU and GPU features with tolerance
    
    Args:
        cpu_features: Dict of CPU feature positions
        gpu_features: Dict of GPU feature positions
        tolerance: Maximum allowed distance in pixels (default: 0.5)
    
    Returns:
        tuple: (passed, total_comparisons, max_error, stats)
    """
    total = 0
    passed = 0
    max_error = 0.0
    errors = []
    
    for feat_id in cpu_features:
        if feat_id not in gpu_features:
            print(f"⚠️  Feature {feat_id} missing in GPU results")
            continue
        
        cpu_pos = cpu_features[feat_id]
        gpu_pos = gpu_features[feat_id]
        
        if len(cpu_pos) != len(gpu_pos):
            print(f"⚠️  Feature {feat_id} has different number of frames")
            continue
        
        # Compare each frame
        for frame_idx, (cpu_xy, gpu_xy) in enumerate(zip(cpu_pos, gpu_pos)):
            cpu_x, cpu_y = cpu_xy
            gpu_x, gpu_y = gpu_xy
            
            # Skip lost features (marked as -1.0, -1.0)
            if cpu_x < 0 or gpu_x < 0:
                if cpu_x < 0 and gpu_x < 0:
                    # Both lost - OK
                    passed += 1
                    total += 1
                else:
                    # One lost, one tracked - difference
                    print(f"⚠️  Feature {feat_id} frame {frame_idx}: tracking mismatch")
                    total += 1
                continue
            
            # Calculate Euclidean distance
            error = ((cpu_x - gpu_x)**2 + (cpu_y - gpu_y)**2)**0.5
            errors.append(error)
            max_error = max(max_error, error)
            
            total += 1
            if error <= tolerance:
                passed += 1
            else:
                print(f"⚠️  Feature {feat_id} frame {frame_idx}: "
                      f"CPU=({cpu_x:.1f},{cpu_y:.1f}) GPU=({gpu_x:.1f},{gpu_y:.1f}) "
                      f"error={error:.3f}px")
    
    # Calculate statistics
    if errors:
        avg_error = sum(errors) / len(errors)
        errors.sort()
        median_error = errors[len(errors)//2]
        p95_error = errors[int(len(errors)*0.95)] if len(errors) > 20 else max_error
    else:
        avg_error = median_error = p95_error = 0.0
    
    stats = {
        'avg_error': avg_error,
        'median_error': median_error,
        'p95_error': p95_error,
        'max_error': max_error
    }
    
    return passed, total, max_error, stats

def main():
    if len(sys.argv) < 3:
        print("Usage: python3 compare_features.py <cpu_feat.txt> <gpu_feat.txt> [tolerance]")
        sys.exit(1)
    
    cpu_file = sys.argv[1]
    gpu_file = sys.argv[2]
    tolerance = float(sys.argv[3]) if len(sys.argv) > 3 else 0.5
    
    print(f"Comparing features with tolerance: {tolerance} pixels")
    print("="*60)
    
    # Parse feature files
    try:
        cpu_features = parse_feature_file(cpu_file)
        gpu_features = parse_feature_file(gpu_file)
    except Exception as e:
        print(f"❌ Error parsing files: {e}")
        sys.exit(1)
    
    print(f"CPU features: {len(cpu_features)}")
    print(f"GPU features: {len(gpu_features)}")
    print()
    
    # Compare features
    passed, total, max_error, stats = compare_features(cpu_features, gpu_features, tolerance)
    
    # Print results
    print("="*60)
    print("COMPARISON RESULTS:")
    print("="*60)
    print(f"Total comparisons: {total}")
    print(f"Passed:            {passed} ({100*passed/total:.1f}%)")
    print(f"Failed:            {total-passed} ({100*(total-passed)/total:.1f}%)")
    print()
    print(f"Average error:     {stats['avg_error']:.3f} px")
    print(f"Median error:      {stats['median_error']:.3f} px")
    print(f"95th percentile:   {stats['p95_error']:.3f} px")
    print(f"Maximum error:     {stats['max_error']:.3f} px")
    print()
    
    # Determine pass/fail
    pass_rate = passed / total if total > 0 else 0
    
    if pass_rate >= 0.99:  # 99% pass rate
        print("✅ PASS - GPU results match CPU within tolerance")
        print(f"   ({pass_rate*100:.2f}% of features within {tolerance}px)")
        return 0
    elif pass_rate >= 0.95:  # 95% pass rate
        print("⚠️  MARGINAL - Most features match but some outliers exist")
        print(f"   ({pass_rate*100:.2f}% of features within {tolerance}px)")
        return 0
    else:
        print("❌ FAIL - Too many features differ significantly")
        print(f"   (Only {pass_rate*100:.2f}% within {tolerance}px)")
        return 1

if __name__ == '__main__':
    sys.exit(main())
