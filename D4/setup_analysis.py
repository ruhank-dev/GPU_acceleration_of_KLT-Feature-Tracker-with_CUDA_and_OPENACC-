#!/usr/bin/env python3
"""
Setup and validation script for performance analysis
"""

import subprocess
import sys
from pathlib import Path

def run_command(cmd, desc):
    """Run a command and return success"""
    print(f"🔧 {desc}...")
    try:
        result = subprocess.run(cmd, shell=True, capture_output=True, text=True)
        if result.returncode == 0:
            print("   ✅ Success")
            return True
        else:
            print(f"   ❌ Failed: {result.stderr}")
            return False
    except Exception as e:
        print(f"   ❌ Error: {e}")
        return False

def main():
    print("🚀 Performance Analysis Setup")
    print("=" * 40)
    
    # Fix clock skew first
    print("⏰ Fixing clock skew...")
    subprocess.run("sudo hwclock -s 2>/dev/null || true", shell=True)
    
    # Build everything
    success = True
    success &= run_command("make clean_all", "Cleaning previous builds")
    success &= run_command("make build_both EXAMPLE=example3", "Building CPU and GPU versions")
    
    # Verify binaries
    print("\n📋 Verification:")
    if Path("example3_gpu").exists():
        print("   ✅ example3_gpu - Built")
    else:
        print("   ❌ example3_gpu - Missing")
        success = False
        
    if Path("example3_cpu").exists():
        print("   ✅ example3_cpu - Built") 
    else:
        print("   ❌ example3_cpu - Missing")
        success = False
    
    if success:
        print("\n✅ Setup completed successfully!")
        print("\nNext steps:")
        print("1. Run GPU benchmark: python3 batch_benchmark.py 5")
        print("2. Run full analysis: make full_analysis EXAMPLE=example3")
    else:
        print("\n❌ Setup failed! Check the errors above.")
        sys.exit(1)

if __name__ == "__main__":
    main()