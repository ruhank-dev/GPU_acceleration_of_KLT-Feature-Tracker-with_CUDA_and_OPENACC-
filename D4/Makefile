	######################################################################
# V3 Makefile - GPU Accelerated KLT with Memory Pool
######################################################################
SHELL := /bin/bash

######################################################################
# Compilers
CC = gcc
NVCC = nvcc
NVC = nvc
# Line 13 - Change from cc86 to cc89:
ACCFLAGS = -O3 -acc=gpu -gpu=cc86 -Minfo=accel -g


######################################################################
# Flags
CFLAGS_GPU = -O0 -Wall -g -DUSE_GPU
CFLAGS_CPU = -O0 -Wall -g
# Universal version (works on RTX 20xx, 30xx, 40xx):
# Change Makefile line 17:
# Line 17:
# Line 17 - Use sm_86 for CUDA 12.4 + RTX 4050:
NVCCFLAGS = -O0 --compiler-options -Wall -arch=compute_86 -code=sm_86,sm_89
#NVCCFLAGS = -O0 -g --compiler-options -Wall -arch=compute_86 -code=sm_86 -lineinfo -rdc=true

######################################################################
# Sources
CPU_SRC = error.c pnmio.c pyramid_wrapper.c klt.c klt_util.c writeFeatures.c \
          selectgoodfeatures_modified.c trackFeatures.c storeFeatures.c convolve.c \
          feature_ops_wrapper.c test_streams.c

GPU_SRC = gpu_memory_pool.cu pyramid_gpu.cu convolve_gpu.cu \
          convolve_separable_gpu.cu feature_ops_gpu.cu gpu_stats_unified.cu \
          convolve_gpu_shared.cu

# V4 sources
OPENACC_SRC = convolve_openacc.c pyramid_openacc.c feature_ops_openacc.c gpu_stats_unified.c
######################################################################
# Object files
CPU_OBJ_CPU = $(CPU_SRC:.c=_cpu.o)
CPU_OBJ_GPU = $(CPU_SRC:.c=_gpu.o)
GPU_OBJ = $(GPU_SRC:.cu=_kernel.o)

######################################################################
# Library
LIB_CPU = -L/usr/local/lib -L/usr/lib -lm
LIB_GPU = -L/usr/local/lib -L/usr/lib -lm -lcudart

######################################################################
# Current example
EXAMPLE = example3

######################################################################
# All examples
EXAMPLES = example1 example2 example3 example4 example5

######################################################################
# Output directories
OUTDIR_GPU = out/$(EXAMPLE)_gpu
OUTDIR_CPU = out/$(EXAMPLE)_cpu
OUTDIR_OPENACC = out/$(EXAMPLE)_openacc
OUTDIR_NSYS = out/$(EXAMPLE)_nsys_profile
OUTDIR_NVPROF = out/$(EXAMPLE)_nvprof_profile

######################################################################
# Define dependencies between examples
EXAMPLE_DEPS_example4 = example3:features.txt
EXAMPLE_DEPS_example5 = example3:features.txt

######################################################################
# Default target
all: compare

######################################################################
# Build GPU version
%_gpu.o: %.c
	@echo "🔧 Compiling $< (GPU mode with -DUSE_GPU)"
	$(CC) -c $(CFLAGS_GPU) $< -o $@


gpu_memory_pool_kernel.o: gpu_memory_pool.cu
	@echo "Compiling GPU memory pool (MEMORY ONLY)"
	$(NVCC) -c $(NVCCFLAGS) -D__GPU_MEMORY_POOL_CU__ $< -o $@

pyramid_gpu_kernel.o: pyramid_gpu.cu
	@echo "Compiling pyramid GPU (PYRAMID COMPUTATION)"
	$(NVCC) -c $(NVCCFLAGS) -D__PYRAMID_GPU_CU__ $< -o $@

convolve_gpu_kernel.o: convolve_gpu.cu
	@echo "Compiling convolution GPU"
	$(NVCC) -c $(NVCCFLAGS) -D__CONVOLVE_GPU_CU__ $< -o $@

convolve_separable_gpu_kernel.o: convolve_separable_gpu.cu
	@echo "Compiling separable convolution GPU"
	$(NVCC) -c $(NVCCFLAGS) -D__CONVOLVE_SEP_GPU_CU__ $< -o $@

feature_ops_gpu_kernel.o: feature_ops_gpu.cu
	@echo "Compiling feature operations GPU"
	$(NVCC) -c $(NVCCFLAGS) -D__FEATURE_OPS_GPU_CU__ $< -o $@

gpu_stats_unified_kernel.o: gpu_stats_unified.cu
	@echo "Compiling unified GPU stats"
	$(NVCC) -c $(NVCCFLAGS) -D__GPU_STATS_UNIFIED_CU__ $< -o $@	
	
%_kernel.o: %.cu
	@echo "Compiling CUDA kernel $<"
	$(NVCC) -c $(NVCCFLAGS) $< -o $@	
	
convolve_gpu_shared_kernel.o: convolve_gpu_shared.cu
	@echo "🚀 Compiling shared memory convolution GPU"
	$(NVCC) -c $(NVCCFLAGS) -D__CONVOLVE_SHARED_GPU_CU__ $< -o $@

libklt_gpu.a: $(CPU_OBJ_GPU) $(GPU_OBJ)
	@echo "===== Building GPU library (with shared memory) ====="
	ar rcs libklt_gpu.a \
		$(CPU_OBJ_GPU) \
		gpu_memory_pool_kernel.o \
		pyramid_gpu_kernel.o \
		convolve_gpu_kernel.o \
		convolve_separable_gpu_kernel.o \
		feature_ops_gpu_kernel.o \
		gpu_stats_unified_kernel.o \
		convolve_gpu_shared_kernel.o
	@echo "✅ libklt_gpu.a created with shared memory"

build_gpu: libklt_gpu.a
	@echo "===== Building $(EXAMPLE) (GPU) ====="
	@mkdir -p $(OUTDIR_GPU)
	$(NVCC) -O0 -g -DUSE_GPU -rdc=true -o $(EXAMPLE)_gpu $(EXAMPLE).c \
		-L. -lklt_gpu \
		-lcudadevrt $(LIB_GPU)
	@echo "✅ $(EXAMPLE)_gpu built successfully"

build_v4: $(CPU_SRC) $(V4_SRC)
	@echo "===== Building V4 (OpenACC) ====="
	@mkdir -p out/example3_v4
	$(NVC) -DUSE_OPENACC $(ACCFLAGS) -o example3_v4 \
		example3.c $(CPU_SRC) $(V4_SRC) $(LIB_CPU)
	@echo "✅ example3_v4 built successfully"
######################################################################
# Build CPU version
%_cpu.o: %.c
	@echo "Compiling $< (CPU mode)"
	$(CC) -c $(CFLAGS_CPU) $< -o $@

libklt_cpu.a: $(CPU_OBJ_CPU)
	@echo "===== Building CPU library ====="
	ar rcs libklt_cpu.a $(CPU_OBJ_CPU)
	@echo "✅ libklt_cpu.a created"

build_cpu: libklt_cpu.a
	@echo "===== Building $(EXAMPLE) (CPU) ====="
	@mkdir -p $(OUTDIR_CPU)
	$(CC) $(CFLAGS_CPU) -o $(EXAMPLE)_cpu $(EXAMPLE).c -L. -lklt_cpu $(LIB_CPU)
	@echo "✅ $(EXAMPLE)_cpu built successfully"

%_openacc.o: %.c
	@echo "🔧 Compiling $< (OpenACC mode with -DUSE_OPENACC)"
	$(NVC) -c $(ACCFLAGS) -DUSE_OPENACC $< -o $@

build_openacc:
	@echo "===== Building $(EXAMPLE) (OpenACC) ====="
	@mkdir -p $(OUTDIR_OPENACC)
	$(NVC) $(ACCFLAGS) -DUSE_OPENACC -o $(EXAMPLE)_openacc \
		$(EXAMPLE).c $(CPU_SRC) $(OPENACC_SRC) $(LIB_CPU)
	@echo "✅ $(EXAMPLE)_openacc built successfully"

######################################################################
# Function to copy dependencies
define copy_dependencies
	@if [ -n "$(EXAMPLE_DEPS_$(EXAMPLE))" ]; then \
		echo "📦 Copying dependencies for $(EXAMPLE)..."; \
		DEP_INFO="$(EXAMPLE_DEPS_$(EXAMPLE))"; \
		DEP_EXAMPLE=$${DEP_INFO%%:*}; \
		DEP_FILES=$${DEP_INFO##*:}; \
		for file in $$DEP_FILES; do \
			if [ -f "out/$${DEP_EXAMPLE}_$(1)/$$file" ]; then \
				cp "out/$${DEP_EXAMPLE}_$(1)/$$file" "$(2)/"; \
				echo "  ✓ Copied $$file from $${DEP_EXAMPLE}_$(1)"; \
			else \
				echo "  ⚠️  Warning: $$file not found in out/$${DEP_EXAMPLE}_$(1)/"; \
			fi; \
		done; \
	fi
endef
build_both: build_gpu build_cpu
	@echo ""
	@echo "═══════════════════════════════════════"
	@echo "✅ Both versions built successfully!"
	@echo "═══════════════════════════════════════"
	@echo ""

# Run ONLY (no building)
run_only_gpu:
	@echo ""
	@echo "===== Running $(EXAMPLE) (GPU - NO REBUILD) ====="
	@mkdir -p $(OUTDIR_GPU)
	@cp img*.pgm $(OUTDIR_GPU)/ 2>/dev/null || true
	@if [ ! -f "$(EXAMPLE)_gpu" ]; then \
		echo "❌ $(EXAMPLE)_gpu not found! Run 'make build_gpu' first."; \
		exit 1; \
	fi
	@cd $(OUTDIR_GPU) && \
	/usr/bin/time -f "GPU_TIME: %e seconds (Wall) | %U seconds (CPU) | %M KB (Memory)" \
	../../$(EXAMPLE)_gpu > output.txt 2>&1 || (echo "❌ GPU execution failed"; exit 1)
	@echo "✅ GPU version completed"

run_only_cpu:
	@echo ""
	@echo "===== Running $(EXAMPLE) (CPU - NO REBUILD) ====="
	@mkdir -p $(OUTDIR_CPU)
	@cp img*.pgm $(OUTDIR_CPU)/ 2>/dev/null || true
	@if [ ! -f "$(EXAMPLE)_cpu" ]; then \
		echo "❌ $(EXAMPLE)_cpu not found! Run 'make build_cpu' first."; \
		exit 1; \
	fi
	@cd $(OUTDIR_CPU) && \
	/usr/bin/time -f "CPU_TIME: %e seconds (Wall) | %U seconds (CPU) | %M KB (Memory)" \
	../../$(EXAMPLE)_cpu > output.txt 2>&1 || (echo "❌ CPU execution failed"; exit 1)
	@echo "✅ CPU version completed"

# Compare WITHOUT rebuilding
compare_fast: run_only_cpu run_only_gpu run_only_openacc
	@echo ""
	@echo "============================================================"
	@echo "     CPU vs CUDA vs OpenACC PERFORMANCE COMPARISON"
	@echo "     (NO REBUILD - Fast comparison)"
	@echo "============================================================"
	@echo ""
	@echo "TIMING RESULTS:"
	@echo "---------------"
	@grep "CPU_TIME:" $(OUTDIR_CPU)/output.txt || echo "  ⚠️  CPU timing not found"
	@grep "GPU_TIME:" $(OUTDIR_GPU)/output.txt || echo "  ⚠️  GPU timing not found"
	@grep "OPENACC_TIME:" $(OUTDIR_OPENACC)/output.txt || echo "  ⚠️  OpenACC timing not found"
	@echo ""
	@echo "TRIPLE SPEEDUP CALCULATION:"
	@echo "-------------------------"
	@python3 compare_three_versions.py || \
		echo "⚠️  Could not calculate speedup"
	@echo ""

build_all: build_cpu build_gpu build_openacc
	@echo ""
	@echo "═══════════════════════════════════════════════════════════"
	@echo "✅ All three versions built successfully!"
	@echo "   - CPU version:     $(EXAMPLE)_cpu"
	@echo "   - CUDA version:    $(EXAMPLE)_gpu"
	@echo "   - OpenACC version: $(EXAMPLE)_openacc"
	@echo "═══════════════════════════════════════════════════════════"
	@echo ""
# Run multiple times WITHOUT rebuilding
benchmark_all: build_all
	@echo ""
	@echo "╔══════════════════════════════════════════════════════════╗"
	@echo "║    COMPREHENSIVE BENCHMARK: 10 Iterations Each           ║"
	@echo "║    CPU vs CUDA vs OpenACC                                ║"
	@echo "╚══════════════════════════════════════════════════════════╝"
	@echo ""
	@rm -f /tmp/cpu_times.txt /tmp/gpu_times.txt /tmp/openacc_times.txt
	@rm -f /tmp/gpu_kernel_times.txt /tmp/openacc_kernel_times.txt
	@touch /tmp/cpu_times.txt /tmp/gpu_times.txt /tmp/openacc_times.txt
	@touch /tmp/gpu_kernel_times.txt /tmp/openacc_kernel_times.txt
	@echo "Iteration | CPU Time | CUDA Wall | CUDA Kern | ACC Wall | ACC Kern | Speedup C | Speedup A"
	@echo "----------|----------|-----------|-----------|----------|----------|-----------|----------"
	@for i in 1 2 3 4 5 6 7 8 9 10; do \
		$(MAKE) -s run_only_cpu > /dev/null 2>&1; \
		CPU_T=$$(grep "CPU_TIME:" $(OUTDIR_CPU)/output.txt | awk '{print $$2}'); \
		$(MAKE) -s run_only_gpu > /dev/null 2>&1; \
		GPU_W=$$(grep "GPU_TIME:" $(OUTDIR_GPU)/output.txt | awk '{print $$2}'); \
		GPU_K=$$(grep "GPU KERNEL EXECUTION TIME:" $(OUTDIR_GPU)/output.txt | awk '{print $$5}' | sed 's/s//'); \
		$(MAKE) -s run_only_openacc > /dev/null 2>&1; \
		ACC_W=$$(grep "OPENACC_TIME:" $(OUTDIR_OPENACC)/output.txt | awk '{print $$2}'); \
		ACC_K=$$(grep "OpenACC KERNEL EXECUTION TIME:" $(OUTDIR_OPENACC)/output.txt | awk '{print $$5}' | sed 's/s//'); \
		if [ -n "$$GPU_K" ] && [ -n "$$ACC_K" ] && [ -n "$$CPU_T" ] && [ "$$(echo "$$GPU_K > 0" | bc)" -eq 1 ] && [ "$$(echo "$$ACC_K > 0" | bc)" -eq 1 ]; then \
			SP_C=$$(echo "scale=2; $$CPU_T / $$GPU_K" | bc); \
			SP_A=$$(echo "scale=2; $$CPU_T / $$ACC_K" | bc); \
		else \
			SP_C="N/A"; \
			SP_A="N/A"; \
		fi; \
		printf "%9d | %8s | %9s | %9s | %8s | %8s | %9s | %8s\n" $$i "$$CPU_T" "$$GPU_W" "$$GPU_K" "$$ACC_W" "$$ACC_K" "$$SP_C" "$$SP_A"; \
		echo "$$CPU_T" >> /tmp/cpu_times.txt; \
		echo "$$GPU_W" >> /tmp/gpu_times.txt; \
		echo "$$ACC_W" >> /tmp/openacc_times.txt; \
		[ -n "$$GPU_K" ] && echo "$$GPU_K" >> /tmp/gpu_kernel_times.txt; \
		[ -n "$$ACC_K" ] && echo "$$ACC_K" >> /tmp/openacc_kernel_times.txt; \
	done
	@echo ""
	@echo "╔══════════════════════════════════════════════════════════╗"
	@echo "║                    STATISTICS                            ║"
	@echo "╚══════════════════════════════════════════════════════════╝"
	@echo ""
	@python3 -c "import statistics; \
		cpu = [float(x) for x in open('/tmp/cpu_times.txt').readlines()]; \
		gpu_wall = [float(x) for x in open('/tmp/gpu_times.txt').readlines()]; \
		acc_wall = [float(x) for x in open('/tmp/openacc_times.txt').readlines()]; \
		gpu_kern = [float(x) for x in open('/tmp/gpu_kernel_times.txt').readlines() if x.strip()]; \
		acc_kern = [float(x) for x in open('/tmp/openacc_kernel_times.txt').readlines() if x.strip()]; \
		print(f'CPU Time:'); \
		print(f'  Average: {statistics.mean(cpu):.4f}s'); \
		print(f'  StdDev:  {statistics.stdev(cpu):.4f}s'); \
		print(f'  Min/Max: {min(cpu):.4f}s / {max(cpu):.4f}s'); \
		print(); \
		print(f'CUDA Wall Time:'); \
		print(f'  Average: {statistics.mean(gpu_wall):.4f}s'); \
		print(f'  StdDev:  {statistics.stdev(gpu_wall):.4f}s'); \
		print(f'  Min/Max: {min(gpu_wall):.4f}s / {max(gpu_wall):.4f}s'); \
		print(); \
		print(f'OpenACC Wall Time:'); \
		print(f'  Average: {statistics.mean(acc_wall):.4f}s'); \
		print(f'  StdDev:  {statistics.stdev(acc_wall):.4f}s'); \
		print(f'  Min/Max: {min(acc_wall):.4f}s / {max(acc_wall):.4f}s'); \
		print(); \
		if gpu_kern: \
			print(f'CUDA Kernel Time:'); \
			print(f'  Average: {statistics.mean(gpu_kern):.4f}s'); \
			print(f'  StdDev:  {statistics.stdev(gpu_kern):.4f}s'); \
			print(f'  Min/Max: {min(gpu_kern):.4f}s / {max(gpu_kern):.4f}s'); \
			print(); \
		if acc_kern: \
			print(f'OpenACC Kernel Time:'); \
			print(f'  Average: {statistics.mean(acc_kern):.4f}s'); \
			print(f'  StdDev:  {statistics.stdev(acc_kern):.4f}s'); \
			print(f'  Min/Max: {min(acc_kern):.4f}s / {max(acc_kern):.4f}s'); \
			print(); \
		if gpu_kern and acc_kern: \
			sp_cuda = statistics.mean([c/g for c,g in zip(cpu, gpu_kern)]); \
			sp_acc = statistics.mean([c/a for c,a in zip(cpu, acc_kern)]); \
			print(f'Average Speedups (Computational):'); \
			print(f'  CUDA:    {sp_cuda:.2f}x'); \
			print(f'  OpenACC: {sp_acc:.2f}x'); \
			print(f'  OpenACC/CUDA Ratio: {sp_acc/sp_cuda:.2f}x ({(sp_acc/sp_cuda)*100:.1f}%)'); \
			print(); \
			sp_cuda_wall = statistics.mean([c/w for c,w in zip(cpu, gpu_wall)]); \
			sp_acc_wall = statistics.mean([c/w for c,w in zip(cpu, acc_wall)]); \
			print(f'Average Speedups (End-to-End):'); \
			print(f'  CUDA:    {sp_cuda_wall:.2f}x'); \
			print(f'  OpenACC: {sp_acc_wall:.2f}x')" 2>/dev/null || \
		echo "⚠️  Could not calculate statistics"
	@rm -f /tmp/cpu_times.txt /tmp/gpu_times.txt /tmp/openacc_times.txt
	@rm -f /tmp/gpu_kernel_times.txt /tmp/openacc_kernel_times.txt
	@echo ""
	@echo "✅ Benchmark complete!"

benchmark: build_both
	@echo ""
	@echo "╔══════════════════════════════════════════════════════════╗"
	@echo "║       BENCHMARK: 10 Iterations with Statistics          ║"
	@echo "╚══════════════════════════════════════════════════════════╝"
	@echo ""
	@rm -f /tmp/cpu_times.txt /tmp/gpu_times.txt /tmp/gpu_kernel_times.txt
	@touch /tmp/cpu_times.txt /tmp/gpu_times.txt /tmp/gpu_kernel_times.txt
	@echo "Iteration | CPU Time | GPU Wall | GPU Kernel | Speedup #1 | Speedup #2"
	@echo "----------|----------|----------|------------|------------|------------"
	@for i in 1 2 3 4 5 6 7 8 9 10; do \
		$(MAKE) -s run_only_cpu > /dev/null 2>&1; \
		CPU_T=$$(grep "CPU_TIME:" $(OUTDIR_CPU)/output.txt | awk '{print $$2}'); \
		$(MAKE) -s run_only_gpu > /dev/null 2>&1; \
		GPU_W=$$(grep "GPU_TIME:" $(OUTDIR_GPU)/output.txt | awk '{print $$2}'); \
		GPU_K=$$(grep "GPU KERNEL EXECUTION TIME:" $(OUTDIR_GPU)/output.txt | awk '{print $$5}' | sed 's/s//'); \
		if [ -n "$$GPU_K" ] && [ -n "$$CPU_T" ] && [ "$$(echo "$$GPU_K > 0" | bc)" -eq 1 ]; then \
			SP1=$$(echo "scale=2; $$CPU_T / $$GPU_K" | bc); \
			SP2=$$(echo "scale=2; $$CPU_T / $$GPU_W" | bc); \
		else \
			SP1="N/A"; \
			SP2="N/A"; \
		fi; \
		printf "%9d | %8s | %8s | %10s | %10s | %10s\n" $$i "$$CPU_T" "$$GPU_W" "$$GPU_K" "$$SP1" "$$SP2"; \
		echo "$$CPU_T" >> /tmp/cpu_times.txt; \
		echo "$$GPU_W" >> /tmp/gpu_times.txt; \
		[ -n "$$GPU_K" ] && echo "$$GPU_K" >> /tmp/gpu_kernel_times.txt; \
	done
	@echo ""
	@echo "╔══════════════════════════════════════════════════════════╗"
	@echo "║                    STATISTICS                            ║"
	@echo "╚══════════════════════════════════════════════════════════╝"
	@echo ""
	@python3 -c "import statistics; \
		cpu = [float(x) for x in open('/tmp/cpu_times.txt').readlines()]; \
		gpu_wall = [float(x) for x in open('/tmp/gpu_times.txt').readlines()]; \
		gpu_kern = [float(x) for x in open('/tmp/gpu_kernel_times.txt').readlines() if x.strip()]; \
		print(f'CPU Time:'); \
		print(f'  Average: {statistics.mean(cpu):.4f}s'); \
		print(f'  StdDev:  {statistics.stdev(cpu):.4f}s'); \
		print(f'  Min/Max: {min(cpu):.4f}s / {max(cpu):.4f}s'); \
		print(); \
		print(f'GPU Wall Time:'); \
		print(f'  Average: {statistics.mean(gpu_wall):.4f}s'); \
		print(f'  StdDev:  {statistics.stdev(gpu_wall):.4f}s'); \
		print(f'  Min/Max: {min(gpu_wall):.4f}s / {max(gpu_wall):.4f}s'); \
		print(); \
		if gpu_kern: \
			print(f'GPU Kernel Time:'); \
			print(f'  Average: {statistics.mean(gpu_kern):.4f}s'); \
			print(f'  StdDev:  {statistics.stdev(gpu_kern):.4f}s'); \
			print(f'  Min/Max: {min(gpu_kern):.4f}s / {max(gpu_kern):.4f}s'); \
			print(); \
			sp1 = statistics.mean([c/k for c,k in zip(cpu, gpu_kern)]); \
			sp2 = statistics.mean([c/w for c,w in zip(cpu, gpu_wall)]); \
			print(f'Average Speedups:'); \
			print(f'  Computational (Type 1): {sp1:.2f}x'); \
			print(f'  End-to-End (Type 2):    {sp2:.2f}x'); \
			print(f'  Efficiency:             {(sp2/sp1)*100:.1f}%')" 2>/dev/null || \
		echo "⚠️  Could not calculate statistics"
	@rm -f /tmp/cpu_times.txt /tmp/gpu_times.txt /tmp/gpu_kernel_times.txt
	@echo ""
	@echo "✅ Benchmark complete!"


# Original compare (rebuilds if needed)
compare: run_cpu run_gpu run_openacc
	@echo ""
	@echo "============================================================"
	@echo "     CPU vs CUDA vs OpenACC PERFORMANCE COMPARISON"
	@echo "     (All three versions - Complete Analysis)"
	@echo "============================================================"
	@echo ""
	@python3 compare_three_versions.py
	@echo ""
	@echo "TIMING RESULTS:"
	@echo "---------------"
	@echo ""
	@echo "CPU Performance:"
	@grep "CPU_TIME:" $(OUTDIR_CPU)/output.txt || echo "  ⚠️  CPU timing not found"
	@echo ""
	@echo "GPU (CUDA) Performance:"
	@grep "GPU_TIME:" $(OUTDIR_GPU)/output.txt || echo "  ⚠️  GPU timing not found"
	@echo ""
	@echo "OpenACC Performance:"
	@grep "OPENACC_TIME:" $(OUTDIR_OPENACC)/output.txt || echo "  ⚠️  OpenACC timing not found"
	@echo ""
	@echo "============================================================"
	@echo "KERNEL EXECUTION TIMES (Pure Computation):"
	@echo "============================================================"
	@echo ""
	@echo "CPU Kernel Time:"
	@grep -A 1 "Total execution time" $(OUTDIR_CPU)/output.txt 2>/dev/null || echo "  N/A"
	@echo ""
	@echo "CUDA Kernel Time:"
	@grep "GPU KERNEL EXECUTION TIME" $(OUTDIR_GPU)/output.txt || echo "  N/A"
	@echo ""
	@echo "OpenACC Kernel Time:"
	@grep "OpenACC KERNEL EXECUTION TIME" $(OUTDIR_OPENACC)/output.txt || echo "  N/A"
	@echo ""
	@echo "============================================================"
	@echo "SPEEDUP CALCULATION:"
	@echo "============================================================"
	@python3 compare_three_versions.py || \
		echo "⚠️  Could not calculate speedup - check output files"
	@echo ""
	@echo "============================================================"
	@echo "CORRECTNESS CHECK:"
	@echo "============================================================"
	@if [ -f "$(OUTDIR_CPU)/feat1.ppm" ] && [ -f "$(OUTDIR_GPU)/feat1.ppm" ] && [ -f "$(OUTDIR_OPENACC)/feat1.ppm" ]; then \
		echo "Comparing CPU vs CUDA:"; \
		python3 compare_features.py $(OUTDIR_CPU)/features.txt $(OUTDIR_GPU)/features.txt 0.5 2>/dev/null || echo "  ⚠️  Comparison failed"; \
		echo ""; \
		echo "Comparing CPU vs OpenACC:"; \
		python3 compare_features.py $(OUTDIR_CPU)/features.txt $(OUTDIR_OPENACC)/features.txt 0.5 2>/dev/null || echo "  ⚠️  Comparison failed"; \
		echo ""; \
		echo "Comparing CUDA vs OpenACC:"; \
		python3 compare_features.py $(OUTDIR_GPU)/features.txt $(OUTDIR_OPENACC)/features.txt 0.5 2>/dev/null || echo "  ⚠️  Comparison failed"; \
	else \
		echo "⚠️  Feature files not found - skipping comparison"; \
	fi
	@echo ""
	@echo "============================================================"
	@echo "GPU PERFORMANCE BREAKDOWN:"
	@echo "============================================================"
	@echo ""
	@echo "CUDA Performance Details:"
	@grep -A 50 "UNIFIED GPU PERFORMANCE" $(OUTDIR_GPU)/output.txt 2>/dev/null || \
		echo "⚠️  CUDA detailed stats not found"
	@echo ""
	@echo "OpenACC Performance Details:"
	@grep -A 30 "OpenACC PERFORMANCE" $(OUTDIR_OPENACC)/output.txt 2>/dev/null || \
		echo "⚠️  OpenACC detailed stats not found"
	@echo ""
	@echo "============================================================"
######################################################################
# Run GPU version
run_gpu: build_gpu
	@echo ""
	@echo "===== Running $(EXAMPLE) (GPU with Memory Pool) ====="
	@mkdir -p $(OUTDIR_GPU)
	@cp img*.pgm $(OUTDIR_GPU)/ 2>/dev/null || true
	$(call copy_dependencies,gpu,$(OUTDIR_GPU))
	
	@cd $(OUTDIR_GPU) && \
	/usr/bin/time -f "GPU_TIME: %e seconds (Wall) | %U seconds (CPU) | %M KB (Memory)" \
	../../$(EXAMPLE)_gpu > output.txt 2>&1 || (echo "❌ GPU execution failed"; exit 1)
	@echo "✅ GPU version completed"

######################################################################
# Run CPU version
run_cpu: build_cpu
	@echo ""
	@echo "===== Running $(EXAMPLE) (CPU) ====="
	@mkdir -p $(OUTDIR_CPU)
	@cp img*.pgm $(OUTDIR_CPU)/ 2>/dev/null || true
	$(call copy_dependencies,cpu,$(OUTDIR_CPU))
	
	@cd $(OUTDIR_CPU) && \
	/usr/bin/time -f "CPU_TIME: %e seconds (Wall) | %U seconds (CPU) | %M KB (Memory)" \
	../../$(EXAMPLE)_cpu > output.txt 2>&1 || (echo "❌ CPU execution failed"; exit 1)
	@echo "✅ CPU version completed"

run_v4: build_v4
	@echo "===== Running V4 (OpenACC) ====="
	@mkdir -p out/example3_v4
	@cp img*.pgm out/example3_v4/
	@cd out/example3_v4 && \
	/usr/bin/time -f "V4_TIME: %e seconds (Wall) | %U seconds (CPU) | %M KB (Memory)" \
	../../example3_v4 > output.txt 2>&1 || (echo "❌ V4 execution failed"; exit 1)
	@echo "✅ V4 version completed"
run_openacc: build_openacc
	@echo ""
	@echo "===== Running $(EXAMPLE) (OpenACC) ====="
	@mkdir -p "$(OUTDIR_OPENACC)"
	@echo "📂 Current directory: $$(pwd)"
	@echo "📁 Output directory: $(OUTDIR_OPENACC)"
	@echo "📋 Copying images..."
	@cp img*.pgm "$(OUTDIR_OPENACC)/" || (echo "❌ Copy failed"; exit 1)
	@echo "✓ Images copied successfully"
	$(call copy_dependencies,openacc,$(OUTDIR_OPENACC))
	
	@cd "$(OUTDIR_OPENACC)" && \
	/usr/bin/time -f "OPENACC_TIME: %e seconds (Wall) | %U seconds (CPU) | %M KB (Memory)" \
	../../$(EXAMPLE)_openacc > output.txt 2>&1 || (echo "❌ OpenACC execution failed"; cat output.txt; exit 1)
	@echo "✅ OpenACC version completed"
compare_all: run_cpu run_gpu run_v4
	@echo ""
	@echo "============================================================"
	@echo "     CPU vs CUDA vs OpenACC PERFORMANCE COMPARISON"
	@echo "============================================================"
	@echo ""
	@echo "TIMING RESULTS:"
	@echo "---------------"
	@grep "CPU_TIME:" out/example3_cpu/output.txt || echo "  ⚠️  CPU timing not found"
	@grep "GPU_TIME:" out/example3_gpu/output.txt || echo "  ⚠️  GPU timing not found"
	@grep "V4_TIME:" out/example3_v4/output.txt || echo "  ⚠️  V4 timing not found"
	@echo ""
	@echo "KERNEL EXECUTION TIMES:"
	@echo "---------------"
	@grep "KERNEL EXECUTION TIME" out/example3_cpu/output.txt || echo "  CPU: N/A"
	@grep "GPU KERNEL EXECUTION TIME" out/example3_gpu/output.txt || echo "  CUDA: N/A"
	@grep "OpenACC KERNEL EXECUTION TIME" out/example3_v4/output.txt || echo "  OpenACC: N/A"
	@echo ""
	@python3 compare_three_versions.py || echo "⚠️  Could not run comparison script"
	@echo ""

# Profile V4 with Nsight Systems
profile_v4_nsys: build_v4
	@echo "===== Profiling V4 (OpenACC) with Nsight Systems ====="
	@mkdir -p out/example3_v4_profile
	@cp img*.pgm out/example3_v4_profile/
	@cd out/example3_v4_profile && \
	nsys profile --trace=openacc,cuda,osrt \
		--stats=true \
		--force-overwrite=true \
		--output=example3_v4_profile \
		../../example3_v4 > nsys_stdout.txt 2>&1
	@echo "✅ V4 profiling complete!"

# Benchmark V4 (10 runs)
benchmark_v4: build_v4
	@echo ""
	@echo "╔══════════════════════════════════════════════════════════╗"
	@echo "║       V4 OpenACC BENCHMARK: 10 Iterations               ║"
	@echo "╚══════════════════════════════════════════════════════════╝"
	@echo ""
	@rm -f /tmp/v4_times.txt /tmp/v4_kernel_times.txt
	@touch /tmp/v4_times.txt /tmp/v4_kernel_times.txt
	@echo "Iteration | Wall Time | Kernel Time"
	@echo "----------|-----------|------------"
	@for i in 1 2 3 4 5 6 7 8 9 10; do \
		$(MAKE) -s run_v4 > /dev/null 2>&1; \
		V4_W=$$(grep "V4_TIME:" out/example3_v4/output.txt | awk '{print $$2}'); \
		V4_K=$$(grep "OpenACC KERNEL EXECUTION TIME:" out/example3_v4/output.txt | awk '{print $$5}' | sed 's/s//'); \
		printf "%9d | %9s | %11s\n" $$i "$$V4_W" "$$V4_K"; \
		echo "$$V4_W" >> /tmp/v4_times.txt; \
		[ -n "$$V4_K" ] && echo "$$V4_K" >> /tmp/v4_kernel_times.txt; \
	done
	@echo ""
	@python3 -c "import statistics; \
		wall = [float(x) for x in open('/tmp/v4_times.txt').readlines()]; \
		kern = [float(x) for x in open('/tmp/v4_kernel_times.txt').readlines() if x.strip()]; \
		print('STATISTICS:'); \
		print(f'  Wall Time:   Avg={statistics.mean(wall):.4f}s  StdDev={statistics.stdev(wall):.4f}s'); \
		if kern: print(f'  Kernel Time: Avg={statistics.mean(kern):.4f}s  StdDev={statistics.stdev(kern):.4f}s')"
	@rm -f /tmp/v4_times.txt /tmp/v4_kernel_times.txt


######################################################################
# Nsight Systems Profiling
######################################################################
profile_nsys: build_gpu
	@echo ""
	@echo "===== Profiling $(EXAMPLE) with Nsight Systems ====="
	@mkdir -p $(OUTDIR_NSYS)
	@cp img*.pgm $(OUTDIR_NSYS)/ 2>/dev/null || true
	$(call copy_dependencies,gpu,$(OUTDIR_NSYS))
	
	@cd $(OUTDIR_NSYS) && \
	nsys profile \
		--trace=cuda,osrt,nvtx \
		--stats=true \
		--force-overwrite=true \
		--output=$(EXAMPLE)_nsys \
		../../$(EXAMPLE)_gpu > nsys_stdout.txt 2>&1
	
	@if [ -f "$(OUTDIR_NSYS)/$(EXAMPLE)_nsys.qdrep" ] || [ -f "$(OUTDIR_NSYS)/$(EXAMPLE)_nsys.nsys-rep" ]; then \
		echo "✅ Nsight Systems profiling successful!"; \
		echo "   Profile: $(OUTDIR_NSYS)/$(EXAMPLE)_nsys.*"; \
	else \
		echo "⚠️  Nsight Systems profile generation failed"; \
	fi
	
# Test pinned memory performance
test_pinned: build_gpu
	@echo ""
	@echo "===== Testing Pinned Memory Performance ====="
	@nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits > /tmp/gpu_mem_before.txt
	@$(MAKE) EXAMPLE=example3 run_gpu
	@nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits > /tmp/gpu_mem_after.txt
	@echo "Memory used: `cat /tmp/gpu_mem_after.txt` MB"	

######################################################################
# nvprof Profiling with Metrics
######################################################################
profile_nvprof: build_gpu
	@echo ""
	@echo "===== Profiling $(EXAMPLE) with nvprof ====="
	@mkdir -p $(OUTDIR_NVPROF)
	@cp img*.pgm $(OUTDIR_NVPROF)/ 2>/dev/null || true
	$(call copy_dependencies,gpu,$(OUTDIR_NVPROF))
	
	@echo "📊 Running nvprof with detailed metrics..."
	@cd $(OUTDIR_NVPROF) && \
	nvprof --print-gpu-trace \
		--log-file nvprof_trace.txt \
		../../$(EXAMPLE)_gpu > stdout.txt 2>&1 || true
	
	@cd $(OUTDIR_NVPROF) && \
	nvprof --metrics achieved_occupancy,gld_efficiency,gst_efficiency,sm_efficiency \
		--log-file nvprof_metrics.txt \
		../../$(EXAMPLE)_gpu > /dev/null 2>&1 || true
	
	@cd $(OUTDIR_NVPROF) && \
	nvprof --metrics flop_count_sp,flop_count_dp,dram_read_throughput,dram_write_throughput \
		--log-file nvprof_throughput.txt \
		../../$(EXAMPLE)_gpu > /dev/null 2>&1 || true
	
	@echo "✅ nvprof profiling completed"
	@echo "   Results: $(OUTDIR_NVPROF)/"

######################################################################
# Profile All Examples (Both Tools)
######################################################################
profile_all: profile_nsys profile_v4_nsys
	@echo "✅ All profiling complete!"

profile_all_examples:
	@echo "🔬 Profiling all examples with Nsight Systems and nvprof..."
	@echo ""
	@for ex in $(EXAMPLES); do \
		echo "╔══════════════════════════════════════════════════════════╗"; \
		echo "📊 Profiling $ex"; \
		echo "╚══════════════════════════════════════════════════════════╝"; \
		$(MAKE) EXAMPLE=$ex profile_nsys || echo "⚠️  Nsight Systems failed for $ex"; \
		$(MAKE) EXAMPLE=$ex profile_nvprof || echo "⚠️  nvprof failed for $ex"; \
		echo ""; \
	done
	@echo "✅ All profiling completed!"
	@echo ""
	@$(MAKE) generate_all_graphs

######################################################################
# Generate Performance Graphs
######################################################################
generate_graphs:
	@echo "📈 Generating performance graphs for $(EXAMPLE)..."
	@python3 generate_graphs.py $(EXAMPLE)
	@echo "✅ Graphs generated in out/$(EXAMPLE)_graphs/"

generate_all_graphs:
	@echo "📈 Generating performance graphs for all examples..."
	@python3 generate_all_graphs.py
	@echo "✅ All graphs generated!"

######################################################################
# Compare both versions
compare: run_cpu run_gpu run_openacc
	@echo ""
	@echo "============================================================"
	@echo "     CPU vs CUDA vs OpenACC PERFORMANCE COMPARISON"
	@echo "     (All three versions - Complete Analysis)"
	@echo "============================================================"
	@echo ""
	@echo "TIMING RESULTS:"
	@echo "---------------"
	@echo ""
	@echo "CPU Performance:"
	@grep "CPU_TIME:" $(OUTDIR_CPU)/output.txt || echo "  ⚠️  CPU timing not found"
	@echo ""
	@echo "GPU (CUDA) Performance:"
	@grep "GPU_TIME:" $(OUTDIR_GPU)/output.txt || echo "  ⚠️  GPU timing not found"
	@echo ""
	@echo "OpenACC Performance:"
	@grep "OPENACC_TIME:" $(OUTDIR_OPENACC)/output.txt || echo "  ⚠️  OpenACC timing not found"
	@echo ""
	@echo "============================================================"
	@echo "KERNEL EXECUTION TIMES (Pure Computation):"
	@echo "============================================================"
	@echo ""
	@echo "CPU Kernel Time:"
	@grep -A 1 "Total execution time" $(OUTDIR_CPU)/output.txt 2>/dev/null || echo "  N/A"
	@echo ""
	@echo "CUDA Kernel Time:"
	@grep "GPU KERNEL EXECUTION TIME" $(OUTDIR_GPU)/output.txt || echo "  N/A"
	@echo ""
	@echo "OpenACC Kernel Time:"
	@grep "OpenACC KERNEL EXECUTION TIME" $(OUTDIR_OPENACC)/output.txt || echo "  N/A"
	@echo ""
	@echo "============================================================"
	@echo "SPEEDUP CALCULATION:"
	@echo "============================================================"
	@python3 compare_three_versions.py || \
		echo "⚠️  Could not calculate speedup - check output files"
	@echo ""
	@echo "============================================================"
	@echo "CORRECTNESS CHECK:"
	@echo "============================================================"
	@if [ -f "$(OUTDIR_CPU)/feat1.ppm" ] && [ -f "$(OUTDIR_GPU)/feat1.ppm" ] && [ -f "$(OUTDIR_OPENACC)/feat1.ppm" ]; then \
		echo "✅ All three versions generated feature visualization files"; \
		echo "   CPU:     $(OUTDIR_CPU)/feat*.ppm"; \
		echo "   CUDA:    $(OUTDIR_GPU)/feat*.ppm"; \
		echo "   OpenACC: $(OUTDIR_OPENACC)/feat*.ppm"; \
		echo ""; \
		echo "📸 Visual inspection recommended (compare feat*.ppm files)"; \
	else \
		echo "⚠️  Some feature visualization files missing"; \
	fi
	@echo ""
	@echo "============================================================"
	@echo "DETAILED PERFORMANCE BREAKDOWN:"
	@echo "============================================================"
	@echo ""
	@echo "CUDA Performance Details:"
	@grep -A 50 "UNIFIED GPU PERFORMANCE" $(OUTDIR_GPU)/output.txt 2>/dev/null || \
		echo "⚠️  CUDA detailed stats not found"
	@echo ""
	@echo "OpenACC Performance Details:"
	@grep -A 30 "OpenACC PERFORMANCE" $(OUTDIR_OPENACC)/output.txt 2>/dev/null || \
		echo "⚠️  OpenACC detailed stats not found"
	@echo ""
	@echo "============================================================"
######################################################################
# Run only GPU (quick test)
gpu: run_gpu
	@echo ""
	@echo "GPU OUTPUT (last 30 lines):"
	@tail -30 $(OUTDIR_GPU)/output.txt

# Run only CPU (quick test)
cpu: run_cpu
	@echo ""
	@echo "CPU OUTPUT (last 30 lines):"
	@tail -30 $(OUTDIR_CPU)/output.txt

######################################################################
# Run all examples
all_examples:
	@echo "🚀 Running all examples in sequence..."
	@for ex in $(EXAMPLES); do \
		echo ""; \
		echo "╔══════════════════════════════════════════════════════════╗"; \
		echo "📷 Running $ex ..."; \
		echo "╚══════════════════════════════════════════════════════════╝"; \
		$(MAKE) EXAMPLE=$ex compare || { echo "❌ $ex failed"; exit 1; }; \
	done
	@echo ""
	@echo "✅ All examples completed successfully!"

profile_v4_nsys: build_openacc
	@echo ""
	@echo "===== Profiling $(EXAMPLE) (OpenACC) with Nsight Systems ====="
	@mkdir -p out/$(EXAMPLE)_openacc_profile
	@cp img*.pgm out/$(EXAMPLE)_openacc_profile/ 2>/dev/null || true
	
	@cd out/$(EXAMPLE)_openacc_profile && \
	nsys profile \
		--trace=openacc,cuda,osrt,nvtx \
		--stats=true \
		--force-overwrite=true \
		--output=$(EXAMPLE)_openacc_nsys \
		../../$(EXAMPLE)_openacc > nsys_stdout.txt 2>&1
	
	@if [ -f "out/$(EXAMPLE)_openacc_profile/$(EXAMPLE)_openacc_nsys.qdrep" ] || [ -f "out/$(EXAMPLE)_openacc_profile/$(EXAMPLE)_openacc_nsys.nsys-rep" ]; then \
		echo "✅ OpenACC Nsight Systems profiling successful!"; \
		echo "   Profile: out/$(EXAMPLE)_openacc_profile/$(EXAMPLE)_openacc_nsys.*"; \
	else \
		echo "⚠️  OpenACC Nsight Systems profile generation failed"; \
	fi
######################################################################
# View profile stats
view_nsys:
	@if [ -f "$(OUTDIR_NSYS)/$(EXAMPLE)_nsys.qdrep" ]; then \
		nsys stats $(OUTDIR_NSYS)/$(EXAMPLE)_nsys.qdrep; \
	elif [ -f "$(OUTDIR_NSYS)/$(EXAMPLE)_nsys.nsys-rep" ]; then \
		nsys stats $(OUTDIR_NSYS)/$(EXAMPLE)_nsys.nsys-rep; \
	else \
		echo "❌ Nsight profile not found"; \
	fi

view_nvprof:
	@if [ -f "$(OUTDIR_NVPROF)/nvprof_trace.txt" ]; then \
		cat $(OUTDIR_NVPROF)/nvprof_trace.txt; \
	else \
		echo "❌ nvprof results not found"; \
	fi

######################################################################
# Open profile in GUI
open_nsys:
	@if [ -f "$(OUTDIR_NSYS)/$(EXAMPLE)_nsys.qdrep" ]; then \
		nsys-ui $(OUTDIR_NSYS)/$(EXAMPLE)_nsys.qdrep & \
	elif [ -f "$(OUTDIR_NSYS)/$(EXAMPLE)_nsys.nsys-rep" ]; then \
		nsys-ui $(OUTDIR_NSYS)/$(EXAMPLE)_nsys.nsys-rep & \
	else \
		echo "❌ Nsight profile not found"; \
	fi

######################################################################
# Clean targets
######################################################################

# Clean build artifacts
clean: clean_outputs
	@echo "🧹 Cleaning build artifacts..."
	rm -f *.o *.a *~ gmon.out
	rm -f *_gpu *_cpu *_openacc
	@echo "✅ Build artifacts cleaned"
# Clean all examples (both GPU and CPU versions)
clean_examples:
	@echo "🧹 Cleaning all example executables..."
	@for ex in $(EXAMPLES); do \
		rm -f $${ex}_gpu $${ex}_cpu; \
	done
	@echo "✅ Example executables cleaned"

# Clean output directories
# Clean targets - ADD OPENACC
clean_outputs:
	@echo "🧹 Cleaning output directories..."
	rm -rf out/
	@echo "✅ Output directories cleaned"





# Clean profile data
clean_profiles:
	@echo "🧹 Cleaning profile directories..."
	rm -rf out/*_nsys_profile out/*_nvprof_profile
	@echo "✅ Profile directories cleaned"

# Clean generated graphs
clean_graphs:
	@echo "🧹 Cleaning generated graphs..."
	rm -rf out/*_graphs
	@echo "✅ Graph directories cleaned"

# Clean Python cache
clean_pycache:
	@echo "🧹 Cleaning Python cache..."
	rm -rf __pycache__/
	rm -f *.pyc
	@echo "✅ Python cache cleaned"

# Clean temporary and backup files
clean_temp:
	@echo "🧹 Cleaning temporary files..."
	rm -f *~ .*~ *.swp *.swo
	rm -f core core.*
	rm -f .nfs*
	@echo "✅ Temporary files cleaned"

# Deep clean - everything except source
clean_all: clean clean_examples clean_outputs clean_pycache clean_temp
	@echo ""
	@echo "╔═══════════════════════════════════════════════════════════╗"
	@echo "║            DEEP CLEAN COMPLETED                          ║"
	@echo "╚═══════════════════════════════════════════════════════════╝"
	@echo ""

# Nuclear clean - absolutely everything (use with caution)
clean_nuclear: clean_all
	@echo "☢️  NUCLEAR CLEAN - Removing ALL generated content..."
	rm -rf out/
	rm -f *.pgm *.ppm *.txt
	find . -name "*.o" -delete
	find . -name "*.a" -delete
	find . -name "*_gpu" -delete
	find . -name "*_cpu" -delete
	@echo "⚠️  All generated files removed!"

# Show what would be cleaned (dry run)
clean_show:
	@echo "Files that would be cleaned:"
	@echo ""
	@echo "Build artifacts:"
	@ls -1 *.o *.a *_gpu *_cpu test_pool 2>/dev/null || echo "  (none)"
	@echo ""
	@echo "Output directories:"
	@ls -d out/*/ 2>/dev/null || echo "  (none)"
	@echo ""
	@echo "Temporary files:"
	@ls -1 *~ *.swp *.pyc 2>/dev/null || echo "  (none)"

######################################################################
# Update .PHONY declaration
######################################################################
speedup:
	@python3 speedup.py $(OUTDIR_CPU)/output.txt $(OUTDIR_GPU)/output.txt

# Accurate speedup with profiler validation
speedup_profiled:
	@make profile_nsys EXAMPLE=$(EXAMPLE) > /dev/null 2>&1
	@python3 speedup.py $(OUTDIR_CPU)/output.txt $(OUTDIR_GPU)/output.txt $(OUTDIR_NSYS)
	
# Enhanced profiled analysis target
speedup_profiled_enhanced:
	@echo "Starting enhanced profiled analysis..."
	@make clean_all > /dev/null 2>&1
	@make build_both EXAMPLE=$(EXAMPLE) > /dev/null 2>&1
	@bash run_profiled_analysis.sh
	@echo "Profiled analysis complete! Check nsight_analysis_report.json for detailed results."

# Quick profiled analysis (single run)
speedup_profiled_quick:
	@make profile_nsys EXAMPLE=$(EXAMPLE) > /dev/null 2>&1
	@python3 nsight_analyzer.py $(OUTDIR_NSYS) $(OUTDIR_CPU)/output.txt $(OUTDIR_GPU)/output.txt	
	
# Performance analysis targets
profile_analysis:
	@make profile_nsys EXAMPLE=$(EXAMPLE) > /dev/null 2>&1
	@python3 profiler_analyzer.py $(OUTDIR_NSYS) $(OUTDIR_CPU)/output.txt $(OUTDIR_GPU)/output.txt

batch_benchmark:
	@python3 batch_benchmark.py 10

final_report:
	@python3 performance_report.py

full_analysis: profile_analysis batch_benchmark final_report
	@echo "✅ Complete analysis finished!"	

######################################################################
# Help
help:
	@echo "KLT GPU Acceleration Makefile - V3 with Memory Pool"
	@echo "====================================================="
	@echo ""
	@echo "Basic Targets:"
	@echo "  make compare              - Build and run both CPU/GPU, compare results"
	@echo "  make gpu                  - Build and run GPU version only"
	@echo "  make cpu                  - Build and run CPU version only"
	@echo "  make all_examples         - Run all 5 examples"
	@echo ""
	@echo "Profiling Targets:"
	@echo "  make profile_nsys         - Profile current example with Nsight Systems"
	@echo "  make profile_nvprof       - Profile current example with nvprof"
	@echo "  make profile_all_examples - Profile ALL 5 examples with both tools + graphs"
	@echo "  make generate_graphs      - Generate graphs for current example"
	@echo "  make generate_all_graphs  - Generate graphs for all examples"
	@echo ""
	@echo "Viewing Results:"
	@echo "  make view_nsys            - View Nsight Systems stats"
	@echo "  make view_nvprof          - View nvprof results"
	@echo "  make open_nsys            - Open Nsight GUI"
	@echo ""
	@echo "Cleaning:"
	@echo "  make clean                - Remove all build artifacts"
	@echo "  make clean_profiles       - Remove profile directories only"
	@echo "  make clean_outputs        - Remove all output directories"
	@echo ""
	@echo "Examples:"
	@echo "  make EXAMPLE=example3 profile_nsys"
	@echo "  make profile_all_examples"
	@echo ""
	@echo "NEW in V3: GPU Memory Pool for zero malloc overhead!"
	@echo ""
		@echo "KLT GPU Acceleration Makefile - V3 with Memory Pool"
	@echo "====================================================="
	@echo ""
	@echo "Basic Targets:"
	@echo "  make build_both           - Build both CPU and GPU (no run)"
	@echo "  make compare              - Build if needed, then run and compare"
	@echo "  make compare_fast         - Compare WITHOUT rebuilding (fast!)"
	@echo "  make benchmark            - Run 10 times and show results"
	@echo "  make gpu                  - Build and run GPU version only"
	@echo "  make cpu                  - Build and run CPU version only"
	@echo ""
	@echo "Running Without Rebuild:"
	@echo "  make run_only_gpu         - Run GPU without rebuilding"
	@echo "  make run_only_cpu         - Run CPU without rebuilding"
	@echo ""
	@echo "Examples:"
	@echo "  # First time (or after changes):"
	@echo "  make build_both"
	@echo ""
	@echo "  # Run many times (fast!):"
	@echo "  make compare_fast"
	@echo "  make compare_fast"
	@echo "  make compare_fast  # Consistently fast!"
	@echo ""
	@echo "  # Or use benchmark:"
	@echo "  make benchmark"
	@echo ""
.PHONY: speedup speedup_profiled speedup_profiled_enhanced speedup_profiled_quick \
        speedup_profiled_quick batch_benchmark final_report full_analysis
.PHONY: build_openacc run_openacc run_only_openacc compare compare_fast \
        build_all benchmark_all profile_all profile_v4_nsys
.PHONY: compare compare_fast benchmark
.PHONY: build_both run_only_gpu run_only_cpu compare_fast benchmark
.PHONY: all compare run_gpu run_cpu gpu cpu build_gpu build_cpu
.PHONY: profile_nsys profile_nvprof profile_all_examples
.PHONY: generate_graphs generate_all_graphs
.PHONY: view_nsys view_nvprof open_nsys
.PHONY: clean clean_examples clean_profiles clean_outputs clean_graphs \
        clean_pycache clean_temp clean_all clean_nuclear clean_show \
        help all_examples
