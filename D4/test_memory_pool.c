// test_memory_pool.c - Test program for GPU memory pool
#include <stdio.h>
#include <stdlib.h>
#include <cuda_runtime.h>
#include "gpu_memory_pool.h"

#define TEST_WIDTH 640
#define TEST_HEIGHT 480
#define TEST_FEATURES 150
#define TEST_PYRAMID_LEVELS 5

void test_initialization() {
    printf("\n");
    printf("═══════════════════════════════════════════════════════════\n");
    printf("TEST 1: Initialization\n");
    printf("═══════════════════════════════════════════════════════════\n");
    
    GPU_InitMemoryPool(TEST_WIDTH, TEST_HEIGHT, TEST_FEATURES, TEST_PYRAMID_LEVELS);
    
    if (GPU_IsPoolInitialized()) {
        printf("✅ Pool initialization successful\n");
    } else {
        printf("❌ Pool initialization failed\n");
        exit(1);
    }
}

void test_buffer_access() {
    printf("\n");
    printf("═══════════════════════════════════════════════════════════\n");
    printf("TEST 2: Buffer Access\n");
    printf("═══════════════════════════════════════════════════════════\n");
    
    // Test pyramid buffers
    printf("\nPyramid buffers:\n");
    for (int level = 0; level < GPU_GetNumPyramidLevels(); level++) {
        float *img = GPU_GetPyramidImage(level);
        float *gradx = GPU_GetPyramidGradX(level);
        float *grady = GPU_GetPyramidGradY(level);
        size_t size = GPU_GetPyramidSize(level);
        
        if (img && gradx && grady && size > 0) {
            printf("  Level %d: ✅ (size: %zu bytes)\n", level, size);
        } else {
            printf("  Level %d: ❌ NULL pointer or zero size\n", level);
        }
    }
    
    // Test working buffers
    printf("\nWorking buffers:\n");
    if (GPU_GetWorkInput()) printf("  Input:  ✅\n");
    else printf("  Input:  ❌\n");
    
    if (GPU_GetWorkOutput()) printf("  Output: ✅\n");
    else printf("  Output: ❌\n");
    
    if (GPU_GetWorkTemp()) printf("  Temp:   ✅\n");
    else printf("  Temp:   ❌\n");
    
    if (GPU_GetKernel()) printf("  Kernel: ✅\n");
    else printf("  Kernel: ❌\n");
    
    // Test feature buffers
    printf("\nFeature buffers:\n");
    if (GPU_GetFeatX()) printf("  Feat X:   ✅\n");
    else printf("  Feat X:   ❌\n");
    
    if (GPU_GetFeatY()) printf("  Feat Y:   ✅\n");
    else printf("  Feat Y:   ❌\n");
    
    if (GPU_GetFeatVal()) printf("  Feat Val: ✅\n");
    else printf("  Feat Val: ❌\n");
    
    if (GPU_GetPointlist()) printf("  Pointlist: ✅\n");
    else printf("  Pointlist: ❌\n");
}

void test_memory_operations() {
    printf("\n");
    printf("═══════════════════════════════════════════════════════════\n");
    printf("TEST 3: Memory Operations\n");
    printf("═══════════════════════════════════════════════════════════\n");
    
    // Allocate host memory
    int ncols = TEST_WIDTH;
    int nrows = TEST_HEIGHT;
    size_t img_size = ncols * nrows * sizeof(float);
    
    float *h_data = (float*)malloc(img_size);
    float *h_result = (float*)malloc(img_size);
    
    if (!h_data || !h_result) {
        printf("❌ Host memory allocation failed\n");
        return;
    }
    
    // Initialize test data
    for (int i = 0; i < ncols * nrows; i++) {
        h_data[i] = (float)(i % 256);
    }
    
    // Test H2D transfer
    printf("\nTesting Host→Device transfer...\n");
    float *d_input = GPU_GetWorkInput();
    cudaError_t err = cudaMemcpy(d_input, h_data, img_size, cudaMemcpyHostToDevice);
    if (err == cudaSuccess) {
        printf("  ✅ H2D transfer successful\n");
    } else {
        printf("  ❌ H2D transfer failed: %s\n", cudaGetErrorString(err));
    }
    
    // Test D2H transfer
    printf("\nTesting Device→Host transfer...\n");
    err = cudaMemcpy(h_result, d_input, img_size, cudaMemcpyDeviceToHost);
    if (err == cudaSuccess) {
        printf("  ✅ D2H transfer successful\n");
    } else {
        printf("  ❌ D2H transfer failed: %s\n", cudaGetErrorString(err));
    }
    
    // Verify data
    printf("\nVerifying data integrity...\n");
    int errors = 0;
    for (int i = 0; i < ncols * nrows; i++) {
        if (h_data[i] != h_result[i]) {
            errors++;
        }
    }
    
    if (errors == 0) {
        printf("  ✅ Data verification passed (all %d values match)\n", ncols * nrows);
    } else {
        printf("  ❌ Data verification failed (%d mismatches)\n", errors);
    }
    
    free(h_data);
    free(h_result);
}

void test_pyramid_sizes() {
    printf("\n");
    printf("═══════════════════════════════════════════════════════════\n");
    printf("TEST 4: Pyramid Size Calculation\n");
    printf("═══════════════════════════════════════════════════════════\n");
    
    int ncols = TEST_WIDTH;
    int nrows = TEST_HEIGHT;
    
    printf("\nPyramid level dimensions and sizes:\n");
    printf("  Base: %d x %d\n", ncols, nrows);
    
    for (int level = 0; level < GPU_GetNumPyramidLevels(); level++) {
        // Calculate expected dimensions
        int level_ncols = ncols;
        int level_nrows = nrows;
        for (int i = 0; i < level; i++) {
            level_ncols = (level_ncols + 1) / 2;
            level_nrows = (level_nrows + 1) / 2;
        }
        
        size_t expected_size = level_ncols * level_nrows * sizeof(float);
        size_t actual_size = GPU_GetPyramidSize(level);
        
        if (expected_size == actual_size) {
            printf("  Level %d: %d x %d = %zu bytes ✅\n", 
                   level, level_ncols, level_nrows, actual_size);
        } else {
            printf("  Level %d: Expected %zu, got %zu ❌\n", 
                   level, expected_size, actual_size);
        }
    }
}

void test_metadata() {
    printf("\n");
    printf("═══════════════════════════════════════════════════════════\n");
    printf("TEST 5: Metadata Verification\n");
    printf("═══════════════════════════════════════════════════════════\n");
    
    int ncols, nrows;
    GPU_GetPoolDimensions(&ncols, &nrows);
    
    printf("\nPool metadata:\n");
    printf("  Dimensions:     %d x %d\n", ncols, nrows);
    printf("  Max features:   %zu\n", GPU_GetMaxFeatures());
    printf("  Max image size: %zu bytes (%.2f MB)\n", 
           GPU_GetMaxImageSize(), GPU_GetMaxImageSize() / (1024.0 * 1024.0));
    printf("  Pyramid levels: %d\n", GPU_GetNumPyramidLevels());
    
    // Verify values
    int pass = 1;
    if (ncols != TEST_WIDTH || nrows != TEST_HEIGHT) {
        printf("  ❌ Dimensions mismatch\n");
        pass = 0;
    }
    if (GPU_GetMaxFeatures() != TEST_FEATURES) {
        printf("  ❌ Features mismatch\n");
        pass = 0;
    }
    if (GPU_GetNumPyramidLevels() != TEST_PYRAMID_LEVELS) {
        printf("  ❌ Pyramid levels mismatch\n");
        pass = 0;
    }
    
    if (pass) {
        printf("\n  ✅ All metadata correct\n");
    }
}

void test_cleanup() {
    printf("\n");
    printf("═══════════════════════════════════════════════════════════\n");
    printf("TEST 6: Cleanup\n");
    printf("═══════════════════════════════════════════════════════════\n");
    
    GPU_FreeMemoryPool();
    
    if (!GPU_IsPoolInitialized()) {
        printf("✅ Pool cleanup successful\n");
    } else {
        printf("❌ Pool cleanup failed (still initialized)\n");
    }
}

void test_reinitialization() {
    printf("\n");
    printf("═══════════════════════════════════════════════════════════\n");
    printf("TEST 7: Re-initialization\n");
    printf("═══════════════════════════════════════════════════════════\n");
    
    printf("\nAttempting to initialize twice (should skip second attempt)...\n");
    GPU_InitMemoryPool(TEST_WIDTH, TEST_HEIGHT, TEST_FEATURES, TEST_PYRAMID_LEVELS);
    GPU_InitMemoryPool(TEST_WIDTH, TEST_HEIGHT, TEST_FEATURES, TEST_PYRAMID_LEVELS);
    
    if (GPU_IsPoolInitialized()) {
        printf("✅ Double initialization handled correctly\n");
    }
}

int main() {
    printf("\n");
    printf("╔═══════════════════════════════════════════════════════════╗\n");
    printf("║         GPU MEMORY POOL TEST SUITE - V3                  ║\n");
    printf("╚═══════════════════════════════════════════════════════════╝\n");
    
    // Run all tests
    test_initialization();
    test_buffer_access();
    test_memory_operations();
    test_pyramid_sizes();
    test_metadata();
    test_reinitialization();
    test_cleanup();
    
    printf("\n");
    printf("╔═══════════════════════════════════════════════════════════╗\n");
    printf("║                   ALL TESTS COMPLETED                    ║\n");
    printf("╚═══════════════════════════════════════════════════════════╝\n");
    printf("\n");
    
    return 0;
}
