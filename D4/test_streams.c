// // test_streams.c - FIXED: Proper memory allocation check
// #include <stdio.h>
// #include <stdlib.h>
// #include "klt.h"

// // Only compile this when USE_GPU is defined
// #ifdef USE_GPU

// #include <cuda_runtime.h>
// #include "gpu_memory_pool.h"

// // Forward declarations for GPU functions
// extern void convolveImageVert_GPU(
//     _KLT_FloatImage imgin,
//     ConvolutionKernel kernel,
//     _KLT_FloatImage imgout,
//     GPUSyncMode sync);

// extern void convolveImageHoriz_GPU(
//     _KLT_FloatImage imgin,
//     ConvolutionKernel kernel,
//     _KLT_FloatImage imgout,
//     GPUSyncMode sync);

// void test_stream_overlap() {
//     printf("\n");
//     printf("╔══════════════════════════════════════════════════════════╗\n");
//     printf("║           TESTING STREAM OVERLAP                         ║\n");
//     printf("╚══════════════════════════════════════════════════════════╝\n\n");
    
//     // Create test images
//     int ncols = 320, nrows = 240;
//     printf("Creating test images (%dx%d)...\n", ncols, nrows);
    
//     _KLT_FloatImage img1 = _KLTCreateFloatImage(ncols, nrows);
//     _KLT_FloatImage img2 = _KLTCreateFloatImage(ncols, nrows);
//     _KLT_FloatImage out1 = _KLTCreateFloatImage(ncols, nrows);
//     _KLT_FloatImage out2 = _KLTCreateFloatImage(ncols, nrows);
    
//     // 🔥 CHECK IF ALLOCATION SUCCEEDED
//     if (!img1 || !img1->data || !img2 || !img2->data || 
//         !out1 || !out1->data || !out2 || !out2->data) {
//         fprintf(stderr, "ERROR: Failed to allocate test images!\n");
//         fprintf(stderr, "  img1=%p (data=%p)\n", (void*)img1, img1 ? (void*)img1->data : NULL);
//         fprintf(stderr, "  img2=%p (data=%p)\n", (void*)img2, img2 ? (void*)img2->data : NULL);
//         fprintf(stderr, "  out1=%p (data=%p)\n", (void*)out1, out1 ? (void*)out1->data : NULL);
//         fprintf(stderr, "  out2=%p (data=%p)\n", (void*)out2, out2 ? (void*)out2->data : NULL);
        
//         // Cleanup what we can
//         if (img1) _KLTFreeFloatImage(img1);
//         if (img2) _KLTFreeFloatImage(img2);
//         if (out1) _KLTFreeFloatImage(out1);
//         if (out2) _KLTFreeFloatImage(out2);
        
//         printf("⚠️  Skipping stream overlap test due to allocation failure\n\n");
//         return;
//     }
    
//     printf("✓ Test images allocated successfully\n");
    
//     // Fill with test data
//     printf("Filling test data...\n");
//     for (int i = 0; i < ncols * nrows; i++) {
//         img1->data[i] = (float)i / (ncols * nrows);
//         img2->data[i] = (float)(ncols * nrows - i) / (ncols * nrows);
//     }
//     printf("✓ Test data filled\n");
    
//     // Create kernel
//     ConvolutionKernel kernel;
//     float kernel_data[7] = {1.0f, 2.0f, 3.0f, 4.0f, 3.0f, 2.0f, 1.0f};
//     kernel.width = 7;
//     kernel.data = kernel_data;
    
//     printf("Creating CUDA events...\n");
//     cudaEvent_t start, mid1, mid2, end;
//     cudaError_t err;
    
//     err = cudaEventCreate(&start);
//     if (err != cudaSuccess) {
//         fprintf(stderr, "Failed to create start event: %s\n", cudaGetErrorString(err));
//         goto cleanup;
//     }
//     err = cudaEventCreate(&mid1);
//     if (err != cudaSuccess) {
//         fprintf(stderr, "Failed to create mid1 event: %s\n", cudaGetErrorString(err));
//         cudaEventDestroy(start);
//         goto cleanup;
//     }
//     err = cudaEventCreate(&mid2);
//     if (err != cudaSuccess) {
//         fprintf(stderr, "Failed to create mid2 event: %s\n", cudaGetErrorString(err));
//         cudaEventDestroy(start);
//         cudaEventDestroy(mid1);
//         goto cleanup;
//     }
//     err = cudaEventCreate(&end);
//     if (err != cudaSuccess) {
//         fprintf(stderr, "Failed to create end event: %s\n", cudaGetErrorString(err));
//         cudaEventDestroy(start);
//         cudaEventDestroy(mid1);
//         cudaEventDestroy(mid2);
//         goto cleanup;
//     }
//     printf("✓ CUDA events created\n\n");
    
//     // Use default stream (NULL) instead of specific stream for testing
//     cudaStream_t stream = 0;
    
//     // TEST 1: With sync (old way)
//     printf("Test 1: WITH sync after each operation (OLD WAY)\n");
//     printf("-----------------------------------------------\n");
//     cudaEventRecord(start, stream);
//     convolveImageVert_GPU(img1, kernel, out1, GPU_SYNC_STREAM);
//     cudaEventRecord(mid1, stream);
//     convolveImageHoriz_GPU(img2, kernel, out2, GPU_SYNC_STREAM);
//     cudaEventRecord(mid2, stream);
//     cudaDeviceSynchronize();  // Make sure all operations complete
    
//     float time1 = 0.0f, time2 = 0.0f, total_sync = 0.0f;
//     cudaEventElapsedTime(&time1, start, mid1);
//     cudaEventElapsedTime(&time2, mid1, mid2);
//     total_sync = time1 + time2;
    
//     printf("  Operation 1: %.2f ms\n", time1);
//     printf("  Operation 2: %.2f ms\n", time2);
//     printf("  Total time:  %.2f ms\n\n", total_sync);
    
//     // TEST 2: Without sync (new way)
//     printf("Test 2: WITHOUT sync (NEW WAY - OVERLAPPED)\n");
//     printf("--------------------------------------------\n");
//     cudaEventRecord(start, stream);
//     convolveImageVert_GPU(img1, kernel, out1, GPU_SYNC_NONE);
//     convolveImageHoriz_GPU(img2, kernel, out2, GPU_SYNC_NONE);
//     cudaEventRecord(end, stream);
//     GPU_SyncAllStreams();  // Sync all streams once
    
//     float total_async = 0.0f;
//     cudaEventElapsedTime(&total_async, start, end);
    
//     printf("  Total time:  %.2f ms\n\n", total_async);
    
//     // Calculate speedup
//     float speedup = (total_sync > 0.0f) ? (total_sync / total_async) : 1.0f;
//     float overlap_pct = (total_sync > 0.0f) ? ((1.0f - total_async / total_sync) * 100.0f) : 0.0f;
    
//     printf("╔══════════════════════════════════════════════════════════╗\n");
//     printf("║                    RESULTS                               ║\n");
//     printf("╠══════════════════════════════════════════════════════════╣\n");
//     printf("║  Speedup:        %.2fx faster                          ║\n", speedup);
//     printf("║  Overlap:        %.1f%% overlap achieved                ║\n", overlap_pct);
//     printf("║                                                          ║\n");
//     if (speedup > 1.3f) {
//         printf("║  Status:         ✅ EXCELLENT! Streams working!         ║\n");
//     } else if (speedup > 1.1f) {
//         printf("║  Status:         ✅ GOOD! Some overlap achieved          ║\n");
//     } else {
//         printf("║  Status:         ⚠️  WARNING: Little/no overlap         ║\n");
//     }
//     printf("╚══════════════════════════════════════════════════════════╝\n\n");
    
//     // Cleanup events
//     cudaEventDestroy(start);
//     cudaEventDestroy(mid1);
//     cudaEventDestroy(mid2);
//     cudaEventDestroy(end);
    
// cleanup:
//     // Cleanup images
//     printf("Cleaning up test images...\n");
//     _KLTFreeFloatImage(img1);
//     _KLTFreeFloatImage(img2);
//     _KLTFreeFloatImage(out1);
//     _KLTFreeFloatImage(out2);
//     printf("✓ Cleanup complete\n\n");
// }

// #else  // !USE_GPU

// // Stub function for CPU mode - does nothing
// void test_stream_overlap() {
//     printf("\n[INFO] Stream overlap test is only available in GPU mode\n");
//     printf("       Compile with USE_GPU to enable this test.\n\n");
// }

// #endif  // USE_GPU




// test_streams.c - FIXED: Proper memory allocation check and header guards
#include <stdio.h>
#include <stdlib.h>
#include "klt.h"

// Only compile this when USE_GPU is defined
#ifdef USE_GPU

// Forward declare CUDA types to avoid needing cuda_runtime.h in gcc compilation
#ifndef __CUDACC__
// When compiled with gcc, we need to forward declare CUDA types
typedef struct CUstream_st *cudaStream_t;
typedef struct CUevent_st *cudaEvent_t;
typedef int cudaError_t;

// Forward declare CUDA functions we use
extern cudaError_t cudaEventCreate(cudaEvent_t *event);
extern cudaError_t cudaEventDestroy(cudaEvent_t event);
extern cudaError_t cudaEventRecord(cudaEvent_t event, cudaStream_t stream);
extern cudaError_t cudaEventElapsedTime(float *ms, cudaEvent_t start, cudaEvent_t end);
extern cudaError_t cudaDeviceSynchronize(void);
extern const char* cudaGetErrorString(cudaError_t error);

#define cudaSuccess 0

#else
// When compiled with nvcc, use the real headers
#include <cuda_runtime.h>
#endif

#include "gpu_memory_pool.h"

// Forward declarations for GPU functions
extern void convolveImageVert_GPU(
    _KLT_FloatImage imgin,
    ConvolutionKernel kernel,
    _KLT_FloatImage imgout,
    GPUSyncMode sync);

extern void convolveImageHoriz_GPU(
    _KLT_FloatImage imgin,
    ConvolutionKernel kernel,
    _KLT_FloatImage imgout,
    GPUSyncMode sync);

void test_stream_overlap() {
    printf("\n");
    printf("╔══════════════════════════════════════════════════════════╗\n");
    printf("║           TESTING STREAM OVERLAP                         ║\n");
    printf("╚══════════════════════════════════════════════════════════╝\n\n");
    
    // Create test images
    int ncols = 320, nrows = 240;
    printf("Creating test images (%dx%d)...\n", ncols, nrows);
    
    _KLT_FloatImage img1 = _KLTCreateFloatImage(ncols, nrows);
    _KLT_FloatImage img2 = _KLTCreateFloatImage(ncols, nrows);
    _KLT_FloatImage out1 = _KLTCreateFloatImage(ncols, nrows);
    _KLT_FloatImage out2 = _KLTCreateFloatImage(ncols, nrows);
    
    // 🔥 CHECK IF ALLOCATION SUCCEEDED
    if (!img1 || !img1->data || !img2 || !img2->data || 
        !out1 || !out1->data || !out2 || !out2->data) {
        fprintf(stderr, "ERROR: Failed to allocate test images!\n");
        fprintf(stderr, "  img1=%p (data=%p)\n", (void*)img1, img1 ? (void*)img1->data : NULL);
        fprintf(stderr, "  img2=%p (data=%p)\n", (void*)img2, img2 ? (void*)img2->data : NULL);
        fprintf(stderr, "  out1=%p (data=%p)\n", (void*)out1, out1 ? (void*)out1->data : NULL);
        fprintf(stderr, "  out2=%p (data=%p)\n", (void*)out2, out2 ? (void*)out2->data : NULL);
        
        // Cleanup what we can
        if (img1) _KLTFreeFloatImage(img1);
        if (img2) _KLTFreeFloatImage(img2);
        if (out1) _KLTFreeFloatImage(out1);
        if (out2) _KLTFreeFloatImage(out2);
        
        printf("⚠️  Skipping stream overlap test due to allocation failure\n\n");
        return;
    }
    
    printf("✓ Test images allocated successfully\n");
    
    // Fill with test data
    printf("Filling test data...\n");
    for (int i = 0; i < ncols * nrows; i++) {
        img1->data[i] = (float)i / (ncols * nrows);
        img2->data[i] = (float)(ncols * nrows - i) / (ncols * nrows);
    }
    printf("✓ Test data filled\n");
    
    // Create kernel
    ConvolutionKernel kernel;
    float kernel_data[7] = {1.0f, 2.0f, 3.0f, 4.0f, 3.0f, 2.0f, 1.0f};
    kernel.width = 7;
    kernel.data = kernel_data;
    
    printf("Creating CUDA events...\n");
    cudaEvent_t start, mid1, mid2, end;
    cudaError_t err;
    
    err = cudaEventCreate(&start);
    if (err != cudaSuccess) {
        fprintf(stderr, "Failed to create start event: %s\n", cudaGetErrorString(err));
        goto cleanup;
    }
    err = cudaEventCreate(&mid1);
    if (err != cudaSuccess) {
        fprintf(stderr, "Failed to create mid1 event: %s\n", cudaGetErrorString(err));
        cudaEventDestroy(start);
        goto cleanup;
    }
    err = cudaEventCreate(&mid2);
    if (err != cudaSuccess) {
        fprintf(stderr, "Failed to create mid2 event: %s\n", cudaGetErrorString(err));
        cudaEventDestroy(start);
        cudaEventDestroy(mid1);
        goto cleanup;
    }
    err = cudaEventCreate(&end);
    if (err != cudaSuccess) {
        fprintf(stderr, "Failed to create end event: %s\n", cudaGetErrorString(err));
        cudaEventDestroy(start);
        cudaEventDestroy(mid1);
        cudaEventDestroy(mid2);
        goto cleanup;
    }
    printf("✓ CUDA events created\n\n");
    
    // Use default stream (NULL) instead of specific stream for testing
    cudaStream_t stream = 0;
    
    // TEST 1: With sync (old way)
    printf("Test 1: WITH sync after each operation (OLD WAY)\n");
    printf("-----------------------------------------------\n");
    cudaEventRecord(start, stream);
    convolveImageVert_GPU(img1, kernel, out1, GPU_SYNC_STREAM);
    cudaEventRecord(mid1, stream);
    convolveImageHoriz_GPU(img2, kernel, out2, GPU_SYNC_STREAM);
    cudaEventRecord(mid2, stream);
    cudaDeviceSynchronize();  // Make sure all operations complete
    
    float time1 = 0.0f, time2 = 0.0f, total_sync = 0.0f;
    cudaEventElapsedTime(&time1, start, mid1);
    cudaEventElapsedTime(&time2, mid1, mid2);
    total_sync = time1 + time2;
    
    printf("  Operation 1: %.2f ms\n", time1);
    printf("  Operation 2: %.2f ms\n", time2);
    printf("  Total time:  %.2f ms\n\n", total_sync);
    
    // TEST 2: Without sync (new way)
    printf("Test 2: WITHOUT sync (NEW WAY - OVERLAPPED)\n");
    printf("--------------------------------------------\n");
    cudaEventRecord(start, stream);
    convolveImageVert_GPU(img1, kernel, out1, GPU_SYNC_NONE);
    convolveImageHoriz_GPU(img2, kernel, out2, GPU_SYNC_NONE);
    cudaEventRecord(end, stream);
    GPU_SyncAllStreams();  // Sync all streams once
    
    float total_async = 0.0f;
    cudaEventElapsedTime(&total_async, start, end);
    
    printf("  Total time:  %.2f ms\n\n", total_async);
    
    // Calculate speedup
    float speedup = (total_sync > 0.0f) ? (total_sync / total_async) : 1.0f;
    float overlap_pct = (total_sync > 0.0f) ? ((1.0f - total_async / total_sync) * 100.0f) : 0.0f;
    
    printf("╔══════════════════════════════════════════════════════════╗\n");
    printf("║                    RESULTS                               ║\n");
    printf("╠══════════════════════════════════════════════════════════╣\n");
    printf("║  Speedup:        %.2fx faster                          ║\n", speedup);
    printf("║  Overlap:        %.1f%% overlap achieved                ║\n", overlap_pct);
    printf("║                                                          ║\n");
    if (speedup > 1.3f) {
        printf("║  Status:         ✅ EXCELLENT! Streams working!         ║\n");
    } else if (speedup > 1.1f) {
        printf("║  Status:         ✅ GOOD! Some overlap achieved          ║\n");
    } else {
        printf("║  Status:         ⚠️  WARNING: Little/no overlap         ║\n");
    }
    printf("╚══════════════════════════════════════════════════════════╝\n\n");
    
    // Cleanup events
    cudaEventDestroy(start);
    cudaEventDestroy(mid1);
    cudaEventDestroy(mid2);
    cudaEventDestroy(end);
    
cleanup:
    // Cleanup images
    printf("Cleaning up test images...\n");
    _KLTFreeFloatImage(img1);
    _KLTFreeFloatImage(img2);
    _KLTFreeFloatImage(out1);
    _KLTFreeFloatImage(out2);
    printf("✓ Cleanup complete\n\n");
}

#else  // !USE_GPU

// Stub function for CPU mode - does nothing
void test_stream_overlap() {
    printf("\n[INFO] Stream overlap test is only available in GPU mode\n");
    printf("       Compile with USE_GPU to enable this test.\n\n");
}

#endif  // USE_GPU