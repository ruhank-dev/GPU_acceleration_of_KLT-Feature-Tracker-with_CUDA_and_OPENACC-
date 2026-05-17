// example3.c - OPTIMIZED: Batched I/O for maximum GPU performance
#include <stdlib.h>
#include <stdio.h>
#include <string.h>
#include "pnmio.h"
#include <math.h>
#include "klt.h"
#include <sys/time.h>

double get_time() {
    struct timeval t;
    gettimeofday(&t, NULL);
    return t.tv_sec + t.tv_usec * 1e-6;
}

#ifdef USE_OPENACC
#include <openacc.h>
#endif

#ifdef USE_GPU
#include "gpu_memory_pool.h"
#include <cuda_runtime.h>

// Only include NVTX if the library is available
// We'll use it optionally for profiling
#ifdef ENABLE_NVTX
#include <nvToolsExt.h>
#else
// Define no-op macros when NVTX is not available
#define nvtxRangePush(name) do {} while(0)
#define nvtxRangePop() do {} while(0)
#endif

extern void print_unified_gpu_stats();

__attribute__((constructor))
static void warm_cuda() {
    cudaFree(0);
}
#else
extern void print_feature_operations_stats();
#endif

#ifdef WIN32
int RunExample3()
#else
int main()
#endif
{
  unsigned char *img1;
  char fnamein[100], fnameout[100];
  KLT_TrackingContext tc;
  KLT_FeatureList fl;
  KLT_FeatureTable ft;
  int nFeatures = 150, nFrames = 10;
  int ncols, nrows;
  int i;

  double t_start = get_time();

  tc = KLTCreateTrackingContext();
  tc->nSkippedPixels = 3; 
  fl = KLTCreateFeatureList(nFeatures);
  ft = KLTCreateFeatureTable(nFrames, nFeatures);
  tc->sequentialMode = TRUE;
  tc->writeInternalImages = FALSE;
  tc->affineConsistencyCheck = -1;

  // Load first frame to get dimensions
  img1 = pgmReadFile("img0.pgm", NULL, &ncols, &nrows);
  if (!img1) {
      printf("ERROR: Failed to read img0.pgm!\n");
      return 1;
  }
  
  printf("Image img0.pgm loaded: %d x %d\n", ncols, nrows);

// 🔥 AUTO-SCALE FOR RESOLUTION
float scale_factor = sqrtf((ncols * nrows) / (320.0f * 240.0f));
printf("📐 Resolution scale factor: %.2fx\n", scale_factor);

tc = KLTCreateTrackingContext();

// Apply scaled parameters with better scaling logic
tc->window_width = ((int)(7 * scale_factor) | 1);
tc->window_height = ((int)(7 * scale_factor) | 1);

// ⚠️ Don't scale nSkippedPixels linearly - use sqrt or cap it
tc->nSkippedPixels = (int)(3 * sqrtf(scale_factor));  // More reasonable
if (tc->nSkippedPixels > 6) tc->nSkippedPixels = 6;  // Cap at 6

tc->mindist = (int)(10 * scale_factor);

// ✅ Use consistent border calculation
tc->borderx = (int)(tc->mindist / 2.0);
tc->bordery = (int)(tc->mindist / 2.0);

// Ensure borders are at least window_width/2
if (tc->borderx < tc->window_width/2) tc->borderx = tc->window_width/2;
if (tc->bordery < tc->window_height/2) tc->bordery = tc->window_height/2;

// Scale min_eigenvalue more conservatively
tc->min_eigenvalue = (int)(400 * scale_factor);  // Linear, not quadratic

printf("🔧 Scaled parameters:\n");
printf("   Window: %dx%d\n", tc->window_width, tc->window_height);
printf("   Skip: %d pixels\n", tc->nSkippedPixels);
printf("   MinDist: %d\n", tc->mindist);
printf("   MinEigen: %d\n", tc->min_eigenvalue);
printf("   Border: %dx%d\n", tc->borderx, tc->bordery);

tc->sequentialMode = TRUE;
tc->writeInternalImages = FALSE;
tc->affineConsistencyCheck = -1;

#ifdef USE_GPU
  // ⚠️ CRITICAL: Calculate borders EXACTLY as GPU kernel does
  int borderx = tc->borderx;
  int bordery = tc->bordery;
  int skip = tc->nSkippedPixels;

  // Ensure borders are at least window_width/2 (for gradient computation)
  if (borderx < tc->window_width/2) borderx = tc->window_width/2;
  if (bordery < tc->window_height/2) bordery = tc->window_height/2;

  // 🔥 EXACT MATCH to GPU kernel calculation in feature_ops_gpu.cu
  int grid_width = ((ncols - 2 * borderx) + skip) / (skip + 1);
  int grid_height = ((nrows - 2 * bordery) + skip) / (skip + 1);
  size_t max_candidates = (size_t)grid_width * (size_t)grid_height;

  // Add 20% safety margin for edge cases and variations
  max_candidates = (max_candidates * 12) / 10;

  printf("📊 Feature Grid Analysis:\n");
  printf("   Image size: %dx%d\n", ncols, nrows);
  printf("   Borders: (%d, %d)\n", borderx, bordery);
  printf("   Skip pixels: %d\n", skip);
  printf("   Grid size: %dx%d\n", grid_width, grid_height);
  printf("   Max candidates: %zu (with 20%% margin)\n", max_candidates);
  printf("   Memory for features: %.2f MB\n", 
         (max_candidates * (2*sizeof(float) + sizeof(int)) * 3) / (1024.0*1024.0));

  GPU_InitMemoryPool(ncols, nrows, max_candidates, tc->nPyramidLevels);
  printf("GPU Memory Pool initialized successfully!\n");
#endif

  //==========================================================================
  // STEP 1: Pre-allocate All Frame Storage
  //==========================================================================
  printf("\n📦 Pre-allocating memory for all frames...\n");
  
  unsigned char **all_frames = (unsigned char**)malloc(nFrames * sizeof(unsigned char*));
  if (!all_frames) {
      printf("ERROR: Failed to allocate frame array!\n");
      free(img1);
      return 1;
  }
  
#ifdef USE_GPU
  // Use pinned memory for all frames (faster GPU transfers)
  for (i = 0; i < nFrames; i++) {
      all_frames[i] = GPU_AllocPinnedUChar(ncols * nrows);
      if (!all_frames[i]) {
          printf("ERROR: Failed to allocate pinned memory for frame %d!\n", i);
          // Cleanup already allocated
          for (int j = 0; j < i; j++) {
              GPU_FreePinned(all_frames[j]);
          }
          free(all_frames);
          free(img1);
          return 1;
      }
  }
  printf("✓ Allocated pinned memory for %d frames (%zu MB total)\n", 
         nFrames, (nFrames * (size_t)ncols * nrows) / (1024*1024));
#else
  for (i = 0; i < nFrames; i++) {
      all_frames[i] = (unsigned char*)malloc(ncols * nrows * sizeof(unsigned char));
      if (!all_frames[i]) {
          printf("ERROR: Failed to allocate memory for frame %d!\n", i);
          for (int j = 0; j < i; j++) {
              free(all_frames[j]);
          }
          free(all_frames);
          free(img1);
          return 1;
      }
  }
  printf("✓ Allocated memory for %d frames (%zu MB total)\n", 
         nFrames, (nFrames * (size_t)ncols * nrows) / (1024*1024));
#endif

  //==========================================================================
  // STEP 2: Batch Read All Images
  //==========================================================================
  printf("\n🔥 Loading all frames into memory...\n");
  double io_start = get_time();
  
  // Copy first frame (already loaded)
  memcpy(all_frames[0], img1, ncols * nrows);
  printf("  ✓ Frame 0 (already loaded)\n");
  
  // Load remaining frames
  for (i = 1; i < nFrames; i++) {
      sprintf(fnamein, "img%d.pgm", i);
      pgmReadFile(fnamein, all_frames[i], &ncols, &nrows);
      printf("  ✓ Frame %d loaded\n", i);
  }
  
  double io_end = get_time();
  printf("✅ All %d frames loaded in %.3f seconds\n", nFrames, io_end - io_start);

  //==========================================================================
  // STEP 3: Process Without I/O
  //==========================================================================
  printf("\n");
  printf("╔═══════════════════════════════════════════════════════════════╗\n");
  printf("║              STARTING KLT FEATURE TRACKING                    ║\n");
  printf("╚═══════════════════════════════════════════════════════════════╝\n");
  printf("Configuration:\n");
  printf("  - Features: %d\n", nFeatures);
  printf("  - Frames: %d\n", nFrames);
  printf("  - Image size: %dx%d\n", ncols, nrows);
  printf("  - Window size: %dx%d\n", tc->window_width, tc->window_height);
  printf("  - Pyramid levels: %d\n", tc->nPyramidLevels);
#ifdef USE_OPENACC
  printf("  - Mode: OpenACC ACCELERATED 🚀\n");
#elif defined(USE_GPU)
  printf("  - Mode: GPU ACCELERATED ⚡ (Batched I/O)\n");
#else
  printf("  - Mode: CPU (Batched I/O)\n");
#endif
  printf("\n");

  double tracking_start = get_time();
  
  // Kernel time tracking for GPU/OpenACC
#if defined(USE_GPU) || defined(USE_OPENACC)
  double total_kernel_time = 0.0;
#endif

  // Frame 0: Select initial features
  printf("Frame 0: Selecting good features...\n");

#ifdef USE_GPU
  nvtxRangePush("Frame0_SelectFeatures");
  cudaEvent_t frame0_start, frame0_end;
  cudaEventCreate(&frame0_start);
  cudaEventCreate(&frame0_end);
  cudaEventRecord(frame0_start, 0);
#elif defined(USE_OPENACC)
  double frame0_start = get_time();
#endif

  KLTSelectGoodFeatures(tc, all_frames[0], ncols, nrows, fl);

#ifdef USE_GPU
  cudaEventRecord(frame0_end, 0);
  cudaEventSynchronize(frame0_end);
  nvtxRangePop();

  float frame0_ms;
  cudaEventElapsedTime(&frame0_ms, frame0_start, frame0_end);
  printf("  GPU frame 0 time: %.2f ms\n", frame0_ms);
  total_kernel_time = frame0_ms / 1000.0;

  cudaEventDestroy(frame0_start);
  cudaEventDestroy(frame0_end);
#elif defined(USE_OPENACC)
  double frame0_end = get_time();
  total_kernel_time = frame0_end - frame0_start;
  printf("  OpenACC frame 0 time: %.2f ms\n", (frame0_end - frame0_start) * 1000.0);
#endif

  KLTStoreFeatureList(fl, ft, 0);
  printf("  ✅ Found %d features\n", KLTCountRemainingFeatures(fl));

  // Track features across frames
#ifdef USE_GPU
  cudaEvent_t frame_start, frame_end;
  cudaEventCreate(&frame_start);
  cudaEventCreate(&frame_end);
#endif

  for (i = 1; i < nFrames; i++) {
      printf("\nFrame %d: Tracking features...\n", i);
      
#ifdef USE_GPU
      char rangeName[64];
      sprintf(rangeName, "Frame%d_TrackFeatures", i);
      nvtxRangePush(rangeName);
      
      cudaEventRecord(frame_start, 0);
#elif defined(USE_OPENACC)
      double frame_start = get_time();
#endif
      
      KLTTrackFeatures(tc, all_frames[i-1], all_frames[i], ncols, nrows, fl);
      
#ifdef USE_GPU
      cudaEventRecord(frame_end, 0);
      cudaEventSynchronize(frame_end);
      nvtxRangePop();
      
      float frame_ms;
      cudaEventElapsedTime(&frame_ms, frame_start, frame_end);
      printf("  GPU frame %d time: %.2f ms\n", i, frame_ms);
      total_kernel_time += (frame_ms / 1000.0);
#elif defined(USE_OPENACC)
      double frame_end = get_time();
      total_kernel_time += (frame_end - frame_start);
      printf("  OpenACC frame %d time: %.2f ms\n", i, (frame_end - frame_start) * 1000.0);
#endif
    
#ifdef REPLACE
      KLTReplaceLostFeatures(tc, all_frames[i], ncols, nrows, fl);
#endif
        
      KLTStoreFeatureList(fl, ft, i);
      printf("  ✅ Tracked %d features\n", KLTCountRemainingFeatures(fl));
  }

#ifdef USE_GPU
  cudaEventDestroy(frame_start);
  cudaEventDestroy(frame_end);
#endif

  double tracking_end = get_time();
  double tracking_time = tracking_end - tracking_start;

  //==========================================================================
  // STEP 4: Batch Write Results
  //==========================================================================
  printf("\n💾 Writing visualization results...\n");
  double write_start = get_time();

#if defined(USE_GPU) || defined(USE_OPENACC)
#ifdef USE_GPU
  GPU_SyncAllStreams();
  cudaDeviceSynchronize();
  printf("  ✅ GPU operations synchronized\n");
#else
  printf("  ✅ OpenACC operations synchronized\n");
#endif
#endif

  for (i = 0; i < nFrames; i++) {
      sprintf(fnameout, "feat%d.ppm", i);
      KLTExtractFeatureList(fl, ft, i);
      
#if defined(USE_GPU) || defined(USE_OPENACC)
#ifdef USE_GPU
      cudaDeviceSynchronize();
#endif
#endif
      
      int valid_count = 0;
      for (int j = 0; j < fl->nFeatures; j++) {
          if (fl->feature[j]->val >= 0) {
              valid_count++;
          }
      }
      printf("  Frame %d: %d valid features (of %d total)\n", i, valid_count, fl->nFeatures);
      
      KLTWriteFeatureListToPPM(fl, all_frames[i], ncols, nrows, fnameout);
      printf("  ✅ Written %s\n", fnameout);
  }
  
  double write_end = get_time();
  printf("✅ All visualization files written in %.3f seconds\n", write_end - write_start);

  //==========================================================================
  // STEP 5: Print Final Timing Summary
  //==========================================================================
#ifdef USE_GPU
  printf("\n");
  printf("╔═══════════════════════════════════════════════════════════════╗\n");
  printf("║          ACCURATE GPU FRAME TIMING                            ║\n");
  printf("╚═══════════════════════════════════════════════════════════════╝\n");
  printf("Total GPU execution time: %.4f seconds\n", total_kernel_time);
  printf("Average per frame: %.4f seconds\n", total_kernel_time / nFrames);
  printf("GPU KERNEL EXECUTION TIME: %.4fs\n", total_kernel_time);
  printf("\n");
#elif defined(USE_OPENACC)
  printf("\n");
  printf("╔═══════════════════════════════════════════════════════════════╗\n");
  printf("║          OpenACC PERFORMANCE SUMMARY                          ║\n");
  printf("╚═══════════════════════════════════════════════════════════════╝\n");
  printf("Total OpenACC execution time: %.4f seconds\n", total_kernel_time);
  printf("Average per frame: %.4f seconds\n", total_kernel_time / nFrames);
  printf("Processing rate: %.2f fps\n", nFrames / total_kernel_time);
  printf("OpenACC KERNEL EXECUTION TIME: %.4fs\n", total_kernel_time);
  printf("\n");
#endif

  double t_end = get_time();
  double total_time = t_end - t_start;

  printf("\n");
  printf("╔═══════════════════════════════════════════════════════════════╗\n");
  printf("║                    TRACKING COMPLETED                         ║\n");
  printf("╚═══════════════════════════════════════════════════════════════╝\n");
  printf("⏱️  Total execution time: %.4f seconds\n", total_time);
  printf("\n");
  printf("📊 Time Breakdown:\n");
  printf("    ├─ Image loading:      %.4f seconds (%.1f%%)\n", 
         io_end - io_start, 100.0 * (io_end - io_start) / total_time);
  printf("    ├─ Feature tracking:   %.4f seconds (%.1f%%)\n", 
         tracking_time, 100.0 * tracking_time / total_time);
#if defined(USE_GPU) || defined(USE_OPENACC)
#ifdef USE_GPU
  printf("    │   ├─ Pure GPU work:  %.4f seconds\n", total_kernel_time);
#else
  printf("    │   ├─ Pure OpenACC:   %.4f seconds\n", total_kernel_time);
#endif
  printf("    │   └─ CPU overhead:   %.4f seconds\n", tracking_time - total_kernel_time);
#endif
  printf("    ├─ Writing results:    %.4f seconds (%.1f%%)\n", 
         write_end - write_start, 100.0 * (write_end - write_start) / total_time);
  printf("    └─ Other (init, etc):  %.4f seconds (%.1f%%)\n",
         total_time - (io_end - io_start) - tracking_time - (write_end - write_start),
         100.0 * (total_time - (io_end - io_start) - tracking_time - (write_end - write_start)) / total_time);
  printf("\n");
  printf("🎯 Performance Metrics:\n");
  printf("    ├─ Time per frame:     %.4f seconds\n", total_time / nFrames);
  printf("    ├─ Processing rate:    %.2f fps\n", nFrames / total_time);
  printf("    └─ Throughput:         %.2f Mpixels/sec\n", 
         (ncols * nrows * nFrames) / (total_time * 1e6));
  printf("\n");

#ifdef USE_GPU
  print_unified_gpu_stats();
#elif defined(USE_OPENACC)
  print_unified_gpu_stats();
#endif

  //==========================================================================
  // STEP 6: Cleanup
  //==========================================================================
  printf("\n🧹 Cleaning up...\n");
  KLTFreeFeatureTable(ft);
  KLTFreeFeatureList(fl);
  KLTFreeTrackingContext(tc);
  free(img1);
  
  printf("  ├─ Freeing frame buffers...\n");
  for (i = 0; i < nFrames; i++) {
#ifdef USE_GPU
      GPU_FreePinned(all_frames[i]);
#else
      free(all_frames[i]);
#endif
  }
  free(all_frames);
  printf("  ✓ All frames freed\n");
  
#ifdef USE_GPU
  GPU_FreeMemoryPool();
  printf("  ✓ GPU memory pool freed\n");
#endif
  
  printf("✅ Done!\n\n");

  return 0;
}