// #ifndef GPU_MEMORY_POOL_H
// #define GPU_MEMORY_POOL_H
// #include <stddef.h>
// #include <cuda_runtime.h>
// #ifdef __cplusplus
// extern "C" {
// #endif
// //=============================================================================
// // SYNC MODE ENUM (5.1 - Add this)
// //=============================================================================
// typedef enum {
//     GPU_SYNC_NONE = 0,      // Caller will sync later
//     GPU_SYNC_STREAM,        // Sync only the stream used for the op
//     GPU_SYNC_ALL           // Device-wide sync (legacy)
// } GPUSyncMode;

// //=============================================================================
// // STREAM SYNCHRONIZATION (5.1 - Add these prototypes)
// //=============================================================================
// void GPU_SyncConvolutionStream(void);
// void GPU_SyncFeatureStream(void);
// void GPU_SyncPyramidStream(void);

// //=============================================================================
// // PINNED MEMORY HELPERS (5.6 - Add these)
// //=============================================================================
// float* GPU_AllocPinnedFloat(size_t n);
// int* GPU_AllocPinnedInt(size_t n);
// unsigned char* GPU_AllocPinnedUChar(size_t n);
// void GPU_FreePinned(void *ptr);

// //=============================================================================
// // INITIALIZATION & CLEANUP
// //=============================================================================
// void GPU_InitMemoryPool(int max_ncols, int max_nrows, int max_n_features, int num_pyramid_levels);
// void GPU_FreeMemoryPool(void);
// //=============================================================================
// // STREAM ACCESSORS
// //=============================================================================
// cudaStream_t GPU_GetDefaultStream(void);
// cudaStream_t GPU_GetConvolutionStream(void);
// cudaStream_t GPU_GetFeatureStream(void);
// cudaStream_t GPU_GetPyramidStream(void);
// //=============================================================================
// // STREAM SYNCHRONIZATION
// //=============================================================================
// void GPU_SyncAllStreams(void);
// void GPU_SyncStream(cudaStream_t stream);
// // Convenience sync helpers
// void GPU_SyncConvolutionStream(void);
// void GPU_SyncFeatureStream(void);
// void GPU_SyncPyramidStream(void);
// //=============================================================================
// // PYRAMID BUFFER ACCESSORS
// //=============================================================================
// float* GPU_GetPyramidImage(int level);
// float* GPU_GetPyramidGradX(int level);
// float* GPU_GetPyramidGradY(int level);
// size_t GPU_GetPyramidSize(int level);
// int GPU_GetNumPyramidLevels(void);
// //=============================================================================
// // WORKING BUFFER ACCESSORS
// //=============================================================================
// float* GPU_GetWorkInput(void);
// float* GPU_GetWorkOutput(void);
// float* GPU_GetWorkTemp(void);
// float* GPU_GetKernel(void);
// //=============================================================================
// // FEATURE BUFFER ACCESSORS
// //=============================================================================
// float* GPU_GetFeatX(void);
// float* GPU_GetFeatY(void);
// int* GPU_GetFeatVal(void);
// int* GPU_GetPointlist(void);
// //=============================================================================
// // POOL STATUS & UTILITIES
// //=============================================================================
// size_t GPU_GetMaxImageSize(void);
// size_t GPU_GetMaxKernelSize(void);
// size_t GPU_GetMaxFeatures(void);
// int GPU_IsPoolInitialized(void);
// double GPU_GetInitTime(void);
// void GPU_GetPoolDimensions(int *ncols, int *nrows);
// void GPU_PrintPoolStatus(void);
// //=============================================================================
// // PINNED MEMORY ALLOCATION HELPERS
// //=============================================================================
// float* GPU_AllocPinnedFloat(size_t n);
// void GPU_FreePinned(void *ptr);
// #ifdef __cplusplus
// }
// #endif
// #endif // GPU_MEMORY_POOL_H


#ifndef GPU_MEMORY_POOL_H
#define GPU_MEMORY_POOL_H
#include <stddef.h>

// Only include CUDA headers when compiling with NVCC or when __CUDACC__ is defined
#ifdef __CUDACC__
#include <cuda_runtime.h>
#endif

#ifdef __cplusplus
extern "C" {
#endif

//=============================================================================
// SYNC MODE ENUM (5.1 - Add this)
//=============================================================================
typedef enum {
    GPU_SYNC_NONE = 0,      // Caller will sync later
    GPU_SYNC_STREAM,        // Sync only the stream used for the op
    GPU_SYNC_ALL           // Device-wide sync (legacy)
} GPUSyncMode;

//=============================================================================
// STREAM SYNCHRONIZATION (5.1 - Add these prototypes)
//=============================================================================
void GPU_SyncConvolutionStream(void);
void GPU_SyncFeatureStream(void);
void GPU_SyncPyramidStream(void);

//=============================================================================
// PINNED MEMORY HELPERS (5.6 - Add these)
//=============================================================================
float* GPU_AllocPinnedFloat(size_t n);
int* GPU_AllocPinnedInt(size_t n);
unsigned char* GPU_AllocPinnedUChar(size_t n);
void GPU_FreePinned(void *ptr);

//=============================================================================
// INITIALIZATION & CLEANUP
//=============================================================================
void GPU_InitMemoryPool(int max_ncols, int max_nrows, int max_n_features, int num_pyramid_levels);
void GPU_FreeMemoryPool(void);

//=============================================================================
// STREAM ACCESSORS
//=============================================================================
#ifdef __CUDACC__
cudaStream_t GPU_GetDefaultStream(void);
cudaStream_t GPU_GetConvolutionStream(void);
cudaStream_t GPU_GetFeatureStream(void);
cudaStream_t GPU_GetPyramidStream(void);
#endif

//=============================================================================
// STREAM SYNCHRONIZATION
//=============================================================================
void GPU_SyncAllStreams(void);
#ifdef __CUDACC__
void GPU_SyncStream(cudaStream_t stream);
#endif

// Convenience sync helpers
void GPU_SyncConvolutionStream(void);
void GPU_SyncFeatureStream(void);
void GPU_SyncPyramidStream(void);

//=============================================================================
// PYRAMID BUFFER ACCESSORS
//=============================================================================
float* GPU_GetPyramidImage(int level);
float* GPU_GetPyramidGradX(int level);
float* GPU_GetPyramidGradY(int level);
size_t GPU_GetPyramidSize(int level);
int GPU_GetNumPyramidLevels(void);

//=============================================================================
// WORKING BUFFER ACCESSORS
//=============================================================================
float* GPU_GetWorkInput(void);
float* GPU_GetWorkOutput(void);
float* GPU_GetWorkTemp(void);
float* GPU_GetKernel(void);

//=============================================================================
// FEATURE BUFFER ACCESSORS
//=============================================================================
float* GPU_GetFeatX(void);
float* GPU_GetFeatY(void);
int* GPU_GetFeatVal(void);
int* GPU_GetPointlist(void);

//=============================================================================
// POOL STATUS & UTILITIES
//=============================================================================
size_t GPU_GetMaxImageSize(void);
size_t GPU_GetMaxKernelSize(void);
size_t GPU_GetMaxFeatures(void);
int GPU_IsPoolInitialized(void);
double GPU_GetInitTime(void);
void GPU_GetPoolDimensions(int *ncols, int *nrows);
void GPU_PrintPoolStatus(void);

//=============================================================================
// PINNED MEMORY ALLOCATION HELPERS
//=============================================================================
float* GPU_AllocPinnedFloat(size_t n);
void GPU_FreePinned(void *ptr);

#ifdef __cplusplus
}
#endif
#endif // GPU_MEMORY_POOL_H