// klt_config.h - Configuration header for GPU/CPU mode
#ifndef KLT_CONFIG_H
#define KLT_CONFIG_H
#include "klt.h"

//=============================================================================
// GPU function declarations (only available when USE_GPU is defined)
//=============================================================================
#ifdef USE_GPU
    // Need to include gpu_memory_pool.h for GPUSyncMode
    #include "gpu_memory_pool.h"
    
    #ifdef __cplusplus
    extern "C" {
    #endif
    
    // 🔥 UPDATED: Added GPUSyncMode parameter
    void convolveImageVert_GPU(_KLT_FloatImage imgin,
                               ConvolutionKernel kernel,
                               _KLT_FloatImage imgout,
                               GPUSyncMode sync);
    
    void convolveImageHoriz_GPU(_KLT_FloatImage imgin,
                                ConvolutionKernel kernel,
                                _KLT_FloatImage imgout,
                                GPUSyncMode sync);
    
    void convolveSeparable_GPU(_KLT_FloatImage imgin,
                               ConvolutionKernel horiz_kernel,
                               ConvolutionKernel vert_kernel,
                               _KLT_FloatImage imgout,
                               GPUSyncMode sync);
    
    #ifdef __cplusplus
    }
    #endif
#endif

//=============================================================================
// Public API (unified interface for GPU/CPU)
// These are the wrappers that dispatch to GPU or CPU
//=============================================================================
void convolveImageVert(_KLT_FloatImage imgin,
                       ConvolutionKernel kernel,
                       _KLT_FloatImage imgout);

void convolveImageHoriz(_KLT_FloatImage imgin,
                        ConvolutionKernel kernel,
                        _KLT_FloatImage imgout);

#endif // KLT_CONFIG_H