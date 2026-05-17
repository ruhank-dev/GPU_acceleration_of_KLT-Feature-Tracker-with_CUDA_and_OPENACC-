// convolve_wrapper.c - Updated to use shared memory version
#include "klt_config.h"
#include "klt.h"
#include "gpu_stats.h"

#ifdef USE_GPU
// Declare SHARED MEMORY versions
extern void convolveImageVert_GPU_Shared(_KLT_FloatImage imgin,
                                          ConvolutionKernel kernel,
                                          _KLT_FloatImage imgout,
                                          GPUSyncMode sync);

extern void convolveImageHoriz_GPU_Shared(_KLT_FloatImage imgin,
                                           ConvolutionKernel kernel,
                                           _KLT_FloatImage imgout,
                                           GPUSyncMode sync);
#endif

// CPU fallback declarations
extern void _convolveImageVert(_KLT_FloatImage imgin,
                               ConvolutionKernel kernel,
                               _KLT_FloatImage imgout);

extern void _convolveImageHoriz(_KLT_FloatImage imgin,
                                ConvolutionKernel kernel,
                                _KLT_FloatImage imgout);

//=============================================================================
// Public wrapper functions - NOW USE SHARED MEMORY
//=============================================================================

void convolveImageVert(_KLT_FloatImage imgin,
                       ConvolutionKernel kernel,
                       _KLT_FloatImage imgout)
{
#ifdef USE_OPENACC
    convolveImageVert_OpenACC(imgin, kernel, imgout);
#elif defined(USE_GPU)
    convolveImageVert_GPU_Shared(imgin, kernel, imgout, GPU_SYNC_STREAM);
#else
    _convolveImageVert(imgin, kernel, imgout);
#endif
}

void convolveImageHoriz(_KLT_FloatImage imgin,
                        ConvolutionKernel kernel,
                        _KLT_FloatImage imgout)
{
#ifdef USE_OPENACC
    convolveImageHoriz_OpenACC(imgin, kernel, imgout);
#elif defined(USE_GPU)
    convolveImageHoriz_GPU_Shared(imgin, kernel, imgout, GPU_SYNC_STREAM);
#else
    _convolveImageHoriz(imgin, kernel, imgout);
#endif
}