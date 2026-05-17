// // pyramid_wrapper.c - Wrapper to dispatch pyramid computation to GPU or CPU
// #include "pyramid.h"
// #include "convolve.h"
// #include "error.h"
// #include <stdio.h>
// #include <string.h>
// #include <stdlib.h>
// #include <assert.h>
// #include <math.h>

// #ifdef USE_GPU

// #include <nvToolsExt.h>
// #endif

// #ifdef USE_GPU
// extern void _KLTUploadPyramidImage_GPU(int level, _KLT_FloatImage img);
// #endif
// //=============================================================================
// // FORWARD DECLARATIONS
// //=============================================================================
// #ifdef USE_GPU
// extern void _KLTComputePyramid_GPU(
//     _KLT_FloatImage img_level0,
//     void *pyramid_ptr,
//     ConvolutionKernel gauss_kernel,
//     int subsampling);
// #endif

// //=============================================================================
// // PYRAMID ALLOCATION/DEALLOCATION (from original pyramid.c)
// //=============================================================================

// _KLT_Pyramid _KLTCreatePyramid(
//     int ncols,
//     int nrows,
//     int subsampling,
//     int nlevels)
// {
//     _KLT_Pyramid pyramid;
//     int nbytes = sizeof(_KLT_PyramidRec) +
//         nlevels * sizeof(_KLT_FloatImage *) +
//         nlevels * sizeof(int) +
//         nlevels * sizeof(int);
//     int i;

//     if (subsampling != 2 && subsampling != 4 && 
//         subsampling != 8 && subsampling != 16 && subsampling != 32)
//         KLTError("(_KLTCreatePyramid)  Pyramid's subsampling must "
//                  "be either 2, 4, 8, 16, or 32");

//     /* Allocate memory for structure and set parameters */
//     pyramid = (_KLT_Pyramid) malloc(nbytes);
//     if (pyramid == NULL)
//         KLTError("(_KLTCreatePyramid)  Out of memory");

//     /* Set parameters */
//     pyramid->subsampling = subsampling;
//     pyramid->nLevels = nlevels;
//     pyramid->img = (_KLT_FloatImage *) (pyramid + 1);
//     pyramid->ncols = (int *) (pyramid->img + nlevels);
//     pyramid->nrows = (int *) (pyramid->ncols + nlevels);

//     /* Allocate memory for each level of pyramid and assign pointers */
//     for (i = 0; i < nlevels; i++) {
//         pyramid->img[i] = _KLTCreateFloatImage(ncols, nrows);
//         pyramid->ncols[i] = ncols;
//         pyramid->nrows[i] = nrows;
//         ncols /= subsampling;
//         nrows /= subsampling;
//     }

//     return pyramid;
// }

// void _KLTFreePyramid(_KLT_Pyramid pyramid)
// {
//     int i;

//     /* Free images */
//     for (i = 0; i < pyramid->nLevels; i++)
//         _KLTFreeFloatImage(pyramid->img[i]);

//     /* Free structure */
//     free(pyramid);
// }

// //=============================================================================
// // CPU PYRAMID COMPUTATION (original from pyramid.c)
// //=============================================================================

// static void _KLTComputePyramid_CPU(
//     _KLT_FloatImage img,
//     _KLT_Pyramid pyramid,
//     float sigma_fact)
// {
//     _KLT_FloatImage currimg, tmpimg;
//     int ncols = img->ncols, nrows = img->nrows;
//     int subsampling = pyramid->subsampling;
//     int subhalf = subsampling / 2;
//     float sigma = subsampling * sigma_fact;
//     int oldncols;
//     int i, x, y;
    
//     if (subsampling != 2 && subsampling != 4 && 
//         subsampling != 8 && subsampling != 16 && subsampling != 32) {
//         fprintf(stderr, "ERROR: Pyramid's subsampling must be 2, 4, 8, 16, or 32\n");
//         exit(1);
//     }
    
//     assert(pyramid->ncols[0] == img->ncols);
//     assert(pyramid->nrows[0] == img->nrows);
    
//     // Copy original image to level 0
//     memcpy(pyramid->img[0]->data, img->data, ncols*nrows*sizeof(float));
    
//     currimg = img;
//     for (i = 1; i < pyramid->nLevels; i++) {
//         tmpimg = _KLTCreateFloatImage(ncols, nrows);
//         _KLTComputeSmoothedImage(currimg, sigma, tmpimg);
        
//         // Subsample
//         oldncols = ncols;
//         ncols /= subsampling;
//         nrows /= subsampling;
        
//         for (y = 0; y < nrows; y++) {
//             for (x = 0; x < ncols; x++) {
//                 pyramid->img[i]->data[y*ncols+x] = 
//                     tmpimg->data[(subsampling*y+subhalf)*oldncols +
//                                 (subsampling*x+subhalf)];
//             }
//         }
        
//         currimg = pyramid->img[i];
//         _KLTFreeFloatImage(tmpimg);
//     }
// }
// /**
//  * Upload pyramid image from CPU to GPU
//  */

// //=============================================================================
// // MAIN WRAPPER FUNCTION
// //=============================================================================

// /**
//  * WRAPPER: Dispatch to GPU or CPU based on USE_GPU flag
//  * 
//  * This replaces the original _KLTComputePyramid() in pyramid.c
//  */
// void _KLTComputePyramid(
//     _KLT_FloatImage img,
//     _KLT_Pyramid pyramid,
//     float sigma_fact)
// {
// #ifdef USE_OPENACC
//     printf("[PYRAMID] Using OpenACC\n");
    
//     int subsampling = pyramid->subsampling;
//     float sigma = subsampling * sigma_fact;
    
//     // Generate Gaussian kernel
//     static float gauss_data[71];
//     int gauss_width = 7;
    
//     float sum = 0.0f;
//     int hw = gauss_width / 2;
//     for (int i = -hw; i <= hw; i++) {
//         float val = expf(-i*i / (2.0f*sigma*sigma));
//         gauss_data[i+hw] = val;
//         sum += val;
//     }
//     for (int i = 0; i < gauss_width; i++) {
//         gauss_data[i] /= sum;
//     }
    
//     ConvolutionKernel gauss_kernel;
//     gauss_kernel.width = gauss_width;
//     gauss_kernel.data = gauss_data;
    
//     _KLTComputePyramid_OpenACC(img, (void*)pyramid, gauss_kernel, subsampling);
    
// #elif defined(USE_GPU)
//     // GPU path: Use pool buffers (ZERO malloc overhead!)
//     printf("[PYRAMID] Using GPU with pool buffers\n");
    
//     // Compute sigma and get Gaussian kernel
//     int subsampling = pyramid->subsampling;
//     float sigma = subsampling * sigma_fact;
    
//     // Get Gaussian kernel (from convolve.c - it caches kernels)
//     ConvolutionKernel gauss_kernel;
    
//     // Simplified: Use a small Gaussian for pyramid (typically sigma ~1.0)
//     static float gauss_data[71];  // MAX_KERNEL_WIDTH from convolve.c
//     int gauss_width = 7;  // Reasonable default for pyramid smoothing
    
//     // Simple Gaussian generation
//     float sum = 0.0f;
//     int hw = gauss_width / 2;
//     for (int i = -hw; i <= hw; i++) {
//         float val = expf(-i*i / (2.0f*sigma*sigma));
//         gauss_data[i+hw] = val;
//         sum += val;
//     }
//     for (int i = 0; i < gauss_width; i++) {
//         gauss_data[i] /= sum;
//     }
    
//     gauss_kernel.width = gauss_width;
//     gauss_kernel.data = gauss_data;
    
//     _KLTComputePyramid_GPU(img, (void*)pyramid, gauss_kernel, subsampling);
    
// #else
//     // CPU path: Original implementation
//     printf("[PYRAMID] Using CPU (with malloc/free overhead)\n");
//     _KLTComputePyramid_CPU(img, pyramid, sigma_fact);
// #endif
// }
// #ifdef USE_GPU
// extern void _KLTComputePyramidGradients_GPU(
//     int level,
//     ConvolutionKernel gauss_kernel,
//     ConvolutionKernel deriv_kernel,
//     int ncols,
//     int nrows);
// #endif

// /**
//  * Compute gradients for a pyramid level
//  * Wrapper dispatches to GPU or CPU
//  */
// void _KLTComputePyramidGradients(
//     _KLT_FloatImage img,
//     _KLT_FloatImage gradx,
//     _KLT_FloatImage grady,
//     int level,
//     float sigma)
// {
// #ifdef USE_OPENACC
//     printf("[PYRAMID] Computing gradients on OpenACC for level %d\n", level);
    
//     // Generate kernels
//     ConvolutionKernel gauss_kernel, deriv_kernel;
//     static float gauss_data[71], deriv_data[71];
    
//     int gauss_width = 7;
//     int hw = gauss_width / 2;
//     float sum = 0.0f;
    
//     // Gaussian kernel
//     for (int i = -hw; i <= hw; i++) {
//         float val = expf(-i*i / (2.0f*sigma*sigma));
//         gauss_data[i+hw] = val;
//         sum += val;
//     }
//     for (int i = 0; i < gauss_width; i++) {
//         gauss_data[i] /= sum;
//     }
    
//     // Derivative kernel
//     sum = 0.0f;
//     for (int i = -hw; i <= hw; i++) {
//         deriv_data[i+hw] = -i * gauss_data[i+hw];
//         sum -= i * deriv_data[i+hw];
//     }
//     for (int i = 0; i < gauss_width; i++) {
//         deriv_data[i] /= sum;
//     }
    
//     gauss_kernel.width = gauss_width;
//     gauss_kernel.data = gauss_data;
//     deriv_kernel.width = gauss_width;
//     deriv_kernel.data = deriv_data;
    
//     _KLTComputePyramidGradients_OpenACC(level, gauss_kernel, deriv_kernel,
//                                         img->ncols, img->nrows,
//                                         img->data, gradx->data, grady->data);
    
// #elif defined(USE_GPU)
//     printf("[PYRAMID] Computing gradients on GPU for level %d\n", level);
    
//     // Get kernels from convolve.c
//     ConvolutionKernel gauss_kernel, deriv_kernel;
//     static float gauss_data[71], deriv_data[71];
    
//     // Compute kernels
//     float sum = 0.0f;
//     int gauss_width = 7;
//     int deriv_width = 7;
//     int hw = gauss_width / 2;
    
//     // Gaussian kernel
//     for (int i = -hw; i <= hw; i++) {
//         float val = expf(-i*i / (2.0f*sigma*sigma));
//         gauss_data[i+hw] = val;
//         sum += val;
//     }
//     for (int i = 0; i < gauss_width; i++) {
//         gauss_data[i] /= sum;
//     }
    
//     // Derivative kernel
//     sum = 0.0f;
//     for (int i = -hw; i <= hw; i++) {
//         deriv_data[i+hw] = -i * gauss_data[i+hw];
//         sum -= i * deriv_data[i+hw];
//     }
//     for (int i = 0; i < deriv_width; i++) {
//         deriv_data[i] /= sum;
//     }
    
//     gauss_kernel.width = gauss_width;
//     gauss_kernel.data = gauss_data;
//     deriv_kernel.width = deriv_width;
//     deriv_kernel.data = deriv_data;
//     // 🔥 Upload image to GPU first!
//    // _KLTUploadPyramidImage_GPU(level, img);
    
//     // Compute gradients on GPU
//     _KLTComputePyramidGradients_GPU(level, gauss_kernel, deriv_kernel, 
//                                     img->ncols, img->nrows);
    
//     // 🔥 CRITICAL FIX: Download gradients back to CPU!
//     extern void _KLTGetPyramidGradients_GPU(
//         int level,
//         _KLT_FloatImage gradx_out,
//         _KLT_FloatImage grady_out,
//         int ncols,
//         int nrows);
    
//     _KLTGetPyramidGradients_GPU(level, gradx, grady, 
//                                 img->ncols, img->nrows);
    
// #else
//     // CPU path - use _KLTComputeGradients from convolve.c
//     printf("[PYRAMID] Computing gradients on CPU for level %d\n", level);
//     _KLTComputeGradients(img, sigma, gradx, grady);
// #endif
// }




// pyramid_wrapper.c - Wrapper to dispatch pyramid computation to GPU or CPU
#include "pyramid.h"
#include "convolve.h"
#include "error.h"
#include <stdio.h>
#include <string.h>
#include <stdlib.h>
#include <assert.h>
#include <math.h>

// Note: nvToolsExt.h is NOT needed here - it's only used in .cu files
// that actually call nvtxRangePush/Pop functions

#ifdef USE_GPU
extern void _KLTUploadPyramidImage_GPU(int level, _KLT_FloatImage img);
#endif

//=============================================================================
// FORWARD DECLARATIONS
//=============================================================================
#ifdef USE_GPU
extern void _KLTComputePyramid_GPU(
    _KLT_FloatImage img_level0,
    void *pyramid_ptr,
    ConvolutionKernel gauss_kernel,
    int subsampling);
#endif

//=============================================================================
// PYRAMID ALLOCATION/DEALLOCATION (from original pyramid.c)
//=============================================================================

_KLT_Pyramid _KLTCreatePyramid(
    int ncols,
    int nrows,
    int subsampling,
    int nlevels)
{
    _KLT_Pyramid pyramid;
    int nbytes = sizeof(_KLT_PyramidRec) +
        nlevels * sizeof(_KLT_FloatImage *) +
        nlevels * sizeof(int) +
        nlevels * sizeof(int);
    int i;

    if (subsampling != 2 && subsampling != 4 && 
        subsampling != 8 && subsampling != 16 && subsampling != 32)
        KLTError("(_KLTCreatePyramid)  Pyramid's subsampling must "
                 "be either 2, 4, 8, 16, or 32");

    /* Allocate memory for structure and set parameters */
    pyramid = (_KLT_Pyramid) malloc(nbytes);
    if (pyramid == NULL)
        KLTError("(_KLTCreatePyramid)  Out of memory");

    /* Set parameters */
    pyramid->subsampling = subsampling;
    pyramid->nLevels = nlevels;
    pyramid->img = (_KLT_FloatImage *) (pyramid + 1);
    pyramid->ncols = (int *) (pyramid->img + nlevels);
    pyramid->nrows = (int *) (pyramid->ncols + nlevels);

    /* Allocate memory for each level of pyramid and assign pointers */
    for (i = 0; i < nlevels; i++) {
        pyramid->img[i] = _KLTCreateFloatImage(ncols, nrows);
        pyramid->ncols[i] = ncols;
        pyramid->nrows[i] = nrows;
        ncols /= subsampling;
        nrows /= subsampling;
    }

    return pyramid;
}

void _KLTFreePyramid(_KLT_Pyramid pyramid)
{
    int i;

    /* Free images */
    for (i = 0; i < pyramid->nLevels; i++)
        _KLTFreeFloatImage(pyramid->img[i]);

    /* Free structure */
    free(pyramid);
}

//=============================================================================
// CPU PYRAMID COMPUTATION (original from pyramid.c)
//=============================================================================

static void _KLTComputePyramid_CPU(
    _KLT_FloatImage img,
    _KLT_Pyramid pyramid,
    float sigma_fact)
{
    _KLT_FloatImage currimg, tmpimg;
    int ncols = img->ncols, nrows = img->nrows;
    int subsampling = pyramid->subsampling;
    int subhalf = subsampling / 2;
    float sigma = subsampling * sigma_fact;
    int oldncols;
    int i, x, y;
    
    if (subsampling != 2 && subsampling != 4 && 
        subsampling != 8 && subsampling != 16 && subsampling != 32) {
        fprintf(stderr, "ERROR: Pyramid's subsampling must be 2, 4, 8, 16, or 32\n");
        exit(1);
    }
    
    assert(pyramid->ncols[0] == img->ncols);
    assert(pyramid->nrows[0] == img->nrows);
    
    // Copy original image to level 0
    memcpy(pyramid->img[0]->data, img->data, ncols*nrows*sizeof(float));
    
    currimg = img;
    for (i = 1; i < pyramid->nLevels; i++) {
        tmpimg = _KLTCreateFloatImage(ncols, nrows);
        _KLTComputeSmoothedImage(currimg, sigma, tmpimg);
        
        // Subsample
        oldncols = ncols;
        ncols /= subsampling;
        nrows /= subsampling;
        
        for (y = 0; y < nrows; y++) {
            for (x = 0; x < ncols; x++) {
                pyramid->img[i]->data[y*ncols+x] = 
                    tmpimg->data[(subsampling*y+subhalf)*oldncols +
                                (subsampling*x+subhalf)];
            }
        }
        
        currimg = pyramid->img[i];
        _KLTFreeFloatImage(tmpimg);
    }
}

//=============================================================================
// MAIN WRAPPER FUNCTION
//=============================================================================

/**
 * WRAPPER: Dispatch to GPU or CPU based on USE_GPU flag
 * 
 * This replaces the original _KLTComputePyramid() in pyramid.c
 */
void _KLTComputePyramid(
    _KLT_FloatImage img,
    _KLT_Pyramid pyramid,
    float sigma_fact)
{
#ifdef USE_OPENACC
    printf("[PYRAMID] Using OpenACC\n");
    
    int subsampling = pyramid->subsampling;
    float sigma = subsampling * sigma_fact;
    
    // Generate Gaussian kernel
    static float gauss_data[71];
    int gauss_width = 7;
    
    float sum = 0.0f;
    int hw = gauss_width / 2;
    for (int i = -hw; i <= hw; i++) {
        float val = expf(-i*i / (2.0f*sigma*sigma));
        gauss_data[i+hw] = val;
        sum += val;
    }
    for (int i = 0; i < gauss_width; i++) {
        gauss_data[i] /= sum;
    }
    
    ConvolutionKernel gauss_kernel;
    gauss_kernel.width = gauss_width;
    gauss_kernel.data = gauss_data;
    
    _KLTComputePyramid_OpenACC(img, (void*)pyramid, gauss_kernel, subsampling);
    
#elif defined(USE_GPU)
    // GPU path: Use pool buffers (ZERO malloc overhead!)
    printf("[PYRAMID] Using GPU with pool buffers\n");
    
    // Compute sigma and get Gaussian kernel
    int subsampling = pyramid->subsampling;
    float sigma = subsampling * sigma_fact;
    
    // Get Gaussian kernel (from convolve.c - it caches kernels)
    ConvolutionKernel gauss_kernel;
    
    // Simplified: Use a small Gaussian for pyramid (typically sigma ~1.0)
    static float gauss_data[71];  // MAX_KERNEL_WIDTH from convolve.c
    int gauss_width = 7;  // Reasonable default for pyramid smoothing
    
    // Simple Gaussian generation
    float sum = 0.0f;
    int hw = gauss_width / 2;
    for (int i = -hw; i <= hw; i++) {
        float val = expf(-i*i / (2.0f*sigma*sigma));
        gauss_data[i+hw] = val;
        sum += val;
    }
    for (int i = 0; i < gauss_width; i++) {
        gauss_data[i] /= sum;
    }
    
    gauss_kernel.width = gauss_width;
    gauss_kernel.data = gauss_data;
    
    _KLTComputePyramid_GPU(img, (void*)pyramid, gauss_kernel, subsampling);
    
#else
    // CPU path: Original implementation
    printf("[PYRAMID] Using CPU (with malloc/free overhead)\n");
    _KLTComputePyramid_CPU(img, pyramid, sigma_fact);
#endif
}

#ifdef USE_GPU
extern void _KLTComputePyramidGradients_GPU(
    int level,
    ConvolutionKernel gauss_kernel,
    ConvolutionKernel deriv_kernel,
    int ncols,
    int nrows);
#endif

/**
 * Compute gradients for a pyramid level
 * Wrapper dispatches to GPU or CPU
 */
void _KLTComputePyramidGradients(
    _KLT_FloatImage img,
    _KLT_FloatImage gradx,
    _KLT_FloatImage grady,
    int level,
    float sigma)
{
#ifdef USE_OPENACC
    printf("[PYRAMID] Computing gradients on OpenACC for level %d\n", level);
    
    // Generate kernels
    ConvolutionKernel gauss_kernel, deriv_kernel;
    static float gauss_data[71], deriv_data[71];
    
    int gauss_width = 7;
    int hw = gauss_width / 2;
    float sum = 0.0f;
    
    // Gaussian kernel
    for (int i = -hw; i <= hw; i++) {
        float val = expf(-i*i / (2.0f*sigma*sigma));
        gauss_data[i+hw] = val;
        sum += val;
    }
    for (int i = 0; i < gauss_width; i++) {
        gauss_data[i] /= sum;
    }
    
    // Derivative kernel
    sum = 0.0f;
    for (int i = -hw; i <= hw; i++) {
        deriv_data[i+hw] = -i * gauss_data[i+hw];
        sum -= i * deriv_data[i+hw];
    }
    for (int i = 0; i < gauss_width; i++) {
        deriv_data[i] /= sum;
    }
    
    gauss_kernel.width = gauss_width;
    gauss_kernel.data = gauss_data;
    deriv_kernel.width = gauss_width;
    deriv_kernel.data = deriv_data;
    
    _KLTComputePyramidGradients_OpenACC(level, gauss_kernel, deriv_kernel,
                                        img->ncols, img->nrows,
                                        img->data, gradx->data, grady->data);
    
#elif defined(USE_GPU)
    printf("[PYRAMID] Computing gradients on GPU for level %d\n", level);
    
    // Get kernels from convolve.c
    ConvolutionKernel gauss_kernel, deriv_kernel;
    static float gauss_data[71], deriv_data[71];
    
    // Compute kernels
    float sum = 0.0f;
    int gauss_width = 7;
    int deriv_width = 7;
    int hw = gauss_width / 2;
    
    // Gaussian kernel
    for (int i = -hw; i <= hw; i++) {
        float val = expf(-i*i / (2.0f*sigma*sigma));
        gauss_data[i+hw] = val;
        sum += val;
    }
    for (int i = 0; i < gauss_width; i++) {
        gauss_data[i] /= sum;
    }
    
    // Derivative kernel
    sum = 0.0f;
    for (int i = -hw; i <= hw; i++) {
        deriv_data[i+hw] = -i * gauss_data[i+hw];
        sum -= i * deriv_data[i+hw];
    }
    for (int i = 0; i < deriv_width; i++) {
        deriv_data[i] /= sum;
    }
    
    gauss_kernel.width = gauss_width;
    gauss_kernel.data = gauss_data;
    deriv_kernel.width = deriv_width;
    deriv_kernel.data = deriv_data;
    
    // Compute gradients on GPU
    _KLTComputePyramidGradients_GPU(level, gauss_kernel, deriv_kernel, 
                                    img->ncols, img->nrows);
    
    // Download gradients back to CPU
    extern void _KLTGetPyramidGradients_GPU(
        int level,
        _KLT_FloatImage gradx_out,
        _KLT_FloatImage grady_out,
        int ncols,
        int nrows);
    
    _KLTGetPyramidGradients_GPU(level, gradx, grady, 
                                img->ncols, img->nrows);
    
#else
    // CPU path - use _KLTComputeGradients from convolve.c
    printf("[PYRAMID] Computing gradients on CPU for level %d\n", level);
    _KLTComputeGradients(img, sigma, gradx, grady);
#endif
}