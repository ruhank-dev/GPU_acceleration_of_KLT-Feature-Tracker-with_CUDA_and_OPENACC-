/*********************************************************************
 * convolve.h - FIXED: Proper type definitions
 *********************************************************************/

#ifndef _CONVOLVE_H_
#define _CONVOLVE_H_

#include "klt.h"

/* ConvolutionKernel must be defined before use */
#ifndef _CONVOLUTION_KERNEL_DEFINED
#define _CONVOLUTION_KERNEL_DEFINED
typedef struct {
    int width;
    float *data;
} ConvolutionKernel;
#endif

#ifdef USE_GPU
#include "gpu_memory_pool.h"  /* For GPUSyncMode enum */
#endif

void _KLTToFloatImage(
  KLT_PixelType *img,
  int ncols, int nrows,
  _KLT_FloatImage floatimg);

void _KLTComputeGradients(
  _KLT_FloatImage img,
  float sigma,
  _KLT_FloatImage gradx,
  _KLT_FloatImage grady);

void _KLTGetKernelWidths(
  float sigma,
  int *gauss_width,
  int *gaussderiv_width);

void _KLTComputeSmoothedImage(
  _KLT_FloatImage img,
  float sigma,
  _KLT_FloatImage smooth);

/* Internal convolution functions (used by both CPU and GPU paths) */
void _convolveImageVert(
    _KLT_FloatImage imgin,
    ConvolutionKernel kernel,
    _KLT_FloatImage imgout);

void _convolveImageHoriz(
    _KLT_FloatImage imgin,
    ConvolutionKernel kernel,
    _KLT_FloatImage imgout);

#endif /* _CONVOLVE_H_ */