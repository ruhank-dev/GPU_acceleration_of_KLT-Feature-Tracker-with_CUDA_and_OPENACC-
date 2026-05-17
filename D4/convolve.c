/*********************************************************************
 * convolve.c - FIXED ASYNC VERSION (V3.3 - TRUE OVERLAP)
 * 
 * KEY CHANGES:
 * 1. Remove ALL intermediate syncs
 * 2. Batch operations together
 * 3. Sync only at API boundaries (when CPU needs results)
 *********************************************************************/

#include <assert.h>
#include <math.h>
#include <stdlib.h>

#include "base.h"
#include "error.h"
#include "convolve.h"
#include "klt_util.h"

#ifdef USE_GPU
#include "klt_config.h"
#endif

#define MAX_KERNEL_WIDTH 71

static float gauss_data[MAX_KERNEL_WIDTH];
static float gaussderiv_data[MAX_KERNEL_WIDTH];

static ConvolutionKernel gauss_kernel = {0, gauss_data};
static ConvolutionKernel gaussderiv_kernel = {0, gaussderiv_data};
static float sigma_last = -10.0f;

//=============================================================================
// GPU FUNCTION DECLARATIONS
//=============================================================================
#ifdef USE_GPU
extern void GPU_SyncConvolutionStream(void);
#endif

/*********************************************************************
 * _KLTToFloatImage
 */
void _KLTToFloatImage(
  KLT_PixelType *img,
  int ncols, int nrows,
  _KLT_FloatImage floatimg)
{
  KLT_PixelType *ptrend = img + ncols*nrows;
  float *ptrout = floatimg->data;

  assert(floatimg->ncols >= ncols);
  assert(floatimg->nrows >= nrows);

  floatimg->ncols = ncols;
  floatimg->nrows = nrows;

  while (img < ptrend)  *ptrout++ = (float) *img++;
}

/*********************************************************************
 * _computeKernels
 */
static void _computeKernels(
  float sigma,
  ConvolutionKernel *gauss,
  ConvolutionKernel *gaussderiv)
{
  const float factor = 0.01f;
  int i;

  assert(MAX_KERNEL_WIDTH % 2 == 1);
  assert(sigma >= 0.0);

  {
    const int hw = MAX_KERNEL_WIDTH / 2;
    float max_gauss = 1.0f, max_gaussderiv = (float) (sigma*exp(-0.5f));
	
    for (i = -hw ; i <= hw ; i++)  {
      gauss->data[i+hw]      = (float) exp(-i*i / (2*sigma*sigma));
      gaussderiv->data[i+hw] = -i * gauss->data[i+hw];
    }

    gauss->width = MAX_KERNEL_WIDTH;
    for (i = -hw ; fabs(gauss->data[i+hw] / max_gauss) < factor ; 
         i++, gauss->width -= 2);
    gaussderiv->width = MAX_KERNEL_WIDTH;
    for (i = -hw ; fabs(gaussderiv->data[i+hw] / max_gaussderiv) < factor ; 
         i++, gaussderiv->width -= 2);
    if (gauss->width == MAX_KERNEL_WIDTH || 
        gaussderiv->width == MAX_KERNEL_WIDTH)
      KLTError("(_computeKernels) MAX_KERNEL_WIDTH %d is too small for "
               "a sigma of %f", MAX_KERNEL_WIDTH, sigma);
  }

  for (i = 0 ; i < gauss->width ; i++)
    gauss->data[i] = gauss->data[i+(MAX_KERNEL_WIDTH-gauss->width)/2];
  for (i = 0 ; i < gaussderiv->width ; i++)
    gaussderiv->data[i] = gaussderiv->data[i+(MAX_KERNEL_WIDTH-gaussderiv->width)/2];
    
  {
    const int hw = gaussderiv->width / 2;
    float den;
			
    den = 0.0;
    for (i = 0 ; i < gauss->width ; i++)  den += gauss->data[i];
    for (i = 0 ; i < gauss->width ; i++)  gauss->data[i] /= den;
    den = 0.0;
    for (i = -hw ; i <= hw ; i++)  den -= i*gaussderiv->data[i+hw];
    for (i = -hw ; i <= hw ; i++)  gaussderiv->data[i+hw] /= den;
  }

  sigma_last = sigma;
}

/*********************************************************************
 * _KLTGetKernelWidths
 */
void _KLTGetKernelWidths(
  float sigma,
  int *gauss_width,
  int *gaussderiv_width)
{
  _computeKernels(sigma, &gauss_kernel, &gaussderiv_kernel);
  *gauss_width = gauss_kernel.width;
  *gaussderiv_width = gaussderiv_kernel.width;
}

/*********************************************************************
 * CPU IMPLEMENTATIONS (unchanged)
 */
static void _convolveImageHoriz_CPU(
  _KLT_FloatImage imgin,
  ConvolutionKernel kernel,
  _KLT_FloatImage imgout)
{
  float *ptrrow = imgin->data;
  register float *ptrout = imgout->data, *ppp;
  register float sum;
  register int radius = kernel.width / 2;
  register int ncols = imgin->ncols, nrows = imgin->nrows;
  register int i, j, k;

  assert(kernel.width % 2 == 1);
  assert(imgin != imgout);
  assert(imgout->ncols >= imgin->ncols);
  assert(imgout->nrows >= imgin->nrows);

  for (j = 0 ; j < nrows ; j++)  {
    for (i = 0 ; i < radius ; i++)
      *ptrout++ = 0.0;

    for ( ; i < ncols - radius ; i++)  {
      ppp = ptrrow + i - radius;
      sum = 0.0;
      for (k = kernel.width-1 ; k >= 0 ; k--)
        sum += *ppp++ * kernel.data[k];
      *ptrout++ = sum;
    }

    for ( ; i < ncols ; i++)
      *ptrout++ = 0.0;

    ptrrow += ncols;
  }
}

static void _convolveImageVert_CPU(
  _KLT_FloatImage imgin,
  ConvolutionKernel kernel,
  _KLT_FloatImage imgout)
{
  float *ptrcol = imgin->data;
  register float *ptrout = imgout->data, *ppp;
  register float sum;
  register int radius = kernel.width / 2;
  register int ncols = imgin->ncols, nrows = imgin->nrows;
  register int i, j, k;

  assert(kernel.width % 2 == 1);
  assert(imgin != imgout);
  assert(imgout->ncols >= imgin->ncols);
  assert(imgout->nrows >= imgin->nrows);

  for (i = 0 ; i < ncols ; i++)  {
    for (j = 0 ; j < radius ; j++)  {
      *ptrout = 0.0;
      ptrout += ncols;
    }

    for ( ; j < nrows - radius ; j++)  {
      ppp = ptrcol + ncols * (j - radius);
      sum = 0.0;
      for (k = kernel.width-1 ; k >= 0 ; k--)  {
        sum += *ppp * kernel.data[k];
        ppp += ncols;
      }
      *ptrout = sum;
      ptrout += ncols;
    }

    for ( ; j < nrows ; j++)  {
      *ptrout = 0.0;
      ptrout += ncols;
    }

    ptrcol++;
    ptrout -= nrows * ncols - 1;
  }
}

/*********************************************************************
 * _convolveSeparable - NO SYNC (let caller decide)
 */
static void _convolveSeparable(
  _KLT_FloatImage imgin,
  ConvolutionKernel horiz_kernel,
  ConvolutionKernel vert_kernel,
  _KLT_FloatImage imgout)
{
#ifdef USE_OPENACC
  // ✅ FIXED: Call the correct function that exists in convolve_openacc.c
  extern void convolveSeparable_OpenACC(
      _KLT_FloatImage imgin,
      ConvolutionKernel horiz_kernel,
      ConvolutionKernel vert_kernel,
      _KLT_FloatImage imgout);
  convolveSeparable_OpenACC(imgin, horiz_kernel, vert_kernel, imgout);
#elif defined(USE_GPU)
  convolveSeparable_GPU(imgin, horiz_kernel, vert_kernel, imgout, GPU_SYNC_NONE);
#else
  _KLT_FloatImage tmpimg;
  tmpimg = _KLTCreateFloatImage(imgin->ncols, imgin->nrows);
  _convolveImageHoriz_CPU(imgin, horiz_kernel, tmpimg);
  _convolveImageVert_CPU(tmpimg, vert_kernel, imgout);
  _KLTFreeFloatImage(tmpimg);
#endif
}

/*********************************************************************
 * _convolveImageVert - NO SYNC wrapper
 */
void _convolveImageVert(
    _KLT_FloatImage imgin,
    ConvolutionKernel kernel,
    _KLT_FloatImage imgout)
{
#ifdef USE_GPU
    // 🔥 NO SYNC - stays async
    convolveImageVert_GPU(imgin, kernel, imgout, GPU_SYNC_NONE);
#else
    _convolveImageVert_CPU(imgin, kernel, imgout);
#endif
}

/*********************************************************************
 * _convolveImageHoriz - NO SYNC wrapper
 */
void _convolveImageHoriz(
    _KLT_FloatImage imgin,
    ConvolutionKernel kernel,
    _KLT_FloatImage imgout)
{
#ifdef USE_GPU
    // 🔥 NO SYNC - stays async
    convolveImageHoriz_GPU(imgin, kernel, imgout, GPU_SYNC_NONE);
#else
    _convolveImageHoriz_CPU(imgin, kernel, imgout);
#endif
}

/*********************************************************************
 * _KLTComputeGradients
 * 
 * 🔥 KEY FIX: Launch BOTH operations WITHOUT SYNC
 * They will overlap on GPU because they use same stream but different data
 */
void _KLTComputeGradients(
    _KLT_FloatImage img,
    float sigma,
    _KLT_FloatImage gradx,
    _KLT_FloatImage grady)
{
    assert(gradx->ncols >= img->ncols);
    assert(gradx->nrows >= img->nrows);
    assert(grady->ncols >= img->ncols);
    assert(grady->nrows >= img->nrows);

    if (fabs(sigma - sigma_last) > 0.05)
        _computeKernels(sigma, &gauss_kernel, &gaussderiv_kernel);
    
    // 🔥 LAUNCH BOTH ASYNC - NO INTERMEDIATE SYNC!
    // gradx = gaussderiv_x * gauss_y
    _convolveSeparable(img, gaussderiv_kernel, gauss_kernel, gradx);
    
    // grady = gauss_x * gaussderiv_y  
    _convolveSeparable(img, gauss_kernel, gaussderiv_kernel, grady);
    
    // 🔥 CRITICAL: DON'T SYNC HERE!
    // Caller will sync when they actually need the data
    // This allows gradx and grady to compute in parallel on GPU
}

/*********************************************************************
 * _KLTComputeSmoothedImage
 * 
 * 🔥 NO SYNC - let caller decide when to sync
 */
void _KLTComputeSmoothedImage(
    _KLT_FloatImage img,
    float sigma,
    _KLT_FloatImage smooth)
{
    assert(smooth->ncols >= img->ncols);
    assert(smooth->nrows >= img->nrows);

    if (fabs(sigma - sigma_last) > 0.05)
        _computeKernels(sigma, &gauss_kernel, &gaussderiv_kernel);

    // 🔥 ASYNC - no sync
    _convolveSeparable(img, gauss_kernel, gauss_kernel, smooth);
    
    // 🔥 DON'T SYNC - caller will sync when needed
}