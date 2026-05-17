/*********************************************************************
 * trackFeatures.c (CONDENSED VERSION - GPU-Relevant Sections Only)
 * 
 * This file shows only the sections relevant to GPU acceleration.
 * Full implementation available in complete source code.
 *********************************************************************/

/* Standard includes */
#include <assert.h>
#include <math.h>
#include <stdlib.h>
#include <stdio.h>

/* Our includes */
#include "base.h"
#include "error.h"
#include "convolve.h"
#include "klt.h"
#include "klt_util.h"
#include "pyramid.h"

extern int KLT_verbose;

/*********************************************************************
 * GPU WRAPPER INTEGRATION
 * 
 * The interpolate function is called thousands of times during tracking.
 * We use a wrapper to switch between CPU/GPU implementations.
 *********************************************************************/
#ifdef USE_GPU
extern float interpolate_Wrapper(float x, float y, _KLT_FloatImage img);
#endif

typedef float *_FloatWindow;

/*********************************************************************
 * _interpolate
 * 
 * Given a point (x,y) in an image, computes the bilinear interpolated 
 * gray-level value of the point in the image.
 * 
 * CRITICAL FOR GPU: This function is called in tight loops during
 * feature tracking (typically 1000s of times per frame). Each call
 * processes a small window around tracked features.
 */
static float _interpolate(
  float x, 
  float y, 
  _KLT_FloatImage img)
{
#ifdef USE_GPU
  // Use GPU wrapper (actually redirects to CPU due to overhead - see wrapper)
  return interpolate_Wrapper(x, y, img);
#else
  // Original CPU implementation
  int xt = (int) x;
  int yt = (int) y;
  float ax = x - xt;
  float ay = y - yt;
  float *ptr = img->data + (img->ncols*yt) + xt;

#ifndef _DNDEBUG
  if (xt<0 || yt<0 || xt>=img->ncols-1 || yt>=img->nrows-1) {
    fprintf(stderr, "(xt,yt)=(%d,%d)  imgsize=(%d,%d)\n"
            "(x,y)=(%f,%f)  (ax,ay)=(%f,%f)\n",
            xt, yt, img->ncols, img->nrows, x, y, ax, ay);
    fflush(stderr);
  }
#endif

  assert (xt >= 0 && yt >= 0 && xt <= img->ncols - 2 && yt <= img->nrows - 2);

  return ( (1-ax) * (1-ay) * *ptr +
           ax   * (1-ay) * *(ptr+1) +
           (1-ax) *   ay   * *(ptr+(img->ncols)) +
           ax   *   ay   * *(ptr+(img->ncols)+1) );
#endif
}

/*********************************************************************
 * USAGE CONTEXT FOR GPU OPTIMIZATION
 * 
 * The _interpolate function is called from several places:
 * 
 * 1. _computeIntensityDifference() - Called in nested loops
 *    for (j = -hh; j <= hh; j++)
 *      for (i = -hw; i <= hw; i++)
 *        g1 = _interpolate(x1+i, y1+j, img1);
 *        g2 = _interpolate(x2+i, y2+j, img2);
 * 
 * 2. _computeGradientSum() - Similar nested loop pattern
 * 
 * 3. Multiple times per iteration in the tracking loop
 * 
 * OPTIMIZATION CONSIDERATIONS:
 * - High call frequency (1000s per frame)
 * - Small data size per call (single float return)
 * - GPU memory transfer overhead >> computation time
 * - Current approach: Keep on CPU even in GPU mode
 * 
 * POTENTIAL GPU STRATEGY:
 * - Batch multiple interpolations into single kernel
 * - Keep image data persistent on GPU between frames
 * - Compute entire window at once rather than per-pixel
 *********************************************************************/

/*********************************************************************
 * _computeIntensityDifference
 *
 * TRACKING ALGORITHM: Computes difference between image patches
 * This is where _interpolate is called most frequently (window_width * window_height times)
 */
static void _computeIntensityDifference(
  _KLT_FloatImage img1,
  _KLT_FloatImage img2,
  float x1, float y1,     /* center of window in 1st img */
  float x2, float y2,     /* center of window in 2nd img */
  int width, int height,  /* size of window */
  _FloatWindow imgdiff)
{
  register int hw = width/2, hh = height/2;
  float g1, g2;
  register int i, j;

  /* Compute values - HOTSPOT for interpolation calls */
  for (j = -hh ; j <= hh ; j++)
    for (i = -hw ; i <= hw ; i++)  {
      g1 = _interpolate(x1+i, y1+j, img1);  // GPU candidate but overhead-limited
      g2 = _interpolate(x2+i, y2+j, img2);
      *imgdiff++ = g1 - g2;
    }
}

/*********************************************************************
 * _computeGradientSum
 *
 * TRACKING ALGORITHM: Computes gradient sums for optical flow
 * Another major caller of _interpolate (2 * window_width * window_height calls)
 */
static void _computeGradientSum(
  _KLT_FloatImage gradx1,
  _KLT_FloatImage grady1,
  _KLT_FloatImage gradx2,
  _KLT_FloatImage grady2,
  float x1, float y1,
  float x2, float y2,
  int width, int height,
  _FloatWindow gradx,
  _FloatWindow grady)
{
  register int hw = width/2, hh = height/2;
  float g1, g2;
  register int i, j;

  /* Compute gradient sum - another interpolation hotspot */
  for (j = -hh ; j <= hh ; j++)
    for (i = -hw ; i <= hw ; i++)  {
      g1 = _interpolate(x1+i, y1+j, gradx1);
      g2 = _interpolate(x2+i, y2+j, gradx2);
      *gradx++ = g1 + g2;
      g1 = _interpolate(x1+i, y1+j, grady1);
      g2 = _interpolate(x2+i, y2+j, grady2);
      *grady++ = g1 + g2;
    }
}

/*********************************************************************
 * REMAINING FUNCTIONS (Implementation Details Omitted for Brevity)
 * 
 * The following functions are part of the KLT tracking algorithm but
 * don't directly interface with GPU code:
 * 
 * - _compute2by2GradientMatrix() - Matrix computation for optical flow
 * - _compute2by1ErrorVector() - Error vector computation
 * - _solveEquation() - 2x2 matrix solver
 * - _allocateFloatWindow() - Memory allocation
 * - _sumAbsFloatWindow() - Sum absolute values
 * - _trackFeature() - Main tracking loop (calls above functions)
 * - _outOfBounds() - Boundary checking
 * - KLTTrackFeatures() - Top-level tracking function
 * 
 * These functions work on CPU and coordinate with GPU-accelerated
 * pyramid computation and convolution operations.
 * 
 * Full implementations available in complete source code.
 *********************************************************************/

/*********************************************************************
 * PERFORMANCE NOTES FOR GPU OPTIMIZATION:
 * 
 * 1. INTERPOLATION BOTTLENECK:
 *    - Called ~(window_width * window_height * features * iterations) times
 *    - For 100 features, 7x7 window, 10 iterations = ~50,000 calls
 *    - Current: Stays on CPU even in GPU mode (transfer overhead too high)
 *    - Future: Consider batched GPU kernel for all interpolations at once
 * 
 * 2. DATA FLOW:
 *    - Pyramids computed on GPU (via convolution)
 *    - Transferred to CPU for tracking iterations
 *    - Gradients computed on GPU
 *    - Feature coordinates updated on CPU
 * 
 * 3. OPTIMIZATION OPPORTUNITIES:
 *    - Keep pyramid levels on GPU between frames (sequential mode)
 *    - Batch feature tracking on GPU (multiple features at once)
 *    - Persistent GPU buffers to reduce transfers
 *    - Stream-based pipeline for overlapping computation/transfer
 * 
 * 4. CURRENT V3 STATUS:
 *    - Convolution: Fully GPU-accelerated ✓
 *    - Pyramid building: GPU-accelerated ✓
 *    - Feature selection: GPU-accelerated ✓
 *    - Tracking iterations: CPU (interpolation overhead)
 *    - Feature storage/extraction: GPU-accelerated ✓
 *********************************************************************/

 /* Condensed version - Full tracking algorithm available in complete source */
