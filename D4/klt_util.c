/*********************************************************************
 * klt_util.c - FIXED VERSION
 * Use regular malloc for all float images to avoid pinned memory exhaustion
 * GPU transfers will use the memory pool buffers instead
 *********************************************************************/

/* Standard includes */
#include <assert.h>
#include <stdlib.h>  /* malloc() */
#include <math.h>    /* fabs() */
#include <stdio.h>   /* fprintf */

/* Our includes */
#include "base.h"
#include "error.h"
#include "pnmio.h"
#include "klt.h"
#include "klt_util.h"


/*********************************************************************/

float _KLTComputeSmoothSigma(
  KLT_TrackingContext tc)
{
  return (tc->smooth_sigma_fact * max(tc->window_width, tc->window_height));
}


/*********************************************************************
 * _KLTCreateFloatImage
 * 
 * FIXED: Always use regular malloc
 * - Avoids pinned memory exhaustion
 * - GPU operations copy to/from GPU memory pool anyway
 * - Pinned memory should only be used for img1/img2 (the actual frame buffers)
 */

_KLT_FloatImage _KLTCreateFloatImage(int ncols, int nrows)
{
    _KLT_FloatImage img;
    
    img = (_KLT_FloatImage) malloc(sizeof(_KLT_FloatImageRec));
    if (!img) {
        fprintf(stderr, "ERROR: Failed to allocate FloatImage structure\n");
        return NULL;
    }
    
    // Always use regular malloc - GPU will copy to pool buffers
    img->data = (float *) malloc(ncols * nrows * sizeof(float));
    if (!img->data) {
        fprintf(stderr, "ERROR: Failed to allocate %d x %d float image (%zu bytes)\n", 
                ncols, nrows, (size_t)ncols * nrows * sizeof(float));
        free(img);
        return NULL;
    }
    
    img->ncols = ncols;
    img->nrows = nrows;
    
    return img;
}


/*********************************************************************
 * _KLTFreeFloatImage
 */

void _KLTFreeFloatImage(_KLT_FloatImage img)
{
    if (img == NULL) {
        return;
    }
    
    if (img->data != NULL) {
        free(img->data);  // Always free with free() since we use malloc()
    }
    
    free(img);
}


/*********************************************************************
 * _KLTPrintSubFloatImage
 */

void _KLTPrintSubFloatImage(
  _KLT_FloatImage floatimg,
  int x0, int y0,
  int width, int height)
{
  int ncols = floatimg->ncols;
  int offset;
  int i, j;

  assert(x0 >= 0);
  assert(y0 >= 0);
  assert(x0 + width <= ncols);
  assert(y0 + height <= floatimg->nrows);

  fprintf(stderr, "\n");
  for (j = 0 ; j < height ; j++)  {
    for (i = 0 ; i < width ; i++)  {
      offset = (j+y0)*ncols + (i+x0);
      fprintf(stderr, "%6.2f ", *(floatimg->data + offset));
    }
    fprintf(stderr, "\n");
  }
  fprintf(stderr, "\n");
}
	

/*********************************************************************
 * _KLTWriteFloatImageToPGM
 */

void _KLTWriteFloatImageToPGM(
  _KLT_FloatImage img,
  char *filename)
{
  int npixs = img->ncols * img->nrows;
  float mmax = -999999.9f, mmin = 999999.9f;
  float fact;
  float *ptr;
  uchar *byteimg, *ptrout;
  int i;

  /* Calculate minimum and maximum values of float image */
  ptr = img->data;
  for (i = 0 ; i < npixs ; i++)  {
    mmax = max(mmax, *ptr);
    mmin = min(mmin, *ptr);
    ptr++;
  }
	
  /* Allocate memory to hold converted image */
  byteimg = (uchar *) malloc(npixs * sizeof(uchar));

  /* Convert image from float to uchar */
  fact = 255.0f / (mmax-mmin);
  ptr = img->data;
  ptrout = byteimg;
  for (i = 0 ; i < npixs ; i++)  {
    *ptrout++ = (uchar) ((*ptr++ - mmin) * fact);
  }

  /* Write uchar image to PGM */
  pgmWriteFile(filename, byteimg, img->ncols, img->nrows);

  /* Free memory */
  free(byteimg);
}

/*********************************************************************
 * _KLTWriteAbsFloatImageToPGM
 */

void _KLTWriteAbsFloatImageToPGM(
  _KLT_FloatImage img,
  char *filename,float scale)
{
  int npixs = img->ncols * img->nrows;
  float fact;
  float *ptr;
  uchar *byteimg, *ptrout;
  int i;
  float tmp;
	
  /* Allocate memory to hold converted image */
  byteimg = (uchar *) malloc(npixs * sizeof(uchar));

  /* Convert image from float to uchar */
  fact = 255.0f / scale;
  ptr = img->data;
  ptrout = byteimg;
  for (i = 0 ; i < npixs ; i++)  {
    tmp = (float) (fabs(*ptr++) * fact);
    if(tmp > 255.0) tmp = 255.0;
    *ptrout++ =  (uchar) tmp;
  }

  /* Write uchar image to PGM */
  pgmWriteFile(filename, byteimg, img->ncols, img->nrows);

  /* Free memory */
  free(byteimg);
}