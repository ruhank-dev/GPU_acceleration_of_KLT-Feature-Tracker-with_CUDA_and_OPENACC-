
#ifndef _KLT_UTIL_H_
#define _KLT_UTIL_H_

typedef struct {
    int ncols;
    int nrows;
    float *data;
} _KLT_FloatImageRec, *_KLT_FloatImage;

/* ConvolutionKernel definition - ONLY defined here */
#ifndef _CONVOLUTION_KERNEL_DEFINED
#define _CONVOLUTION_KERNEL_DEFINED
typedef struct {
    int width;
    float *data;
} ConvolutionKernel;
#endif

_KLT_FloatImage _KLTCreateFloatImage(
    int ncols,
    int nrows);

void _KLTFreeFloatImage(
    _KLT_FloatImage);

void _KLTPrintSubFloatImage(
    _KLT_FloatImage floatimg,
    int x0, int y0,
    int width, int height);

void _KLTWriteFloatImageToPGM(
    _KLT_FloatImage img,
    char *filename);

/* for affine mapping */
void _KLTWriteAbsFloatImageToPGM(
    _KLT_FloatImage img,
    char *filename, float scale);

#endif /* _KLT_UTIL_H_ */
