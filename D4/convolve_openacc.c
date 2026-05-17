/*********************************************************************
 * convolve_openacc.c - OpenACC optimized convolution operations
 * V4 implementation using OpenACC pragmas
 *********************************************************************/

#include <assert.h>
#include <math.h>
#include <stdlib.h>
#include <sys/time.h>
#include <openacc.h>

#include "base.h"
#include "error.h"
#include "convolve.h"
#include "klt_util.h"

// Statistics tracking
extern void record_convolve_stats(double h2d, double kernel, double d2h, int is_vert);

static double get_time() {
    struct timeval t;
    gettimeofday(&t, NULL);
    return t.tv_sec + t.tv_usec * 1e-6;
}

/*********************************************************************
 * convolveImageVert_OpenACC - Vertical convolution with OpenACC
 *********************************************************************/
void convolveImageVert_OpenACC(
    _KLT_FloatImage imgin,
    ConvolutionKernel kernel,
    _KLT_FloatImage imgout)
{
    printf("    [OpenACC] Vert convolution: %dx%d\n", imgin->ncols, imgin->nrows);
    int ncols = imgin->ncols;
    int nrows = imgin->nrows;
    int radius = kernel.width / 2;
    
    float *input = imgin->data;
    float *output = imgout->data;
    float *kern = kernel.data;
    int kwidth = kernel.width;
    
    if (kwidth % 2 != 1) {
        fprintf(stderr, "Error: Kernel width must be odd\n");
        return;
    }
    
    double t_start = get_time();
    
    #pragma acc data copyin(input[0:ncols*nrows], kern[0:kwidth]) \
                     copyout(output[0:ncols*nrows])
    {
        #pragma acc parallel loop gang vector collapse(2) \
                present(input, output, kern)
        for (int row = 0; row < nrows; row++) {
            for (int col = 0; col < ncols; col++) {
                int idx = row * ncols + col;
                
                if (row < radius || row >= nrows - radius) {
                    output[idx] = 0.0f;
                } else {
                    float sum = 0.0f;
                    
                    #pragma acc loop seq reduction(+:sum)
                    for (int k = 0; k < kwidth; k++) {
                        int r = row - radius + k;
                        int input_idx = r * ncols + col;
                        sum += input[input_idx] * kern[kwidth - 1 - k];
                    }
                    output[idx] = sum;
                }
            }
        }
    }
    
    double t_end = get_time();
    printf("    [OpenACC] Vert took %.4fs\n", t_end - t_start);
    record_convolve_stats(0.0, t_end - t_start, 0.0, 1);
}

/*********************************************************************
 * convolveImageHoriz_OpenACC - Horizontal convolution with OpenACC
 *********************************************************************/
void convolveImageHoriz_OpenACC(
    _KLT_FloatImage imgin,
    ConvolutionKernel kernel,
    _KLT_FloatImage imgout)
{
    printf("    [OpenACC] Horiz convolution: %dx%d\n", imgin->ncols, imgin->nrows);
    int ncols = imgin->ncols;
    int nrows = imgin->nrows;
    int radius = kernel.width / 2;
    
    float *input = imgin->data;
    float *output = imgout->data;
    float *kern = kernel.data;
    int kwidth = kernel.width;
    
    if (kwidth % 2 != 1) {
        fprintf(stderr, "Error: Kernel width must be odd\n");
        return;
    }
    
    double t_start = get_time();
    
    #pragma acc data copyin(input[0:ncols*nrows], kern[0:kwidth]) \
                     copyout(output[0:ncols*nrows])
    {
        #pragma acc parallel loop gang vector collapse(2) \
                present(input, output, kern)
        for (int row = 0; row < nrows; row++) {
            for (int col = 0; col < ncols; col++) {
                int idx = row * ncols + col;
                
                if (col < radius || col >= ncols - radius) {
                    output[idx] = 0.0f;
                } else {
                    float sum = 0.0f;
                    
                    #pragma acc loop seq reduction(+:sum)
                    for (int k = 0; k < kwidth; k++) {
                        int c = col - radius + k;
                        int input_idx = row * ncols + c;
                        sum += input[input_idx] * kern[kwidth - 1 - k];
                    }
                    output[idx] = sum;
                }
            }
        }
    }
    
   double t_end = get_time();
    printf("    [OpenACC] Horiz took %.4fs\n", t_end - t_start);
    record_convolve_stats(0.0, t_end - t_start, 0.0, 0);
}

/*********************************************************************
 * convolveSeparable_OpenACC - Separable convolution (batched)
 *********************************************************************/
/*********************************************************************
 * convolveSeparable_OpenACC - Separable convolution (batched)
 *********************************************************************/
void convolveSeparable_OpenACC(
    _KLT_FloatImage imgin,
    ConvolutionKernel horiz_kernel,
    ConvolutionKernel vert_kernel,
    _KLT_FloatImage imgout)
{
    int ncols = imgin->ncols;
    int nrows = imgin->nrows;
    
    float *temp = (float*)malloc(ncols * nrows * sizeof(float));
    if (!temp) {
        fprintf(stderr, "Error: Memory allocation failed\n");
        return;
    }
    
    double t_start = get_time();
    
    int h_radius = horiz_kernel.width / 2;
    int v_radius = vert_kernel.width / 2;
    int h_width = horiz_kernel.width;
    int v_width = vert_kernel.width;
    
    float *input = imgin->data;
    float *output = imgout->data;
    float *h_kern = horiz_kernel.data;
    float *v_kern = vert_kernel.data;
    
    #pragma acc data copyin(input[0:ncols*nrows], \
                            h_kern[0:h_width], \
                            v_kern[0:v_width]) \
                     create(temp[0:ncols*nrows]) \
                     copyout(output[0:ncols*nrows])
    {
        // Pass 1: Horizontal convolution
        #pragma acc parallel loop gang vector collapse(2) \
                present(input, temp, h_kern)
        for (int row = 0; row < nrows; row++) {
            for (int col = 0; col < ncols; col++) {
                int idx = row * ncols + col;
                
                if (col < h_radius || col >= ncols - h_radius) {
                    temp[idx] = 0.0f;
                } else {
                    float sum = 0.0f;
                    #pragma acc loop seq reduction(+:sum)
                    for (int k = 0; k < h_width; k++) {
                        int c = col - h_radius + k;
                        sum += input[row * ncols + c] * h_kern[h_width - 1 - k];
                    }
                    temp[idx] = sum;
                }
            }
        }
        
        // Pass 2: Vertical convolution
        #pragma acc parallel loop gang vector collapse(2) \
                present(temp, output, v_kern)
        for (int row = 0; row < nrows; row++) {
            for (int col = 0; col < ncols; col++) {
                int idx = row * ncols + col;
                
                if (row < v_radius || row >= nrows - v_radius) {
                    output[idx] = 0.0f;
                } else {
                    float sum = 0.0f;
                    #pragma acc loop seq reduction(+:sum)
                    for (int k = 0; k < v_width; k++) {
                        int r = row - v_radius + k;
                        sum += temp[r * ncols + col] * v_kern[v_width - 1 - k];
                    }
                    output[idx] = sum;
                }
            }
        }
    }
    
    double t_end = get_time();
    double elapsed = t_end - t_start;
    
    // Record stats for both passes
    record_convolve_stats(0.0, elapsed/2.0, 0.0, 0);  // Horizontal
    record_convolve_stats(0.0, elapsed/2.0, 0.0, 1);  // Vertical
    
    free(temp);
}