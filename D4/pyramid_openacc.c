/*********************************************************************
 * pyramid_openacc.c - OpenACC optimized pyramid operations
 *********************************************************************/

#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <stdio.h>
#include <sys/time.h>
#include <openacc.h>

#include "base.h"
#include "error.h"
#include "convolve.h"
#include "pyramid.h"
#include "klt_util.h"

extern void record_pyramid_build_stats(double time);
extern void record_pyramid_gradient_stats(double time);
// At the top of pyramid_openacc.c, add these declarations
extern void convolveImageHoriz_OpenACC(_KLT_FloatImage imgin,
                                       ConvolutionKernel kernel,
                                       _KLT_FloatImage imgout);
extern void convolveImageVert_OpenACC(_KLT_FloatImage imgin,
                                      ConvolutionKernel kernel,
                                      _KLT_FloatImage imgout);
static double get_time() {
    struct timeval t;
    gettimeofday(&t, NULL);
    return t.tv_sec + t.tv_usec * 1e-6;
}

/*********************************************************************
 * _KLTComputePyramid_OpenACC
 *********************************************************************/
/*********************************************************************
 * _KLTComputePyramid_OpenACC
 *********************************************************************/
void _KLTComputePyramid_OpenACC(
    _KLT_FloatImage img_level0,
    void *pyramid_ptr,
    ConvolutionKernel gauss_kernel,
    int subsampling)
{
    typedef struct {
        int subsampling;
        int nLevels;
        _KLT_FloatImage *img;
        int *ncols;
        int *nrows;
    } _KLT_PyramidRec;
    
    _KLT_PyramidRec *pyramid = (_KLT_PyramidRec *)pyramid_ptr;
    
    printf("\n📺 OpenACC Pyramid Build (subsampling=%d, levels=%d)\n", 
           subsampling, pyramid->nLevels);
    
    double t_start = get_time();
    
    // Copy level 0
    memcpy(pyramid->img[0]->data, img_level0->data, 
           img_level0->ncols * img_level0->nrows * sizeof(float));
    
    // 🔥 DECLARE EXTERNAL OPENACC CONVOLUTION FUNCTIONS
    extern void convolveImageHoriz_OpenACC(_KLT_FloatImage imgin,
                                           ConvolutionKernel kernel,
                                           _KLT_FloatImage imgout);
    extern void convolveImageVert_OpenACC(_KLT_FloatImage imgin,
                                          ConvolutionKernel kernel,
                                          _KLT_FloatImage imgout);
    
    // Build remaining levels
    for (int level = 1; level < pyramid->nLevels; level++) {
        int curr_ncols = pyramid->ncols[level - 1];
        int curr_nrows = pyramid->nrows[level - 1];
        int next_ncols = curr_ncols / subsampling;
        int next_nrows = curr_nrows / subsampling;
        int subhalf = subsampling / 2;
        
        _KLT_FloatImage curr_level = pyramid->img[level - 1];
        _KLT_FloatImage next_level = pyramid->img[level];
        
        // Create temporary image for intermediate results
        _KLT_FloatImage temp = _KLTCreateFloatImage(curr_ncols, curr_nrows);
        
        printf("  Level %d: %dx%d -> %dx%d\n", 
               level, curr_ncols, curr_nrows, next_ncols, next_nrows);
        
        // 🔥 USE OPENACC CONVOLUTION WRAPPERS (will record stats)
        // Horizontal blur
        convolveImageHoriz_OpenACC(curr_level, gauss_kernel, temp);
        
        // Vertical blur (overwrites curr_level, which is OK since we have temp)
        convolveImageVert_OpenACC(temp, gauss_kernel, curr_level);
        
        // Subsample using OpenACC
        float *curr_data = curr_level->data;
        float *next_data = next_level->data;
        
        #pragma acc data copyin(curr_data[0:curr_ncols*curr_nrows]) \
                         copyout(next_data[0:next_ncols*next_nrows])
        {
            #pragma acc parallel loop gang vector collapse(2) \
                    present(curr_data, next_data)
            for (int row = 0; row < next_nrows; row++) {
                for (int col = 0; col < next_ncols; col++) {
                    int src_row = row * subsampling + subhalf;
                    int src_col = col * subsampling + subhalf;
                    
                    if (src_row < curr_nrows && src_col < curr_ncols) {
                        next_data[row * next_ncols + col] = 
                            curr_data[src_row * curr_ncols + src_col];
                    } else {
                        next_data[row * next_ncols + col] = 0.0f;
                    }
                }
            }
        }
        
        _KLTFreeFloatImage(temp);
    }
    
    double t_end = get_time();
    printf("  ✅ Pyramid built in %.2f ms\n", (t_end - t_start) * 1000.0);
    record_pyramid_build_stats(t_end - t_start);
}
/*********************************************************************
 * _KLTComputePyramidGradients_OpenACC
 *********************************************************************/
void _KLTComputePyramidGradients_OpenACC(
    int level,
    ConvolutionKernel gauss_kernel,
    ConvolutionKernel deriv_kernel,
    int ncols,
    int nrows,
    float *img_data,
    float *gradx_data,
    float *grady_data)
{
    printf("🔍 Computing gradients for level %d (%dx%d)\n", level, ncols, nrows);
    
    double t_start = get_time();
    
    int g_radius = gauss_kernel.width / 2;
    int d_radius = deriv_kernel.width / 2;
    
    #pragma acc data copyin(img_data[0:ncols*nrows], \
                            gauss_kernel.data[0:gauss_kernel.width], \
                            deriv_kernel.data[0:deriv_kernel.width]) \
                     copyout(gradx_data[0:ncols*nrows], grady_data[0:ncols*nrows])
    {
        #pragma acc parallel loop gang vector collapse(2) \
                present(img_data, gradx_data, grady_data, gauss_kernel.data, deriv_kernel.data)
        for (int row = 0; row < nrows; row++) {
            for (int col = 0; col < ncols; col++) {
                int idx = row * ncols + col;
                
                // Compute gradx
                if (col >= d_radius && col < ncols - d_radius &&
                    row >= g_radius && row < nrows - g_radius) {
                    float sum_x = 0.0f;
                    #pragma acc loop seq reduction(+:sum_x)
                    for (int k = 0; k < deriv_kernel.width; k++) {
                        int c = col - d_radius + k;
                        float val = 0.0f;
                        for (int ky = 0; ky < gauss_kernel.width; ky++) {
                            int r = row - g_radius + ky;
                            val += img_data[r * ncols + c] * gauss_kernel.data[gauss_kernel.width - 1 - ky];
                        }
                        sum_x += val * deriv_kernel.data[deriv_kernel.width - 1 - k];
                    }
                    gradx_data[idx] = sum_x;
                } else {
                    gradx_data[idx] = 0.0f;
                }
                
                // Compute grady
                if (col >= g_radius && col < ncols - g_radius &&
                    row >= d_radius && row < nrows - d_radius) {
                    float sum_y = 0.0f;
                    #pragma acc loop seq reduction(+:sum_y)
                    for (int k = 0; k < deriv_kernel.width; k++) {
                        int r = row - d_radius + k;
                        float val = 0.0f;
                        for (int kx = 0; kx < gauss_kernel.width; kx++) {
                            int c = col - g_radius + kx;
                            val += img_data[r * ncols + c] * gauss_kernel.data[gauss_kernel.width - 1 - kx];
                        }
                        sum_y += val * deriv_kernel.data[deriv_kernel.width - 1 - k];
                    }
                    grady_data[idx] = sum_y;
                } else {
                    grady_data[idx] = 0.0f;
                }
            }
        }
    }
    
    double t_end = get_time();
    printf("  ✅ Gradients computed in %.2f ms\n", (t_end - t_start) * 1000.0);
    record_pyramid_gradient_stats(t_end - t_start);
}
