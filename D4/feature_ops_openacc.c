/*********************************************************************
 * feature_ops_openacc.c - OpenACC optimized feature operations
 *********************************************************************/

#include <stdlib.h>
#include <math.h>
#include <stdio.h>
#include <sys/time.h>
#include <float.h>
#include <openacc.h>

#include "base.h"
#include "error.h"
#include "klt.h"
#include "klt_util.h"

extern void record_interpolate_stats(double h2d, double kernel, double d2h);
extern void record_store_stats(double h2d, double kernel, double d2h);
extern void record_extract_stats(double h2d, double kernel, double d2h);
extern void record_select_stats(double h2d, double kernel, double d2h);


static double get_time() {
    struct timeval t;
    gettimeofday(&t, NULL);
    return t.tv_sec + t.tv_usec * 1e-6;
}


/*********************************************************************
 * selectGoodFeatures_OpenACC
 *********************************************************************/
void selectGoodFeatures_OpenACC(
    _KLT_FloatImage gradx,
    _KLT_FloatImage grady,
    int **pointlist_out,
    int *npoints_out,
    int window_width,
    int window_height,
    int borderx,
    int bordery,
    int n_skipped_pixels)
{
    int ncols = gradx->ncols;
    int nrows = gradx->nrows;
    int window_hw = window_width / 2;
    int window_hh = window_height / 2;
    
    int grid_width = ((ncols - 2 * borderx) + n_skipped_pixels) / (n_skipped_pixels + 1);
    int grid_height = ((nrows - 2 * bordery) + n_skipped_pixels) / (n_skipped_pixels + 1);
    size_t total_points = (size_t)grid_width * grid_height;
    
    int *pointlist = (int*)malloc(total_points * 3 * sizeof(int));
    if (!pointlist) {
        *pointlist_out = NULL;
        *npoints_out = 0;
        return;
    }
    
    float *grad_x = gradx->data;
    float *grad_y = grady->data;
    
    double t_start = get_time();
    
    #pragma acc data copyin(grad_x[0:ncols*nrows], grad_y[0:ncols*nrows]) \
                     copyout(pointlist[0:total_points*3])
    {
        #pragma acc parallel loop gang vector collapse(2) \
                present(grad_x, grad_y, pointlist)
        for (int grid_y = 0; grid_y < grid_height; grid_y++) {
            for (int grid_x = 0; grid_x < grid_width; grid_x++) {
                int x = borderx + grid_x * (n_skipped_pixels + 1);
                int y = bordery + grid_y * (n_skipped_pixels + 1);
                
                float gxx = 0.0f, gxy = 0.0f, gyy = 0.0f;
                
                #pragma acc loop seq reduction(+:gxx,gxy,gyy)
                for (int yy = -window_hh; yy <= window_hh; yy++) {
                    for (int xx = -window_hw; xx <= window_hw; xx++) {
                        int idx = (y + yy) * ncols + (x + xx);
                        float gx = grad_x[idx];
                        float gy = grad_y[idx];
                        gxx += gx * gx;
                        gxy += gx * gy;
                        gyy += gy * gy;
                    }
                }
                
                float trace = gxx + gyy;
                float det = gxx * gyy - gxy * gxy;
                float discriminant = trace * trace - 4.0f * det;
                float val = (trace - sqrtf(fmaxf(discriminant, 0.0f))) / 2.0f;
                
                int point_idx = grid_y * grid_width + grid_x;
                int out_base = point_idx * 3;
                pointlist[out_base + 0] = x;
                pointlist[out_base + 1] = y;
                pointlist[out_base + 2] = (int)val;
            }
        }
    }
    
    double t_end = get_time();
    record_select_stats(0.0, t_end - t_start, 0.0);
    
    *pointlist_out = pointlist;
    *npoints_out = (int)total_points;
}

/*********************************************************************
 * interpolate_OpenACC
 *********************************************************************/
void interpolate_OpenACC(
    _KLT_FloatImage img,
    float x,
    float y,
    float *result)
{
    int xt = (int)floorf(x);
    int yt = (int)floorf(y);
    float ax = x - xt;
    float ay = y - yt;
    
    if (xt < 0 || yt < 0 || xt >= img->ncols - 1 || yt >= img->nrows - 1) {
        *result = 0.0f;
        return;
    }
    
    int ncols = img->ncols;
    float *data = img->data;
    
    double t_start = get_time();
    
    #pragma acc data copyin(data[0:ncols*img->nrows])
    {
        int base_idx = ncols * yt + xt;
        float v00, v10, v01, v11;
        
        #pragma acc parallel present(data)
        {
            v00 = data[base_idx];
            v10 = data[base_idx + 1];
            v01 = data[base_idx + ncols];
            v11 = data[base_idx + ncols + 1];
        }
        
        *result = (1.0f - ax) * (1.0f - ay) * v00 +
                  ax * (1.0f - ay) * v10 +
                  (1.0f - ax) * ay * v01 +
                  ax * ay * v11;
    }
    
    double t_end = get_time();
    record_interpolate_stats(0.0, t_end - t_start, 0.0);
}

/*********************************************************************
 * KLTStoreFeatureList_OpenACC
 *********************************************************************/
void KLTStoreFeatureList_OpenACC(
    const float *feat_x,
    const float *feat_y,
    const int *feat_val,
    float *table_x,
    float *table_y,
    int *table_val,
    int frame,
    int n_features)
{
    if (n_features <= 0) return;
    
    double t_start = get_time();
    
    #pragma acc data copyin(feat_x[0:n_features], feat_y[0:n_features], feat_val[0:n_features]) \
                     copyout(table_x[frame*n_features:n_features], \
                             table_y[frame*n_features:n_features], \
                             table_val[frame*n_features:n_features])
    {
        #pragma acc parallel loop gang vector present(feat_x, feat_y, feat_val, table_x, table_y, table_val)
        for (int feat = 0; feat < n_features; feat++) {
            int idx = frame * n_features + feat;
            table_x[idx] = feat_x[feat];
            table_y[idx] = feat_y[feat];
            table_val[idx] = feat_val[feat];
        }
    }
    
    double t_end = get_time();
    record_store_stats(0.0, t_end - t_start, 0.0);
}

/*********************************************************************
 * KLTExtractFeatureList_OpenACC
 *********************************************************************/
void KLTExtractFeatureList_OpenACC(
    float *feat_x,
    float *feat_y,
    int *feat_val,
    const float *table_x,
    const float *table_y,
    const int *table_val,
    int frame,
    int n_features)
{
    if (n_features <= 0) return;
    
    double t_start = get_time();
    
    #pragma acc data copyin(table_x[frame*n_features:n_features], \
                            table_y[frame*n_features:n_features], \
                            table_val[frame*n_features:n_features]) \
                     copyout(feat_x[0:n_features], feat_y[0:n_features], feat_val[0:n_features])
    {
        #pragma acc parallel loop gang vector present(feat_x, feat_y, feat_val, table_x, table_y, table_val)
        for (int feat = 0; feat < n_features; feat++) {
            int idx = frame * n_features + feat;
            feat_x[feat] = table_x[idx];
            feat_y[feat] = table_y[idx];
            feat_val[feat] = table_val[idx];
        }
    }
    
    double t_end = get_time();
    record_extract_stats(0.0, t_end - t_start, 0.0);
}
