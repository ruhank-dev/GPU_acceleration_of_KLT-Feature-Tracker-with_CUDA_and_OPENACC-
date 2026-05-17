/*********************************************************************
 * feature_ops_wrapper.h
 * 
 * Header file for GPU-accelerated feature operations
 *********************************************************************/

#ifndef FEATURE_OPS_WRAPPER_H
#define FEATURE_OPS_WRAPPER_H

#include "klt.h"

#ifdef __cplusplus
extern "C" {
#endif

/*********************************************************************
 * INTERPOLATION
 *********************************************************************/

/**
 * Interpolate a single point using bilinear interpolation
 * Routes to GPU or CPU based on USE_GPU flag
 */
float interpolate_Wrapper(float x, float y, _KLT_FloatImage img);

/*********************************************************************
 * FEATURE LIST OPERATIONS
 *********************************************************************/

/**
 * Store feature list to table (frame-based storage)
 * 
 * @param feat_x Array of feature x-coordinates
 * @param feat_y Array of feature y-coordinates
 * @param feat_val Array of feature values/status
 * @param table_x Flat array for all frames' x-coordinates
 * @param table_y Flat array for all frames' y-coordinates
 * @param table_val Flat array for all frames' values
 * @param frame Frame number to store
 * @param n_features Number of features
 */
void KLTStoreFeatureList_Wrapper(
    const float *feat_x,
    const float *feat_y,
    const int *feat_val,
    float *table_x,
    float *table_y,
    int *table_val,
    int frame,
    int n_features);

/**
 * Extract feature list from table (frame-based retrieval)
 * 
 * @param feat_x Output array for feature x-coordinates
 * @param feat_y Output array for feature y-coordinates
 * @param feat_val Output array for feature values/status
 * @param table_x Flat array of all frames' x-coordinates
 * @param table_y Flat array of all frames' y-coordinates
 * @param table_val Flat array of all frames' values
 * @param frame Frame number to extract
 * @param n_features Number of features
 */
void KLTExtractFeatureList_Wrapper(
    float *feat_x,
    float *feat_y,
    int *feat_val,
    const float *table_x,
    const float *table_y,
    const int *table_val,
    int frame,
    int n_features);

/*********************************************************************
 * FEATURE SELECTION
 *********************************************************************/

/**
 * Select good features by computing minimum eigenvalues
 * 
 * @param gradx X-gradient image
 * @param grady Y-gradient image
 * @param pointlist_out Output pointer to allocated point list (x,y,val triplets)
 * @param npoints_out Output number of points computed
 * @param window_width Width of feature detection window
 * @param window_height Height of feature detection window
 * @param borderx Border to exclude from x edges
 * @param bordery Border to exclude from y edges
 * @param n_skipped_pixels Number of pixels to skip between feature candidates
 */
void selectGoodFeatures_Wrapper(
    _KLT_FloatImage gradx,
    _KLT_FloatImage grady,
    int **pointlist_out,
    int *npoints_out,
    int window_width,
    int window_height,
    int borderx,
    int bordery,
    int n_skipped_pixels);

/*********************************************************************
 * STATISTICS
 *********************************************************************/

/**
 * Print GPU performance statistics
 * (Only prints if USE_GPU is defined)
 */
void print_feature_operations_stats(void);

#ifdef __cplusplus
}
#endif

#endif /* FEATURE_OPS_WRAPPER_H */
