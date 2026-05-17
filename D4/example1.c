/**********************************************************************
Finds the 100 best features in an image and tracks them to the next image.
Includes timing, debug output, and optional GPU memory pool initialization.
**********************************************************************/

#include <stdlib.h>
#include <stdio.h>
#include <sys/time.h>
#include "pnmio.h"
#include "klt.h"

#ifdef USE_GPU
#include "gpu_memory_pool.h"
#include "gpu_stats.h"
extern void print_feature_gpu_stats();
extern void print_gpu_stats();
#endif

// --------------------------------------------------------------------
// Timing utility
// --------------------------------------------------------------------
double get_time() {
    struct timeval t;
    gettimeofday(&t, NULL);
    return t.tv_sec + t.tv_usec * 1e-6;
}

#ifdef USE_GPU
#include "gpu_memory_pool.h"
extern void print_feature_operations_stats();
#endif

#ifdef WIN32
int RunExample1()
#else
int main()
#endif
{
    printf("=== DEBUG: Program started (Example 1) ===\n");

    unsigned char *img1, *img2;
    KLT_TrackingContext tc;
    KLT_FeatureList fl;
    int nFeatures = 100;
    int ncols, nrows;
    double t_start;

    // --------------------------------------------------------------
    // 1. Initialize KLT context
    // --------------------------------------------------------------
    printf("=== DEBUG: Creating tracking context ===\n");
    tc = KLTCreateTrackingContext();
    tc->sequentialMode = TRUE;
    tc->writeInternalImages = FALSE;
    tc->affineConsistencyCheck = -1;
    KLTPrintTrackingContext(tc);

    fl = KLTCreateFeatureList(nFeatures);

    // --------------------------------------------------------------
    // 2. Read first two images
    // --------------------------------------------------------------
    printf("=== DEBUG: Reading first two images ===\n");
    img1 = pgmReadFile("img0.pgm", NULL, &ncols, &nrows);
    img2 = pgmReadFile("img1.pgm", NULL, &ncols, &nrows);
    if (!img1 || !img2) {
        printf("ERROR: Failed to read one of the input images!\n");
        return 1;
    }
    printf("Image size: %d x %d\n", ncols, nrows);

#ifdef USE_GPU
    // --------------------------------------------------------------
    // 3. Initialize GPU memory pool
    // --------------------------------------------------------------
    printf("=== DEBUG: Initializing GPU pool ===\n");
    int nPyramidLevels = tc->nPyramidLevels;
    int max_candidates = ((ncols - 48) / (0 + 1)) * ((nrows - 48) / (0 + 1));
    printf("nPyramidLevels = %d\n", nPyramidLevels);
    printf("Max candidate points: %d\n", max_candidates);
    GPU_InitMemoryPool(ncols, nrows, max_candidates, nPyramidLevels);
    printf("GPU Memory Pool initialized successfully!\n");
#endif

    // --------------------------------------------------------------
    // 4. Select good features in first image
    // --------------------------------------------------------------
    printf("=== DEBUG: Selecting features ===\n");
    t_start = get_time();
    KLTSelectGoodFeatures(tc, img1, ncols, nrows, fl);
    printf("Select features: %.4fs\n", get_time() - t_start);

    printf("\nIn first image:\n");
    for (int i = 0; i < fl->nFeatures; i++) {
        printf("Feature #%d: (%.2f, %.2f) val=%d\n",
               i, fl->feature[i]->x, fl->feature[i]->y,
               fl->feature[i]->val);
    }

    KLTWriteFeatureListToPPM(fl, img1, ncols, nrows, "feat1.ppm");
    KLTWriteFeatureList(fl, "feat1.txt", "%3d");

    // --------------------------------------------------------------
    // 5. Track features into second image
    // --------------------------------------------------------------
    printf("=== DEBUG: Tracking features ===\n");
    t_start = get_time();
    KLTTrackFeatures(tc, img1, img2, ncols, nrows, fl);
    printf("Track features: %.4fs\n", get_time() - t_start);

    printf("\nIn second image:\n");
    for (int i = 0; i < fl->nFeatures; i++) {
        printf("Feature #%d: (%.2f, %.2f) val=%d\n",
               i, fl->feature[i]->x, fl->feature[i]->y,
               fl->feature[i]->val);
    }

    // --------------------------------------------------------------
    // 6. Write results
    // --------------------------------------------------------------
    KLTWriteFeatureListToPPM(fl, img2, ncols, nrows, "feat2.ppm");
    KLTWriteFeatureList(fl, "feat2.fl", NULL);
    KLTWriteFeatureList(fl, "feat2.txt", "%5.1f");

    // --------------------------------------------------------------
    // 7. Cleanup and report
    // --------------------------------------------------------------
    KLTFreeFeatureList(fl);
    KLTFreeTrackingContext(tc);
    free(img1);
    free(img2);

#ifdef USE_GPU
    printf("\n");
    printf("====================================================================\n");
    printf("                    GPU PERFORMANCE REPORT                          \n");
    printf("====================================================================\n");
    //print_gpu_stats();              // Convolution stats
    print_feature_operations_stats();      // Feature operation stats
    printf("====================================================================\n");
#endif

    printf("=== DEBUG: Example 1 completed successfully ===\n");
    return 0;
}
