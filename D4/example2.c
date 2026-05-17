/**********************************************************************
Finds the 100 best features in an image, tracks these
features to the next image, and replaces lost features.
Adds GPU memory pool initialization and timing support.
**********************************************************************/

#include <stdlib.h>
#include <stdio.h>
#include "pnmio.h"
#include "klt.h"
#include <sys/time.h>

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
int RunExample2()
#else
int main()
#endif
{
    printf("=== DEBUG: Program started ===\n");

    unsigned char *img1, *img2;
    KLT_TrackingContext tc;
    KLT_FeatureList fl;
    int nFeatures = 100;
    int ncols, nrows;

    printf("=== DEBUG: Creating tracking context ===\n");
    tc = KLTCreateTrackingContext();
    fl = KLTCreateFeatureList(nFeatures);

    printf("=== DEBUG: Reading image ===\n");
    img1 = pgmReadFile("img0.pgm", NULL, &ncols, &nrows);
    img2 = pgmReadFile("img1.pgm", NULL, &ncols, &nrows);

    if (!img1 || !img2) {
        printf("ERROR: Failed to read input images!\n");
        return 1;
    }

#ifdef USE_GPU
    printf("=== DEBUG: Initializing GPU memory pool ===\n");
    printf("nPyramidLevels = %d\n", tc->nPyramidLevels);
    int max_candidates = ((ncols - 48) / (0 + 1)) * ((nrows - 48) / (0 + 1));
    printf("Max candidate points: %d\n", max_candidates);
    GPU_InitMemoryPool(ncols, nrows, max_candidates, tc->nPyramidLevels);
    printf("GPU Memory Pool initialized successfully!\n");
#endif

    double t_start;

    printf("=== DEBUG: Selecting good features ===\n");
    t_start = get_time();
    KLTSelectGoodFeatures(tc, img1, ncols, nrows, fl);
    printf("Select features: %.4fs\n", get_time() - t_start);

    KLTWriteFeatureListToPPM(fl, img1, ncols, nrows, "feat1.ppm");
    KLTWriteFeatureList(fl, "feat1.txt", "%3d");

    printf("=== DEBUG: Tracking and replacing lost features ===\n");
    t_start = get_time();
    KLTTrackFeatures(tc, img1, img2, ncols, nrows, fl);
    printf("Track features: %.4fs\n", get_time() - t_start);

    t_start = get_time();
    KLTReplaceLostFeatures(tc, img2, ncols, nrows, fl);
    printf("Replace lost features: %.4fs\n", get_time() - t_start);

    KLTWriteFeatureListToPPM(fl, img2, ncols, nrows, "feat2.ppm");
    KLTWriteFeatureList(fl, "feat2.txt", "%3d");

#ifdef USE_GPU
    printf("\n");
    printf("====================================================================\n");
    printf("                    GPU PERFORMANCE REPORT                          \n");
    printf("====================================================================\n");
    print_feature_operations_stats();   // unified GPU stats
    printf("====================================================================\n");
#endif

    printf("=== DEBUG: Program completed successfully ===\n");
    return 0;
}
