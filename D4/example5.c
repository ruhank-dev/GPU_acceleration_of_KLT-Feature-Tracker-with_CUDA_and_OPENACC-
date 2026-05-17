/**********************************************************************
Demonstrates manually tweaking the tracking context parameters.
Now includes GPU memory pool initialization and timing support.
**********************************************************************/

#include <stdlib.h>
#include <stdio.h>
#include <sys/time.h>
#include "pnmio.h"
#include "klt.h"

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
int RunExample5()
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
    tc->mindist = 20;
    tc->window_width  = 9;
    tc->window_height = 9;
    KLTChangeTCPyramid(tc, 15);
    KLTUpdateTCBorder(tc);
    fl = KLTCreateFeatureList(nFeatures);

    printf("=== DEBUG: Reading images ===\n");
    img1 = pgmReadFile("img0.pgm", NULL, &ncols, &nrows);
    img2 = pgmReadFile("img2.pgm", NULL, &ncols, &nrows);

    if (!img1 || !img2) {
        printf("ERROR: Failed to read input images!\n");
        return 1;
    }

#ifdef USE_GPU
    printf("=== DEBUG: Initializing GPU Memory Pool ===\n");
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

    KLTWriteFeatureListToPPM(fl, img1, ncols, nrows, "feat1b.ppm");

    printf("=== DEBUG: Tracking features ===\n");
    t_start = get_time();
    KLTTrackFeatures(tc, img1, img2, ncols, nrows, fl);
    printf("Track features: %.4fs\n", get_time() - t_start);

    KLTWriteFeatureListToPPM(fl, img2, ncols, nrows, "feat2b.ppm");

#ifdef USE_GPU
    printf("\n");
    printf("====================================================================\n");
    printf("                    GPU PERFORMANCE REPORT                          \n");
    printf("====================================================================\n");
    print_feature_operations_stats();  // unified GPU profiling
    printf("====================================================================\n");
#endif

    printf("=== DEBUG: Program completed successfully ===\n");
    return 0;
}
