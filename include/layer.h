#pragma once

#include <opencv2/opencv.hpp>
#include "tool.h"

void AbstractionSaliency(
    int width, 
    int height, 
    BGRu8* src, 
    BGRu8* abst, 
    float* saliency_res, 
    float SLIC_N, 
    float SLIC_ITER_NUM, 
    float SLIC_M, 
    float SALLIENCY_LAMBDA, 
    float SALLIENCY_SIGMA2
);

void AbstractionSaliencyFirst(
    int width,
    int height,
    float** saliency
);