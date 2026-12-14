#pragma once

#include <opencv2/opencv.hpp>
#include <omp.h>
#include "cuda_runtime.h"
#include "device_launch_parameters.h"
#include "type.h"

void Preprocess(cv::Mat& img);

void ColorCorrection(cv::Mat& img);

void ShowFloatImg(int width, int height, float* data, float scale, std::string name);

void ShowBGRImg(int width, int height, BGRu8* img, const std::string& name);

void PrefixInclusive(int len, unsigned int* arr);

inline __device__ float atomicMax(float* address, float val)
{
	int* address_as_i = (int*)address;
	int old = *address_as_i, assumed;
	do {
		assumed = old;
		old = ::atomicCAS(address_as_i, assumed, __float_as_int(::fmaxf(val, __int_as_float(assumed))));
	} while (assumed != old);
	return __int_as_float(old);
}

inline __host__ __device__ int GetMaxPathPointLen(int max_pixel_len, int r)
{
    return round(max_pixel_len / (float)r) - 1;
}