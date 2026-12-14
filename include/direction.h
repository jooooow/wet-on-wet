#pragma once

#include <iostream>
#include <opencv2/opencv.hpp>
#include "type.h"

void DirectionFieldSmooth(int width, int height, unsigned char* src, float* direction_field, float* gradient_mag, int ETF_ITER_NUM, int is_use_gpu);

void ShowDiectionField(std::string name, int width, int height, float* dx, float* dy);

cv::Mat GetDiectionFieldImg(int width, int height, float* direction_field);

unsigned short GetBrushArea(unsigned char brush_r);
