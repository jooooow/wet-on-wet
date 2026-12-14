#pragma once

#include <opencv2/opencv.hpp>
#include <iostream>
#include <chrono>
#include "cuda_runtime.h"
#include "device_launch_parameters.h"

//#define SAVE_ROOT "../output/"
extern std::string SAVE_ROOT;

#define PI 3.1415926
#define SQRT_2PI 2.506628


#define LAYER_NUM 5

#define POW2(a) ((a) * (a))

#define CLAMP(a, b, c) ((a) < (b) ? (b) : ((a) > (c) ? (c) : (a)))

#define DP(val, n) ((int)(powf(10,n) * val) / powf(10,n)) // keep n decimal places

#define IMSHOW(a, b) cv::imwrite(SAVE_ROOT + std::string(a) + ".png", b)


#define TIME_BEGIN_required(a) auto time_begin_##a = std::chrono::high_resolution_clock::now()

#define TIME_END_required(a)   auto time_end_##a = std::chrono::high_resolution_clock::now();\
					  auto elapse_##a = std::chrono::duration_cast<std::chrono::nanoseconds>(time_end_##a - time_begin_##a);\
                      printf("[%s time measured : %.2f seconds.]\n", #a, elapse_##a.count() * 1e-9)

#define CHECK_CUDA_ERR_required(a) cudaDeviceSynchronize();\
                          cudaError_t cuda_err_##a = cudaGetLastError();\
						  if (cuda_err_##a != cudaSuccess){\
                              printf("CUDA Error at %s : %s\n", #a, cudaGetErrorString(cuda_err_##a));\
							  exit(-1);\
						  }


// Debug timing: synchronize after every step and print per-stage times.
// Enable with cmake -DWOW_DEBUG_TIMING=ON.
#ifdef WOW_DEBUG_TIMING

#define CHECK_CUDA_ERR(a) cudaDeviceSynchronize();\
                          cudaError_t cuda_err_##a = cudaGetLastError();\
						  if (cuda_err_##a != cudaSuccess){\
                              printf("CUDA Error at %s : %s\n", #a, cudaGetErrorString(cuda_err_##a));\
							  exit(-1);\
						  }

#define TIME_BEGIN(a) auto time_begin_##a = std::chrono::high_resolution_clock::now()

#define TIME_END(a)   auto time_end_##a = std::chrono::high_resolution_clock::now();\
					  auto elapse_##a = std::chrono::duration_cast<std::chrono::nanoseconds>(time_end_##a - time_begin_##a);\
                      printf("[%s time measured : %.5f seconds.]\n", #a, elapse_##a.count() * 1e-9)

#define TIME_BEGIN2(a) cudaEvent_t start_##a, stop_##a;\
                       cudaEventCreate(&start_##a);\
                       cudaEventCreate(&stop_##a);\
                       cudaEventRecord(start_##a);

#define TIME_END2(a)   cudaEventRecord(stop_##a);\
                       cudaEventSynchronize(stop_##a);\
                       float milliseconds_##a = 0;\
                       cudaEventElapsedTime(&milliseconds_##a, start_##a, stop_##a);\
                       printf("[%s time measured : %.5f seconds.]\n", #a, milliseconds_##a * 1e-3)

#else

#define CHECK_CUDA_ERR(a)

#define TIME_BEGIN(a) 

#define TIME_END(a)  

#define TIME_BEGIN2(a) 

#define TIME_END2(a)   

#endif 



struct HSV;

struct BGRu8
{
    unsigned char b;
    unsigned char g;
    unsigned char r;

    static BGRu8 fromVec3b(const cv::Vec3b& bgr)
    {
        return {bgr[0], bgr[1], bgr[2]};
    }

    cv::Vec3b toVec3b()
    {
        return cv::Vec3b(b, g, r);
    }

    __host__ __device__ BGRu8 operator *(const BGRu8& c)
    {
        BGRu8 res;
        res.b = this->b * c.b / 255;
        res.g = this->g * c.g / 255;
        res.r = this->r * c.r / 255;

        return res;
    }

    __host__ __device__ BGRu8 operator *(float k)
    {
        BGRu8 res;
        float b = this->b * k;
        float g = this->g * k;
        float r = this->r * k;
        res.b = b > 255 ? 255 : b;
        res.g = g > 255 ? 255 : g;
        res.r = r > 255 ? 255 : r;

        return res;
    }
};



struct HSV
{
    float h;
    float s;
    float v;

    // Must be callable on the device: Render() builds HSV values in BGR2HSV.
    __host__ __device__ HSV(float _h, float _s, float _v) : h(_h), s(_s), v(_v)
    {
        
    }

    static HSV fromVec3b(const BGRu8& bgr)
    {
        float rr = bgr.r / 255.0f;
        float gg = bgr.g / 255.0f;
        float bb = bgr.b / 255.0f;
        float max_val = MAX(MAX(rr,gg),bb);
        float min_val = MIN(MIN(rr,gg),bb);
        float V = max_val;
        float S = 1.0f - min_val / max_val;
        float H;
        if(max_val == min_val)
            H = 0.0f;
        else if(max_val == rr && gg >= bb)
            H = 60.0f * (gg - bb) / (max_val - min_val) + 0.0f;
        else if(max_val == rr && gg < bb)
            H = 60.0f * (gg - bb) / (max_val - min_val) + 360.0f;
        else if(max_val == gg)
            H = 60.0f * (bb - rr) / (max_val - min_val) + 120.0f;
        else
            H = 60.0f * (rr - gg) / (max_val - min_val) + 240.0f;
        H = fmod(H, 360.0f);

        return {H, S, V};
    }

    BGRu8 toBGRu8()
    {
        float H = h;
        float S = s;
        float V = v;

        float C = V * S;
        float X = C * (1 - fabsf(fmod(H / 60.0, 2.0) - 1));
        float m = V - C;
        float R_, G_, B_;
        int flag = int(H / 60.0f);
        switch(flag)
        {
            case 0: R_ = C; G_ = X; B_ = 0; break;
            case 1: R_ = X; G_ = C; B_ = 0; break;
            case 2: R_ = 0; G_ = C; B_ = X; break;
            case 3: R_ = 0; G_ = X; B_ = C; break;
            case 4: R_ = X; G_ = 0; B_ = C; break;
            case 5: R_ = C; G_ = 0; B_ = X; break;
            case 6: R_ = C; G_ = 0; B_ = X; break;
        }

        int rr = (R_ + m) * 255;
        int gg = (G_ + m) * 255;
        int bb = (B_ + m) * 255;

        return {(unsigned char)bb, (unsigned char)gg, (unsigned char)rr};
    }
};

struct Lab
{
	float L;
	float a;
	float b;
};

struct Pos
{
    short x;
    short y;
    friend std::ostream& operator<<(std::ostream& out, const Pos& pos)
	{
		out << "(" << pos.x << "," << pos.y << ")";
		return out;
	}
    cv::Point toPoint()
    {
        return cv::Point(x, y);
    }
};

struct StrokeInfo
{
    int len;
    BGRu8 color;
    short width;
    short height;
    Pos pos;
};
