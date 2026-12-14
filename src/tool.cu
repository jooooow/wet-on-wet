#include "tool.h"

void Preprocess(cv::Mat& img)
{
    cv::medianBlur(img, img, 3);

    //ColorCorrection(img);
}

static inline float f2(float x, float k)
{
    return (log(k * x + 1.0 / 2.71828) + 1) / (log(k + 1.0 / 2.71828) + 1);
}

void ColorCorrection(cv::Mat& img)
{
    int height = img.size().height;
    int width = img.size().width;


    #pragma omp parallel for
    for(int j = 0; j < height; j++)
    {
        for(int i = 0; i < width; i++)
        {
            cv::Vec3b& bgr = img.at<cv::Vec3b>(cv::Point(i, j));
            bgr[0] = 255 * f2(bgr[0] / 255.0, 1.2);
            bgr[1] = 255 * f2(bgr[1] / 255.0, 1.2);
            bgr[2] = 255 * f2(bgr[2] / 255.0, 1.2);
            HSV hsv = HSV::fromVec3b(BGRu8::fromVec3b(bgr));
            hsv.s = hsv.s * 2 > 1.0 ? 1.0 : hsv.s * 2;
            img.at<cv::Vec3b>(cv::Point(i, j)) = hsv.toBGRu8().toVec3b();
        }
    }
}

void ShowFloatImg(int width, int height, float* data, float scale, std::string name)
{
	cv::Mat img = cv::Mat::zeros(cv::Size(width, height), CV_32FC1);
	for (int j = 0; j < height; j++)
	{
		for (int i = 0; i < width; i++)
		{
			img.at<float>(cv::Point(i, j)) = data[j * width + i] * scale;
		}
	}

	IMSHOW(name,img);
}

void ShowBGRImg(int width, int height, BGRu8* img, const std::string& name)
{
	cv::Mat show = cv::Mat::zeros(cv::Size(width, height), CV_8UC3);
	memcpy(show.data, img, height * width * sizeof(BGRu8));

	IMSHOW(name,show);
}

#define PREFIX_X 0
#define PREFIX_A ((unsigned long long)1 << 62)
#define PREFIX_P ((unsigned long long)3 << 62)
#define PREFIX_FLAG ((unsigned long long)3 << 62)

__global__ void GPU_PrefixScan_Inclusive(int size, unsigned int* data, volatile unsigned long long* agg_inc, int* cnt)
{
	__shared__ int block_id;
	__shared__ unsigned int exclusive;
	__shared__ unsigned int temp[32];

	int thread_id = threadIdx.y * blockDim.x + threadIdx.x;
	if (thread_id == 0)
	{
		block_id = atomicAdd(cnt, 1);
		agg_inc[block_id] = 0;
		exclusive = 0;
	}
	__syncthreads();

	//block-wide scan
	unsigned int val1;
	if (block_id * 1024 + thread_id < size)
		val1 = data[block_id * 1024 + thread_id];
	else
		val1 = 0;
	for (int i = 1; i < 32; i <<= 1)
	{
		int val2 = __shfl_up_sync(0xFFFFFFFF, val1, i);
		if (threadIdx.x >= i)
		{
			val1 += val2;
		}
	}
	if (threadIdx.x == 31)
	{
		temp[threadIdx.y] = val1;
	}
	__syncthreads();

	if (threadIdx.y == 0)
	{
		int val3 = temp[threadIdx.x];
		for (int i = 1; i < 32; i <<= 1)
		{
			int val4 = __shfl_up_sync(0xFFFFFFFF, val3, i);
			if (threadIdx.x >= i)
			{
				val3 += val4;
			}
		}
		temp[threadIdx.x] = val3;
		if (threadIdx.x == 31)
		{
			if (block_id == 0)
			{
				agg_inc[block_id] = (unsigned long long)val3 | PREFIX_P;
			}
			else
			{
				agg_inc[block_id] = (unsigned long long)val3 | PREFIX_A;
			}
		}
	}

	if (threadIdx.y == 0 && block_id != 0)
	{
		int bidx;
		unsigned long long agg_inc_val = 0;
		int step = 0;
		int is_p = 0;
		unsigned int agg = 0;
		unsigned int val;
		int is_p_flag;
		int i = 0;

		while (1)
		{
			bidx = block_id - 1 - thread_id - step * 32;

			if (bidx >= 0)
			{
				do
				{
					agg_inc_val = agg_inc[bidx];
				} while ((agg_inc_val & PREFIX_FLAG) == PREFIX_X);

				val = (agg_inc_val << 2) >> 2;
				is_p = (agg_inc_val & PREFIX_FLAG) == PREFIX_P;
			}
			else
			{
				val = 0;
				is_p = 0;
			}

			is_p_flag = __ballot_sync(0xFFFFFFFF, is_p);

			if (is_p_flag == 0) //all A
			{
				agg += val;
			}
			else  //have P
			{
				int p_idx;
				for (i = 0; i < 32; i++)
				{
					if ((is_p_flag & (1 << i)) != 0)
					{
						p_idx = i;
						break;
					}
				}
				agg += val * (threadIdx.x <= p_idx);
				break;
			}
			step++;
		}


		//warp-wide reduction
		agg += __shfl_down_sync(0xFFFFFFFF, agg, 16);
		agg += __shfl_down_sync(0xFFFFFFFF, agg, 8);
		agg += __shfl_down_sync(0xFFFFFFFF, agg, 4);
		agg += __shfl_down_sync(0xFFFFFFFF, agg, 2);
		agg += __shfl_down_sync(0xFFFFFFFF, agg, 1);

		if (threadIdx.x == 0)
		{
			exclusive = agg;
			agg_inc[block_id] = (agg_inc[block_id] + exclusive) | PREFIX_P;
		}
	}
	__syncthreads();


	int val5 = threadIdx.y > 0 ? temp[threadIdx.y - 1] : 0;
	if (block_id * 1024 + thread_id < size)
		data[block_id * 1024 + thread_id] = val1 + val5 + exclusive;
}

void PrefixInclusive(int len, unsigned int* arr)
{
	int prefix_scan_grid_size = (len + 1023) / 1024;
	unsigned long long* gpu_agg_inc;
	int* gpu_prefix_cnt;
	cudaMalloc((void**)&gpu_agg_inc, prefix_scan_grid_size * sizeof(unsigned long long));
	cudaMemset(gpu_agg_inc, 0, prefix_scan_grid_size * sizeof(unsigned long long));
	cudaMalloc((void**)&gpu_prefix_cnt, 1 * sizeof(int));
	cudaMemset(gpu_prefix_cnt, 0, 1 * sizeof(int));

	dim3 kernel_block_size32(32, 32);
	GPU_PrefixScan_Inclusive << <prefix_scan_grid_size, kernel_block_size32 >> > (len, arr, gpu_agg_inc, gpu_prefix_cnt);

	cudaFree(gpu_agg_inc);
	cudaFree(gpu_prefix_cnt);
}