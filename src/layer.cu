/*
	[1] http://www.easyrgb.com/en/math.php#text2
	[2] SLIC Superpixels Compared to State-of-the-art Superpixel Methods
	[3] https://github.com/carlren/gSLICr
	[4] https://openaccess.thecvf.com/content_cvpr_2013/papers/Yan_Hierarchical_Saliency_Detection_2013_CVPR_paper.pdf
*/

#include "layer.h"
#include "tool.h"
#include <iostream>
#include "cuda_runtime.h"
#include "device_launch_parameters.h"
//#include "cuda_tool.h"

struct ClusterCenter
{
	int cnt;
	int x;
	int y;
	float L;
	float a;
	float b;
};

inline __device__ void GPU_SumReduction(unsigned char block_height, int* arr)
{
	if (threadIdx.y == 0)
	{
		int val = 0;
		for (unsigned i = 0; i < block_height; i++)
		{
			val += arr[i * 32 + threadIdx.x];
		}
		val += __shfl_down_sync(0xFFFFFFFF, val, 16);
		val += __shfl_down_sync(0xFFFFFFFF, val, 8);
		val += __shfl_down_sync(0xFFFFFFFF, val, 4);
		val += __shfl_down_sync(0xFFFFFFFF, val, 2);
		val += __shfl_down_sync(0xFFFFFFFF, val, 1);
		if (threadIdx.x == 0)
		{
			arr[0] = val;
		}
	}
}

inline __device__ void GPU_SumReduction(unsigned char block_height, float* arr)
{
	if (threadIdx.y == 0)
	{
		float val = 0;
		for (unsigned i = 0; i < block_height; i++)
		{
			val += arr[i * 32 + threadIdx.x];
		}
		val += __shfl_down_sync(0xFFFFFFFF, val, 16);
		val += __shfl_down_sync(0xFFFFFFFF, val, 8);
		val += __shfl_down_sync(0xFFFFFFFF, val, 4);
		val += __shfl_down_sync(0xFFFFFFFF, val, 2);
		val += __shfl_down_sync(0xFFFFFFFF, val, 1);
		if (threadIdx.x == 0)
		{
			arr[0] = val;
		}
	}
}

__global__ void GPU_BGR2Lab(int width, int height, BGRu8* src, Lab* dst);

__global__ void GPU_Lab2BGR(int width, int height, Lab* src, BGRu8* dst);

__global__ void GPU_InitClusterCenters(int width, int height, Lab* src, int S, int cluster_num_width, int cluster_num_height, ClusterCenter* cluster_centers);

__global__ void GPU_UpdatePixelTag(int width, int height, Lab* src, int S, int cluster_num_width, int cluster_num_height, ClusterCenter* cluster_centers, int* tags, int SLIC_M);

__global__ void GPU_GetClusterSum(
	int width, 
	int height, 
	Lab* src, 
	int S, 
	int cluster_num_width, 
	int cluster_num_height, 
	int block_num_per_window_sqrt, 
	ClusterCenter* cluster_centers, 
	int* tags,
	ClusterCenter* cluster_partial_sum
);

__global__ void GPU_UpdateClusterCenter(int block_num_per_window, ClusterCenter* cluster_partial_sum, ClusterCenter* cluster_centers_dst);

__device__ float GPU_Get5dDistance(Lab* lab1, int x1, int y1, Lab* lab2, int x2, int y2, int S, int SLIC_M);

__global__ void GPU_RecreateImageByTag(int width, int height, ClusterCenter* cluster_centers, int* tags, BGRu8* dst);

__device__ void GPU_Lab2BGR_pixel(Lab* lab, BGRu8* bgr);

__global__ void GPU_ConserveContinuity(int width, int height, int* tags);

__global__ void GPU_SaliencyPre(int width, int height, int* tags, int* pixel_number_each_cluster, float* cdist_exp_sum, float SALLIENCY_LAMBDA);

__global__ void GPU_Saliency(int width, int height, int cluster_num, float* s_max, ClusterCenter* cluster_centers, int* pixel_number_each_cluster, float* cdist_exp_sum, float* saliency, float SALLIENCY_SIGMA2);

__global__ void GPU_SaliencyReconstruct(int width, int height, float* s_max, int* tags, float* saliency, float* saliency_res);

__host__ __device__ void Lab2BGR_pixel(Lab* lab, BGRu8* bgr);

__global__ void GPU_AbstractionSaliencyFirst(int width, int height, float** saliency);

void CPU_Lab2BGR_pixel(Lab* lab, BGRu8* bgr);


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
    float SALLIENCY_SIGMA2)
{
	//std::cout << "AbstractionSaliency(GPU)" << std::endl;

	BGRu8* gpu_src = src;
	BGRu8* gpu_dst = abst;
	Lab* gpu_lab_src;
	int* gpu_tags;

	cudaMalloc((void**)&gpu_lab_src, height * width * sizeof(Lab));
	cudaMalloc((void**)&gpu_tags, height * width * sizeof(int));

	dim3 block_size(32, 32);
	dim3 grid_size(width / 32, height / 32);

	// init cluster centers
	int S = sqrt(width * height / SLIC_N);
	S = floor(S / 2) * 2 + 1;
	int cluster_num_width = (width + S / 2 - 1) / S;
	int cluster_num_height = (height + S / 2 - 1) / S;
	int cluster_num = cluster_num_width * cluster_num_height;
	//printf("S:%d, width_num:%d, height_num:%d, cluster_num:%d\n", S, cluster_num_width, cluster_num_height, cluster_num);

	ClusterCenter* gpu_cluster_centers;
	cudaMalloc((void**)&gpu_cluster_centers, cluster_num * sizeof(ClusterCenter));

	int thread_per_block;
	int block_per_grid;
	if (cluster_num <= 1024)
	{
		thread_per_block = cluster_num;
		block_per_grid = 1;
	}
	else
	{
		thread_per_block = 1024;
		block_per_grid = (cluster_num + 1023 / 1024);
	}
	dim3 thread_per_block_img(32, 32);
	dim3 block_per_grid_img(width / 32, height / 32);

	dim3 thread_per_block_window(32, 32);
	int block_num_per_window_sqrt = ceil(S * 3.0f / 32);
	int block_num_per_window = powf(block_num_per_window_sqrt, 2);
	dim3 block_num_per_grid_window(cluster_num_width, cluster_num_height, block_num_per_window);  // sw * sh * bww
	//std::cout << "block_num_per_window_sqrt : " << block_num_per_window_sqrt << std::endl;


	dim3 block_per_grid_update(cluster_num_width, cluster_num_height);

	ClusterCenter* gpu_sum_clusters;
	cudaMalloc((void**)&gpu_sum_clusters, cluster_num_height * cluster_num_width * block_num_per_window * sizeof(ClusterCenter));

	int* gpu_pixel_number_each_cluster;
	float* gpu_cdist_exp_sum;
	float* gpu_saliency;
	float* s_max;
	cudaMalloc((void**)&gpu_pixel_number_each_cluster, cluster_num * sizeof(int));
	cudaMalloc((void**)&gpu_cdist_exp_sum, cluster_num * sizeof(float));
	cudaMalloc((void**)&gpu_saliency, cluster_num * sizeof(float));
	cudaMalloc((void**)&s_max, 1 * sizeof(float));
	cudaMemset(gpu_pixel_number_each_cluster, 0, cluster_num * sizeof(int));
	cudaMemset(gpu_cdist_exp_sum, 0, cluster_num * sizeof(int));
	cudaMemset(s_max, 0, 1 * sizeof(float));

	GPU_BGR2Lab << <grid_size, block_size >> > (width, height, gpu_src, gpu_lab_src);
	
	GPU_InitClusterCenters << <block_per_grid, thread_per_block >> > (width, height, gpu_lab_src, S, cluster_num_width, cluster_num_height, gpu_cluster_centers);

	for (int iter = 0; iter < SLIC_ITER_NUM; iter++)
	{			
		GPU_UpdatePixelTag << <block_per_grid_img, thread_per_block_img >> > (width, height, gpu_lab_src, S, cluster_num_width, cluster_num_height, gpu_cluster_centers, gpu_tags, SLIC_M);

		GPU_GetClusterSum << <block_num_per_grid_window, thread_per_block_window >> > (
			width,
			height, 
			gpu_lab_src,
			S,
			cluster_num_width, 
			cluster_num_height,
			block_num_per_window_sqrt,
			gpu_cluster_centers, 
			gpu_tags, 
			gpu_sum_clusters
		);

		GPU_UpdateClusterCenter << < block_per_grid_update, 1 >> > (block_num_per_window, gpu_sum_clusters, gpu_cluster_centers);
	}

	GPU_RecreateImageByTag << <block_per_grid_img, thread_per_block_img >> > (width, height, gpu_cluster_centers, gpu_tags, gpu_dst);
	cudaDeviceSynchronize();

	//std::cout << "saliency detection start" << std::endl;

	int saliency_th_num = MIN((int)(cluster_num / 32 + 1) * 32, 1024);
	//printf("saliency_th_num = %d\n", saliency_th_num);

	GPU_SaliencyPre << <block_per_grid_img, thread_per_block_img >> > (width, height, gpu_tags, gpu_pixel_number_each_cluster, gpu_cdist_exp_sum, SALLIENCY_LAMBDA);

	GPU_Saliency <<< cluster_num, saliency_th_num >>> (width, height, cluster_num, s_max, gpu_cluster_centers, gpu_pixel_number_each_cluster, gpu_cdist_exp_sum, gpu_saliency, SALLIENCY_SIGMA2);

	GPU_SaliencyReconstruct << <block_per_grid_img, thread_per_block_img >> > (width, height, s_max, gpu_tags, gpu_saliency, saliency_res);
	
	
	//std::cout << "saliency detection over" << std::endl;


	cudaFree(gpu_lab_src);
	cudaFree(gpu_tags);
	cudaFree(gpu_sum_clusters);
	cudaFree(gpu_pixel_number_each_cluster);
	cudaFree(gpu_cdist_exp_sum);
	cudaFree(s_max);
}

__global__ void GPU_SaliencyPre(int width, int height, int* tags, int* pixel_number_each_cluster, float* cdist_exp_sum, float SALLIENCY_LAMBDA)
{
	int i = blockIdx.x * blockDim.x + threadIdx.x;
	int j = blockIdx.y * blockDim.y + threadIdx.y;
	int tag = tags[j * width + i];
	atomicAdd(&pixel_number_each_cluster[tag], 1);
	atomicAdd(&cdist_exp_sum[tag], expf(-SALLIENCY_LAMBDA * (powf((j - height / 2) / ((float)height), 2) + powf((i - width / 2) / ((float)width), 2))));
}


__global__ void GPU_Saliency(int width, int height, int cluster_num, float* s_max, ClusterCenter* cluster_centers, int* pixel_number_each_cluster, float* cdist_exp_sum, float* saliency, float SALLIENCY_SIGMA2)
{
	int this_idx = blockIdx.y * gridDim.x + blockIdx.x;
	int thread_idx = threadIdx.y * blockDim.x + threadIdx.x;
	int thread_num = (int)blockDim.x;

	__shared__ float cache[1024];

	cache[thread_idx] = 0.0f;

	ClusterCenter* this_cluster = cluster_centers + this_idx;
	Lab this_lab = {this_cluster->L, this_cluster->a, this_cluster->b};
	BGRu8 this_bgr;
	Lab2BGR_pixel(&this_lab, &this_bgr);
	int wi = pixel_number_each_cluster[this_idx];
	float Ci = 0;

	for(int j = 0; j < cluster_num; j += thread_num)
	{
		int that_idx = thread_idx + j;
		if(that_idx <= cluster_num - 1 && this_idx != that_idx)
		{
			ClusterCenter* that_cluster = cluster_centers + that_idx;
			Lab that_lab = {that_cluster->L, that_cluster->a, that_cluster->b};
			BGRu8 that_bgr;
			Lab2BGR_pixel(&that_lab, &that_bgr);
			int wj = pixel_number_each_cluster[that_idx];

			float dist2 = powf((that_cluster->x - this_cluster->x) / ((float)width),  2)
						+ powf((that_cluster->y - this_cluster->y) / ((float)height), 2);
			float fai = expf(-dist2 / SALLIENCY_SIGMA2);
			float contrast = sqrtf(powf(that_bgr.r / 255.0 - this_bgr.r / 255.0, 2) +
								   powf(that_bgr.g / 255.0 - this_bgr.g / 255.0, 2) +
								   powf(that_bgr.b / 255.0 - this_bgr.b / 255.0, 2));
			cache[thread_idx] = wj * fai * contrast;
		}
		else
		{
			cache[thread_idx] = 0.0f;
		}
		__syncthreads();
		if (thread_idx / 32 == 0)
		{
			float val = 0;
			for (int i = 0; i < thread_num / 32; i++)
			{
				val += cache[i * 32 + threadIdx.x % 32];
			}
			val += __shfl_down_sync(0xFFFFFFFF, val, 16);
			val += __shfl_down_sync(0xFFFFFFFF, val, 8);
			val += __shfl_down_sync(0xFFFFFFFF, val, 4);
			val += __shfl_down_sync(0xFFFFFFFF, val, 2);
			val += __shfl_down_sync(0xFFFFFFFF, val, 1);
			if (thread_idx == 0)
			{
				Ci += val;
			}
		}
		__syncthreads();
	}

	if(thread_idx == 0)
	{
		float Hi = 1.0f / wi * cdist_exp_sum[this_idx];
		saliency[this_idx] = Ci * Hi;
		
		atomicMax(s_max, saliency[this_idx]);
	}
}

__global__ void GPU_SaliencyReconstruct(int width, int height, float* s_max, int* tags, float* saliency, float* saliency_res)
{
	int i = blockIdx.x * blockDim.x + threadIdx.x;
	int j = blockIdx.y * blockDim.y + threadIdx.y;
	int tag = tags[j * width + i];

	saliency_res[j * width + i] = saliency[tag] / *s_max;
}

__global__ void GPU_UpdatePixelTag(int width, int height, Lab* src, int S, int cluster_num_width, int cluster_num_height, ClusterCenter* cluster_centers, int* tags, int SLIC_M)
{
	int x = blockIdx.x * blockDim.x + threadIdx.x;
	int y = blockIdx.y * blockDim.y + threadIdx.y;
	Lab* this_lab = src + y * width + x;

	int base_c_idx_x = MIN(x / S, cluster_num_width - 1);
	int base_c_idx_y = MIN(y / S, cluster_num_height - 1);

	float dist_min = powf(2, 31) - 1;
	int nearest_c_tag = -1;

	for (int c_idx_y = base_c_idx_y - 1; c_idx_y <= base_c_idx_y + 1; c_idx_y++)
	{
		for (int c_idx_x = base_c_idx_x - 1; c_idx_x <= base_c_idx_x + 1; c_idx_x++)
		{
			if (c_idx_y < 0 || c_idx_y > cluster_num_height - 1 || c_idx_x < 0 || c_idx_x > cluster_num_width - 1)
				continue;

			ClusterCenter* c = cluster_centers + c_idx_y * cluster_num_width + c_idx_x;

			Lab c_lab = { c->L, c->a, c->b };

			float dist = GPU_Get5dDistance(this_lab, x, y, &c_lab, c->x, c->y, S, SLIC_M);

			if (dist < dist_min)
			{
				dist_min = dist;
				nearest_c_tag = c_idx_y * cluster_num_width + c_idx_x;
			}
		}
	}

	tags[y * width + x] = nearest_c_tag;
}

__global__ void GPU_ConserveContinuity(int width, int height, int* tags)  //have bug
{
	int this_x = blockIdx.x * blockDim.x + threadIdx.x;
	int this_y = blockIdx.y * blockDim.y + threadIdx.y;

	int window_size = 2;

	int count = 0;
	int new_tag = tags[this_y * width + this_x];
	for (int y = this_y - window_size; y <= this_y + window_size; y++)
	{
		for (int x = this_x - window_size; x <= this_x + window_size; x++)
		{
			if (x < 0 || x > width - 1 || y <0 || y>height - 1)
				continue;

			if (tags[this_y * width + this_x] != tags[y * width + x])
			{
				count++;
				new_tag = tags[y * width + x];
			}
		}
	}

	if (count > 15)
	{
		tags[this_y * width + this_x] = new_tag;  // bug, write after write
	}
}

__global__ void GPU_UpdateClusterCenter(int block_num_per_window, ClusterCenter* cluster_partial_sum, ClusterCenter* cluster_centers_dst)
{
	int this_cluster_id = blockIdx.y * gridDim.x + blockIdx.x;
	ClusterCenter* cluster_partial_sum_entry = cluster_partial_sum + this_cluster_id * block_num_per_window;

	int count = 0;
	float L = 0.0f;
	float a = 0.0f;
	float b = 0.0f;
	float x = 0.0f;
	float y = 0.0f;
	for (int i = 0; i < block_num_per_window; i++)
	{
		ClusterCenter* cluster_partial_sum_element = cluster_partial_sum_entry + i;

		count += cluster_partial_sum_element->cnt;
		L += cluster_partial_sum_element->L;
		a += cluster_partial_sum_element->a;
		b += cluster_partial_sum_element->b;
		x += cluster_partial_sum_element->x;
		y += cluster_partial_sum_element->y;
	}
	L /= count;
	a /= count;
	b /= count;
	x /= count;
	y /= count;

	//printf("[%d] %.2f,%.2f,%.2f    %.2f, %.2f\n", this_cluster_id, L, a, b, x, y);
	ClusterCenter* cluster_centers_dst_element = cluster_centers_dst + this_cluster_id;

	//printf("%d -> %.2f\n", cluster_centers_dst_element->x, x);

	cluster_centers_dst_element->L = L;
	cluster_centers_dst_element->a = a;
	cluster_centers_dst_element->b = b;
	cluster_centers_dst_element->x = (int)x;
	cluster_centers_dst_element->y = (int)y;
	cluster_centers_dst_element->cnt = count;
}

/*
	desp : get cluster sum of every pixel associated to a certain cluster
	warning : the sum is partial(sum of every block in a search window), needs to be sumed further
*/
__global__ void GPU_GetClusterSum(
	int width,
	int height,
	Lab* src,
	int S,
	int cluster_num_width,
	int cluster_num_height,
	int block_num_per_window_sqrt,
	ClusterCenter* cluster_centers,
	int* tags,
	ClusterCenter* cluster_partial_sum
)
{
	__shared__ int count[32 * 32];
	__shared__ float L[32 * 32];
	__shared__ float a[32 * 32];
	__shared__ float b[32 * 32];
	__shared__ float x[32 * 32];
	__shared__ float y[32 * 32];

	int idx_in_block = threadIdx.y * 32 + threadIdx.x;

	count[idx_in_block] = 0;
	L[idx_in_block] = 0.0f;
	a[idx_in_block] = 0.0f;
	b[idx_in_block] = 0.0f;
	x[idx_in_block] = 0.0f;
	y[idx_in_block] = 0.0f;
	__syncthreads();

	int this_cluster_id = blockIdx.y * gridDim.x + blockIdx.x;

	int block_idx_x_within_window = blockIdx.z % block_num_per_window_sqrt;
	int block_idx_y_within_window = blockIdx.z / block_num_per_window_sqrt;

	int idx_x_within_window = block_idx_x_within_window * 32 + threadIdx.x;
	int idx_y_within_window = block_idx_y_within_window * 32 + threadIdx.y;

	if (idx_x_within_window < 3 * block_num_per_window_sqrt * 32 && idx_y_within_window < 3 * block_num_per_window_sqrt * 32)
	{
		int x_window_start = blockIdx.x * S - S;
		int y_window_start = blockIdx.y * S - S;

		int x_img = x_window_start + idx_x_within_window;
		int y_img = y_window_start + idx_y_within_window;

		if (x_img >= 0 && x_img <= width - 1 && y_img >= 0 && y_img <= height - 1)
		{
			if (tags[y_img * width + x_img] == this_cluster_id)
			{
				Lab* lab = src + y_img * width + x_img;

				count[idx_in_block] = 1;
				L[idx_in_block] = lab->L;
				a[idx_in_block] = lab->a;
				b[idx_in_block] = lab->b;
				x[idx_in_block] = x_img;
				y[idx_in_block] = y_img;
			}
		}
	}
	__syncthreads();

	GPU_SumReduction(32, count);
	__syncthreads();
	GPU_SumReduction(32, L);
	__syncthreads();
	GPU_SumReduction(32, a);
	__syncthreads();
	GPU_SumReduction(32, b);
	__syncthreads();
	GPU_SumReduction(32, x);
	__syncthreads();
	GPU_SumReduction(32, y);
	__syncthreads();

	/*if (this_cluster_id == 0 && threadIdx.x == 0 && threadIdx.y == 0)
	{
		printf("[%d] %d   %.2f,%2.f,%.2f  %.2f,%.2f\n", blockIdx.z, count[0], L[0], a[0], b[0], x[0], y[0]);
	}*/

	if (idx_in_block == 0)
	{
		ClusterCenter* sum_cluster_entry = cluster_partial_sum + this_cluster_id * gridDim.z + blockIdx.z;
		
		sum_cluster_entry->cnt = count[0];
		sum_cluster_entry->L = L[0];
		sum_cluster_entry->a = a[0];
		sum_cluster_entry->b = b[0];
		sum_cluster_entry->x = x[0];
		sum_cluster_entry->y = y[0];
	}
	__syncthreads();
}

__global__ void GPU_RecreateImageByTag(int width, int height, ClusterCenter* cluster_centers, int* tags, BGRu8* dst)
{
	int x = blockIdx.x * blockDim.x + threadIdx.x;
	int y = blockIdx.y * blockDim.y + threadIdx.y;

	int tag = tags[y * width + x];

	ClusterCenter* cluster = cluster_centers + tag;

	Lab lab = { cluster->L, cluster->a,cluster->b };

	GPU_Lab2BGR_pixel(&lab, &dst[y * width + x]);
}

__global__ void GPU_InitClusterCenters(int width, int height, Lab* src, int S, int cluster_num_width, int cluster_num_height, ClusterCenter* cluster_centers)
{
	int block_idx = blockIdx.y * gridDim.x + blockIdx.x;
	int thread_idx = threadIdx.y * blockDim.x + threadIdx.x;
	int cluster_center_idx = block_idx * 1024 + thread_idx;

	if (cluster_center_idx > cluster_num_width * cluster_num_height - 1)
		return;

	int cidx_x = cluster_center_idx % cluster_num_width;
	int cidx_y = cluster_center_idx / cluster_num_width;

	ClusterCenter* center = cluster_centers + cluster_center_idx;

	int c_x_now = (int)(S / 2) + cidx_x * S;
	int c_y_now = (int)(S / 2) + cidx_y * S;
	Lab* c_lab_now = src + c_y_now * width + c_x_now;

	float min_gradient = powf(2, 31) - 1;
	int x_new = c_x_now;
	int y_new = c_y_now;
	for (int bias_y = -1; bias_y <= 1; bias_y++)
	{
		for (int bias_x = -1; bias_x <= 1; bias_x++)
		{
			if (bias_y == 0 && bias_x == 0)
				continue;

			int xb = c_x_now + bias_x;
			int yb = c_y_now + bias_y;

			if (xb < 0 || xb > width - 1 || yb < 0 || yb > height - 1)
				continue;

			Lab* b_lab_now = src + yb * width + xb;

			float gradient = sqrt(powf(c_lab_now->L - b_lab_now->L, 2) + powf(c_lab_now->a - b_lab_now->a, 2) + powf(c_lab_now->b - b_lab_now->b, 2));

			if(gradient < min_gradient)
			{
				min_gradient = gradient;
				x_new = xb;
				y_new = yb;
			}
		}
	}

	center->x = x_new;
	center->y = y_new;
	Lab* lab_new = src + y_new * width + x_new;
	center->L = lab_new->L;
	center->a = lab_new->a;
	center->b = lab_new->b;
}

__device__ float GPU_Get5dDistance(Lab* lab1, int x1, int y1, Lab* lab2, int x2, int y2, int S, int SLIC_M)
{
	float d_c = sqrt(powf(lab1->L - lab2->L, 2) + powf(lab1->a - lab2->a, 2) + powf(lab1->b - lab2->b, 2)) / SLIC_M;
	float d_s = sqrt(powf(x1 - x2, 2) + powf(y1 - y2, 2)) / (float)S;

	return sqrt(d_c * d_c + d_s * d_s);
}

__global__ void GPU_BGR2Lab(int width, int height, BGRu8* src, Lab* dst)
{
	int img_idx_x = blockIdx.x * blockDim.x + threadIdx.x;
	int img_idx_y = blockIdx.y * blockDim.y + threadIdx.y;

	BGRu8* bgr = &src[img_idx_y * width + img_idx_x];
	Lab* lab = &dst[img_idx_y * width + img_idx_x];

	float val_R = bgr->r / 255.0f;
	float val_G = bgr->g / 255.0f;
	float val_B = bgr->b / 255.0f;

	//D65, 2-degree
	if (val_R > 0.04045)
		val_R = powf(((val_R + 0.055f) / 1.055f), 2.4f);
	else
		val_R = val_R / 12.92f;
	if (val_G > 0.04045)
		val_G = powf(((val_G + 0.055f) / 1.055f), 2.4f);
	else
		val_G = val_G / 12.92f;
	if (val_B > 0.04045)
		val_B = powf(((val_B + 0.055f) / 1.055f), 2.4f);
	else
		val_B = val_B / 12.92f;

	val_R = val_R * 100.0f;
	val_G = val_G * 100.0f;
	val_B = val_B * 100.0f;

	float X = val_R * 0.4124f + val_G * 0.3576f + val_B * 0.1805f;
	float Y = val_R * 0.2126f + val_G * 0.7152f + val_B * 0.0722f;
	float Z = val_R * 0.0193f + val_G * 0.1192f + val_B * 0.9505f;

	//D65, 2-degree
	float val_X = X / 95.047f;
	float val_Y = Y / 100.0f;
	float val_Z = Z / 108.883f;

	if (val_X > 0.008856)
		val_X = powf(val_X, 1.0f / 3);
	else
		val_X = (7.787f * val_X) + (16.0f / 116);
	if (val_Y > 0.008856)
		val_Y = powf(val_Y, 1.0f / 3);
	else
		val_Y = (7.787f * val_Y) + (16.0f / 116);
	if (val_Z > 0.008856)
		val_Z = powf(val_Z, 1.0f / 3);
	else
		val_Z = (7.787f * val_Z) + (16.0f / 116);

	lab->L = (116 * val_Y) - 16.0f;
	lab->a = 500.0f * (val_X - val_Y);
	lab->b = 200.0f * (val_Y - val_Z);
}

__global__ void GPU_Lab2BGR(int width, int height, Lab* src, BGRu8* dst)
{
	int img_idx_x = blockIdx.x * blockDim.x + threadIdx.x;
	int img_idx_y = blockIdx.y * blockDim.y + threadIdx.y;

	Lab* lab = &src[img_idx_y * width + img_idx_x];
	BGRu8* bgr = &dst[img_idx_y * width + img_idx_x];

	GPU_Lab2BGR_pixel(lab, bgr);
}

__device__ void GPU_Lab2BGR_pixel(Lab* lab, BGRu8* bgr)
{
	float val_Y = (lab->L + 16.0f) / 116.0f;
	float val_X = lab->a / 500.0f + val_Y;
	float val_Z = val_Y - lab->b / 200.0f;

	if (powf(val_Y, 3) > 0.008856f)
		val_Y = powf(val_Y, 3);
	else
		val_Y = (val_Y - 16.0f / 116) / 7.787f;
	if (powf(val_X, 3) > 0.008856f)
		val_X = powf(val_X, 3);
	else
		val_X = (val_X - 16.0f / 116) / 7.787f;
	if (powf(val_Z, 3) > 0.008856f)
		val_Z = powf(val_Z, 3);
	else
		val_Z = (val_Z - 16.0f / 116) / 7.787f;

	//D65, 2-degree
	float X = val_X * 95.047f;
	float Y = val_Y * 100.0f;
	float Z = val_Z * 108.883f;


	//D65, 2-degree
	val_X = X / 100.0f;
	val_Y = Y / 100.0f;
	val_Z = Z / 100.0f;

	float val_R = val_X * 3.2406 + val_Y * -1.5372 + val_Z * -0.4986f;
	float val_G = val_X * -0.9689 + val_Y * 1.8758 + val_Z * 0.0415f;
	float val_B = val_X * 0.0557 + val_Y * -0.2040 + val_Z * 1.0570f;

	if (val_R > 0.0031308)
		val_R = 1.055f * (powf(val_R, (1.0f / 2.4))) - 0.055f;
	else
		val_R = 12.92f * val_R;
	if (val_G > 0.0031308)
		val_G = 1.055f * (powf(val_G, (1.0f / 2.4))) - 0.055f;
	else
		val_G = 12.92f * val_G;
	if (val_B > 0.0031308)
		val_B = 1.055f * (powf(val_B, (1.0f / 2.4))) - 0.055f;
	else
		val_B = 12.92f * val_B;

	bgr->r = CLAMP(val_R * 255.0f, 0, 255);
	bgr->g = CLAMP(val_G * 255.0f, 0, 255);
	bgr->b = CLAMP(val_B * 255.0f, 0, 255);
}


void CPU_Lab2BGR_pixel(Lab* lab, BGRu8* bgr)
{
	float val_Y = (lab->L + 16.0f) / 116.0f;
	float val_X = lab->a / 500.0f + val_Y;
	float val_Z = val_Y - lab->b / 200.0f;

	if (powf(val_Y, 3) > 0.008856f)
		val_Y = powf(val_Y, 3);
	else
		val_Y = (val_Y - 16.0f / 116) / 7.787f;
	if (powf(val_X, 3) > 0.008856f)
		val_X = powf(val_X, 3);
	else
		val_X = (val_X - 16.0f / 116) / 7.787f;
	if (powf(val_Z, 3) > 0.008856f)
		val_Z = powf(val_Z, 3);
	else
		val_Z = (val_Z - 16.0f / 116) / 7.787f;

	//D65, 2-degree
	float X = val_X * 95.047f;
	float Y = val_Y * 100.0f;
	float Z = val_Z * 108.883f;


	//D65, 2-degree
	val_X = X / 100.0f;
	val_Y = Y / 100.0f;
	val_Z = Z / 100.0f;

	float val_R = val_X * 3.2406 + val_Y * -1.5372 + val_Z * -0.4986f;
	float val_G = val_X * -0.9689 + val_Y * 1.8758 + val_Z * 0.0415f;
	float val_B = val_X * 0.0557 + val_Y * -0.2040 + val_Z * 1.0570f;

	if (val_R > 0.0031308)
		val_R = 1.055f * (powf(val_R, (1.0f / 2.4))) - 0.055f;
	else
		val_R = 12.92f * val_R;
	if (val_G > 0.0031308)
		val_G = 1.055f * (powf(val_G, (1.0f / 2.4))) - 0.055f;
	else
		val_G = 12.92f * val_G;
	if (val_B > 0.0031308)
		val_B = 1.055f * (powf(val_B, (1.0f / 2.4))) - 0.055f;
	else
		val_B = 12.92f * val_B;

	bgr->r = CLAMP(val_R * 255.0f, 0, 255);
	bgr->g = CLAMP(val_G * 255.0f, 0, 255);
	bgr->b = CLAMP(val_B * 255.0f, 0, 255);
}

__host__ __device__ void Lab2BGR_pixel(Lab* lab, BGRu8* bgr)
{
	float val_Y = (lab->L + 16.0f) / 116.0f;
	float val_X = lab->a / 500.0f + val_Y;
	float val_Z = val_Y - lab->b / 200.0f;

	if (powf(val_Y, 3) > 0.008856f)
		val_Y = powf(val_Y, 3);
	else
		val_Y = (val_Y - 16.0f / 116) / 7.787f;
	if (powf(val_X, 3) > 0.008856f)
		val_X = powf(val_X, 3);
	else
		val_X = (val_X - 16.0f / 116) / 7.787f;
	if (powf(val_Z, 3) > 0.008856f)
		val_Z = powf(val_Z, 3);
	else
		val_Z = (val_Z - 16.0f / 116) / 7.787f;

	//D65, 2-degree
	float X = val_X * 95.047f;
	float Y = val_Y * 100.0f;
	float Z = val_Z * 108.883f;


	//D65, 2-degree
	val_X = X / 100.0f;
	val_Y = Y / 100.0f;
	val_Z = Z / 100.0f;

	float val_R = val_X * 3.2406 + val_Y * -1.5372 + val_Z * -0.4986f;
	float val_G = val_X * -0.9689 + val_Y * 1.8758 + val_Z * 0.0415f;
	float val_B = val_X * 0.0557 + val_Y * -0.2040 + val_Z * 1.0570f;

	if (val_R > 0.0031308)
		val_R = 1.055f * (powf(val_R, (1.0f / 2.4))) - 0.055f;
	else
		val_R = 12.92f * val_R;
	if (val_G > 0.0031308)
		val_G = 1.055f * (powf(val_G, (1.0f / 2.4))) - 0.055f;
	else
		val_G = 12.92f * val_G;
	if (val_B > 0.0031308)
		val_B = 1.055f * (powf(val_B, (1.0f / 2.4))) - 0.055f;
	else
		val_B = 12.92f * val_B;

	bgr->r = CLAMP(val_R * 255.0f, 0, 255);
	bgr->g = CLAMP(val_G * 255.0f, 0, 255);
	bgr->b = CLAMP(val_B * 255.0f, 0, 255);
}



void AbstractionSaliencyFirst(
    int width,
    int height,
    float** saliency
)
{
	dim3 thread_per_block_img(32, 32);
	dim3 block_per_grid_img(width / 32, height / 32);

	GPU_AbstractionSaliencyFirst<<<block_per_grid_img, thread_per_block_img>>>(width, height, saliency);
}

__global__ void GPU_AbstractionSaliencyFirst(int width, int height, float** saliency)
{
	int x = blockIdx.x * blockDim.x + threadIdx.x;
	int y = blockIdx.y * blockDim.y + threadIdx.y;

	float s = 0.0f;
	for(int i = 1; i < LAYER_NUM; i++)
	{
		s += 1.0 / (LAYER_NUM - 1) * saliency[i][y * width + x];
	}
	s = 1.0f - s;
	if(s > 0.77)
	{
		*(*saliency + y * width + x) = (float)1.0;
	}
	else
	{
		*(*saliency + y * width + x) = 0;
	}
}