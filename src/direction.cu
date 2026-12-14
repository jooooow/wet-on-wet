#include "direction.h"
#include "cuda_runtime.h"
#include "device_launch_parameters.h"
#include "type.h"
#include "tool.h"
#include <iostream>
#include <opencv2/opencv.hpp>


#define ETF_KERNEL_SIZE 12
#define ETF_ETA 0.5f


__global__ void GPU_SobelNormDxDy(int width, int height, unsigned char* src, float* dx, float* dy, float* gradient_mag, float* mag_max);

__global__ void GPU_Normalize(int width, int height, float* data, float* max_val);

__global__ void GPU_ETF_smooth(int width, int height, float* dx, float* dy, float* dx_cur, float* dy_cur, float* mag, int kernel_size, float eta);

__global__ void GPU_DxDy2Direction(int width, int height, float* dx, float* dy, float* direction_field);


void CPU_SobelNorm(int width, int height, unsigned char* src, float* dx, float* dy, float* gradient_mag);

void CPU_ETF_smooth(int width, int height, float* dx, float* dy, float* dx_cur, float* dy_cur, float* mag, int kernel_size, float eta);

int trace_pixel(unsigned char* noise, float* dx, float* dy, double x, double y, int width, int height, int step);

void generate_lic(unsigned char* noise, unsigned char* output, float* dx, float* dy, int width, int height);

void GetVisualizedDirectionField(int width, int height, float* dx, float* dy, unsigned char* direction_field_img);

void DxDy2Direction(int width, int height, float* dx, float* dy, float* direction_field);



void DirectionFieldSmooth(int width, int height, unsigned char* src, float* direction_field, float* gradient_mag, int ETF_ITER_NUM, int is_use_gpu)
{
	if (!is_use_gpu)
	{
		//CPU version
		//std::cout << "DirectionFieldSmooth(CPU)" << std::endl;

		float* dx = new float[height * width];
		float* dy = new float[height * width];
		float* dx_temp = new float[height * width];
		float* dy_temp = new float[height * width];

		//use sobel to compute the inital direction field
		CPU_SobelNorm(width, height, src, dx, dy, gradient_mag);

		//edge tangent flow algorithm
		for (int i = 0; i < ETF_ITER_NUM; i++)
		{
			CPU_ETF_smooth(width, height, dx, dy, dx_temp, dy_temp, gradient_mag, ETF_KERNEL_SIZE, ETF_ETA);
		}

		DxDy2Direction(width, height, dx, dy, direction_field);

		delete[] dx;
		delete[] dy;
		delete[] dx_temp;
		delete[] dy_temp;
	}
	else
	{
		//GPU version
		//std::cout << "DirectionFieldSmooth(GPU)" << std::endl;

		unsigned char* gpu_src = src;
		float* gpu_gradient_mag = gradient_mag;
		float* gpu_direction_field = direction_field;
		float* gpu_dx;
		float* gpu_dy;
		float* gpu_dx_temp;
		float* gpu_dy_temp;
		float* gpu_mag_max;

		cudaMalloc((void**)&gpu_dx, height * width * sizeof(float));
		cudaMalloc((void**)&gpu_dy, height * width * sizeof(float));
		cudaMalloc((void**)&gpu_dx_temp, height * width * sizeof(float));
		cudaMalloc((void**)&gpu_dy_temp, height * width * sizeof(float));
		cudaMalloc((void**)&gpu_mag_max, 1 * sizeof(float));
		cudaMemset(gpu_mag_max, 0, 1 * sizeof(float));

		dim3 block_size(32, 32);
		dim3 grid_size(width / 32, height / 32);

		// sobel with only dx and dy normalized
		GPU_SobelNormDxDy << <grid_size, block_size >> > (width, height, gpu_src, gpu_dx, gpu_dy, gpu_gradient_mag, gpu_mag_max);

		// normalize mag
		GPU_Normalize << <grid_size, block_size >> > (width, height, gpu_gradient_mag, gpu_mag_max);

		// edge tangent flow smooth
		for (int iter = 0; iter < ETF_ITER_NUM; iter++)
		{
			cudaMemcpy(gpu_dx_temp, gpu_dx, height * width * sizeof(float), cudaMemcpyDeviceToDevice);
			cudaMemcpy(gpu_dy_temp, gpu_dy, height * width * sizeof(float), cudaMemcpyDeviceToDevice);
			GPU_ETF_smooth << <grid_size, block_size >> > (width, height, gpu_dx, gpu_dy, gpu_dx_temp, gpu_dy_temp, gpu_gradient_mag, ETF_KERNEL_SIZE, ETF_ETA);
		}
		//cudaDeviceSynchronize();

		// convert dxdy to direction field
		GPU_DxDy2Direction << <grid_size, block_size >> > (width, height, gpu_dx, gpu_dy, gpu_direction_field);
		//cudaDeviceSynchronize();

		cudaFree(gpu_dx);
		cudaFree(gpu_dy);
		cudaFree(gpu_dx_temp);
		cudaFree(gpu_dy_temp);
		cudaFree(gpu_mag_max);
	}
}


/********************************************* CPU code *****************************************************/

/*
	warning : this sobel function rotate the (dx,dy) by 90-degree to get the tangent
*/
void CPU_SobelNorm(int width, int height, unsigned char* src, float* dx, float* dy, float* gradient_mag)
{
	float max_mag = 0.0f;
	float default_dx = 1.0f;
	float default_dy = 0.0f;
	float suppress_threshold = 3.0f;

	for (int j = 0; j < height; j++)
	{
		for (int i = 0; i < width; i++)
		{
			int sx, sy;
			float smag;
			if (i == 0 || i == width - 1 || j == 0 || j == height - 1)
			{
				sx = 0;
				sy = 0;
				smag = 0;
			}
			else
			{
				sx = -src[(j - 1) * width + i - 1]
					- 2 * src[j * width + i - 1]
					- src[(j + 1) * width + i - 1]
					+ src[(j - 1) * width + i + 1]
					+ 2 * src[j * width + i + 1]
					+ src[(j + 1) * width + i + 1];

				sy = -src[(j - 1) * width + i - 1]
					- 2 * src[(j - 1) * width + i]
					- src[(j - 1) * width + i + 1]
					+ src[(j + 1) * width + i - 1]
					+ 2 * src[(j + 1) * width + i]
					+ src[(j + 1) * width + i + 1];

				smag = sqrt(sx * sx + sy * sy);
			}

			max_mag = MAX(max_mag, smag);

			if (smag <= suppress_threshold)
			{
				int norm = sqrt(default_dx * default_dx + default_dy * default_dy);
				dx[j * width + i] = default_dx / norm;
				dy[j * width + i] = default_dy / norm;
				gradient_mag[j * width + i] = 0.0f;
			}
			else
			{
				dx[j * width + i] = -sy / smag;
				dy[j * width + i] = sx / smag;
				gradient_mag[j * width + i] = smag;
			}
		}
	}
	std::cout << "max_mag cpu : "<<max_mag << std::endl;
	if (max_mag > 0.0f)
	{
		for (int j = 0; j < height; j++)
		{
			for (int i = 0; i < width; i++)
			{
				gradient_mag[j * width + i] /= max_mag;
			}
		}
	}
}

static int _ws(float xa, float xb, float ya, float yb, float r)
{
	float a = xa - ya;
	float b = xb - yb;
	if (a * a + b * b <= r * r)
		return 1;
	return 0;
}

static float _wm(float mx, float my, float eta)
{
	return 0.5f * (1.0f + tanh(eta * (my - mx)));
}

static float _wd(float xa, float xb, float ya, float yb)
{
	return abs(xa * ya + xb * yb);
	//return 1;
}

static int _theta(float xa, float xb, float ya, float yb)
{
	if (xa * ya + xb * yb > 0)
		return 1;
	return -1;
}

int trace_pixel(unsigned char* noise, float* dx, float* dy, double x, double y, int width, int height, int step)
{
	int ix, iy;
	int noise_color = 0;
	double next_x, next_y;

	while (step >= 0)
	{
		ix = int(x + 1 + width) % width;
		iy = int(y + 1 + height) % height;


		noise_color += noise[iy * width + ix];

		ix = (int(x + width)) % width;
		iy = (int(y + height)) % height;

		next_x = x + dx[iy * width + ix];
		next_y = y + dy[iy * width + ix];

		x = next_x;
		y = next_y;

		step--;
	}

	return noise_color;
}

void generate_lic(unsigned char* noise, unsigned char* output, float* dx, float* dy, int width, int height)
{
	int y, x;
	int L = 20;

	for (x = 0; x < width; x++)
	{
		for (y = 0; y < height; y++)
		{
			int sum_val = trace_pixel(noise, dx, dy, x, y, width, height, L);

			output[y * width + x] = sum_val / L;
		}
	}
}

void GetVisualizedDirectionField(int width, int height, float* dx, float* dy, unsigned char* direction_field_img)
{
	unsigned char* noise = new unsigned char[height * width];

	for (int j = 0; j < height; j++)
	{
		for (int i = 0; i < width; i++)
		{
			noise[j * width + i] = rand() % 2 == 0 ? 255 : 0;
		}
	}
	generate_lic(noise, direction_field_img, dx, dy, width, height);

	delete[] noise;
}

void DxDy2Direction(int width, int height, float* dx, float* dy, float* direction_field)
{
	for (int j = 0; j < height; j ++)
	{
		for (int i = 0; i < width; i++)
		{
			direction_field[j * width + i] = DP(atan2f(dy[j * width + i], dx[j * width + i]), 1);
		}
	}
}

void ShowDiectionField(std::string name, int width, int height, float* dx, float* dy)
{
	unsigned char* direction_field_img = new unsigned char[width * height];
	GetVisualizedDirectionField(width, height, dx, dy, direction_field_img);
	cv::Mat direction_field_mat1 = cv::Mat(cv::Size(width, height), CV_8UC1, direction_field_img);
	IMSHOW(name, direction_field_mat1);
	delete[] direction_field_img;
}

cv::Mat GetDiectionFieldImg(int width, int height, float* direction_field)
{
	cv::Mat direction_field_img = cv::Mat::zeros(cv::Size(width, height), CV_8UC1);
	float* dx = new float[width * height];
	float* dy = new float[width * height];

	for (int j = 0; j < height; j++)
	{
		for (int i = 0; i < width; i++)
		{
			dx[j * width + i] = cos(direction_field[j * width + i]);
			dy[j * width + i] = sin(direction_field[j * width + i]);
		}
	}

	GetVisualizedDirectionField(width, height, dx, dy, direction_field_img.data);

	delete[] dx;
	delete[] dy;

	return direction_field_img;
}

/*
	edge tangent field
	[Coherent Line Drawing, Henry Kang, 2007]
*/
void CPU_ETF_smooth(int width, int height, float* dx, float* dy, float* dx_cur, float* dy_cur, float* mag, int kernel_size, float eta)
{
	memcpy(dx_cur, dx, height * width * sizeof(float));
	memcpy(dy_cur, dy, height * width * sizeof(float));

	for (int j = 0; j < height; j++)
	{
		for (int i = 0; i < width; i++)
		{
			float this_dx_cur = dx_cur[j * width + i];
			float this_dy_cur = dy_cur[j * width + i];
			float this_mag_cur = mag[j * width + i];

			float this_dx_sum = 0.0f;
			float this_dy_sum = 0.0f;

			for (int y = j - kernel_size; y <= j + kernel_size; y++)
			{
				for (int x = i - kernel_size; x <= i + kernel_size; x++)
				{
					if (x < 0 || x > width - 1 || y < 0 || y > height - 1)
						continue;

					float that_dx_cur = dx_cur[y * width + x];
					float that_dy_cur = dy_cur[y * width + x];
					float that_mag_cur = mag[y * width + x];

					float w1 = _theta(this_dx_cur, this_dy_cur, that_dx_cur, that_dy_cur);
					float w2 = _ws(x, y, i, j, kernel_size);
					float w3 = _wm(this_mag_cur, that_mag_cur, eta);
					float w4 = _wd(this_dx_cur, this_dy_cur, that_dx_cur, that_dy_cur);

					this_dx_sum += that_dx_cur * w1 * w2 * w3 * w4;
					this_dy_sum += that_dy_cur * w1 * w2 * w3 * w4;
				}
			}

			float this_len = sqrt(this_dx_sum * this_dx_sum + this_dy_sum * this_dy_sum);

			dx[j * width + i] = this_dx_sum / this_len;
			dy[j * width + i] = this_dy_sum / this_len;
		}
	}
}




/********************************************* GPU code *****************************************************/

/*
	warning : this sobel function rotate the (dx,dy) by 90-degree to get the tangent
*/
__global__ void GPU_SobelNormDxDy(int width, int height, unsigned char* src, float* dx, float* dy, float* gradient_mag, float* mag_max)
{
	int img_idx_x = blockIdx.x * blockDim.x + threadIdx.x;
	int img_idx_y = blockIdx.y * blockDim.y + threadIdx.y;


	if (img_idx_x == 0 || img_idx_x == width - 1 || img_idx_y == 0 || img_idx_y == height - 1)
	{
		dx[img_idx_y * width + img_idx_x] = 1.0f;
		dy[img_idx_y * width + img_idx_x] = 0.0f;
		gradient_mag[img_idx_y * width + img_idx_x] = 0.0f;
	}
	else
	{
		float sx, sy, smag;
		sx = -src[(img_idx_y - 1) * width + img_idx_x - 1]
			- 2 * src[img_idx_y * width + img_idx_x - 1]
			- src[(img_idx_y + 1) * width + img_idx_x - 1]
			+ src[(img_idx_y - 1) * width + img_idx_x + 1]
			+ 2 * src[img_idx_y * width + img_idx_x + 1]
			+ src[(img_idx_y + 1) * width + img_idx_x + 1];

		sy = -src[(img_idx_y - 1) * width + img_idx_x - 1]
			- 2 * src[(img_idx_y - 1) * width + img_idx_x]
			- src[(img_idx_y - 1) * width + img_idx_x + 1]
			+ src[(img_idx_y + 1) * width + img_idx_x - 1]
			+ 2 * src[(img_idx_y + 1) * width + img_idx_x]
			+ src[(img_idx_y + 1) * width + img_idx_x + 1];

		smag = sqrt(sx * sx + sy * sy);

		atomicMax(mag_max, smag);

		if (smag <= 3.0f)
		{
			dx[img_idx_y * width + img_idx_x] = 1.0f;
			dy[img_idx_y * width + img_idx_x] = 0.0f;
			gradient_mag[img_idx_y * width + img_idx_x] = 0.0f;
		}
		else
		{
			dx[img_idx_y * width + img_idx_x] = -sy / smag;
			dy[img_idx_y * width + img_idx_x] = sx / smag;
			gradient_mag[img_idx_y * width + img_idx_x] = smag;
		}
	}
}

__global__ void GPU_Normalize(int width, int height, float* data, float* max_val)
{
	int img_idx_x = blockIdx.x * blockDim.x + threadIdx.x;
	int img_idx_y = blockIdx.y * blockDim.y + threadIdx.y;

	data[img_idx_y * width + img_idx_x] /= *max_val;
}

__global__ void GPU_ETF_smooth(int width, int height, float* dx, float* dy, float* dx_cur, float* dy_cur, float* mag, int kernel_size, float eta)
{
	int img_idx_x = blockIdx.x * blockDim.x + threadIdx.x;
	int img_idx_y = blockIdx.y * blockDim.y + threadIdx.y;

	float this_dx_cur = dx_cur[img_idx_y * width + img_idx_x];
	float this_dy_cur = dy_cur[img_idx_y * width + img_idx_x];
	float this_mag_cur = mag[img_idx_y * width + img_idx_x];

	float this_dx_sum = 0.0f;
	float this_dy_sum = 0.0f;


	for (int y = img_idx_y - kernel_size; y <= img_idx_y + kernel_size; y++)
	{
		for (int x = img_idx_x - kernel_size; x <= img_idx_x + kernel_size; x++)
		{
			if (x < 0 || x > width - 1 || y < 0 || y > height - 1)
				continue;
			
			if ((x - img_idx_x) * (x - img_idx_x) + (y - img_idx_y) * (y - img_idx_y) <= kernel_size * kernel_size)
			{
				
				float that_dx_cur = dx_cur[y * width + x];
				float that_dy_cur = dy_cur[y * width + x];
				float that_mag_cur = mag[y * width + x];

				float w1 = this_dx_cur * that_dx_cur + this_dy_cur * that_dy_cur > 0 ? 1 : -1;
				float w2 = 0.5f * (1.0f + tanh(eta * (that_mag_cur - this_mag_cur)));
				float w3 = abs(this_dx_cur * that_dx_cur + this_dy_cur * that_dy_cur);

				this_dx_sum += that_dx_cur * w1 * w2 * w3, 2;
				this_dy_sum += that_dy_cur * w1 * w2 * w3, 2;
			}
		}
	}

	float this_len = sqrt(this_dx_sum * this_dx_sum + this_dy_sum * this_dy_sum);

	dx[img_idx_y * width + img_idx_x] = this_dx_sum / this_len;
	dy[img_idx_y * width + img_idx_x] = this_dy_sum / this_len;
}


/*
	desp : convert gradient in x(dx) and y(dy) to a single radian field(direction field)
	warning : the output direction field is in [-pi, pi]
*/
__global__ void GPU_DxDy2Direction(int width, int height, float* dx, float* dy, float* direction_field)
{
	int img_idx_x = blockIdx.x * blockDim.x + threadIdx.x;
	int img_idx_y = blockIdx.y * blockDim.y + threadIdx.y;

	direction_field[img_idx_y * width + img_idx_x] = DP(atan2f(dy[img_idx_y * width + img_idx_x], dx[img_idx_y * width + img_idx_x]), 1);
}
