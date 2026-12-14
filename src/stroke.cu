#include "stroke.h"

__global__ void GPU_SwitchPhase(
    int len,
    unsigned int* prefix,
    int phase,
    int phase_size
)
{
    int idx = blockIdx.x * 1024 + threadIdx.x;
    if(idx < len)
    {
        prefix[idx] = (prefix[idx] + phase) / phase_size;
    }
}

void SwitchPhase(
    int len,
    unsigned int* prefix,
    int phase,
    int phase_size
)
{
    int block_num = (len + 1023) / 1024;
    GPU_SwitchPhase<<<block_num, 1024>>>(len, prefix, phase, phase_size);
}

__global__ void GPU_SwitchPhase2(
    int len,
    unsigned int* prefix,
    unsigned int* prefix_temp,
    int phase,
    int phase_size
)
{
    int idx = blockIdx.x * 1024 + threadIdx.x;
    if(idx < len)
    {
        prefix_temp[idx] = (prefix[idx] + phase) / phase_size;
    }
}

void SwitchPhase2(
    int len,
    unsigned int* prefix,
    unsigned int* prefix_temp,
    int phase,
    int phase_size
)
{
    int block_num = (len + 1023) / 1024;
    GPU_SwitchPhase2<<<block_num, 1024>>>(len, prefix, prefix_temp, phase, phase_size);
}

int GetCandidateNumber(int width, int height, int r)
{
    return ((width - r - 2) / r) * ((height - r - 2) / r);
}

__host__ __device__ Pos CandidateIdx2Position(int width, int height, int r, int idx)
{
    int dx = (width - r - 2) / r;
    int x = r + (idx % dx) * r;
    int y = r + (idx / dx) * r;

    return {(short)x, (short)y};
}

__global__ void GPU_CheckSaliency(int width, int height, int r, float* saliency, unsigned int* flags, float th)
{
    extern __shared__ float smem[];
    float* cache = smem;

    int block_idx = blockIdx.x;  // also candidate_idx
    int thread_idx = threadIdx.x;
    int thread_num = blockDim.x;
    int w = 2 * r + 1;
    int s = w * w;

    float ssum = 0.0f;

    Pos pixel_pos = CandidateIdx2Position(width, height, r, block_idx);
    for(int offset = 0; offset < s; offset += thread_num)
    {
        int pidx = offset + thread_idx;
        if(pidx < s)
        {
            int pidx_x = pixel_pos.x - r + pidx % w;
            int pidx_y = pixel_pos.y - r + pidx / w;
            cache[thread_idx] = saliency[pidx_y * width + pidx_x];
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
				ssum += val;
			}
		}
        __syncthreads();
    }


    if(thread_idx == 0)
    {
        if(ssum / (r * r * PI) >= th)
        {
            flags[block_idx] = 1;
        }
        else
        {
            flags[block_idx] = 0;
        }
    }
}

void CheckSaliency(int width, int height, int r, float* saliency, unsigned int* flags, float th)
{
    int candidate_num = GetCandidateNumber(width, height, r);
    int th_per_block = MIN(((int)((2 * r + 1) * (2 * r + 1) / 32) + 1) * 32, 1024);
    printf("CheckSaliency ~ th_per_block = %d\n", th_per_block);

    GPU_CheckSaliency <<<candidate_num, th_per_block, th_per_block * sizeof(float)>>>(width, height, r, saliency, flags, th);
}

__global__ void GPU_GetCandidates(unsigned int* prefix, int* res)
{
    int idx = blockIdx.x;
    if(idx == 0)
    {
        if(prefix[0] == 1)
        {
            res[0] = 0;
        }
    }
    else
    {
        if(prefix[idx] != prefix[idx - 1])
        {
            res[prefix[idx]-1] = idx;
        }
    }
}

void GetCandidates(unsigned int* prefix, int len, int* res)
{
    GPU_GetCandidates<<<len, 1>>>(prefix, res);
}

__global__ void GPU_GetLibStrokeInfo(unsigned int* prefix, StrokeInfo* stroke_info, StrokeInfo* lib_stroke_info)
{
    int idx = blockIdx.x;
    if(idx == 0)
    {
        if(prefix[0] == 1)
        {
            lib_stroke_info[0] = stroke_info[0];
        }
    }
    else
    {
        if(prefix[idx] != prefix[idx - 1])
        {
            lib_stroke_info[prefix[idx]-1] = stroke_info[idx];
        }
    }
}

void GetLibStrokeInfo(unsigned int* prefix, int len, StrokeInfo* stroke_info, StrokeInfo* lib_stroke_info)
{
    GPU_GetLibStrokeInfo<<<len, 1>>>(prefix, stroke_info, lib_stroke_info);
}

__global__ void GPU_GeneratePathAndFlag(
    int width, 
    int height, 
    int r,
    int max_path_point_len,
    BGRu8* ref, 
    float* direction_field,
    float* saliency,
    BGRu8* canvas, 
    int* generate_candidates,
    StrokeInfo* stroke_info,
    Pos* path_cache, 
    unsigned int* candidates_flag,
    unsigned int* total_size,
    float sth
)
{
    extern __shared__ float smem[];
    __shared__ float ssum[4];
    __shared__ int scb, scg, scr;
    __shared__ char cur_x_offset, cur_y_offset;
    __shared__ Pos p;
    __shared__ int stop_flag;
    __shared__ Pos path_temp[1024];
    __shared__ int len;

    int thread_idx = threadIdx.x;
    int thread_idx_y = thread_idx / 32;
    int block_idx = blockIdx.x;
    int thread_num = blockDim.x;

    int generate_candidate = generate_candidates[block_idx];
    Pos pixel_pos_of_generate_candidate = CandidateIdx2Position(width, height, r, generate_candidate);  //start point

    float* cache1 = smem;
    float* cache2 = cache1 + thread_num;
    float* cache3 = cache2 + thread_num;
    float* cache4 = cache3 + thread_num;

    int s = 2 * r + 1;
    int ssize = s * s;
    
    if(thread_idx == 0)
    {
        ssum[0] = ssum[1] = ssum[2] = ssum[3] = 0.0f;
        cur_x_offset = 0;
        cur_y_offset = 0;
        p.x = pixel_pos_of_generate_candidate.x;
        p.y = pixel_pos_of_generate_candidate.y;
        stop_flag = 0;
        len = 0;
    }
    __syncthreads();

    float scb_sum = 0, scg_sum = 0, scr_sum = 0, p_sum = 0;
    for(int offset = 0; offset < ssize; offset += thread_num)
    {
        int idx = thread_idx + offset;
        int pidx_x = p.x - r + idx % s;
        int pidx_y = p.y - r + idx / s;
        if(idx < ssize)
        {
            if(POW2(pidx_x - p.x) + POW2(pidx_y - p.y) <= POW2(r))
            {
                BGRu8* c = ref + pidx_y * width + pidx_x;
                scb_sum += c->b;
                scg_sum += c->g;
                scr_sum += c->r;
                p_sum += 1;
            }
        }
    }
    cache1[thread_idx] = scb_sum;
    cache2[thread_idx] = scg_sum;
    cache3[thread_idx] = scr_sum;
    cache4[thread_idx] = p_sum;
    __syncthreads();

    for(int offset = 0; offset < 4; offset += thread_num / 32)
    {
        int row_idx = thread_idx_y + offset;
        if(row_idx < 4)
        {
            float val = 0;
            float* cache = cache1 + thread_num * row_idx;
            for (int i = 0; i < thread_num / 32; i++)
            {
                val += cache[i * 32 + threadIdx.x % 32];
            }
            val += __shfl_down_sync(0xFFFFFFFF, val, 16);
            val += __shfl_down_sync(0xFFFFFFFF, val, 8);
            val += __shfl_down_sync(0xFFFFFFFF, val, 4);
            val += __shfl_down_sync(0xFFFFFFFF, val, 2);
            val += __shfl_down_sync(0xFFFFFFFF, val, 1);
            if (thread_idx % 32 == 0)
            {
                ssum[row_idx] += val;
            }
        }
        __syncthreads();
    }

    if(thread_idx == 0)
    {
        scb = ssum[0] / ssum[3];
        scg = ssum[1] / ssum[3];
        scr = ssum[2] / ssum[3];
    }
    __syncthreads();

    float& brush_pixel_num = ssum[3];
    short x_min = width, x_max = 0, y_min = height, y_max = 0;
    for(int step = 0; step < max_path_point_len && !stop_flag; step++)
    {
        /*if(block_idx == 10)
        {
            for(int offset = 0; offset < ssize; offset += thread_num)
            {
                int idx = thread_idx + offset;
                int pidx_x = p.x - r + idx % s;
                int pidx_y = p.y - r + idx / s;
                if(idx < ssize)
                {
                    if(POW2(pidx_x - p.x) + POW2(pidx_y - p.y) <= POW2(r))
                    {
                        canvas[pidx_y * width + pidx_x] = {(unsigned char)scb, (unsigned char)scg, (unsigned char)scr};
                    }
                }
            }
        }*/

        /************** check saliency **************/
        float saliency_sum = 0.0f;
        for(int offset = 0; offset < ssize; offset += thread_num)
        {
            int idx = thread_idx + offset;
            int pidx_x = p.x - r + idx % s;
            int pidx_y = p.y - r + idx / s;
            if(idx < ssize)
            {
                if(POW2(pidx_x - p.x) + POW2(pidx_y - p.y) <= POW2(r))
                {
                    saliency_sum += *(saliency + pidx_y * width + pidx_x);
                }
            }
        }
        cache1[thread_idx] = saliency_sum;
        __syncthreads();
        if (thread_idx / 32 == 0)
		{
			float val = 0;
			for (int i = 0; i < thread_num / 32; i++)
			{
				val += cache1[i * 32 + threadIdx.x % 32];
			}
			val += __shfl_down_sync(0xFFFFFFFF, val, 16);
			val += __shfl_down_sync(0xFFFFFFFF, val, 8);
			val += __shfl_down_sync(0xFFFFFFFF, val, 4);
			val += __shfl_down_sync(0xFFFFFFFF, val, 2);
			val += __shfl_down_sync(0xFFFFFFFF, val, 1);
			if (thread_idx == 0)
			{
				if(val / brush_pixel_num < MAX(sth / 2, 0.1))  //0.1
                {
                    stop_flag = 1;
                }
			}
		}
		__syncthreads();
        if(stop_flag == 1)
            break;
        /***************************************************/

        if(thread_idx == 0)
        {
            path_temp[len].x = p.x;
            path_temp[len].y = p.y;
            len++;

            if(p.x > x_max) x_max = p.x;
            if(p.x < x_min) x_min = p.x;
            if(p.y > y_max) y_max = p.y;
            if(p.y < y_min) y_min = p.y;
        }
        
        /********************** move ***********************/
        if(thread_idx == 0)
        {
            float direction = direction_field[p.y * width + p.x];
            char x_offset = r * cosf(direction);
            char y_offset = r * sinf(direction);

            if (step == 0)
            {
                int refer_offset_x = width / 2 - p.x;
                int refer_offset_y = height / 2 - p.y;
                if (refer_offset_x < refer_offset_y)
                    refer_offset_x = 0;
                else if (refer_offset_x > refer_offset_y)
                    refer_offset_y = 0;

                if (refer_offset_x * x_offset + refer_offset_y * y_offset < 0)
                {
                    x_offset *= -1;
                    y_offset *= -1;
                }
            }
            else
            {
                if (cur_x_offset * x_offset + cur_y_offset * y_offset < 0)
                {
                    x_offset *= -1;
                    y_offset *= -1;
                }
            }

            p.x += x_offset;
            p.y += y_offset;
            cur_x_offset = x_offset;
            cur_y_offset = y_offset;

            if(p.x < r || p.x > width - 1 - r || p.y < r || p.y > height - 1 - r)
            {
                stop_flag = 1;
            }
        }
        __syncthreads();
        /***************************************************/
    }

    /******************* save *******************/
    if(len > max_path_point_len / 4)
    {
        if(thread_idx == 0)
        {
            StrokeInfo* info = stroke_info + block_idx;
            info->len = len;
            info->color = {(unsigned char)scb, (unsigned char)scg, (unsigned char)scr};
            info->width = x_max - x_min + 2 * r + 1;
            info->height = y_max - y_min + 2 * r + 1;
            info->pos = {(short)(x_min - r), (short)(y_min - r)};
            candidates_flag[block_idx] = 1;
            atomicAdd(total_size, info->width * info->height);
        }
        for(int offset = 0; offset < len; offset += thread_num)
        {
            int idx = thread_idx + offset;
            if(idx < len)
            {
                path_cache[block_idx * max_path_point_len + idx] = path_temp[idx];
            }
        }
    }
    else
    {
        if(thread_idx == 0)
        {
            candidates_flag[block_idx] = 0;
        }
    }
}

void GeneratePathAndFlag(
    int width, 
    int height, 
    int r,
    int max_path_point_len,
    BGRu8* ref, 
    float* direction_field,
    float* saliency,
    BGRu8* canvas, 
    int generate_candidates_num, 
    int* generate_candidates,
    StrokeInfo* stroke_info,
    Pos* path_cache, 
    unsigned int* candidates_flag,
    float sth
)
{
    int th_per_block = MIN(((int)((2 * r + 1) * (2 * r + 1) / 32) + 1) * 32, 1024);
    printf("GeneratePathAndFlag ~ th_per_block = %d\n", th_per_block);

    unsigned int* total_size;
    cudaMalloc((void**)&total_size, 1 * sizeof(unsigned int));
    cudaMemset(total_size, 0, 1 * sizeof(unsigned int));
    GPU_GeneratePathAndFlag<<<generate_candidates_num, th_per_block, th_per_block * 4 * sizeof(float)>>>(
        width,
        height,
        r,
        max_path_point_len,
        ref,
        direction_field,
        saliency,
        canvas,
        generate_candidates,
        stroke_info,
        path_cache,
        candidates_flag,
        total_size,
        sth
    );

    unsigned int cpu_total_size;
    cudaMemcpy(&cpu_total_size, total_size, 1 * sizeof(unsigned int), cudaMemcpyDeviceToHost);
    printf("(atomic)total_size = %u\n", cpu_total_size);
}

__global__ void GPU_EliminateStroke(
    int width,
    int height,
    int r,
    BGRu8* ref,
    float* saliency,
    BGRu8* canvas,
    BGRu8* layer0_canvas,
    int max_path_point_len,
    int generate_candidates_num, 
    StrokeInfo* stroke_info,
    Pos* path_cache, 
    unsigned int* candidates_flag
)
{
    extern __shared__ float smem[];
    float* cache1 = smem;
    __shared__ int is_stop;
    __shared__ int cnt;

    int thread_idx = threadIdx.x;
    int thread_idx_y = thread_idx / 32;
    int block_idx = blockIdx.x;
    int thread_num = blockDim.x;

    int s = 2 * r + 1;
    int ssize = s * s;

    __shared__ StrokeInfo info;

    if(thread_idx == 0)
    {
        info = stroke_info[block_idx];
        is_stop = 0;
        cnt = 0;
    }
    __syncthreads();

    BGRu8 scolor = info.color;

    if(layer0_canvas != nullptr && candidates_flag[block_idx] == 1)
    {
        for(int pidx = 0; pidx < info.len && !is_stop; pidx++)
        {
            Pos p = path_cache[block_idx * max_path_point_len + pidx];
            float layer0_err_sum = 0.0f;
            for(int offset = 0; offset < ssize; offset += thread_num)
            {
                int idx = thread_idx + offset;
                int pidx_x = p.x - r + idx % s;
                int pidx_y = p.y - r + idx / s;
                if(idx < ssize)
                {
                    if(POW2(pidx_x - p.x) + POW2(pidx_y - p.y) <= POW2(r))
                    {
                        BGRu8 l0color = layer0_canvas[pidx_y * width + pidx_x];
                        layer0_err_sum += abs(l0color.b - scolor.b) + abs(l0color.g - scolor.g) + abs(l0color.r - scolor.r);
                    }
                }
            }
            cache1[thread_idx] = layer0_err_sum;
            __syncthreads();
            if (thread_idx / 32 == 0)
            {
                float val = 0;
                for (int i = 0; i < thread_num / 32; i++)
                {
                    val += cache1[i * 32 + threadIdx.x % 32];
                }
                val += __shfl_down_sync(0xFFFFFFFF, val, 16);
                val += __shfl_down_sync(0xFFFFFFFF, val, 8);
                val += __shfl_down_sync(0xFFFFFFFF, val, 4);
                val += __shfl_down_sync(0xFFFFFFFF, val, 2);
                val += __shfl_down_sync(0xFFFFFFFF, val, 1);
                if (thread_idx == 0)
                {
                    if(val / (PI * r * r) / 3 < 10)
                    {
                        cnt++;
                        if(cnt >= 2)
                        {
                            candidates_flag[block_idx] = 0;
                            is_stop = 1;
                        }
                    }
                }
            }
            __syncthreads();
        }
    }
}

void EliminateStroke(
    int width,
    int height,
    int r,
    BGRu8* ref,
    float* saliency,
    BGRu8* canvas,
    BGRu8* layer0_canvas,
    int max_path_point_len,
    int generate_candidates_num, 
    StrokeInfo* stroke_info,
    Pos* path_cache, 
    unsigned int* candidates_flag
)
{
    int th_per_block = MIN(((int)((2 * r + 1) * (2 * r + 1) / 32) + 1) * 32, 1024);
    printf("EliminateStroke ~ th_per_block = %d\n", th_per_block);

    GPU_EliminateStroke<<<generate_candidates_num, th_per_block, th_per_block * sizeof(float)>>>(
        width,
        height,
        r,
        ref,
        saliency,
        canvas,
        layer0_canvas,
        max_path_point_len,
        generate_candidates_num,
        stroke_info,
        path_cache,
        candidates_flag
    );
}

inline __device__ Pos GPU_CatmullRomSingleT(
	Pos a,
	Pos b,
	Pos c,
	Pos d,
	float tao,
	float t
)
{
	float x =
		1 * b.x +
		t * (-tao * a.x + tao * c.x) +
		t * t * (2 * tao * a.x + (tao - 3) * b.x + (3 - 2 * tao) * c.x - tao * d.x) +
		t * t * t * (-tao * a.x + (2 - tao) * b.x + (tao - 2) * c.x + tao * d.x);

	float y =
		1 * b.y +
		t * (-tao * a.y + tao * c.y) +
		t * t * (2 * tao * a.y + (tao - 3) * b.y + (3 - 2 * tao) * c.y - tao * d.y) +
		t * t * t * (-tao * a.y + (2 - tao) * b.y + (tao - 2) * c.y + tao * d.y);

	return { (short)(x),(short)(y) };
}

__global__ void GPU_MakeStrokeArea(
    int width,
    int height,
    int r,
    int max_path_point_len,
    int stroke_num,
    int* stroke_lib_candidates, 
    StrokeInfo* stroke_info,
    Pos* path_cache,
    BGRu8* debug,
    unsigned int* stroke_sizes,
    unsigned char* stroke_areas,
    Pos* new_stroke_path
)
{
    __shared__ Pos new_path[STROKE_SUBDIVIDED_NUM];
    __shared__ int stroke_lib_candidate;
    __shared__ StrokeInfo sinfo;
    __shared__ unsigned char* stroke_area;

    int thread_idx = threadIdx.x;
    int thread_idx_y = thread_idx / 32;
    int block_idx = blockIdx.x;
    int thread_num = blockDim.x;

    int s = 2 * r + 1;
    int ssize = s * s;

    int subdiv = STROKE_SUBDIVIDED_NUM;
    float subdiv_step = 1.0f / (subdiv - 1);
    if(thread_idx == 0)
    {
        stroke_lib_candidate = stroke_lib_candidates[block_idx];
        sinfo = stroke_info[block_idx];
        stroke_area = stroke_areas + (block_idx == 0 ? 0 : stroke_sizes[block_idx - 1]);
        Pos* path = path_cache + stroke_lib_candidate * max_path_point_len;

        int pidx[4];
        for(int i = 0; i <= subdiv - 1; i++)
        {
            float t = i * subdiv_step;
            pidx[1] = (int)(t * (sinfo.len - 1));
            float t_relative = t * (sinfo.len - 1) - (float)pidx[1];
            pidx[0] = pidx[1] - 1 < 0 ? 0 : pidx[1] - 1;
            pidx[2] = pidx[1] + 1 > sinfo.len - 1 ? sinfo.len - 1 : pidx[1] + 1;
            pidx[3] = pidx[1] + 2 > sinfo.len - 1 ? sinfo.len - 1 : pidx[1] + 2;

            Pos p = GPU_CatmullRomSingleT(path[pidx[0]], path[pidx[1]], path[pidx[2]], path[pidx[3]], 0.5, t_relative);

            new_path[i] = p;
        }
    }
    __syncthreads();

    for(int i = 0; i < STROKE_SUBDIVIDED_NUM; i++)
    {
        Pos p = new_path[i];
        for(int offset = 0; offset < ssize; offset += thread_num)
        {
            int idx = thread_idx + offset;
            int pidx_x = p.x - r + idx % s;
            int pidx_y = p.y - r + idx / s;
            if(idx < ssize)
            {
                if(POW2(pidx_x - p.x) + POW2(pidx_y - p.y) <= POW2(r))
                {
                    /*if(block_idx == 10552)
                    debug[pidx_y * width + pidx_x] = sinfo.color;
                    if(block_idx == 10461 && i / STROKE_SUBDIV_SCALE + 1 == 1)
                    debug[pidx_y * width + pidx_x] = sinfo.color;*/
                    Pos pp = {(short)(pidx_x - sinfo.pos.x), (short)(pidx_y - sinfo.pos.y)};
                    if(pp.x >= 0 && pp.x <= sinfo.width - 1 && pp.y >= 0 && pp.y <= sinfo.height - 1)
                    {
                        unsigned char pixel = stroke_area[pp.y * sinfo.width + pp.x];
                        int cnt = i / STROKE_SUBDIV_SCALE + 1;
                        if(pixel == 0 || pixel >= cnt)
                        {
                            stroke_area[(pidx_y - sinfo.pos.y) * sinfo.width + (pidx_x - sinfo.pos.x)] = cnt;
                        }
                    }
                }
            }
        }
        __syncthreads();
    }

    if(thread_idx / 32 == 0)
    {
        for(int offset = 0; offset < STROKE_SUBDIVIDED_NUM; offset+=32)
        {
            int idx = thread_idx + offset;
            if(idx < STROKE_SUBDIVIDED_NUM)
            {
                new_stroke_path[STROKE_SUBDIVIDED_NUM * block_idx + idx] = new_path[idx];
            }
        }
    }
}

void MakeStrokeArea(
    int width,
    int height,
    int r,
    int max_path_point_len,
    int stroke_num,
    int* stroke_lib_candidates, 
    StrokeInfo* stroke_info,
    Pos* path_cache,
    BGRu8* debug,
    unsigned int* stroke_sizes,
    unsigned char* stroke_areas,
    Pos* new_stroke_path
)
{
    int th_per_block = MIN(((int)((2 * r + 1) * (2 * r + 1) / 32) + 1) * 32, 1024);
    //printf("MakeStrokeArea ~ th_per_block = %d\n", th_per_block);

    GPU_MakeStrokeArea<<<stroke_num, th_per_block>>>(
        width,
        height,
        r,
        max_path_point_len,
        stroke_num,
        stroke_lib_candidates,
        stroke_info,
        path_cache,
        debug,
        stroke_sizes,
        stroke_areas,
        new_stroke_path
    );
}

__global__ void GPU_GetStrokeSizes(StrokeInfo* lib_stroke_info, unsigned int* stroke_sizes)
{
    int block_idx = blockIdx.x;
    StrokeInfo* info = lib_stroke_info + block_idx;
    stroke_sizes[block_idx] = (unsigned int)info->height * (unsigned int)info->width;
}

void GetStrokeSizes(int stroke_num, StrokeInfo* lib_stroke_info, unsigned int* stroke_sizes)
{
    GPU_GetStrokeSizes<<<stroke_num, 1>>>(lib_stroke_info, stroke_sizes);
}

__global__ void GPU_CheckOverlap4(
    int r,
    int stroke_num,
    StrokeOverlapFlag* overlap_flags,
    char* is_overlap,
    StrokeInfo* stroke_info,
    unsigned int* stroke_sizes,
    unsigned char* stroke_areas,
    Pos* stroke_path
)
{
    int block_idx = blockIdx.x;
    int thread_idx = threadIdx.y * blockDim.x + threadIdx.x;
    int thread_num = blockDim.x * blockDim.y;
    int warp_idx = threadIdx.y;
    int warp_num = blockDim.y;
    int lane_idx = threadIdx.x;
    
    __shared__ StrokeInfo this_stroke_info;
    __shared__ Pos this_stroke_path[STROKE_SUBDIVIDED_NUM];
    __shared__ StrokeOverlapFlag overlap_flag_cache[32];

    if(warp_idx == 0)
    {
        for(int offset = 0; offset < STROKE_SUBDIVIDED_NUM; offset += 32)
        {
            int idx = offset + lane_idx;
            if(idx < STROKE_SUBDIVIDED_NUM)
            {
                this_stroke_path[idx] = stroke_path[block_idx * STROKE_SUBDIVIDED_NUM + idx];
            }
        }
        if(lane_idx == 0)
        {
            this_stroke_info = stroke_info[block_idx];
        }
        overlap_flag_cache[lane_idx].flag = 0;
    }
    __syncthreads();

    int total_num = stroke_num / 2 - (1 - stroke_num % 2) * (block_idx % 2);
    for(int offset1 = 0; offset1 < total_num; offset1 += warp_num)
    {
        int idx1 = warp_idx + offset1;
        if(idx1 < total_num)
        {
            /*for(int offset2 = 0; offset2 < STROKE_SUBDIV * STROKE_SUBDIV; offset2 += 32)
            {
                int idx = offset2 + lane_idx;
                if(idx < STROKE_SUBDIV * STROKE_SUBDIV)
                {
                    overlap_flag_cache[warp_idx].flag &= ~(1 << idx);
                }
            }*/
            
            int that_stroke_idx = block_idx + 1 + idx1 * 2;
            if(that_stroke_idx > stroke_num - 1)
            {
                that_stroke_idx =  2 * (that_stroke_idx % stroke_num / 2) + block_idx % 2;
            }

            int stop_flag;
            if(lane_idx == 0)
            {
                StrokeInfo that_stroke_info = stroke_info[that_stroke_idx];

                #define x1_min this_stroke_info.pos.x
                #define x1_max this_stroke_info.pos.x + this_stroke_info.width
                #define y1_min this_stroke_info.pos.y
                #define y1_max this_stroke_info.pos.y + this_stroke_info.height
                #define x2_min that_stroke_info.pos.x
                #define x2_max that_stroke_info.pos.x + that_stroke_info.width
                #define y2_min that_stroke_info.pos.y
                #define y2_max that_stroke_info.pos.y + that_stroke_info.height

                if(x2_max < x1_min || x1_max < x2_min || y1_min > y2_max || y2_min > y1_max) // overlapping is impossible
                {
                    stop_flag = 1;
                }
                else
                {
                    stop_flag = 0;
                }
            }
            stop_flag = __shfl_sync(-1, stop_flag, 0, 32);
            if(stop_flag == 0)
            {
                for(int joffset = 0; joffset < STROKE_SUBDIVIDED_NUM; joffset += 32)
                {
                    int j = joffset + lane_idx;
                    if(j < STROKE_SUBDIVIDED_NUM)
                    {
                        Pos& this_p = this_stroke_path[j];
                        for(int i = 0; i < STROKE_SUBDIVIDED_NUM; i++)
                        {
                            Pos that_p = stroke_path[that_stroke_idx * STROKE_SUBDIVIDED_NUM + i];
                            if(POW2(this_p.x - that_p.x) + POW2(this_p.y - that_p.y) < 4 * r * r)
                            {
                                /*for(int jj = j / STROKE_SUBDIV_SCALE; jj < STROKE_SUBDIV; jj++)
                                {
                                    for(int ii = i / STROKE_SUBDIV_SCALE; ii < STROKE_SUBDIV; ii++)
                                    {
                                        overlap_flag_cache[warp_idx].flag |= 1 << (jj * STROKE_SUBDIV + ii);
                                        overlap_flag_cache[warp_idx].flag |= 1 << (ii * STROKE_SUBDIV + jj);
                                    }
                                }*/
                                unsigned char d = j / STROKE_SUBDIV_SCALE * 4 + i / STROKE_SUBDIV_SCALE;
                                unsigned int a = (~((1 << d) - 1)) & ((1 << (4 * ((unsigned char)(d / 4) + 1))) - 1);
                                overlap_flag_cache[warp_idx].flag |= (a * 2321);
                            }
                        }
                    }
                }
                
                if(lane_idx == 0)
                {
                    long long widx1 = (long long)block_idx * (long long)stroke_num + (long long)that_stroke_idx;
                    long long widx2 = (long long)that_stroke_idx * (long long)stroke_num + (long long)block_idx;
                    is_overlap[widx1] = 1;
                    is_overlap[widx2] = 1;
                    overlap_flags[widx1].flag = overlap_flag_cache[warp_idx].flag;
                    overlap_flags[widx2].flag = overlap_flag_cache[warp_idx].flag;
                }
            }
            if(lane_idx == 0)
            {
                overlap_flag_cache[warp_idx].flag = 0;
            }
        }
        //__syncthreads();
	}
}

void CheckOverlap(
    int r,
    int stroke_num,
    StrokeOverlapFlag* overlap_flags,
    char* is_overlap,
    StrokeInfo* stroke_info,
    unsigned int* stroke_sizes,
    unsigned char* stroke_areas,
    Pos* new_stroke_path
)
{
    dim3 block_size(32, 8);
    printf("CheckOverlap4 ~ stroke_num = %d\n", stroke_num);

    GPU_CheckOverlap4<<<stroke_num, block_size>>>(
        r,
        stroke_num,
        overlap_flags,
        is_overlap,
        stroke_info,
        stroke_sizes,
        stroke_areas,
        new_stroke_path
    );
}

__global__ void GPU_GetStrokeImproveValue(
    int r,
    int stroke_num,
    StrokeInfo* stroke_infos,
    unsigned int* stroke_sizes,
    unsigned char* stroke_areas,
    StrokeProgressiveImprove* stroke_improves,
    int width,
    BGRu8* refer,
    BGRu8* canvas
)
{
    extern __shared__ float smem[];
    float* cache = smem;

    __shared__ float progressive_cache[STROKE_SUBDIV];
    __shared__ StrokeInfo stroke_info;
    __shared__ unsigned char* stroke_area;
    __shared__ int this_stroke_size;

    int block_idx = blockIdx.x;
    int thread_idx = threadIdx.y * blockDim.x + threadIdx.x;
    int thread_num = blockDim.x * blockDim.y;
    
    if(thread_idx == 0)
    {
        stroke_info = stroke_infos[block_idx];
        stroke_area = stroke_areas + (block_idx == 0 ? 0 : stroke_sizes[block_idx - 1]);
        this_stroke_size = stroke_info.width * stroke_info.height;
    }
    __syncthreads();

    for(int target_parition_id = 0; target_parition_id < STROKE_SUBDIV; target_parition_id++)
    {
        float partition_sum = 0.0f;
        for(int offset = 0; offset < this_stroke_size; offset += thread_num)
        {
            int idx = thread_idx + offset;
            if(idx < this_stroke_size)
            {
                int sidx_x = idx % stroke_info.width;
                int sidx_y = idx / stroke_info.width;
                int pixel_idx = (sidx_y + stroke_info.pos.y) * width + sidx_x + stroke_info.pos.x;
                if(stroke_area[sidx_y * stroke_info.width + sidx_x] - 1 == target_parition_id)
                {
                    BGRu8 cc = canvas[pixel_idx];
                    BGRu8 rc = refer[pixel_idx];
                    partition_sum += abs(rc.b - cc.b)
                                   + abs(rc.g - cc.g)
                                   + abs(rc.r - cc.r)
                                   - abs(rc.b - stroke_info.color.b)
                                   - abs(rc.g - stroke_info.color.g)
                                   - abs(rc.r - stroke_info.color.r);
                }
            }
        }
        
        cache[thread_idx] = partition_sum;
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
                progressive_cache[target_parition_id] = val;
			}
		}
    }

    if(thread_idx == 0)
    {
        float prefix = 0;
        for(int i = 0; i < STROKE_SUBDIV; i++)
        {
            prefix += progressive_cache[i];
            stroke_improves[block_idx].imp[i] = prefix;
        }
    }
}

void GetStrokeImproveValue(
    int r,
    int stroke_num,
    StrokeInfo* stroke_infos,
    unsigned int* stroke_sizes,
    unsigned char* stroke_areas,
    StrokeProgressiveImprove* stroke_improves,
    int width,
    BGRu8* refer,
    BGRu8* canvas
)
{
    int th_per_block = MIN(((int)((2 * r + 1) * (2 * r + 1) / 32) + 1) * 32, 1024);
    //printf("GetStrokeImproveValue ~ th_per_block = %d\n", th_per_block);

    GPU_GetStrokeImproveValue<<<stroke_num, th_per_block, th_per_block * sizeof(float)>>>(
        r,
        stroke_num,
        stroke_infos,
        stroke_sizes,
        stroke_areas,
        stroke_improves,
        width,
        refer,
        canvas
    );
}

__global__ void GPU_SelectStroke(
    int r,
    int stroke_num,
    StrokeParitionState* stroke_state,
    char* is_overlap,
    StrokeOverlapFlag* overlap_flags,
    StrokeProgressiveImprove* stroke_improves,
    unsigned int* stroke_selected_flag,
    int* selected_stroke_partition,
    int* selected_num
)
{
    long long block_idx = blockIdx.x;
    int thread_idx = threadIdx.y * blockDim.x + threadIdx.x;
    int thread_num = blockDim.x * blockDim.y;
    int is_quit;

    __shared__ int is_inner_max;
    __shared__ int is_outer_max;

    if(thread_idx == 0)
    {
        if(stroke_selected_flag[block_idx] == 1)
            is_quit = 1;
        else
            is_quit = 0;
    }
    __syncthreads();
    if(is_quit)
        return;

    for(int this_parition_id = 0; this_parition_id < STROKE_SUBDIV; this_parition_id++)
    {
        //__syncthreads();
        if(stroke_state[block_idx].sta[this_parition_id] == 0/**/ && (stroke_improves[block_idx].imp[this_parition_id] / (PI * r * r * STROKE_SUBDIVIDED_NUM)) > 0)
        {
            if(thread_idx == 0)
            {
                is_inner_max = 1;
                is_outer_max = 1;
                for(int i = 0; i < STROKE_SUBDIV && is_inner_max; i++)
                {
                    if(i != this_parition_id && stroke_state[block_idx].sta[i] != -2)
                    {
                        if(stroke_state[block_idx].sta[i] == -1 || stroke_improves[block_idx].imp[this_parition_id] < stroke_improves[block_idx].imp[i])
                        {
                            is_inner_max = 0;
                        }
                    }
                }
            }
            __syncthreads();
            if(is_inner_max == 0)
                continue;

            for(int offset = 0; offset < stroke_num && is_outer_max; offset += thread_num)
            {
                int idx = thread_idx + offset;
                if(idx < stroke_num)
                {
                    if(is_overlap[block_idx * stroke_num + idx] == 1)
                    {
                        for(int ii = 0; ii < STROKE_SUBDIV; ii++)
                        {
                            if(overlap_flags[block_idx * stroke_num + idx].flag & (1 << (this_parition_id * STROKE_SUBDIV + ii)) && stroke_state[idx].sta[ii] != -2)
                            {
                                if(stroke_state[idx].sta[ii] == -1 || 
                                  (stroke_state[idx].sta[ii] != -1 && stroke_improves[block_idx].imp[this_parition_id] < stroke_improves[idx].imp[ii]))
                                {
                                    is_outer_max = 0;
                                }
                            }
                        }
                    }
                }
            }
            __syncthreads();
            if((thread_idx == 0 && is_outer_max == 1))
            {
                stroke_selected_flag[block_idx] = 1;
                selected_stroke_partition[block_idx] = this_parition_id;
                stroke_state[block_idx].sta[this_parition_id] = -1;
                atomicAdd(selected_num, 1);
                //printf("%d -- %d\n", block_idx, this_parition_id);
            }
            //__syncthreads();
        }
    }
}

__global__ void GPU_SelectStroke_debug4(
    int r,
    int stroke_num,
    StrokeParitionState* stroke_state,
    char* is_overlap,
    StrokeOverlapFlag* overlap_flags,
    StrokeProgressiveImprove* stroke_improves,
    unsigned int* stroke_selected_flag,
    int* selected_stroke_partition,
    int* selected_num
)
{
    int block_idx = blockIdx.x;
    int thread_idx = threadIdx.x;
    int thread_num = blockDim.x * blockDim.y;
    int is_quit;

    __shared__ int is_inner_max;
    __shared__ unsigned char is_outer_maxs[256];

    if(thread_idx == 0)
    {
        if(stroke_selected_flag[block_idx] == 1)
            is_quit = 1;
        else
            is_quit = 0;
    }
    __syncthreads();
    if(is_quit)
        return;
    

    unsigned char is_outer_max;
    for(int this_parition_id = 0; this_parition_id < STROKE_SUBDIV; this_parition_id++)
    {
        if(stroke_state[block_idx].sta[this_parition_id] == 0 && (stroke_improves[block_idx].imp[this_parition_id] / (PI * r * r * STROKE_SUBDIVIDED_NUM)) > 0)
        {
            is_outer_max = 1;
            if(thread_idx == 0)
            {
                is_inner_max = 1;
                for(int i = 0; i < STROKE_SUBDIV && is_inner_max; i++)
                {
                    if(i != this_parition_id && stroke_state[block_idx].sta[i] != -2)
                    {
                        if(stroke_state[block_idx].sta[i] == -1 || stroke_improves[block_idx].imp[this_parition_id] < stroke_improves[block_idx].imp[i])
                        {
                            is_inner_max = 0;
                        }
                    }
                }
            }
            __syncthreads();
            if(is_inner_max == 0)
                continue;

            for(int offset = 0; offset < stroke_num; offset += thread_num)
            {
                int idx = thread_idx + offset;
                if(idx < stroke_num)
                {
                    if(is_overlap[(long long)block_idx * (long long)stroke_num + (long long)idx] == 1)
                    {
                        for(int ii = 0; ii < STROKE_SUBDIV; ii++)
                        {
                            if(overlap_flags[(long long)block_idx * (long long)stroke_num + (long long)idx].flag & (1 << (this_parition_id * STROKE_SUBDIV + ii)) && stroke_state[idx].sta[ii] != -2)
                            {
                                if(stroke_state[idx].sta[ii] == -1 || 
                                  (stroke_state[idx].sta[ii] != -1 && stroke_improves[block_idx].imp[this_parition_id] < stroke_improves[idx].imp[ii]))
                                {
                                    is_outer_max = 0;
                                }
                            }
                        }
                    }
                }
            }
            //
            __syncthreads();
            is_outer_maxs[thread_idx] = is_outer_max;
            __syncthreads();

            if(thread_idx == 0)
            {
                int flag = 1;
                for(int i = 0; i < 256; i++)
                {
                    if(is_outer_maxs[i] == 0)
                    {
                        flag = 0;
                        break;
                    }
                }
                if(flag == 1)
                {
                    stroke_selected_flag[block_idx] = 1;
                    selected_stroke_partition[block_idx] = this_parition_id;
                    stroke_state[block_idx].sta[this_parition_id] = -1;
                    atomicAdd(selected_num, 1);
                }
            }

            __syncthreads();
        }
        __syncthreads();
    }
}

__global__ void GPU_DeleteStroke(
    int stroke_num,
    StrokeParitionState* stroke_state,
    char* is_overlap,
    StrokeOverlapFlag* overlap_flags,
    StrokeProgressiveImprove* stroke_improves,
    unsigned int* stroke_selected_flag,
    int* selected_stroke_partition
)
{
    long long block_idx = blockIdx.x;
    int thread_idx = threadIdx.y * blockDim.x + threadIdx.x;
    int thread_num = blockDim.x * blockDim.y;

    if(stroke_selected_flag[block_idx] == 1)
    {
        int partion = selected_stroke_partition[block_idx];
        for(int ioffset = 0; ioffset < stroke_num; ioffset += thread_num)
        {
            int i = ioffset + thread_idx;
            if(i < stroke_num)
            {
                if(is_overlap[block_idx * stroke_num + i] == 1)
                {
                    for(int ii = 0; ii < STROKE_SUBDIV; ii++)
                    {
                        if(overlap_flags[block_idx * stroke_num + i].flag & (1 << (partion * STROKE_SUBDIV + ii)))
                        {
                            stroke_state[i].sta[ii] = -2;
                        }
                    }
                }
            }
        }
    }
}

void DeleteStroke(
    int stroke_num,
    StrokeParitionState* stroke_state,
    char* is_overlap,
    StrokeOverlapFlag* overlap_flags,
    StrokeProgressiveImprove* stroke_improves,
    unsigned int* stroke_selected_flag,
    int* selected_stroke_partition
)
{
    GPU_DeleteStroke<<<stroke_num, 128>>>(
        stroke_num,
        stroke_state,
        is_overlap,
        overlap_flags,
        stroke_improves,
        stroke_selected_flag,
        selected_stroke_partition
    );
}

void SelectStroke(
    int r,
    int stroke_num,
    StrokeParitionState* stroke_state,
    char* is_overlap,
    StrokeOverlapFlag* overlap_flags,
    StrokeProgressiveImprove* stroke_improves,
    unsigned int* stroke_selected_flag,
    int* selected_stroke_partition,
    int* selected_num
)
{
    GPU_SelectStroke<<<stroke_num, 256>>>(
        r,
        stroke_num,
        stroke_state,
        is_overlap,
        overlap_flags,
        stroke_improves,
        stroke_selected_flag,
        selected_stroke_partition,
        selected_num
    );
}


__global__ void GPU_DrawStroke(
    int draw_stroke_num,
    int* draw_stroke_idx,
    StrokeInfo* stroke_infos,
    unsigned int* stroke_sizes,
    unsigned char* stroke_areas,
    int* selected_stroke_partition,
    int width,
    int height,
    BGRu8* canvas,
    BGRu8* append,
    BGRu8* layer0,
    unsigned char* cell,
    unsigned char* water_region_flag,
    __half* h_old,
    __half* gks,
    Pigment* pigments
)
{
    int block_idx = blockIdx.x;
    int thread_idx = threadIdx.y * blockDim.x + threadIdx.x;
    int thread_num = blockDim.x * blockDim.y;

    int stroke_idx = draw_stroke_idx[block_idx];

    unsigned char* stroke_area = stroke_areas + (stroke_idx == 0 ? 0 : stroke_sizes[stroke_idx - 1]);

    __shared__ StrokeInfo stroke_info;
    __shared__ int stroke_size, partition;
    __shared__ Pigment pig;

    if(thread_idx == 0)
    {
        stroke_info = stroke_infos[stroke_idx];
        stroke_size = stroke_info.width * stroke_info.height;
        partition = selected_stroke_partition[stroke_idx];

        int ridx = stroke_info.color.r / 8;
        int gidx = stroke_info.color.g / 8;
        int bidx = stroke_info.color.b / 8;
        int PIGMENT_STEP = 256 / 8;
        int pigment_idx = ridx * PIGMENT_STEP * PIGMENT_STEP + gidx * PIGMENT_STEP + bidx;
        pig = pigments[pigment_idx];
    }
    __syncthreads();

    for(int offset = 0; offset < stroke_size; offset += thread_num)
    {
        int idx = offset + thread_idx;
        if(idx < stroke_size)
        {
            int sidx_x = idx % stroke_info.width;
            int sidx_y = idx / stroke_info.width;
            int pidx_x = stroke_info.pos.x + sidx_x;
            int pidx_y = stroke_info.pos.y + sidx_y;
            int idx_x = pidx_x + PAPER_PADDING;
            int idx_y = pidx_y + PAPER_PADDING;
            int partition_tag = stroke_area[sidx_y * stroke_info.width + sidx_x] - 1;
            if(partition_tag >= 0 && partition_tag <= partition)
            {
                canvas[pidx_y * width + pidx_x] = stroke_info.color;
                //append[pidx_y * width + pidx_x] = stroke_info.color;
                if(layer0 != nullptr)
                    layer0[pidx_y * width + pidx_x] = stroke_info.color;
                
                for(int layer_idx = 0; layer_idx < 5; layer_idx++)
                {
                    //gks[layer_idx * (height + 2 * PAPER_PADDING) * (width + 2 * PAPER_PADDING) + idx_y * (width + 2 * PAPER_PADDING) + idx_x] += 0.01;
                    gks[layer_idx * (height + 2 * PAPER_PADDING) * (width + 2 * PAPER_PADDING) + idx_y * (width + 2 * PAPER_PADDING) + idx_x] += PIGMENT_THICK * pig.w[layer_idx];
                }
                h_old[idx_y * (width + 2 * PAPER_PADDING) + idx_x] += WATER_H;
                cell[idx_y * (width + 2 * PAPER_PADDING) + idx_x] = WATER;
                water_region_flag[idx_y * (width + 2 * PAPER_PADDING) + idx_x] = 1;
            }
        }
    }
}


void DrawStroke(
    int r,
    int draw_stroke_num,
    int* draw_stroke_idx,
    StrokeInfo* stroke_infos,
    unsigned int* stroke_sizes,
    unsigned char* stroke_areas,
    int* selected_stroke_partition,
    int width,
    int height,
    BGRu8* canvas,
    BGRu8* append,
    BGRu8* layer0,
    unsigned char* cell,
    unsigned char* water_region_flag,
    __half* h_old,
    __half* gks,
    Pigment* pigments
)
{
    int th_per_block = MIN(((int)((2 * r + 1) * (2 * r + 1) / 32) + 1) * 32, 1024);
    //printf("DrawStroke ~ th_per_block = %d\n", th_per_block);

    GPU_DrawStroke<<<draw_stroke_num, th_per_block>>>(
        draw_stroke_num,
        draw_stroke_idx,
        stroke_infos,
        stroke_sizes,
        stroke_areas,
        selected_stroke_partition,
        width,
        height,
        canvas,
        append,
        layer0,
        cell,
        water_region_flag,
        h_old,
        gks,
        pigments
    );
}
