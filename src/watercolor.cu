#include <fstream>
#include <string>
#include "watercolor.h"
#include "cuda_runtime.h"
#include "device_launch_parameters.h"
#include "tool.h"

__host__ __device__ BGRu8 HSV2BGR(const HSV& hsv)
{
    float H = hsv.h;
    float S = hsv.s;
    float V = hsv.v;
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
    return {bb, gg, rr};
}
__host__ __device__ HSV BGR2HSV(const BGRu8& bgr)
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


__global__ void GPU_InitStemp(int width, int height, __half* s_temp, __half val)
{
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if(x <= width - 1 && y <= height - 1)
    {
        s_temp[y * width + x] = val;
    }
}

void InitStemp(int width, int height, __half* s_temp, __half val)
{
    dim3 grid_size((width + 31) / 32, (height + 31) / 32);
    GPU_InitStemp<<<grid_size, dim3(32, 32)>>>(width, height, s_temp, val);
    //cudaDeviceSynchronize();
}

__global__ void InitSpectrum(
    Spectrum* spec,
    BGRu8* canvas,
    int width,
    int height
);

__global__ void UpdateH_shared(
    int height, 
    int width,
    __half* h_new,
    __half* h_old,
    __half* u_new,
    __half* u_old,
    __half* v_new,
    __half* v_old,
    unsigned char* cell
);

__global__ void UpdateUV_shared(
    int height, 
    int width,
    __half* h_new,
    __half* h_old,
    __half* u_new,
    __half* u_old,
    __half* v_new,
    __half* v_old,
    unsigned char* cell
);

__global__ void UpdateS(
    int height, 
    int width,
    int tank_dim_x,
    int tank_dim_y,
    __half* s,
    __half* s_temp,
    float* z
);

__global__ void EvaporateY(
    int height,
    int width,
	unsigned char* water_region_flag,
    __half* evap
);

__global__ void EvaporateXAbsorb(
    int height,
    int width,
    unsigned char* cell,
	__half* h_new,
	__half* s,
	float* z,
    __half* evap,
	unsigned char* water_region_flag
);

__global__ void UpdateCell(
    int height,
    int width,
    __half* h_new,
    __half* s,
    unsigned char* cell,
    unsigned char* water_region_flag
);

__global__ void UpdatePigment_Independent_5(
    int height,
    int width,
    __half* u_new,
    __half* v_new,
    __half* gks,
    __half* gk_temps,
    __half* dks,
    unsigned char* cell,
    float* z
);

__global__ void AdvectPigment(
    int height,
    int width,
    __half* u_new,
    __half* v_new,
    __half* gks,
    __half* gk_temps,
    __half* dks,
    unsigned char* cell,
    float* z
);

__global__ void Render(
    int height,
    int width,
    __half* gks,
    __half* dks,
    unsigned char* cell,
    Spectrum* spec,
    BGRu8* paper,
    BGRu8* canvas,
    BGRu8* output,
    float exposure,
    float saturation
);

__global__ void UpdateSpectrum(
    int height,
    int width,
    unsigned char* cell,
	Spectrum* spec,
	__half* gks,
	__half* dks
);

__host__ __device__ BGRu8 GetKmColor(KM km, float thickness, Spectrum sp);

__host__ __device__ float f2(float x, float k)
{
    return (log(k * x + 1.0 / 2.71828) + 1) / (log(k + 1.0 / 2.71828) + 1);
}


// Read a paper texture; it must cover the whole simulation canvas.
static cv::Mat LoadPaper(const std::string& path, int flags)
{
    cv::Mat img = cv::imread(path, flags);
    if(img.empty())
    {
        fprintf(stderr, "error: cannot read paper texture %s\n", path.c_str());
        exit(1);
    }
    return img;
}

std::shared_future<PaperTextures> LoadPaperTexturesAsync(
    const std::string& height_path, const std::string& image_path)
{
    return std::async(std::launch::async, [height_path, image_path] {
        std::future<cv::Mat> height = std::async(std::launch::async, LoadPaper, height_path, cv::IMREAD_GRAYSCALE);
        cv::Mat image = LoadPaper(image_path, cv::IMREAD_COLOR);
        return PaperTextures{height.get(), image};
    }).share();
}

static void CheckPaperSize(const cv::Mat& img, const char* what, int width, int height)
{
    if(img.cols < width || img.rows < height)
    {
        fprintf(stderr, "error: paper %s texture is %dx%d, smaller than the canvas %dx%d\n",
                what, img.cols, img.rows, width, height);
        exit(1);
    }
}

WatercolorSimulator::WatercolorSimulator(
    int _width,
    int _height,
    BGRu8* gpu_output_canvas,
    unsigned char* cell,
    unsigned char* water_region_flag,
    __half* h_old,
    __half* gks,
    const std::string& paper_height_path,
    const std::string& paper_image_path
) : WatercolorSimulator(_width, _height, gpu_output_canvas, cell, water_region_flag, h_old, gks,
                        LoadPaperTexturesAsync(paper_height_path, paper_image_path).get())
{
}

WatercolorSimulator::WatercolorSimulator(
    int _width,
    int _height,
    BGRu8* gpu_output_canvas,
    unsigned char* cell,
    unsigned char* water_region_flag,
    __half* h_old,
    __half* gks,
    const PaperTextures& paper_textures
)
{
    height = _height;
    width = _width;
    this->cell = cell;
    this->water_region_flag = water_region_flag;
    this->h_old = h_old;
    this->gks = gks;
    this->output = gpu_output_canvas;
    tick1 = 0;
    tick2 = 0;
    printf("watercolor simulation(width = %d, height = %d, PAPER_PADDING = %d)\n", width, height, PAPER_PADDING);

    TIME_BEGIN(simulation_memory);
    cudaMalloc((void**)&h_new, height * width * sizeof(__half));
    cudaMalloc((void**)&u_new, height * (width + 1) * sizeof(__half));
    cudaMalloc((void**)&u_old, height * (width + 1) * sizeof(__half));
    cudaMalloc((void**)&v_new, (height + 1) * width * sizeof(__half));
    cudaMalloc((void**)&v_old, (height + 1) * width * sizeof(__half));
    cudaMalloc((void**)&s, height * width * sizeof(__half));
    cudaMalloc((void**)&s_temp, height * width * sizeof(__half));
    cudaMalloc((void**)&z, height * width * sizeof(float));
    cudaMalloc((void**)&evap1, height * width * sizeof(__half));
    cudaMalloc((void**)&gk_temps, height * width * sizeof(__half) * 5);
    cudaMalloc((void**)&dks, height * width * sizeof(__half) * 5);
    cudaMalloc((void**)&spec, height * width * sizeof(Spectrum));
    cudaMalloc((void**)&canvas, height * width * sizeof(BGRu8));
    cudaMalloc((void**)&paper, height * width * sizeof(BGRu8));
    // cudaMalloc does not zero memory; layer 0 reads all of these.
    cudaMemset(h_new, 0, height * width * sizeof(__half));
    cudaMemset(u_new, 0, height * (width + 1) * sizeof(__half));
    cudaMemset(u_old, 0, height * (width + 1) * sizeof(__half));
    cudaMemset(v_new, 0, (height + 1) * width * sizeof(__half));
    cudaMemset(v_old, 0, (height + 1) * width * sizeof(__half));
    cudaMemset(s, 0, height * width * sizeof(__half));
    cudaMemset(s_temp, 0, height * width * sizeof(__half));
    cudaMemset(evap1, 0, height * width * sizeof(__half));
    cudaMemset(gk_temps, 0, height * width * sizeof(__half) * 5);
    cudaMemset(dks, 0, height * width * sizeof(__half) * 5);
    cudaMalloc((void**)&z_half, height * width * sizeof(__half));
    cudaMalloc((void**)&cell_alt, height * width);
    cudaMalloc((void**)&wrf_alt, height * width);
    cell_cur = cell;
    cell_nxt = cell_alt;
    wrf_cur = water_region_flag;
    wrf_nxt = wrf_alt;
    CHECK_CUDA_ERR(simulation_memory);
    TIME_END(simulation_memory);

    TIME_BEGIN(simulation_prepare_paper);
    {
        CheckPaperSize(paper_textures.height, "height", width, height);
        CheckPaperSize(paper_textures.image, "image", width, height);
        cv::Mat paper_height;
        cv::normalize(paper_textures.height(cv::Rect(0, 0, width, height)), paper_height, 255, 0, cv::NORM_MINMAX);
        cv::Mat paper_height_norm;
        paper_height.convertTo(paper_height_norm, CV_32FC1, 1 / 255.0);
        cudaMemcpy(z, ((float*)(paper_height_norm.data)), height * width * sizeof(float), cudaMemcpyHostToDevice);
        cv::Mat paper_img = paper_textures.image(cv::Rect(0, 0, width, height)).clone();
        cudaMemcpy(paper, paper_img.data, height * width * sizeof(BGRu8), cudaMemcpyHostToDevice);
    }
	TIME_END(simulation_prepare_paper);

    TIME_BEGIN(simulation_init);

    InitStemp(width, height, s_temp, __half(CAP_sigma * 0.6));

    unsigned int render_block_width = 32;
    unsigned int render_block_height = 32;
    render_block_size = dim3(render_block_width,render_block_height);
    render_grid_size = dim3((width + render_block_width - 1) / render_block_width, (height + render_block_height - 1) / render_block_height);

    InitSpectrum<<<render_grid_size, render_block_size>>>(
        spec,
        canvas,
        width,
        height
    );

    int swe_block_num_want = 64;

    swe_block_size = dim3(SWE_BLOCK_WIDTH, SWE_BLOCK_HEIGHT);
    swe_tank_dim_x = (width + SWE_TANK_WIDTH - 1) / SWE_TANK_WIDTH;
    swe_tank_dim_y = (height + SWE_TANK_HEIGHT - 1) / SWE_TANK_HEIGHT;
    int swe_tank_num = swe_tank_dim_x * swe_tank_dim_y;
    swe_block_num = min(swe_block_num_want == -1 ? swe_tank_num : swe_block_num_want, swe_tank_num);
    printf("SWE kernel : total=%d, have=%d, real=%d\n", swe_tank_num, swe_block_num_want, swe_block_num);

    int save_block_num_need = (height * width + SAVE_BLOCK_SIZE - 1) / SAVE_BLOCK_SIZE;
    int save_block_num = min(SAVE_BLOCK_NUM == -1 ? save_block_num_need : SAVE_BLOCK_NUM, save_block_num_need);
    printf("Save kernel : total=%d, have=%d, real=%d\n", save_block_num_need, SAVE_BLOCK_NUM, save_block_num);

    evap_grid_size = dim3((width + EVAP_BLOCK_WIDTH - 1) / EVAP_BLOCK_WIDTH, (height + EVAP_BLOCK_HEIGHT - 1) / EVAP_BLOCK_HEIGHT);
    evap_block_size = dim3(EVAP_BLOCK_WIDTH, EVAP_BLOCK_HEIGHT);
    printf("Evap kernel : [%d*%d] [%d*%d]\n", evap_grid_size.x, evap_grid_size.y, EVAP_BLOCK_WIDTH, EVAP_BLOCK_HEIGHT);

    pigment_grid_size = dim3((width + 30 - 1) / 30, (height + 30 - 1) / 30);
    std::cout<<pigment_grid_size.x<<","<<pigment_grid_size.y<<std::endl;
    pigment_block_size = dim3(32,32);
    pigment_grid_size_5 = dim3((width - 2 + 30 - 1) / 30, (height - 2 + 30 - 1) / 30, 5);  // now
    printf("pigment_grid_size_5 = (%d,%d,%d)\n", pigment_grid_size_5.x, pigment_grid_size_5.y, pigment_grid_size_5.z);
    pigment_grid_size_23 = dim3((width + 30 - 1) / 30, (height + 30 - 1) / 30, 2);

    grid_size_32 = dim3((width + 31) / 32, (height + 31) / 32);
    block_size_32 = dim3(32, 32);

    grid_size_uv_shared = dim3((width - 2 + 31) / 32, (height - 2 + 31) / 32);
    grid_size_uv_shared2 = dim3((width - 2 + 31) / 32, (height - 2 + 31) / 32, 2);

    fused_grid = dim3((width + 31) / 32, (height + 31) / 32);
    num_tiles = fused_grid.x * fused_grid.y;
    cudaMalloc((void**)&tile_flags, 2 * num_tiles);
    cudaMemset(tile_flags, 3, 2 * num_tiles);
    uv_grid_x = grid_size_uv_shared.x;
    uv_grid_y = grid_size_uv_shared.y;
    InitZHalf();

    TIME_END(simulation_init);
}

void WatercolorSimulator::SelectBuffers()
{
    if(tick1 % 2 == 0)
    {
        h1 = h_new;
        h2 = h_old;
        u1 = u_new;
        u2 = u_old;
        v1 = v_new;
        v2 = v_old;
        s1 = s;
        s2 = s_temp;
    }
    else
    {
        h1 = h_old;
        h2 = h_new;
        u1 = u_old;
        u2 = u_new;
        v1 = v_old;
        v2 = v_new;
        s1 = s_temp;
        s2 = s;
    }
}

void WatercolorSimulator::SimulationReference()
{
    SelectBuffers();

    UpdateH_shared<<<grid_size_32, block_size_32>>>(
        height,
        width,
        h1,
        h2,
        u1,
        u2,
        v1,
        v2,
        cell
    );

    UpdateUV_shared<<<grid_size_uv_shared, block_size_32>>>(
        height,
        width,
        h1,
        h2,
        u1,
        u2,
        v1,
        v2,
        cell
    );

    UpdateS<<<swe_block_num, swe_block_size>>>(
        height,
        width,
        swe_tank_dim_x,
        swe_tank_dim_y,
        s1,
        s2,
        z
    );

    EvaporateY<<<evap_grid_size, evap_block_size>>>(
        height,
        width,
        water_region_flag,
        evap1
    );
    EvaporateXAbsorb<<<evap_grid_size, evap_block_size>>>(
        height,
        width,
        cell,
        h1,
        s1,
        z,
        evap1,
        water_region_flag
    );

    UpdateCell<<<evap_grid_size, evap_block_size>>>(
        height,
        width,
        h1,
        s1,
        cell,
        water_region_flag
    );
    

    if(tick1 % 2 == 0)
    {
        if(tick2 % 2 == 0)
        {
            gk1 = gks;
            gk2 = gk_temps;
        }
        else
        {
            gk1 = gk_temps;
            gk2 = gks;
        }
        UpdatePigment_Independent_5<<<pigment_grid_size_5, pigment_block_size>>>(
            height,
            width,
            u1,
            v1,
            gk1,
            gk2,
            dks,
            cell,
            z
        );
        /*AdvectPigment<<<pigment_grid_size_5, pigment_block_size>>>(
            height,
            width,
            u1,
            v1,
            gk1,
            gk2,
            dks,
            cell,
            z
        );*/
        
        tick2++;
    }

    
    tick1++;
}

void WatercolorSimulator::Dry()
{
    Flush();
    printf("dry!!!!!!!!\n");
    /*Render<<<render_grid_size, render_block_size>>>(
        height,
        width,
        gk1,
        dks,
        cell,
        spec,
        paper,
        canvas,
        output
    );*/
    UpdateSpectrum<<<render_grid_size, render_block_size>>>(
        height,
        width,
        cell,
        spec,
        gks,
        dks
    );
    cudaMemset(cell, BLOCK, height * width * sizeof(unsigned char));
    cudaMemset(h_new, 0, height * width * sizeof(__half));
    cudaMemset(h_old, 0, height * width * sizeof(__half));
    cudaMemset(u_new, 0, height * (width + 1) * sizeof(__half));
    cudaMemset(u_old, 0, height * (width + 1) * sizeof(__half));
    cudaMemset(v_new, 0, (height + 1) * width * sizeof(__half));
    cudaMemset(v_old, 0, (height + 1) * width * sizeof(__half));
    cudaMemset(s, 0, height * width * sizeof(__half));
    cudaMemset(gks, 0, height * width * sizeof(__half) * 5);
    cudaMemset(gk_temps, 0, height * width * sizeof(__half) * 5);
    cudaMemset(dks, 0, height * width * sizeof(__half) * 5);
    //cudaMemset(water_region_flag, 0, height * width * sizeof(unsigned char));
}

void WatercolorSimulator::ResetS(int flag)
{
    if(flag == 1)
    {
        InitStemp(width, height, s_temp, __half(CAP_sigma * 0.6));
    }
    else
    {
        cudaMemset(s_temp, 0, height * width * sizeof(__half));
    }
}

void WatercolorSimulator::Rendering(float exposure, float saturation)
{
    Flush();
    Render<<<render_grid_size, render_block_size>>>(
        height,
        width,
        gk1,
        dks,
        cell,
        spec,
        paper,
        canvas,
        output,
        exposure,
        saturation
    );
}


__global__ void InitSpectrum(
    Spectrum* spec,
    BGRu8* canvas,
    int width,
    int height
)
{
    int pixel_idx_x = blockIdx.x * blockDim.x + threadIdx.x;
    int pixel_idx_y = blockIdx.y * blockDim.y + threadIdx.y;

    if(pixel_idx_x >= 0 && pixel_idx_x <= width - 1 && pixel_idx_y >= 0 && pixel_idx_y <= height - 1)
    {
        spec[pixel_idx_y * width + pixel_idx_x].Rr = 1;
        spec[pixel_idx_y * width + pixel_idx_x].Rg = 1;
        spec[pixel_idx_y * width + pixel_idx_x].Rb = 1;
        canvas[pixel_idx_y * width + pixel_idx_x] = {255,255,255};
    }
}

__global__ void UpdateH_shared(
    int height, 
    int width,
    __half* h_new,
    __half* h_old,
    __half* u_new,
    __half* u_old,
    __half* v_new,
    __half* v_old,
    unsigned char* cell
)
{
    __shared__ __half h[34][34];
    __shared__ __half u[32][33];
    __shared__ __half v[33][33];

    int block_idx = blockIdx.y * gridDim.x + blockIdx.x;
    int thread_idx = threadIdx.y * blockDim.x + threadIdx.x;

    int pidx_x = blockIdx.x * 32 + threadIdx.x + 1;  //one offset
    int pidx_y = blockIdx.y * 32 + threadIdx.y + 1;
    unsigned char this_cell = BLOCK;

    if(pidx_x >= 1 && pidx_x <= width - 2 && pidx_y >= 1 && pidx_y <= height - 2)
    {
        h[threadIdx.y + 1][threadIdx.x + 1] = h_old[pidx_y * width + pidx_x];
        u[threadIdx.y][threadIdx.x] = u_old[pidx_y * (width + 1) + pidx_x];
        v[threadIdx.y][threadIdx.x] = v_old[pidx_y * width + pidx_x];
        this_cell = cell[pidx_y * width + pidx_x];
    }
    else
    {
        h[threadIdx.y + 1][threadIdx.x + 1] = 0;
        u[threadIdx.y][threadIdx.x] = 0;
        v[threadIdx.y][threadIdx.x] = 0;
    }
    if(threadIdx.y == 0)
    {
        if(pidx_x <= width - 1)
            h[0][threadIdx.x + 1] = h_old[(pidx_y - 1) * width + pidx_x];
        else
            h[0][threadIdx.x + 1] = 0;
    }
    else if(threadIdx.y == 31)
    {
        if(pidx_y + 1 <= height - 1 && pidx_x <= width - 1)
        {
            h[33][threadIdx.x + 1] = h_old[(pidx_y + 1) * width + pidx_x];
            v[32][threadIdx.x] = v_old[(pidx_y + 1) * width + pidx_x];
        }
        else
        {
            h[33][threadIdx.x + 1] = 0;
            v[32][threadIdx.x] = 0;
        }
    }
    else if(threadIdx.y == 1)
    {
        if(blockIdx.y * 32 + threadIdx.x + 1 <= height - 1)
            h[threadIdx.x + 1][0] = h_old[(blockIdx.y * 32 + threadIdx.x + 1) * width + blockIdx.x * 32];
        else
            h[threadIdx.x + 1][0] = 0;
    }
    else if(threadIdx.y == 30)
    {
        if(blockIdx.y * 32 + threadIdx.x + 1 <= height - 1 && blockIdx.x * 32 + 33 <= width - 1)
        {
            h[threadIdx.x + 1][33] = h_old[(blockIdx.y * 32 + threadIdx.x + 1) * width + blockIdx.x * 32 + 33];
            u[threadIdx.x][32] = u_old[(blockIdx.y * 32 + threadIdx.x + 1) * (width + 1) + blockIdx.x * 32 + 33];
        }
        else
        {
            h[threadIdx.x + 1][33] = 0;
            u[threadIdx.x][32] = 0;
        }
    }
    __syncthreads();


    if(this_cell == WATER || this_cell == FREE)
    {
        if(pidx_x >= 1 && pidx_x <= width - 2 && pidx_y >= 1 && pidx_y <= height - 2)
        {
            __half p_i_p_half_j_old = u[threadIdx.y][threadIdx.x + 1] * (__hge(u[threadIdx.y][threadIdx.x + 1], 0) ? h[threadIdx.y + 1][threadIdx.x + 1] : h[threadIdx.y + 1][threadIdx.x + 2]);
            __half p_i_n_half_j_old = u[threadIdx.y][threadIdx.x] * (__hge(u[threadIdx.y][threadIdx.x], 0) ? h[threadIdx.y + 1][threadIdx.x] : h[threadIdx.y + 1][threadIdx.x + 1]);
            __half q_i_j_p_half_old = v[threadIdx.y + 1][threadIdx.x] * (__hge(v[threadIdx.y + 1][threadIdx.x], 0) ? h[threadIdx.y + 1][threadIdx.x + 1] : h[threadIdx.y + 2][threadIdx.x + 1]);
            __half q_i_j_n_half_old = v[threadIdx.y][threadIdx.x] * (__hge(v[threadIdx.y][threadIdx.x], 0) ? h[threadIdx.y][threadIdx.x + 1] : h[threadIdx.y + 1][threadIdx.x + 1]);
            h_new[pidx_y * width + pidx_x] = h[threadIdx.y + 1][threadIdx.x + 1] - __half(dt / SWE_dx) * (p_i_p_half_j_old - p_i_n_half_j_old) - __half(dt / SWE_dy) * (q_i_j_p_half_old - q_i_j_n_half_old);
        }
    }
}

__global__ void UpdateUV_shared(
    int height, 
    int width,
    __half* h_new,
    __half* h_old,
    __half* u_new,
    __half* u_old,
    __half* v_new,
    __half* v_old,
    unsigned char* cell
)
{
    __shared__ __half h[35][35];
    __shared__ __half hn[35][35];
    __shared__ __half u[35][34];
    __shared__ __half v[34][35];
    __shared__ unsigned char c[35][35];

    int block_idx = blockIdx.y * gridDim.x + blockIdx.x;
    int thread_idx = threadIdx.y * blockDim.x + threadIdx.x;

    int i = threadIdx.x + 2;
    int j = threadIdx.y + 2;
    unsigned char update_flag = 0x03;
    __half u_new_out = 0;
    __half v_new_out = 0;

    int pidx_x = blockIdx.x * 32 + threadIdx.x + 1; // one offset
    int pidx_y = blockIdx.y * 32 + threadIdx.y + 1;

    for(int idx = threadIdx.y * 32 + threadIdx.x; idx < 35 * 35; idx += 1024)
    {
        int idx_y = idx / 35;
        int idx_x = idx % 35;
        int pidx_y = (int)(blockIdx.y) * 32 - 1 + idx_y;
        int pidx_x = (int)(blockIdx.x) * 32 - 1 + idx_x;
        if(pidx_x >= 0 && pidx_x <= width - 1 && pidx_y >= 0 && pidx_y <= height - 1)
        {
            h[idx_y][idx_x] = h_old[pidx_y * width + pidx_x];
            hn[idx_y][idx_x] = h_new[pidx_y * width + pidx_x];
            c[idx_y][idx_x] = cell[pidx_y * width + pidx_x];
            if(idx_x - 1 >= 0)
                u[idx_y][idx_x - 1] = u_old[pidx_y * (width + 1) + pidx_x];
            if(idx_y - 1 >= 0)
                v[idx_y - 1][idx_x] = v_old[pidx_y * width + pidx_x];
        }
        else
        {
            h[idx_y][idx_x] = 0;
            hn[idx_y][idx_x] = 0;
            c[idx_y][idx_x] = BLOCK;
            if(idx_x - 1 >= 0)
                u[idx_y][idx_x - 1] = 0;
            if(idx_y - 1 >= 0)
                v[idx_y - 1][idx_x] = 0;
        }
    }
    __syncthreads();

    if(c[j][i] == BLOCK || c[j][i] == DAMP)
    {
        update_flag = 0;
    }
    else
    {
        if(c[j][i-1] == BLOCK || c[j][i-1] == DAMP)
        {
            update_flag &= ~0x02;
        }
        if(c[j-1][i] == BLOCK || c[j-1][i] == DAMP)
        {
            update_flag &= ~0x01;
        }
    }
    if(pidx_x == 1) update_flag &= ~0x02;
    if(pidx_y == 1) update_flag &= ~0x01; 

    if(update_flag & 0x02) // update u
    {
        if(!__heq((hn[j][i] + hn[j][i - 1]) / __half(2), 0))
        {
            __half q_i_p_1_j_p_half_old = v[j][i] * (__hge(v[j][i], 0) ? h[j][i] : h[j + 1][i]);
            __half q_i_j_p_half_old = v[j][i - 1] * (__hge(v[j][i - 1], 0) ? h[j][i - 1] : h[j + 1][i - 1]);
            __half q_i_p_1_j_n_half_old = v[j - 1][i] * (__hge(v[j - 1][i], 0) ? h[j - 1][i] : h[j][i]);
            __half q_i_j_n_half_old = v[j - 1][i - 1] * (__hge(v[j - 1][i - 1], 0) ? h[j - 1][i - 1] : h[j][i - 1]);
            __half q_i_p_half_j_p_half_old = (q_i_p_1_j_p_half_old + q_i_j_p_half_old) / __half(2);
			__half q_i_p_half_j_n_half_old = (q_i_p_1_j_n_half_old + q_i_j_n_half_old) / __half(2);
            __half quy = q_i_p_half_j_p_half_old * (__hge(q_i_p_half_j_p_half_old, 0) ? u[j][i - 1] : u[j + 1][i - 1])
			          - q_i_p_half_j_n_half_old * (__hge(q_i_p_half_j_n_half_old, 0) ? u[j - 1][i - 1] : u[j][i - 1]);

            __half p_i_p_3half_j_old = u[j][i] * (__hge(u[j][i], 0) ? h[j][i] : h[j][i + 1]);
            __half p_i_p_half_j_old = u[j][i - 1] * (__hge(u[j][i - 1], 0) ? h[j][i - 1] : h[j][i]);
            __half p_i_n_half_j_old = u[j][i - 2] * (__hge(u[j][i - 2], 0) ? h[j][i - 2] : h[j][i - 1]);
            __half p_i_p_1_j_old = (p_i_p_3half_j_old + p_i_p_half_j_old) / __half(2);
            __half p_i_j_old = (p_i_p_half_j_old + p_i_n_half_j_old) / __half(2);
            __half pux = p_i_p_1_j_old * (__hge(p_i_p_1_j_old, 0) ? u[j][i - 1] : u[j][i])
                      - p_i_j_old * (__hge(p_i_j_old, 0) ? u[j][i - 2] : u[j][i - 1]);

			u_new_out = (((h[j][i - 1] + h[j][i]) / __half(2)) * u[j][i - 1] 
                      - __half(dt / SWE_dy) * quy 
                      - __half(dt / SWE_dx) * (pux + __half(0.5 * SWE_g) * (hn[j][i] * hn[j][i] - hn[j][i - 1] * hn[j][i - 1])) 
                      - __half(dt / SWE_dx * SWE_g) * ((hn[j][i] + hn[j][i - 1]) / __half(2.0f)) * __half(SWE_incline_x)
                        ) / (((hn[j][i] + hn[j][i - 1]) / __half(2.0f)) + __half(dt * SWE_f / 8) * __habs(u[j][i - 1]));
        }
    }
    
    if(update_flag & 0x01) // update v
    {
        if(!__heq((hn[j][i] + hn[j - 1][i]) / __half(2), 0))
        {
            __half p_i_p_half_j_p_1_old = u[j][i] * (__hge(u[j][i], 0) ? h[j][i] : h[j][i + 1]);
			__half p_i_p_half_j_old = u[j - 1][i] * (__hge(u[j - 1][i], 0) ? h[j - 1][i] : h[j - 1][i + 1]);
			__half p_i_n_half_j_p_1_old = u[j][i - 1] * (__hge(u[j][i - 1], 0) ? h[j][i - 1] : h[j][i]);
			__half p_i_n_half_j_old = u[j - 1][i - 1] * (__hge(u[j - 1][i - 1], 0) ? h[j - 1][i - 1] : h[j - 1][i]);
			__half p_i_p_half_j_p_half_old = (p_i_p_half_j_p_1_old + p_i_p_half_j_old) / __half(2);
			__half p_i_n_half_j_p_half_old = (p_i_n_half_j_p_1_old + p_i_n_half_j_old) / __half(2);
            __half pvx = p_i_p_half_j_p_half_old * (__hge(p_i_p_half_j_p_half_old, 0) ? v[j - 1][i] : v[j - 1][i + 1])
			           - p_i_n_half_j_p_half_old * (__hge(p_i_n_half_j_p_half_old, 0) ? v[j - 1][i - 1] : v[j - 1][i]);
            
            __half q_i_j_p_3half_old = v[j][i] * (__hge(v[j][i], 0) ? h[j][i] : h[j + 1][i]);
			__half q_i_j_p_half_old = v[j - 1][i] * (__hge(v[j - 1][i], 0) ? h[j - 1][i] : h[j][i]);
			__half q_i_j_n_half_old = v[j - 2][i] * (__hge(v[j - 2][i], 0) ? h[j - 2][i] : h[j - 1][i]);
			__half q_i_j_p_1_old = (q_i_j_p_3half_old + q_i_j_p_half_old) / __half(2);
			__half q_i_j_old = (q_i_j_p_half_old + q_i_j_n_half_old) / __half(2);
			__half qvy = q_i_j_p_1_old * (__hge(q_i_j_p_1_old, 0) ? v[j - 1][i] : v[j][i])
			           - q_i_j_old * (__hge(q_i_j_old, 0) ? v[j - 2][i] : v[j - 1][i]);

            v_new_out = (((h[j - 1][i] + h[j][i]) / __half(2)) * v[j - 1][i]
                        - __half(dt / SWE_dx) * pvx 
                        - __half(dt / SWE_dy) * (qvy + __half(0.5 * SWE_g) * (hn[j][i] * hn[j][i] - hn[j - 1][i] * hn[j - 1][i]))
                        - __half(dt / SWE_dy * SWE_g) * ((hn[j][i] + hn[j - 1][i]) / __half(2.0f)) * __half(SWE_incline_y)
                    ) / (((hn[j][i] + hn[j - 1][i]) / __half(2.0f)) + __half(dt * SWE_f / 8) * __habs(v[j - 1][i]));
        }
    }

    u_new[pidx_y * (width + 1) + pidx_x] = u_new_out;
    v_new[pidx_y * width + pidx_x] = v_new_out;
}

__global__ void UpdateS(
    int height, 
    int width,
    int tank_dim_x,
    int tank_dim_y,
    __half* s,
    __half* s_temp,
    float* z
)
{
    //int block_idx = blockIdx.y * gridDim.x + blockIdx.x;
    //int thread_idx = threadIdx.y * blockDim.x + threadIdx.x;

    for(int tank_idx = blockIdx.y * gridDim.x + blockIdx.x; tank_idx < tank_dim_x * tank_dim_y; tank_idx += gridDim.x)
    {
        for(int grid_idx = threadIdx.y * blockDim.x + threadIdx.x; grid_idx < SWE_TANK_HEIGHT * SWE_TANK_WIDTH; grid_idx += SWE_BLOCK_HEIGHT * SWE_BLOCK_WIDTH)
        {
            int grid_idx_x = tank_idx % tank_dim_x * SWE_TANK_WIDTH + grid_idx % SWE_TANK_WIDTH + 1;
            int grid_idx_y = tank_idx / tank_dim_x * SWE_TANK_HEIGHT + grid_idx / SWE_TANK_WIDTH + 1;
            if(grid_idx_x < width - 1 && grid_idx_y < height - 1)
            {
                //update s
                __half s_this = s_temp[grid_idx_y * width + grid_idx_x];
                __half s_that = s_temp[(grid_idx_y - 1) * width + grid_idx_x];
                __half z_this = z[grid_idx_y * width + grid_idx_x];
                __half z_that = z[(grid_idx_y - 1) * width + grid_idx_x];
                __half s_this_new = s_this;
                if(__hge(s_this, CAP_epsilon) && __hgt(s_this, s_that) && __hge(s_that, CAP_delta))
                {
                    s_this_new -= __hmax(0, __hmin(s_this - s_that, z_that * __half(C_MAX - C_MIN) + __half(C_MIN) - s_that) / __half(4.0));
                }
                else if(__hge(s_that, CAP_epsilon) && __hgt(s_that, s_this) && __hge(s_this, CAP_delta))
                {
                    s_this_new += __hmax(0, __hmin(s_that - s_this, z_this * __half(C_MAX - C_MIN) + __half(C_MIN) - s_this) / __half(4.0));
                }
                s_that = s_temp[(grid_idx_y + 1) * width + grid_idx_x];
                z_that = z[(grid_idx_y + 1) * width + grid_idx_x];
                if(__hge(s_this, CAP_epsilon) && __hgt(s_this, s_that) && __hge(s_that, CAP_delta))
                {
                    s_this_new -= __hmax(0, __hmin(s_this - s_that, z_that * __half(C_MAX - C_MIN) + __half(C_MIN) - s_that) / __half(4.0));
                }
                else if(__hge(s_that, CAP_epsilon) && __hgt(s_that, s_this) && __hge(s_this, CAP_delta))
                {
                    s_this_new += __hmax(0, __hmin(s_that - s_this, z_this * __half(C_MAX - C_MIN) + __half(C_MIN) - s_this) / __half(4.0));
                }
                s_that = s_temp[grid_idx_y * width + grid_idx_x - 1];
                z_that = z[grid_idx_y * width + grid_idx_x - 1];
                if(__hge(s_this, CAP_epsilon) && __hgt(s_this, s_that) && __hge(s_that, CAP_delta))
                {
                    s_this_new -= __hmax(0, __hmin(s_this - s_that, z_that * __half(C_MAX - C_MIN) + __half(C_MIN) - s_that) / __half(4.0));
                }
                else if(__hge(s_that, CAP_epsilon) && __hgt(s_that, s_this) && __hge(s_this, CAP_delta))
                {
                    s_this_new += __hmax(0, __hmin(s_that - s_this, z_this * __half(C_MAX - C_MIN) + __half(C_MIN) - s_this) / __half(4.0));
                }
                s_that = s_temp[grid_idx_y * width + grid_idx_x + 1];
                z_that = z[grid_idx_y * width + grid_idx_x + 1];
                if(__hge(s_this, CAP_epsilon) && __hgt(s_this, s_that) && __hge(s_that, CAP_delta))
                {
                    s_this_new -= __hmax(0, __hmin(s_this - s_that, z_that * __half(C_MAX - C_MIN) + __half(C_MIN) - s_that) / __half(4.0));
                }
                else if(__hge(s_that, CAP_epsilon) && __hgt(s_that, s_this) && __hge(s_this, CAP_delta))
                {
                    s_this_new += __hmax(0, __hmin(s_that - s_this, z_this * __half(C_MAX - C_MIN) + __half(C_MIN) - s_this) / __half(4.0));
                }
                s[grid_idx_y * width + grid_idx_x] = s_this_new;

                //debug[grid_idx_y * width + grid_idx_x] = {255,0,0};
            }
        }
    }   
}

__global__ void EvaporateY(
    int height,
    int width,
	unsigned char* water_region_flag,
    __half* evap
)
{
    __shared__ __half evap1[EVAP_BLOCK_HEIGHT + 8][EVAP_BLOCK_WIDTH + 8];

    int thread_idx = threadIdx.y * blockDim.x + threadIdx.x;
    int pixel_idx = (blockIdx.y * blockDim.y + threadIdx.y) * width + blockIdx.x * blockDim.x + threadIdx.x;
    
    
    for(int i = thread_idx; i < (EVAP_BLOCK_WIDTH + 8) * (EVAP_BLOCK_HEIGHT + 8); i += EVAP_BLOCK_WIDTH * EVAP_BLOCK_HEIGHT)
    {
        if(i < (EVAP_BLOCK_WIDTH + 8) * (EVAP_BLOCK_HEIGHT + 8))
        {
            int pixel_idx_x = blockIdx.x * blockDim.x - 4 + i % (EVAP_BLOCK_WIDTH + 8);
            int pixel_idx_y = (blockIdx.y * blockDim.y - 4 + i / (EVAP_BLOCK_WIDTH + 8));
            if(pixel_idx_x >= 0 && pixel_idx_x <= width - 1 && pixel_idx_y >= 0 && pixel_idx_y <= height - 1)
                evap1[i / (EVAP_BLOCK_WIDTH + 8)][i % (EVAP_BLOCK_WIDTH + 8)] = __half(water_region_flag[pixel_idx_y * width + pixel_idx_x]);
            else
                evap1[i / (EVAP_BLOCK_WIDTH + 8)][i % (EVAP_BLOCK_WIDTH + 8)] = 0.0f;
        }
    }
    __syncthreads();
    evap[pixel_idx] = evap1[threadIdx.y + 4 - 4][threadIdx.x + 4] * __half(0.1109038212717001f) +
                      evap1[threadIdx.y + 4 - 3][threadIdx.x + 4] * __half(0.1110591953579631f) + 
                      evap1[threadIdx.y + 4 - 2][threadIdx.x + 4] * __half(0.1111703101014332f) +
                      evap1[threadIdx.y + 4 - 1][threadIdx.x + 4] * __half(0.1112370323021526f) +
                      evap1[threadIdx.y + 4    ][threadIdx.x + 4] * __half(0.1112592819335020f) + 
                      evap1[threadIdx.y + 4 + 1][threadIdx.x + 4] * __half(0.1112370323021526f) + 
                      evap1[threadIdx.y + 4 + 2][threadIdx.x + 4] * __half(0.1111703101014332f) + 
                      evap1[threadIdx.y + 4 + 3][threadIdx.x + 4] * __half(0.1110591953579631f) +
                      evap1[threadIdx.y + 4 + 4][threadIdx.x + 4] * __half(0.1109038212717001f);
}

__global__ void EvaporateXAbsorb(
    int height,
    int width,
    unsigned char* cell,
	__half* h_new,
	__half* s,
	float* z,
    __half* evap,
	unsigned char* water_region_flag
)
{
    __shared__ __half evap1[EVAP_BLOCK_HEIGHT + 8][EVAP_BLOCK_WIDTH + 8];

    int pixel_idx = (blockIdx.y * blockDim.y + threadIdx.y) * width + blockIdx.x * blockDim.x + threadIdx.x; 
    int thread_idx = threadIdx.y * blockDim.x + threadIdx.x;

    unsigned char this_cell = cell[pixel_idx];
    __half h_new_this = h_new[pixel_idx];
    
    for(int i = thread_idx; i < (EVAP_BLOCK_WIDTH + 8) * (EVAP_BLOCK_HEIGHT + 8); i += EVAP_BLOCK_WIDTH * EVAP_BLOCK_HEIGHT)
    {
        if(i < (EVAP_BLOCK_WIDTH + 8) * (EVAP_BLOCK_HEIGHT + 8))
        {
            int pixel_idx_x = blockIdx.x * blockDim.x - 4 + i % (EVAP_BLOCK_WIDTH + 8);
            int pixel_idx_y = (blockIdx.y * blockDim.y - 4 + i / (EVAP_BLOCK_WIDTH + 8));
            if(pixel_idx_x >= 0 && pixel_idx_x <= width - 1 && pixel_idx_y >= 0 && pixel_idx_y <= height - 1)
                evap1[i / (EVAP_BLOCK_WIDTH + 8)][i % (EVAP_BLOCK_WIDTH + 8)] = evap[pixel_idx_y * width + pixel_idx_x];
            else
                evap1[i / (EVAP_BLOCK_WIDTH + 8)][i % (EVAP_BLOCK_WIDTH + 8)] = 0.0f;
        }
    }
    __syncthreads();
    __half evap_this = evap1[threadIdx.y + 4][threadIdx.x + 4 - 4] * __half(0.1109038212717001f) +
                       evap1[threadIdx.y + 4][threadIdx.x + 4 - 3] * __half(0.1110591953579631f) + 
                       evap1[threadIdx.y + 4][threadIdx.x + 4 - 2] * __half(0.1111703101014332f) +
                       evap1[threadIdx.y + 4][threadIdx.x + 4 - 1] * __half(0.1112370323021526f) +
                       evap1[threadIdx.y + 4][threadIdx.x + 4    ] * __half(0.1112592819335020f) + 
                       evap1[threadIdx.y + 4][threadIdx.x + 4 + 1] * __half(0.1112370323021526f) + 
                       evap1[threadIdx.y + 4][threadIdx.x + 4 + 2] * __half(0.1111703101014332f) + 
                       evap1[threadIdx.y + 4][threadIdx.x + 4 + 3] * __half(0.1110591953579631f) +
                       evap1[threadIdx.y + 4][threadIdx.x + 4 + 4] * __half(0.1109038212717001f);

    evap_this = (__half(1) - evap_this) * __float2half(water_region_flag[pixel_idx]);
    evap_this = h_new_this * __half(SWE_eta_water) * (evap_this * __half(1 - SWE_eta_water_const) + __half(SWE_eta_water_const));
    
    __half s_out = s[pixel_idx];

    if(this_cell == WATER)
    {
        __half ds = __half(ABSORB) / (evap_this + __half(ABSORB)) * __hmin(evap_this + __half(ABSORB), h_new_this);
        s_out += __hmin(__half(z[pixel_idx]) * __half(C_MAX - C_MIN) + __half(C_MIN) - s_out, ds);
        h_new_this -= __hmin(evap_this + __half(ABSORB), h_new_this);
    }
    else if(this_cell == FREE)
    {
        s_out -= __hmin(s_out, SWE_EVAP_FREE); 
    }
    else if(this_cell == DAMP)
    {
        s_out -= __hmin(s_out, SWE_EVAP_DAMP); 
    }

    h_new[pixel_idx] = h_new_this;
    s[pixel_idx] = s_out;
}

__global__ void UpdateCell(
    int height,
    int width,
    __half* h_new,
    __half* s,
    unsigned char* cell,
    unsigned char* water_region_flag
)
{
    int pixel_idx = (blockIdx.y * blockDim.y + threadIdx.y) * width + blockIdx.x * blockDim.x + threadIdx.x; 

    __half h_this = h_new[pixel_idx];
    __half s_this = s[pixel_idx];

    if(__heq(h_this, 0) && __hlt(s_this, CAP_delta))
    {
        cell[pixel_idx] = BLOCK;
        water_region_flag[pixel_idx] = 0;
    }
    else if(!__heq(h_this, 0))
    {
        cell[pixel_idx] = WATER;
        water_region_flag[pixel_idx] = 1;
    }
    else if(__heq(h_this, 0))
    {
        if(__hge(s_this, CAP_sigma))
        {
            cell[pixel_idx] = FREE;
            water_region_flag[pixel_idx] = 0;
        }
        else if(__hge(s_this, CAP_delta))
        {
            cell[pixel_idx] = DAMP;
            water_region_flag[pixel_idx] = 0;
        }
    }
}

__global__ void UpdatePigment_Independent_5(
    int height,
    int width,
    __half* u_new,
    __half* v_new,
    __half* gks,
    __half* gk_temps,
    __half* dks,
    unsigned char* cell,
    float* z
)
{
    __shared__ __half u[32][33];
    __shared__ __half v[33][32];
    __shared__ __half w[32][33];

    int pixel_idx_x = blockIdx.x * 30 + threadIdx.x - 1 + 1;
    int pixel_idx_y = blockIdx.y * 30 + threadIdx.y - 1 + 1;
    unsigned char cell_this = BLOCK;
    __half z_this = 0.0f;
    __half* gk = gks + (int)(blockIdx.z) * height * width;
    __half* gk_temp = gk_temps + (int)(blockIdx.z) * height * width;
    __half* dk = dks + (int)(blockIdx.z) * height * width;
    __half gk_new = 0.0f;
    __half gk_old = 0.0f;
    int pixel_idx = pixel_idx_y * width + pixel_idx_x;

    if(pixel_idx_x >= 1 && pixel_idx_x <= width - 2 && pixel_idx_y >= 1 && pixel_idx_y <= height - 2)
    {
        u[threadIdx.y][threadIdx.x] = u_new[pixel_idx_y * (width + 1) + pixel_idx_x];
        v[threadIdx.y][threadIdx.x] = v_new[pixel_idx];
        cell_this = cell[pixel_idx];
        z_this = z[pixel_idx];
    }
    else
    {
        u[threadIdx.y][threadIdx.x] = 0.0f;
        v[threadIdx.y][threadIdx.x] = 0.0f;
    }
    if(threadIdx.y == 0)
    {
        if(blockIdx.x * 30 + 30 + 2 <= width - 1 && blockIdx.y * 30 + threadIdx.x <= height - 2)
            u[threadIdx.x][32] = u_new[(blockIdx.y * 30 + threadIdx.x) * (width + 1) + blockIdx.x * 30 + 32];
        else
            u[threadIdx.x][32] = 0.0f;
    }
    else if(threadIdx.y == 1)
    {
        if(blockIdx.y * 30 + 32 <= height - 1 && blockIdx.x * 30 + threadIdx.x <= width - 2)
            v[32][threadIdx.x] = v_new[(blockIdx.y * 30 + 32) * width + blockIdx.x * 30 + threadIdx.x];
        else
            v[32][threadIdx.x] = 0.0f;
    }

    if(cell_this == WATER && pixel_idx_x >= 1 && pixel_idx_x <= width - 2 && pixel_idx_y >= 1 && pixel_idx_y <= height - 2)
    {
        gk_old = gk[pixel_idx];
        gk_new = gk_old;
    }

    __syncthreads();

    __half abs_uv_sum = - __hmin(u[threadIdx.y][threadIdx.x], 0)
                        + __hmax(u[threadIdx.y][threadIdx.x + 1], 0)
                        - __hmin(v[threadIdx.y][threadIdx.x], 0)
                        + __hmax(v[threadIdx.y + 1][threadIdx.x], 0);

    if(cell_this != WATER)
    {
        w[threadIdx.y][threadIdx.x] = 0.0f;
    }
    else
    {
        if(__hgt(abs_uv_sum, 1.0f))
        {
            w[threadIdx.y][threadIdx.x] = gk_old / abs_uv_sum;
        }
        else
        {
            w[threadIdx.y][threadIdx.x] = gk_old;
            gk_old *= abs_uv_sum;
        }
    }

    __syncthreads();

    if(cell_this == WATER && threadIdx.x >= 1 && threadIdx.x <= 30 && threadIdx.y >= 1 && threadIdx.y <= 30)
    {
        if(pixel_idx_x >= 1 && pixel_idx_x <= width - 2 && pixel_idx_y >= 1 && pixel_idx_y <= height - 2)
        {
            gk_new += __hmax(u[threadIdx.y][threadIdx.x] * w[threadIdx.y][threadIdx.x - 1], 0) 
                    - __hmin(u[threadIdx.y][threadIdx.x + 1] * w[threadIdx.y][threadIdx.x + 1], 0) 
                    + __hmax(v[threadIdx.y][threadIdx.x] * w[threadIdx.y - 1][threadIdx.x], 0) 
                    - __hmin(v[threadIdx.y + 1][threadIdx.x] * w[threadIdx.y + 1][threadIdx.x], 0);

            gk_new -= gk_old;

            __half dk_this = dk[pixel_idx];
            __half delta_down = gk_new * (__half(1) - z_this * __half(SWE_gamma)) * __half(SWE_rou);
            __half delta_up = dk_this * (__half(1) + (z_this - __half(1)) * __half(SWE_gamma)) * __half(SWE_rou / SWE_omega);
            dk[pixel_idx] = dk_this + delta_down - delta_up;
            gk_temp[pixel_idx] = gk_new - delta_down + delta_up;
        }
    }    
}

__global__ void AdvectPigment(
    int height,
    int width,
    __half* u_new,
    __half* v_new,
    __half* gks,
    __half* gk_temps,
    __half* dks,
    unsigned char* cell,
    float* z
)
{
    __shared__ __half u[32][33];
    __shared__ __half v[33][32];

    int pixel_idx_x = blockIdx.x * 30 + threadIdx.x - 1 + 1;
    int pixel_idx_y = blockIdx.y * 30 + threadIdx.y - 1 + 1;
    unsigned char cell_this = BLOCK;
    __half z_this = 0.0f;
    __half* gk = gks + (int)(blockIdx.z) * height * width;
    __half* gk_temp = gk_temps + (int)(blockIdx.z) * height * width;
    __half* dk = dks + (int)(blockIdx.z) * height * width;
    __half gk_new = 0.0f;
    int pixel_idx = pixel_idx_y * width + pixel_idx_x;

    if(pixel_idx_x >= 1 && pixel_idx_x <= width - 2 && pixel_idx_y >= 1 && pixel_idx_y <= height - 2)
    {
        u[threadIdx.y][threadIdx.x] = u_new[pixel_idx_y * (width + 1) + pixel_idx_x];
        v[threadIdx.y][threadIdx.x] = v_new[pixel_idx];
        cell_this = cell[pixel_idx];
        z_this = z[pixel_idx];
    }
    else
    {
        u[threadIdx.y][threadIdx.x] = 0.0f;
        v[threadIdx.y][threadIdx.x] = 0.0f;
    }
    if(threadIdx.y == 0)
    {
        if(blockIdx.x * 30 + 30 + 2 <= width - 1 && blockIdx.y * 30 + threadIdx.x <= height - 2)
            u[threadIdx.x][32] = u_new[(blockIdx.y * 30 + threadIdx.x) * (width + 1) + blockIdx.x * 30 + 32];
        else
            u[threadIdx.x][32] = 0.0f;
    }
    else if(threadIdx.y == 1)
    {
        if(blockIdx.y * 30 + 32 <= height - 1 && blockIdx.x * 30 + threadIdx.x <= width - 2)
            v[32][threadIdx.x] = v_new[(blockIdx.y * 30 + 32) * width + blockIdx.x * 30 + threadIdx.x];
        else
            v[32][threadIdx.x] = 0.0f;
    }
    __syncthreads();

    if(cell_this == WATER && pixel_idx_x >= 1 && pixel_idx_x <= width - 2 && pixel_idx_y >= 1 && pixel_idx_y <= height - 2)
    {
        float k = 100;
        float this_u = 0.5 * (__half2float(u[threadIdx.y][threadIdx.x] + u[threadIdx.y][threadIdx.x + 1]));
        float this_v = 0.5 * (__half2float(v[threadIdx.y][threadIdx.x] + v[threadIdx.y + 1][threadIdx.x]));
        float x = pixel_idx_x - k * dt * this_u;
        float y = pixel_idx_y - k * dt * this_v;
        if (x < 0.5) x = 0.5;
        else if (x > (float)width - 2 + 0.5) x = (float)width - 2 + 0.5;
        if (y < 0.5) y = 0.5;
        else if (y > (float)height - 2 + 0.5) y = (float)height - 2 + 0.5;
        int i0 = (int)x;
        int i1 = i0 + 1;
        int j0 = (int)y;
        int j1 = j0 + 1;
        __half s = __half(x - i0);
        __half t = __half(y - j0);

        __half y_inter1 = (__half(1) - t) * gk[j0 * width + i0] + t * gk[j1 * width + i0];
		__half y_inter2 = (__half(1) - t) * gk[j0 * width + i1] + t * gk[j1 * width + i1];
        __half x_inter = (__half(1) - s) * y_inter1 + s * y_inter2;
        gk_new = x_inter;

        if(cell_this == WATER && threadIdx.x >= 1 && threadIdx.x <= 30 && threadIdx.y >= 1 && threadIdx.y <= 30)
        {
            __half dk_this = dk[pixel_idx];
            __half delta_down = gk_new * (__half(1) - z_this * __half(SWE_gamma)) * __half(SWE_rou);
            __half delta_up = dk_this * (__half(1) + (z_this - __half(1)) * __half(SWE_gamma)) * __half(SWE_rou / SWE_omega);
            dk[pixel_idx] = dk_this + delta_down - delta_up;
            gk_temp[pixel_idx] = gk_new - delta_down + delta_up;
        }
    }
}

__global__ void Render(
    int height,
    int width,
    __half* gks,
    __half* dks,
    unsigned char* cell,
    Spectrum* spec,
    BGRu8* paper,
    BGRu8* canvas,
    BGRu8* output,
    float exposure,
    float saturation
)
{
    int pixel_idx_x = blockIdx.x * blockDim.x + threadIdx.x;
    int pixel_idx_y = blockIdx.y * blockDim.y + threadIdx.y;

    if(pixel_idx_x >= 0 && pixel_idx_x <= width - 1 && pixel_idx_y >= 0 && pixel_idx_y <= height - 1)
    {
        float thickness_sum = 0.0f;
        float gk, dk;
        for(int p = 0; p < 5; p++)
        {
            gk = gks[height * width * p + pixel_idx_y * width + pixel_idx_x];
            dk = dks[height * width * p + pixel_idx_y * width + pixel_idx_x];
            thickness_sum += gk + dk;
        }

        if(thickness_sum > 0)
        {
            float w;
            KM km = {0,0,0,0,0,0};

            gk = gks[height * width * 0 + pixel_idx_y * width + pixel_idx_x];
            dk = dks[height * width * 0 + pixel_idx_y * width + pixel_idx_x];
            w = (gk + dk) / thickness_sum;
            km.kb += w * 0.25;
            km.kg += w * 0.32;
            km.kr += w * 1.52;
            km.sb += w * 0.40;
            km.sg += w * 0.26;
            km.sr += w * 0.06;

            gk = gks[height * width * 1 + pixel_idx_y * width + pixel_idx_x];
            dk = dks[height * width * 1 + pixel_idx_y * width + pixel_idx_x];
            w = (gk + dk) / thickness_sum;
            km.kb += w * 0.57;
            km.kg += w * 1.47;
            km.kr += w * 0.22;
            km.sb += w * 0.03;
            km.sg += w * 0.003;
            km.sr += w * 0.05;

            gk = gks[height * width * 2 + pixel_idx_y * width + pixel_idx_x];
            dk = dks[height * width * 2 + pixel_idx_y * width + pixel_idx_x];
            w = (gk + dk) / thickness_sum;
            km.kb += w * 1.78;
            km.kg += w * 0.21;
            km.kr += w * 0.06;
            km.sb += w * 0.009;
            km.sg += w * 0.88;
            km.sr += w * 0.50;

            gk = gks[height * width * 3 + pixel_idx_y * width + pixel_idx_x];
            dk = dks[height * width * 3 + pixel_idx_y * width + pixel_idx_x];
            w = (gk + dk) / thickness_sum;
            km.kb += w * 0.0097;
            km.kg += w * 0.0097;
            km.kr += w * 0.0097;
            km.sb += w * 0.886;
            km.sg += w * 0.886;
            km.sr += w * 0.886;

            gk = gks[height * width * 4 + pixel_idx_y * width + pixel_idx_x];
            dk = dks[height * width * 4 + pixel_idx_y * width + pixel_idx_x];
            w = (gk + dk) / thickness_sum;
            km.kb += w * 1.12;
            km.kg += w * 1.12;
            km.kr += w * 1.12;
            km.sb += w * 0.21;
            km.sg += w * 0.21;
            km.sr += w * 0.21;

            Spectrum sp = spec[pixel_idx_y * width + pixel_idx_x];

            //const float saturation = 2;
            BGRu8 tc = GetKmColor(km, thickness_sum, sp);  //bright
            tc.b = 255 * f2(tc.b / 255.0, exposure);
            tc.g = 255 * f2(tc.g / 255.0, exposure);
            tc.r = 255 * f2(tc.r / 255.0, exposure);
            HSV hsv = BGR2HSV(tc);
            hsv.s = hsv.s * saturation > 1.0 ? 1.0 : hsv.s * saturation;
            canvas[pixel_idx_y * width + pixel_idx_x] = HSV2BGR(hsv);
        }
        output[pixel_idx_y * width + pixel_idx_x] = canvas[pixel_idx_y * width + pixel_idx_x] * paper[pixel_idx_y * width + pixel_idx_x];
    }
}

__host__ __device__ BGRu8 GetKmColor(KM km, float thickness, Spectrum sp)
{
	BGRu8 res = { 0,0,0 };

	float ar = 1 + km.kr / km.sr;
	float ag = 1 + km.kg / km.sg;
	float ab = 1 + km.kb / km.sb;

	float br = sqrt(ar * ar - 1);
	float bg = sqrt(ag * ag - 1);
	float bb = sqrt(ab * ab - 1);

	float cr = ar * sinh(br * km.sr * thickness) + br * cosh(br * km.sr * thickness);
	float cg = ag * sinh(bg * km.sg * thickness) + bg * cosh(bg * km.sg * thickness);
	float cb = ab * sinh(bb * km.sb * thickness) + bb * cosh(bb * km.sb * thickness);

	float R1r = sinh(br * km.sr * thickness) / cr;
	float R1g = sinh(bg * km.sg * thickness) / cg;
	float R1b = sinh(bb * km.sb * thickness) / cb;

	float Tr = br / cr;
	float Tg = bg / cg;
	float Tb = bb / cb;

	float Rr = R1r + (Tr * Tr * sp.Rr) / (1 - R1r * sp.Rr);
	float Rg = R1g + (Tg * Tg * sp.Rg) / (1 - R1g * sp.Rg);
	float Rb = R1b + (Tb * Tb * sp.Rb) / (1 - R1b * sp.Rb);

	res.r = Rr * 255.0f;
	res.g = Rg * 255.0f;
	res.b = Rb * 255.0f;

	return res;
}

__device__ Spectrum GetSpect(KM km, float thickness, Spectrum sp)
{
    Spectrum res;

	float ar = 1 + km.kr / km.sr;
	float ag = 1 + km.kg / km.sg;
	float ab = 1 + km.kb / km.sb;

	float br = sqrt(ar * ar - 1);
	float bg = sqrt(ag * ag - 1);
	float bb = sqrt(ab * ab - 1);

	float cr = ar * sinh(br * km.sr * thickness) + br * cosh(br * km.sr * thickness);
	float cg = ag * sinh(bg * km.sg * thickness) + bg * cosh(bg * km.sg * thickness);
	float cb = ab * sinh(bb * km.sb * thickness) + bb * cosh(bb * km.sb * thickness);

	float R1r = sinh(br * km.sr * thickness) / cr;
	float R1g = sinh(bg * km.sg * thickness) / cg;
	float R1b = sinh(bb * km.sb * thickness) / cb;

	float Tr = br / cr;
	float Tg = bg / cg;
	float Tb = bb / cb;

	res.Rr = R1r + (Tr * Tr * sp.Rr) / (1 - R1r * sp.Rr);
	res.Rg = R1g + (Tg * Tg * sp.Rg) / (1 - R1g * sp.Rg);
	res.Rb = R1b + (Tb * Tb * sp.Rb) / (1 - R1b * sp.Rb);

	return res;
}

__global__ void UpdateSpectrum(
    int height,
    int width,
    unsigned char* cell,
	Spectrum* spec,
	__half* gks,
	__half* dks
)
{
    int pixel_idx_x = blockIdx.x * blockDim.x + threadIdx.x;
    int pixel_idx_y = blockIdx.y * blockDim.y + threadIdx.y;

    if(pixel_idx_x >= 0 && pixel_idx_x <= width - 1 && pixel_idx_y >= 0 && pixel_idx_y <= height - 1)
    {
        float thickness_sum = 0.0f;
        float gk, dk;
        for(int p = 0; p < 5; p++)
        {
            gk = gks[height * width * p + pixel_idx_y * width + pixel_idx_x];
            dk = dks[height * width * p + pixel_idx_y * width + pixel_idx_x];
            thickness_sum += gk + dk;
        }

        if(thickness_sum > 0)
        {
            float w;
            KM km = {0,0,0,0,0,0};

            gk = gks[height * width * 0 + pixel_idx_y * width + pixel_idx_x];
            dk = dks[height * width * 0 + pixel_idx_y * width + pixel_idx_x];
            w = (gk + dk) / thickness_sum;
            km.kb += w * 0.25;
            km.kg += w * 0.32;
            km.kr += w * 1.52;
            km.sb += w * 0.40;
            km.sg += w * 0.26;
            km.sr += w * 0.06;

            gk = gks[height * width * 1 + pixel_idx_y * width + pixel_idx_x];
            dk = dks[height * width * 1 + pixel_idx_y * width + pixel_idx_x];
            w = (gk + dk) / thickness_sum;
            km.kb += w * 0.57;
            km.kg += w * 1.47;
            km.kr += w * 0.22;
            km.sb += w * 0.03;
            km.sg += w * 0.003;
            km.sr += w * 0.05;

            gk = gks[height * width * 2 + pixel_idx_y * width + pixel_idx_x];
            dk = dks[height * width * 2 + pixel_idx_y * width + pixel_idx_x];
            w = (gk + dk) / thickness_sum;
            km.kb += w * 1.78;
            km.kg += w * 0.21;
            km.kr += w * 0.06;
            km.sb += w * 0.009;
            km.sg += w * 0.88;
            km.sr += w * 0.50;

            gk = gks[height * width * 3 + pixel_idx_y * width + pixel_idx_x];
            dk = dks[height * width * 3 + pixel_idx_y * width + pixel_idx_x];
            w = (gk + dk) / thickness_sum;
            km.kb += w * 0.0097;
            km.kg += w * 0.0097;
            km.kr += w * 0.0097;
            km.sb += w * 0.886;
            km.sg += w * 0.886;
            km.sr += w * 0.886;

            gk = gks[height * width * 4 + pixel_idx_y * width + pixel_idx_x];
            dk = dks[height * width * 4 + pixel_idx_y * width + pixel_idx_x];
            w = (gk + dk) / thickness_sum;
            km.kb += w * 1.12;
            km.kg += w * 1.12;
            km.kr += w * 1.12;
            km.sb += w * 0.21;
            km.sg += w * 0.21;
            km.sr += w * 0.21;

			spec[pixel_idx_y * width + pixel_idx_x] = GetSpect(km, thickness_sum, spec[pixel_idx_y * width + pixel_idx_x]);
        }
    }
}

Pigments::Pigments(std::string pigfile_path)
{
    std::string pigment_file_path = pigfile_path;
    std::ifstream pigment_file(pigment_file_path);
    if(!pigment_file)
    {
        fprintf(stderr, "error: cannot open pigment file %s\n", pigment_file_path.c_str());
        exit(1);
    }
    std::string temp_str;
    int pigment_cnt = 0;
    getline(pigment_file, temp_str);
    int pigment_num = stoi(temp_str);
    while (getline(pigment_file, temp_str))
    {
        std::stringstream temp_stream(temp_str);
        std::string value_str;
        int km_idx = 0;
        Pigment this_pigment;
        while (getline(temp_stream, value_str, ' '))
        {
            float km_value = std::stod(value_str);
            this_pigment.w[km_idx] = km_value;
            km_idx++;
        }
        pigment_cnt++;
        pigments.push_back(this_pigment);
    }
    std::cout << "pigment_num = " << pigment_num << std::endl;
    std::cout << "pigments.size() = " << pigments.size() << std::endl;
    if((int)pigments.size() != pigment_num || pigment_num != 32 * 32 * 32)
    {
        fprintf(stderr, "error: pigment file %s should hold 32768 entries (header %d, read %zu)\n",
                pigment_file_path.c_str(), pigment_num, pigments.size());
        exit(1);
    }

    cudaMalloc((void**)&gpu_pigments, pigment_num * sizeof(Pigment));
    cudaMemcpy(gpu_pigments, pigments.data(), pigment_num * sizeof(Pigment), cudaMemcpyHostToDevice);
}

Pigments::~Pigments()
{
    cudaFree(gpu_pigments);
}

Pigment Pigments::GetPigment(BGRu8 bgr)
{
	int ridx = bgr.r / 8;
	int gidx = bgr.g / 8;
	int bidx = bgr.b / 8;
	int PIGMENT_STEP = 256 / 8;
	int pigment_idx = ridx * PIGMENT_STEP * PIGMENT_STEP + gidx * PIGMENT_STEP + bidx;
	return pigments.at(pigment_idx);
}