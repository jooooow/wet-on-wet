#pragma once

#include "type.h"
#include <cuda_fp16.h>
#include <future>
#include <string>
#include <vector>

#define paper_scale 0.5  //0.45
#define PAPER_PADDING 32

#define SWE_dx 1
#define SWE_dy SWE_dx
#define dt_max 0.1
#define CFL_a 2
#define SWE_f 0.4  //0.075
#define SWE_g 9.8
#define SWE_incline_x 0
#define SWE_incline_y -0.002
#define SWE_gamma 0.8
#define SWE_rou   0.4
#define SWE_omega 5.5
#define dt dt_max

#define SWE_eta_water 0.005  //0.005
#define SWE_eta_water_const 0.2 //0.1
#define SWE_EVAP_FREE 0.0003
#define SWE_EVAP_DAMP 0.00000015

#define ABSORB 0.000085
#define C_MAX  0.01
#define C_MIN  0.0028
#define CAP_epsilon 0.008
#define CAP_delta 0.00001
#define CAP_sigma 0.001

#define SWE_TANK_WIDTH 32
#define SWE_TANK_HEIGHT 64
#define SWE_BLOCK_WIDTH 32
#define SWE_BLOCK_HEIGHT 32
#define SAVE_BLOCK_SIZE (32 * 8)
#define SAVE_BLOCK_NUM -1
#define EVAP_BLOCK_WIDTH 32
#define EVAP_BLOCK_HEIGHT 8

#define WATER_H 0.1  //0.1
#define PIGMENT_THICK 0.24  //0.27

#define BLOCK 0
#define WATER 1
#define DAMP 2
#define FREE 3

// Data files, looked up in the directory given by --data_dir.
#define PAPER_HEIGHT_FILE "paper_4k_test5_half.png"
#define PAPER_IMAGE_FILE  "paper_4k_test5_rendered_modified_2_half.png"
#define PIGMENT_FILE      "pigment_coeff_8.txt"

#define SAVE(path, img) cv::imwrite(std::string("../output/") + path + ".png", img)

struct Pigment
{
    float w[5];
};

struct Spectrum
{
	__host__ __device__ Spectrum()
	{
		Rr = 1;
		Rg = 1;
		Rb = 1;
	}
	float Rr;
	float Rg;
	float Rb;
};

struct KM
{
    float kb;
    float kg;
    float kr;
    float sb;
    float sg;
    float sr;
};

// Paper textures as decoded from disk, before cropping to the canvas.
struct PaperTextures
{
    cv::Mat height;   // 8-bit grey
    cv::Mat image;    // 8-bit BGR
};

// Decode both paper textures on background threads. Decoding takes a few
// hundred milliseconds, so start it early and get() it when needed.
std::shared_future<PaperTextures> LoadPaperTexturesAsync(
    const std::string& height_path, const std::string& image_path);

// One device buffer of the simulation state, for save/load/compare.
struct StateField
{
    const char* name;
    void* ptr;
    size_t count;      // number of elements
    int elem_size;     // bytes per element
    char type;         // 'h' = __half, 'f' = float, 'u' = unsigned char
};

class WatercolorSimulator
{
public:
    WatercolorSimulator(
        int _width,
        int _height,
        BGRu8* gpu_output_canvas,
        unsigned char* cell,
        unsigned char* water_region_flag,
        __half* h_old,
        __half* gks,
        const PaperTextures& paper_textures
    );

    // Same, decoding the paper textures first.
    WatercolorSimulator(
        int _width,
        int _height,
        BGRu8* gpu_output_canvas,
        unsigned char* cell,
        unsigned char* water_region_flag,
        __half* h_old,
        __half* gks,
        const std::string& paper_height_path,
        const std::string& paper_image_path
    );

    ~WatercolorSimulator()
    {

    }

    // One simulation step. Simulation() is the optimized path;
    // SimulationReference() is the original 2023 kernels, kept to check
    // the optimized path against (see tools/sim_replay.cu).
    void Simulation();
    void SimulationReference();

    // Save or restore every buffer the simulation reads or writes, plus the
    // step counters, so one layer can be replayed from identical input.
    void SaveState(const std::string& path);
    void LoadState(const std::string& path);
    std::vector<StateField> Fields() const;
    unsigned int Tick1() const { return tick1; }
    unsigned int Tick2() const { return tick2; }

    // The optimized step double-buffers cell and water_region_flag. Flush()
    // copies the current ones back into the buffers the caller owns; call it
    // before anything outside Simulation() reads or writes those buffers.
    void Flush();

    int Width() const { return width; }
    int Height() const { return height; }

    void Dry();

    void ResetS(int flag);

    void Rendering(float exposure, float saturation);
    
    void cleartick1(){tick1 = 0;}

    void cleartick2(){tick2 = 0;}

public:
    unsigned char* cell;
    unsigned char* water_region_flag;
    __half* h_new;
    __half* h_old;
    __half* u_new;
    __half* u_old;
    __half* v_new;
    __half* v_old;
    __half* s;
    __half* s_temp;
    float* z;
    __half* evap1;
    __half* gks;
    __half* gk_temps;
    __half* dks;
    Spectrum* spec;
    BGRu8* canvas;
    BGRu8* output;
    BGRu8* paper;
private:
    int height;
    int width;
    __half *h1, *h2;
    __half *s1, *s2;
    __half *u1, *u2, *v1, *v2;
    __half *gk1, *gk2;
    __half *p, *q;

    unsigned int tick1;
    unsigned int tick2;

    // Optimized step (sim_fused.cu).
    void SelectBuffers();
    void InitZHalf();
    __half* z_half;                     // z rounded to half once
    unsigned char* cell_alt;
    unsigned char* wrf_alt;
    unsigned char *cell_cur, *cell_nxt; // cell before / after this step
    unsigned char *wrf_cur, *wrf_nxt;
    dim3 fused_grid;
    int num_tiles;
    unsigned char* tile_flags;          // 2 x num_tiles, see StepFused
    int uv_grid_x, uv_grid_y;           // tiles the original UpdateUV covered

    int swe_tank_dim_x;
    int swe_tank_dim_y;
    int swe_block_num;
    dim3 swe_block_size;
    dim3 evap_grid_size;
    dim3 evap_block_size;
    dim3 pigment_grid_size;
    dim3 pigment_block_size;
    dim3 pigment_grid_size_5;
    dim3 pigment_grid_size_23;
    dim3 grid_size_32;
    dim3 block_size_32;
    dim3 grid_size_uv_shared;
    dim3 grid_size_uv_shared2;
    dim3 render_block_size;
    dim3 render_grid_size;
    
};

class Pigments
{
public:
    Pigments(std::string pigfile_path);

    ~Pigments();

    Pigment GetPigment(BGRu8 bgr);

private:
    std::vector<Pigment> pigments;
public:
    Pigment* gpu_pigments;
};