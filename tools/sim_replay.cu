// Replay one layer of the watercolor simulation from a saved state and
// compare the optimized Simulation() with SimulationReference().
//
//   sim_replay STATE [--steps N] [--lockstep K] [--activity K] [--data_dir DIR]
//
// STATE is written by `watercolor --dump_sim_state DIR`. Both versions start
// from the same state and run N steps; every buffer is then compared element
// by element. With --lockstep K the two run side by side and are compared
// every K steps, which finds the first step where they diverge. With
// --activity K only the reference runs, printing how much is wet every K steps.
#include <cmath>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>
#include <cuda_runtime.h>
#include "watercolor.h"

std::string SAVE_ROOT = "./";

namespace
{
struct Buffers
{
    BGRu8* output = nullptr;
    unsigned char* cell = nullptr;
    unsigned char* water_region_flag = nullptr;
    __half* h_old = nullptr;
    __half* gks = nullptr;

    Buffers(int w, int h)
    {
        size_t n = (size_t)w * h;
        cudaMalloc(&output, n * sizeof(BGRu8));
        cudaMalloc(&cell, n);
        cudaMalloc(&water_region_flag, n);
        cudaMalloc(&h_old, n * sizeof(__half));
        cudaMalloc(&gks, 5 * n * sizeof(__half));
    }
};

void ReadStateSize(const std::string& path, int& w, int& h)
{
    FILE* f = fopen(path.c_str(), "rb");
    unsigned int header[4];
    char magic[8];
    if(!f || fread(magic, 1, 8, f) != 8 || fread(header, sizeof(header), 1, f) != 1)
    {
        fprintf(stderr, "error: cannot read state %s\n", path.c_str());
        exit(1);
    }
    fclose(f);
    w = header[0];
    h = header[1];
}

float ToFloat(const char* p, char type)
{
    switch(type)
    {
    case 'h': { __half v; memcpy(&v, p, 2); return __half2float(v); }
    case 'f': { float v; memcpy(&v, p, 4); return v; }
    default: return (float)(unsigned char)*p;
    }
}

// Compare every buffer bit for bit; print a line per differing buffer.
// Returns the number of buffers that differ.
int Compare(WatercolorSimulator& ref, WatercolorSimulator& opt, int step, bool quiet_if_equal)
{
    ref.Flush();
    opt.Flush();
    cudaDeviceSynchronize();
    std::vector<StateField> a = ref.Fields(), b = opt.Fields();
    int width = ref.Width();
    int differing = 0;
    std::vector<char> ha, hb;
    for(size_t f = 0; f < a.size(); f++)
    {
        size_t bytes = a[f].count * a[f].elem_size;
        ha.resize(bytes);
        hb.resize(bytes);
        cudaMemcpy(ha.data(), a[f].ptr, bytes, cudaMemcpyDeviceToHost);
        cudaMemcpy(hb.data(), b[f].ptr, bytes, cudaMemcpyDeviceToHost);
        if(memcmp(ha.data(), hb.data(), bytes) == 0) continue;
        differing++;
        size_t mismatches = 0, first = (size_t)-1;
        float max_diff = 0;
        int es = a[f].elem_size;
        for(size_t i = 0; i < a[f].count; i++)
        {
            if(memcmp(&ha[i * es], &hb[i * es], es) == 0) continue;
            if(first == (size_t)-1) first = i;
            mismatches++;
            float d = fabsf(ToFloat(&ha[i * es], a[f].type) - ToFloat(&hb[i * es], a[f].type));
            if(!(d <= max_diff)) max_diff = d;  // also catches NaN
        }
        // Row width of this buffer: u has width+1 columns.
        int row = strcmp(a[f].name, "u_new") == 0 || strcmp(a[f].name, "u_old") == 0 ? width + 1 : width;
        size_t plane = (size_t)ref.Height() * width;
        size_t in_plane = a[f].count > plane * 2 ? first % plane : first;
        printf("  step %d: %-18s %zu / %zu differ (%.4f%%), max |diff| %g, first at x=%zu y=%zu%s\n",
               step, a[f].name, mismatches, a[f].count, 100.0 * mismatches / a[f].count, max_diff,
               in_plane % row, in_plane / row,
               a[f].count > plane * 2 ? (" ch=" + std::to_string(first / plane)).c_str() : "");
    }
    if(differing == 0 && !quiet_if_equal)
        printf("  step %d: all %zu buffers identical\n", step, a.size());
    return differing;
}

// Print how much of the canvas is active: cells by type, and 32x32 tiles
// that hold any WATER or FREE cell (the only cells whose state changes).
void PrintActivity(const WatercolorSimulator& sim, int step)
{
    cudaDeviceSynchronize();
    int w = sim.Width(), h = sim.Height();
    std::vector<unsigned char> cell((size_t)w * h);
    for(const StateField& f : sim.Fields())
        if(!strcmp(f.name, "cell")) cudaMemcpy(cell.data(), f.ptr, cell.size(), cudaMemcpyDeviceToHost);
    size_t count[4] = {0, 0, 0, 0};
    int tw = (w + 31) / 32, th = (h + 31) / 32;
    std::vector<char> active((size_t)tw * th, 0);
    for(int y = 0; y < h; y++)
        for(int x = 0; x < w; x++)
        {
            unsigned char c = cell[(size_t)y * w + x];
            if(c < 4) count[c]++;
            if(c == WATER || c == FREE) active[(y / 32) * tw + x / 32] = 1;
        }
    size_t tiles = 0;
    for(char a : active) tiles += a;
    double n = (double)w * h;
    printf("  step %4d: WATER %5.1f%%  FREE %5.1f%%  DAMP %5.1f%%  BLOCK %5.1f%%  active tiles %5.1f%%\n",
           step, 100 * count[WATER] / n, 100 * count[FREE] / n, 100 * count[DAMP] / n,
           100 * count[BLOCK] / n, 100.0 * tiles / active.size());
}

template <typename F>
float TimeSteps(int steps, F&& step)
{
    cudaEvent_t start, stop;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);
    cudaEventRecord(start);
    for(int i = 0; i < steps; i++) step();
    cudaEventRecord(stop);
    cudaEventSynchronize(stop);
    float ms = 0;
    cudaEventElapsedTime(&ms, start, stop);
    return ms;
}
}

int main(int argc, char** argv)
{
    if(argc < 2)
    {
        fprintf(stderr, "usage: %s STATE [--steps N] [--lockstep K] [--data_dir DIR]\n", argv[0]);
        return 2;
    }
    std::string state = argv[1];
    int steps = 750, lockstep = 0, activity = 0;
    std::string data_dir = "../data";
    for(int i = 2; i + 1 < argc; i += 2)
    {
        if(!strcmp(argv[i], "--steps")) steps = atoi(argv[i + 1]);
        else if(!strcmp(argv[i], "--lockstep")) lockstep = atoi(argv[i + 1]);
        else if(!strcmp(argv[i], "--activity")) activity = atoi(argv[i + 1]);
        else if(!strcmp(argv[i], "--data_dir")) data_dir = argv[i + 1];
        else { fprintf(stderr, "unknown option %s\n", argv[i]); return 2; }
    }

    int w, h;
    ReadStateSize(state, w, h);
    std::string height_path = data_dir + "/" + PAPER_HEIGHT_FILE;
    std::string image_path = data_dir + "/" + PAPER_IMAGE_FILE;
    Buffers rb(w, h), ob(w, h);
    WatercolorSimulator ref(w, h, rb.output, rb.cell, rb.water_region_flag, rb.h_old, rb.gks, height_path, image_path);
    WatercolorSimulator opt(w, h, ob.output, ob.cell, ob.water_region_flag, ob.h_old, ob.gks, height_path, image_path);
    ref.LoadState(state);
    opt.LoadState(state);
    printf("state %s: %dx%d, tick1=%u tick2=%u, %d steps\n", state.c_str(), w, h, ref.Tick1(), ref.Tick2(), steps);

    if(activity > 0)
    {
        for(int i = 0; i <= steps; i++)
        {
            if(i % activity == 0 || i == steps) PrintActivity(ref, i);
            if(i < steps) ref.SimulationReference();
        }
        return 0;
    }

    int differing = 0;
    if(lockstep > 0)
    {
        for(int i = 1; i <= steps; i++)
        {
            ref.SimulationReference();
            opt.Simulation();
            if(i % lockstep == 0 || i == steps)
            {
                differing = Compare(ref, opt, i, true);
                if(differing) break;
            }
        }
        if(!differing) printf("  identical through step %d\n", steps);
    }
    else
    {
        // Warm up both paths once on a scratch copy, then time from the state.
        ref.SimulationReference();
        opt.Simulation();
        ref.LoadState(state);
        opt.LoadState(state);
        float ref_ms = TimeSteps(steps, [&] { ref.SimulationReference(); });
        float opt_ms = TimeSteps(steps, [&] { opt.Simulation(); });
        printf("  reference %.1f ms (%.3f ms/step), optimized %.1f ms (%.3f ms/step), speedup %.2fx\n",
               ref_ms, ref_ms / steps, opt_ms, opt_ms / steps, ref_ms / opt_ms);
        differing = Compare(ref, opt, steps, false);
    }
    cudaError_t err = cudaGetLastError();
    if(err != cudaSuccess)
    {
        printf("CUDA error: %s\n", cudaGetErrorString(err));
        return 1;
    }
    printf(differing ? "RESULT: DIFFERENT\n" : "RESULT: IDENTICAL\n");
    return differing ? 1 : 0;
}
