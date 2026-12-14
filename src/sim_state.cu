// Save and restore the complete simulation state of WatercolorSimulator,
// so a layer can be replayed from identical input (tools/sim_replay.cu).
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#include "watercolor.h"

namespace
{
const char kMagic[8] = {'W', 'O', 'W', 'S', 'T', 'A', 'T', '1'};

void Fail(const char* what, const std::string& path)
{
    fprintf(stderr, "error: %s %s\n", what, path.c_str());
    exit(1);
}
}

std::vector<StateField> WatercolorSimulator::Fields() const
{
    const size_t n = (size_t)width * height;
    const size_t nu = (size_t)height * (width + 1);
    const size_t nv = (size_t)(height + 1) * width;
    return {
        {"h_new", h_new, n, 2, 'h'},
        {"h_old", h_old, n, 2, 'h'},
        {"u_new", u_new, nu, 2, 'h'},
        {"u_old", u_old, nu, 2, 'h'},
        {"v_new", v_new, nv, 2, 'h'},
        {"v_old", v_old, nv, 2, 'h'},
        {"s", s, n, 2, 'h'},
        {"s_temp", s_temp, n, 2, 'h'},
        {"z", z, n, 4, 'f'},
        {"cell", cell, n, 1, 'u'},
        {"water_region_flag", water_region_flag, n, 1, 'u'},
        {"gks", gks, 5 * n, 2, 'h'},
        {"gk_temps", gk_temps, 5 * n, 2, 'h'},
        {"dks", dks, 5 * n, 2, 'h'},
    };
}

void WatercolorSimulator::SaveState(const std::string& path)
{
    Flush();
    cudaDeviceSynchronize();
    FILE* f = fopen(path.c_str(), "wb");
    if(!f) Fail("cannot write state file", path);
    unsigned int header[4] = {(unsigned)width, (unsigned)height, tick1, tick2};
    fwrite(kMagic, 1, sizeof(kMagic), f);
    fwrite(header, sizeof(header), 1, f);
    std::vector<char> host;
    for(const StateField& field : Fields())
    {
        size_t bytes = field.count * field.elem_size;
        host.resize(bytes);
        cudaMemcpy(host.data(), field.ptr, bytes, cudaMemcpyDeviceToHost);
        if(fwrite(host.data(), 1, bytes, f) != bytes) Fail("short write to", path);
    }
    fclose(f);
}

void WatercolorSimulator::LoadState(const std::string& path)
{
    // Point the double buffers back at the canonical ones before loading
    // into those, or a later Flush() would copy stale data over the state.
    Flush();
    FILE* f = fopen(path.c_str(), "rb");
    if(!f) Fail("cannot read state file", path);
    char magic[8];
    unsigned int header[4];
    if(fread(magic, 1, sizeof(magic), f) != sizeof(magic) || memcmp(magic, kMagic, sizeof(kMagic)) != 0)
        Fail("not a simulation state file:", path);
    if(fread(header, sizeof(header), 1, f) != 1) Fail("truncated state file", path);
    if((int)header[0] != width || (int)header[1] != height)
    {
        fprintf(stderr, "error: state %s is %ux%u, simulator is %dx%d\n",
                path.c_str(), header[0], header[1], width, height);
        exit(1);
    }
    tick1 = header[2];
    tick2 = header[3];
    std::vector<char> host;
    for(const StateField& field : Fields())
    {
        size_t bytes = field.count * field.elem_size;
        host.resize(bytes);
        if(fread(host.data(), 1, bytes, f) != bytes) Fail("truncated state file", path);
        cudaMemcpy(field.ptr, host.data(), bytes, cudaMemcpyHostToDevice);
    }
    fclose(f);
    cudaDeviceSynchronize();
}
