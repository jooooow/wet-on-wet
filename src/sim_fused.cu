// Optimized simulation step.
//
// One step of the reference path is six kernels (UpdateH, UpdateUV, UpdateS,
// EvaporateY, EvaporateXAbsorb, UpdateCell), each reading and writing whole
// buffers. Every stage only looks at neighbours within 4 cells, so StepFused
// does all six for one 32x32 tile: it loads the tile and its halo into shared
// memory once, recomputes the halo where a later stage needs it, and writes
// the results once. The pigment update handles all five pigments per thread.
//
// The arithmetic is the reference expressions in the same order, so results
// are bit-identical; tools/sim_replay checks this.
//
// Neighbouring tiles read cell and water_region_flag of the previous step
// while this tile writes the new ones, so those two are double-buffered
// (cell_cur/cell_nxt). h1 is read in the halo too, but only for cells the
// step does not change, so the values written and read there are the same.
#include <utility>
#include <cuda_fp16.h>
#include "watercolor.h"

namespace
{
constexpr int kTile = 32;
constexpr int kThreadsX = 32;
constexpr int kThreadsY = 8;
constexpr int kThreads = kThreadsX * kThreadsY;

__device__ __forceinline__ bool InImage(int x, int y, int width, int height)
{
    return x >= 0 && x < width && y >= 0 && y < height;
}

__device__ __forceinline__ bool Interior(int x, int y, int width, int height)
{
    return x >= 1 && x <= width - 2 && y >= 1 && y <= height - 2;
}

// 9-tap evaporation blur, taps t0..t8 from -4 to +4. Rounding as nvcc
// compiled EvaporateY / EvaporateXAbsorb: tap -3 is a rounded product, the
// others are fused into the running sum, starting with tap -4.
__device__ __forceinline__ __half BlurTaps(__half t0, __half t1, __half t2, __half t3, __half t4,
                                           __half t5, __half t6, __half t7, __half t8)
{
    __half e = __hmul_rn(t1, __half(0.1110591953579631f));
    e = __hfma(t0, __half(0.1109038212717001f), e);
    e = __hfma(t2, __half(0.1111703101014332f), e);
    e = __hfma(t3, __half(0.1112370323021526f), e);
    e = __hfma(t4, __half(0.1112592819335020f), e);
    e = __hfma(t5, __half(0.1112370323021526f), e);
    e = __hfma(t6, __half(0.1111703101014332f), e);
    e = __hfma(t7, __half(0.1110591953579631f), e);
    e = __hfma(t8, __half(0.1109038212717001f), e);
    return e;
}

__global__ void HalfFromFloat(int n, const float* in, __half* out)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if(i < n) out[i] = in[i];
}

// One simulation step for the tile with origin (x0, y0) = 32 * blockIdx.
//   cells    P = [x0, x0+31]^2 : capillary, evaporation, cell state
//   cells    R = [x0, x0+32]^2 : water height after UpdateH (P plus the
//                                 row and column the velocity stage needs)
//   faces    T = [x0+1, x0+32]^2 : velocities, as UpdateUV indexed them
__global__ void __launch_bounds__(kThreads) StepFused(
    int height,
    int width,
    int uv_grid_x,
    int uv_grid_y,
    const __half* __restrict__ h_old,
    __half* h_new,
    const __half* __restrict__ u_old,
    __half* __restrict__ u_new,
    const __half* __restrict__ v_old,
    __half* __restrict__ v_new,
    const __half* __restrict__ s_old,
    __half* __restrict__ s_new,
    const __half* __restrict__ z,
    const unsigned char* __restrict__ cell_in,
    unsigned char* __restrict__ cell_out,
    const unsigned char* __restrict__ wrf_in,
    unsigned char* __restrict__ wrf_out,
    const unsigned char* __restrict__ flags_prev,
    unsigned char* __restrict__ flags_cur
)
{
    // Index conventions follow UpdateUV_shared so its body can be reused:
    //   sh_h[a][b]  h_old at (x0-1+b, y0-1+a)       35x35
    //   U_(a, b)    u_old face (x0+b, row y0-1+a)
    //   V_(a, b)    v_old face (row y0+a, col x0-1+b)
    //   HN_(a, b)   water height after UpdateH at (x0-1+b, y0-1+a)
    //   C_(a, b)    cell at (x0-1+b, y0-1+a)
    __shared__ __half sh_h[35][35];
    __shared__ __half sh_u[34][34];
    __shared__ __half sh_v[34][34];
    __shared__ __half sh_hn[33][33];
    __shared__ unsigned char sh_c[33][33];
    __shared__ __half sh_s[34][34];         // s_old at (x0-1+b, y0-1+a)
    __shared__ __half sh_wf[40][40];        // water flag at (x0-4+b, y0-4+a)
    __shared__ __half sh_ev[32][40];        // vertical blur at (x0-4+b, y0+a)

#define H_(a, b) sh_h[a][b]
#define HN_(a, b) sh_hn[(a) - 1][(b) - 1]
#define U_(a, b) sh_u[(a) - 1][b]
#define V_(a, b) sh_v[a][(b) - 1]
#define C_(a, b) sh_c[(a) - 1][(b) - 1]

    const int x0 = blockIdx.x * kTile;
    const int y0 = blockIdx.y * kTile;
    const int tid = threadIdx.y * kThreadsX + threadIdx.x;
    const int tile = blockIdx.y * gridDim.x + blockIdx.x;

    // ---- skip a tile whose inputs equal those of two steps ago
    // A tile reads only the 3x3 tiles around it. flags hold bit 0 = "outputs
    // changed in the last step", bit 1 = "... in the step before". If neither
    // happened anywhere in the 3x3, this step's inputs are the inputs of two
    // steps ago, so the outputs are what the output buffers already hold.
    {
        bool quiet = true;
        for(int dy = -1; dy <= 1; dy++)
            for(int dx = -1; dx <= 1; dx++)
            {
                int nx = (int)blockIdx.x + dx, ny = (int)blockIdx.y + dy;
                if(nx >= 0 && nx < (int)gridDim.x && ny >= 0 && ny < (int)gridDim.y)
                    quiet = quiet && flags_prev[ny * gridDim.x + nx] == 0;
            }
        if(quiet)
        {
            if(tid == 0) flags_cur[tile] = 0;
            return;
        }
    }

    // ---- load
    for(int k = tid; k < 35 * 35; k += kThreads)
    {
        int a = k / 35, b = k % 35;
        int x = x0 - 1 + b, y = y0 - 1 + a;
        sh_h[a][b] = InImage(x, y, width, height) ? h_old[y * width + x] : __half(0);
    }
    for(int k = tid; k < 34 * 34; k += kThreads)
    {
        int a = k / 34, b = k % 34;
        int x = x0 + b, y = y0 + a;
        bool in = InImage(x, y, width, height);
        sh_u[a][b] = in ? u_old[y * (width + 1) + x] : __half(0);
        sh_v[a][b] = in ? v_old[y * width + x] : __half(0);
        int sx = x0 - 1 + b, sy = y0 - 1 + a;
        sh_s[a][b] = InImage(sx, sy, width, height) ? s_old[sy * width + sx] : __half(0);
    }
    for(int k = tid; k < 33 * 33; k += kThreads)
    {
        int a = k / 33, b = k % 33;
        int x = x0 + b, y = y0 + a;
        sh_c[a][b] = InImage(x, y, width, height) ? cell_in[y * width + x] : (unsigned char)BLOCK;
    }
    for(int k = tid; k < 40 * 40; k += kThreads)
    {
        int a = k / 40, b = k % 40;
        int x = x0 - 4 + b, y = y0 - 4 + a;
        sh_wf[a][b] = InImage(x, y, width, height) ? __half(wrf_in[y * width + x]) : __half(0.0f);
    }
    __syncthreads();

    // ---- UpdateH on R, and the vertical evaporation blur (EvaporateY)
    int wet_local = 0;
    for(int k = tid; k < 33 * 33; k += kThreads)
    {
        int a = k / 33, b = k % 33;
        int x = x0 + b, y = y0 + a;
        unsigned char this_cell = sh_c[a][b];
        wet_local |= (this_cell == WATER || this_cell == FREE);
        __half hn;
        if((this_cell == WATER || this_cell == FREE) && Interior(x, y, width, height))
        {
            // h at (x+dx, y+dy) is sh_h[a+1+dy][b+1+dx]; u face x at sh_u[a][b],
            // face x+1 at sh_u[a][b+1]; v face y at sh_v[a][b], y+1 at sh_v[a+1][b].
            __half hc = sh_h[a + 1][b + 1];
            __half u_r = sh_u[a][b + 1], u_l = sh_u[a][b];
            __half v_d = sh_v[a + 1][b], v_u = sh_v[a][b];
            // Rounding as nvcc compiled UpdateH_shared: the incoming fluxes
            // are rounded products, the outgoing ones are fused into the
            // difference, and both updates of h are fused multiply-adds.
            __half p_i_n_half_j_old = __hmul_rn(u_l, __hge(u_l, 0) ? sh_h[a + 1][b] : hc);
            __half q_i_j_n_half_old = __hmul_rn(v_u, __hge(v_u, 0) ? sh_h[a][b + 1] : hc);
            __half dp = __hfma(u_r, __hge(u_r, 0) ? hc : sh_h[a + 1][b + 2], __hneg(p_i_n_half_j_old));
            __half dq = __hfma(v_d, __hge(v_d, 0) ? hc : sh_h[a + 2][b + 1], __hneg(q_i_j_n_half_old));
            hn = __hfma(dp, __hneg(__half(dt / SWE_dx)), hc);
            hn = __hfma(dq, __hneg(__half(dt / SWE_dy)), hn);
        }
        else
        {
            hn = InImage(x, y, width, height) ? h_new[y * width + x] : __half(0);
        }
        sh_hn[a][b] = hn;
    }
    for(int k = tid; k < 32 * 40; k += kThreads)
    {
        int a = k / 40, b = k % 40;
        int x = x0 - 4 + b, y = y0 + a;
        __half e = 0.0f;
        if(InImage(x, y, width, height))
        {
            e = BlurTaps(sh_wf[a][b], sh_wf[a + 1][b], sh_wf[a + 2][b], sh_wf[a + 3][b], sh_wf[a + 4][b],
                         sh_wf[a + 5][b], sh_wf[a + 6][b], sh_wf[a + 7][b], sh_wf[a + 8][b]);
        }
        sh_ev[a][b] = e;
    }
    // A dry tile (no WATER or FREE cell in R) leaves h alone and sets the
    // velocities to zero; only the capillary layer and cell states can still
    // change. It compares what it computes with what the buffers hold, writes
    // only the differences and reports whether there were any. A wet tile
    // writes everything and always reports a change.
    const bool wet = __syncthreads_or(wet_local);
    int changed = wet;

    // ---- UpdateUV on T (body copied from UpdateUV_shared)
    if(blockIdx.x < uv_grid_x && blockIdx.y < uv_grid_y)
    {
        for(int ty = threadIdx.y; ty < kTile; ty += kThreadsY)
        {
            int tx = threadIdx.x;
            int i = tx + 2;
            int j = ty + 2;
            int pidx_x = x0 + tx + 1;
            int pidx_y = y0 + ty + 1;
            unsigned char update_flag = 0x03;
            __half u_new_out = 0;
            __half v_new_out = 0;

            if(C_(j, i) == BLOCK || C_(j, i) == DAMP)
            {
                update_flag = 0;
            }
            else
            {
                if(C_(j, i - 1) == BLOCK || C_(j, i - 1) == DAMP)
                {
                    update_flag &= ~0x02;
                }
                if(C_(j - 1, i) == BLOCK || C_(j - 1, i) == DAMP)
                {
                    update_flag &= ~0x01;
                }
            }
            if(pidx_x == 1) update_flag &= ~0x02;
            if(pidx_y == 1) update_flag &= ~0x01;

            // Rounding as nvcc compiled UpdateUV_shared. Of each pair of
            // fluxes that is averaged, the one nearer +x (+y) is fused into
            // the sum; of each upwind difference the first product is fused;
            // the pressure difference fuses the first square; the update
            // fuses every subtracted term into the running value.
            if(update_flag & 0x02) // update u
            {
                if(!__heq((HN_(j, i) + HN_(j, i - 1)) / __half(2), 0))
                {
                    __half q_i_j_p_half_old = __hmul_rn(V_(j, i - 1), __hge(V_(j, i - 1), 0) ? H_(j, i - 1) : H_(j + 1, i - 1));
                    __half q_i_p_1_j_n_half_old = __hmul_rn(V_(j - 1, i), __hge(V_(j - 1, i), 0) ? H_(j - 1, i) : H_(j, i));
                    __half q_i_j_n_half_old = __hmul_rn(V_(j - 1, i - 1), __hge(V_(j - 1, i - 1), 0) ? H_(j - 1, i - 1) : H_(j, i - 1));
                    __half q_i_p_half_j_p_half_old = __hfma(V_(j, i), __hge(V_(j, i), 0) ? H_(j, i) : H_(j + 1, i), q_i_j_p_half_old) / __half(2);
                    __half q_i_p_half_j_n_half_old = __hadd(q_i_p_1_j_n_half_old, q_i_j_n_half_old) / __half(2);
                    __half quy = __hfma(q_i_p_half_j_p_half_old, __hge(q_i_p_half_j_p_half_old, 0) ? U_(j, i - 1) : U_(j + 1, i - 1),
                                        __hneg(__hmul_rn(q_i_p_half_j_n_half_old, __hge(q_i_p_half_j_n_half_old, 0) ? U_(j - 1, i - 1) : U_(j, i - 1))));

                    __half p_i_p_half_j_old = __hmul_rn(U_(j, i - 1), __hge(U_(j, i - 1), 0) ? H_(j, i - 1) : H_(j, i));
                    __half p_i_n_half_j_old = __hmul_rn(U_(j, i - 2), __hge(U_(j, i - 2), 0) ? H_(j, i - 2) : H_(j, i - 1));
                    __half p_i_p_1_j_old = __hfma(U_(j, i), __hge(U_(j, i), 0) ? H_(j, i) : H_(j, i + 1), p_i_p_half_j_old) / __half(2);
                    __half p_i_j_old = __hadd(p_i_p_half_j_old, p_i_n_half_j_old) / __half(2);
                    __half pux = __hfma(p_i_p_1_j_old, __hge(p_i_p_1_j_old, 0) ? U_(j, i - 1) : U_(j, i),
                                        __hneg(__hmul_rn(p_i_j_old, __hge(p_i_j_old, 0) ? U_(j, i - 2) : U_(j, i - 1))));

                    __half h_avg = (H_(j, i - 1) + H_(j, i)) / __half(2);
                    __half hn_avg = (HN_(j, i) + HN_(j, i - 1)) / __half(2.0f);
                    __half hn_sq = __hfma(HN_(j, i), HN_(j, i), __hneg(__hmul_rn(HN_(j, i - 1), HN_(j, i - 1))));
                    __half num = __hfma(h_avg, U_(j, i - 1), __hneg(__hmul_rn(__half(dt / SWE_dy), quy)));
                    num = __hfma(__hfma(hn_sq, __half(0.5 * SWE_g), pux), __hneg(__half(dt / SWE_dx)), num);
                    num = __hfma(__hmul_rn(__half(dt / SWE_dx * SWE_g), hn_avg), __hneg(__half(SWE_incline_x)), num);
                    u_new_out = num / __hfma(__habs(U_(j, i - 1)), __half(dt * SWE_f / 8), hn_avg);
                }
            }

            if(update_flag & 0x01) // update v
            {
                if(!__heq((HN_(j, i) + HN_(j - 1, i)) / __half(2), 0))
                {
                    __half p_i_p_half_j_old = __hmul_rn(U_(j - 1, i), __hge(U_(j - 1, i), 0) ? H_(j - 1, i) : H_(j - 1, i + 1));
                    __half p_i_n_half_j_p_1_old = __hmul_rn(U_(j, i - 1), __hge(U_(j, i - 1), 0) ? H_(j, i - 1) : H_(j, i));
                    __half p_i_n_half_j_old = __hmul_rn(U_(j - 1, i - 1), __hge(U_(j - 1, i - 1), 0) ? H_(j - 1, i - 1) : H_(j - 1, i));
                    __half p_i_p_half_j_p_half_old = __hfma(U_(j, i), __hge(U_(j, i), 0) ? H_(j, i) : H_(j, i + 1), p_i_p_half_j_old) / __half(2);
                    __half p_i_n_half_j_p_half_old = __hadd(p_i_n_half_j_p_1_old, p_i_n_half_j_old) / __half(2);
                    __half pvx = __hfma(p_i_p_half_j_p_half_old, __hge(p_i_p_half_j_p_half_old, 0) ? V_(j - 1, i) : V_(j - 1, i + 1),
                                        __hneg(__hmul_rn(p_i_n_half_j_p_half_old, __hge(p_i_n_half_j_p_half_old, 0) ? V_(j - 1, i - 1) : V_(j - 1, i))));

                    __half q_i_j_p_half_old = __hmul_rn(V_(j - 1, i), __hge(V_(j - 1, i), 0) ? H_(j - 1, i) : H_(j, i));
                    __half q_i_j_n_half_old = __hmul_rn(V_(j - 2, i), __hge(V_(j - 2, i), 0) ? H_(j - 2, i) : H_(j - 1, i));
                    __half q_i_j_p_1_old = __hfma(V_(j, i), __hge(V_(j, i), 0) ? H_(j, i) : H_(j + 1, i), q_i_j_p_half_old) / __half(2);
                    __half q_i_j_old = __hadd(q_i_j_p_half_old, q_i_j_n_half_old) / __half(2);
                    __half qvy = __hfma(q_i_j_p_1_old, __hge(q_i_j_p_1_old, 0) ? V_(j - 1, i) : V_(j, i),
                                        __hneg(__hmul_rn(q_i_j_old, __hge(q_i_j_old, 0) ? V_(j - 2, i) : V_(j - 1, i))));

                    __half h_avg = (H_(j - 1, i) + H_(j, i)) / __half(2);
                    __half hn_avg = (HN_(j, i) + HN_(j - 1, i)) / __half(2.0f);
                    __half hn_sq = __hfma(HN_(j, i), HN_(j, i), __hneg(__hmul_rn(HN_(j - 1, i), HN_(j - 1, i))));
                    __half num = __hfma(h_avg, V_(j - 1, i), __hneg(__hmul_rn(__half(dt / SWE_dx), pvx)));
                    num = __hfma(__hfma(hn_sq, __half(0.5 * SWE_g), qvy), __hneg(__half(dt / SWE_dy)), num);
                    num = __hfma(__hmul_rn(__half(dt / SWE_dy * SWE_g), hn_avg), __hneg(__half(SWE_incline_y)), num);
                    v_new_out = num / __hfma(__habs(V_(j - 1, i)), __half(dt * SWE_f / 8), hn_avg);
                }
            }

            // Same addresses UpdateUV_shared wrote, including its writes past
            // the right edge (they wrap into column 0 of v, always zero) but
            // not the ones past the end of the u buffer.
            size_t ui = (size_t)pidx_y * (width + 1) + pidx_x;
            size_t vi = (size_t)pidx_y * width + pidx_x;
            if(ui < (size_t)height * (width + 1))
            {
                if(wet) u_new[ui] = u_new_out;
                else if(__half_as_ushort(u_new[ui]) != __half_as_ushort(u_new_out)) { u_new[ui] = u_new_out; changed = 1; }
            }
            if(vi < (size_t)(height + 1) * width)
            {
                if(wet) v_new[vi] = v_new_out;
                else if(__half_as_ushort(v_new[vi]) != __half_as_ushort(v_new_out)) { v_new[vi] = v_new_out; changed = 1; }
            }
        }
    }

    // ---- UpdateS, EvaporateXAbsorb, UpdateCell on P
    for(int a = threadIdx.y; a < kTile; a += kThreadsY)
    {
        int b = threadIdx.x;
        int x = x0 + b, y = y0 + a;
        if(!InImage(x, y, width, height)) continue;
        int pixel_idx = y * width + x;

        // UpdateS: s_old at (x+dx, y+dy) is sh_s[a+1+dy][b+1+dx]
        __half s_out;
        if(Interior(x, y, width, height))
        {
            __half s_this = sh_s[a + 1][b + 1];
            __half s_that = sh_s[a][b + 1];
            __half z_this = z[pixel_idx];
            __half z_that = z[pixel_idx - width];
            __half s_this_new = s_this;
            if(__hge(s_this, CAP_epsilon) && __hgt(s_this, s_that) && __hge(s_that, CAP_delta))
            {
                s_this_new -= __hmax(0, __hmin(s_this - s_that, __hsub(__hfma(z_that, __half(C_MAX - C_MIN), __half(C_MIN)), s_that)) / __half(4.0));
            }
            else if(__hge(s_that, CAP_epsilon) && __hgt(s_that, s_this) && __hge(s_this, CAP_delta))
            {
                s_this_new += __hmax(0, __hmin(s_that - s_this, __hsub(__hfma(z_this, __half(C_MAX - C_MIN), __half(C_MIN)), s_this)) / __half(4.0));
            }
            s_that = sh_s[a + 2][b + 1];
            z_that = z[pixel_idx + width];
            if(__hge(s_this, CAP_epsilon) && __hgt(s_this, s_that) && __hge(s_that, CAP_delta))
            {
                s_this_new -= __hmax(0, __hmin(s_this - s_that, __hsub(__hfma(z_that, __half(C_MAX - C_MIN), __half(C_MIN)), s_that)) / __half(4.0));
            }
            else if(__hge(s_that, CAP_epsilon) && __hgt(s_that, s_this) && __hge(s_this, CAP_delta))
            {
                s_this_new += __hmax(0, __hmin(s_that - s_this, __hsub(__hfma(z_this, __half(C_MAX - C_MIN), __half(C_MIN)), s_this)) / __half(4.0));
            }
            s_that = sh_s[a + 1][b];
            z_that = z[pixel_idx - 1];
            if(__hge(s_this, CAP_epsilon) && __hgt(s_this, s_that) && __hge(s_that, CAP_delta))
            {
                s_this_new -= __hmax(0, __hmin(s_this - s_that, __hsub(__hfma(z_that, __half(C_MAX - C_MIN), __half(C_MIN)), s_that)) / __half(4.0));
            }
            else if(__hge(s_that, CAP_epsilon) && __hgt(s_that, s_this) && __hge(s_this, CAP_delta))
            {
                s_this_new += __hmax(0, __hmin(s_that - s_this, __hsub(__hfma(z_this, __half(C_MAX - C_MIN), __half(C_MIN)), s_this)) / __half(4.0));
            }
            s_that = sh_s[a + 1][b + 2];
            z_that = z[pixel_idx + 1];
            if(__hge(s_this, CAP_epsilon) && __hgt(s_this, s_that) && __hge(s_that, CAP_delta))
            {
                s_this_new -= __hmax(0, __hmin(s_this - s_that, __hsub(__hfma(z_that, __half(C_MAX - C_MIN), __half(C_MIN)), s_that)) / __half(4.0));
            }
            else if(__hge(s_that, CAP_epsilon) && __hgt(s_that, s_this) && __hge(s_this, CAP_delta))
            {
                s_this_new += __hmax(0, __hmin(s_that - s_this, __hsub(__hfma(z_this, __half(C_MAX - C_MIN), __half(C_MIN)), s_this)) / __half(4.0));
            }
            s_out = s_this_new;
        }
        else
        {
            s_out = s_new[pixel_idx];   // UpdateS leaves the border alone
        }

        // EvaporateXAbsorb: horizontal blur of sh_ev, centre at column b+4
        unsigned char this_cell = sh_c[a][b];
        __half h_new_this = sh_hn[a][b];
        __half evap_this = BlurTaps(sh_ev[a][b], sh_ev[a][b + 1], sh_ev[a][b + 2], sh_ev[a][b + 3], sh_ev[a][b + 4],
                                    sh_ev[a][b + 5], sh_ev[a][b + 6], sh_ev[a][b + 7], sh_ev[a][b + 8]);

        // Rounding as nvcc compiled EvaporateXAbsorb.
        evap_this = __hmul_rn(__hsub(__half(1), evap_this), __float2half(wrf_in[pixel_idx]));
        evap_this = __hfma(evap_this, __half(1 - SWE_eta_water_const), __half(SWE_eta_water_const));
        evap_this = __hmul_rn(__hmul_rn(h_new_this, __half(SWE_eta_water)), evap_this);

        if(this_cell == WATER)
        {
            __half ds = __hmul_rn(__half(ABSORB) / (evap_this + __half(ABSORB)), __hmin(evap_this + __half(ABSORB), h_new_this));
            s_out += __hmin(__hsub(__hfma(z[pixel_idx], __half(C_MAX - C_MIN), __half(C_MIN)), s_out), ds);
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

        // UpdateCell
        unsigned char c_out = this_cell, f_out = wrf_in[pixel_idx];
        if(__heq(h_new_this, 0) && __hlt(s_out, CAP_delta))
        {
            c_out = BLOCK;
            f_out = 0;
        }
        else if(!__heq(h_new_this, 0))
        {
            c_out = WATER;
            f_out = 1;
        }
        else if(__heq(h_new_this, 0))
        {
            if(__hge(s_out, CAP_sigma))
            {
                c_out = FREE;
                f_out = 0;
            }
            else if(__hge(s_out, CAP_delta))
            {
                c_out = DAMP;
                f_out = 0;
            }
        }
        if(wet)
        {
            h_new[pixel_idx] = h_new_this;
            s_new[pixel_idx] = s_out;
            cell_out[pixel_idx] = c_out;
            wrf_out[pixel_idx] = f_out;
        }
        else
        {
            // h is unchanged here: no cell of the tile is WATER or FREE.
            if(__half_as_ushort(s_new[pixel_idx]) != __half_as_ushort(s_out)) { s_new[pixel_idx] = s_out; changed = 1; }
            if(cell_out[pixel_idx] != c_out) { cell_out[pixel_idx] = c_out; changed = 1; }
            if(wrf_out[pixel_idx] != f_out) { wrf_out[pixel_idx] = f_out; changed = 1; }
        }
    }
    changed = __syncthreads_or(changed);
    if(tid == 0) flags_cur[tile] = (changed ? 1 : 0) | ((flags_prev[tile] & 1) << 1);
#undef H_
#undef HN_
#undef U_
#undef V_
#undef C_
}

// UpdatePigment_Independent_5 for all five pigments of a 32x32 tile at
// (x0, y0) = 32 * blockIdx. A tile without WATER cells writes nothing in the
// reference either, so it returns at once.
__global__ void __launch_bounds__(kThreads) PigmentFused(
    int height,
    int width,
    const __half* __restrict__ u_new,
    const __half* __restrict__ v_new,
    const __half* __restrict__ gks,
    __half* __restrict__ gk_temps,
    __half* __restrict__ dks,
    const unsigned char* __restrict__ cell,
    const __half* __restrict__ z
)
{
    //   sh_u[a][b]  u face (x0-1+b, row y0-1+a)   34x35
    //   sh_v[a][b]  v face (row y0-1+a, col x0-1+b) 35x34
    //   cells (x0-1+b, y0-1+a) for the rest, 34x34
    __shared__ __half sh_u[34][35];
    __shared__ __half sh_v[35][34];
    __shared__ __half sh_abs[34][34];
    __shared__ __half sh_w[34][34];
    __shared__ unsigned char sh_water[34][34];

    const int x0 = blockIdx.x * kTile;
    const int y0 = blockIdx.y * kTile;
    const int tid = threadIdx.y * kThreadsX + threadIdx.x;
    const size_t plane = (size_t)height * width;

    int any_water = 0;
    for(int k = tid; k < 34 * 34; k += kThreads)
    {
        int a = k / 34, b = k % 34;
        int x = x0 - 1 + b, y = y0 - 1 + a;
        bool water = Interior(x, y, width, height) && cell[y * width + x] == WATER;
        sh_water[a][b] = water;
        if(water && a >= 1 && a <= 32 && b >= 1 && b <= 32) any_water = 1;
    }
    if(!__syncthreads_or(any_water)) return;

    // Velocities of interior cells; zero elsewhere, as the reference loaded them.
    for(int k = tid; k < 34 * 35; k += kThreads)
    {
        int a = k / 35, b = k % 35;
        int x = x0 - 1 + b, y = y0 - 1 + a;
        sh_u[a][b] = (y >= 1 && y <= height - 2 && x >= 1 && x <= width - 1) ? u_new[y * (width + 1) + x] : __half(0.0f);
    }
    for(int k = tid; k < 35 * 34; k += kThreads)
    {
        int a = k / 34, b = k % 34;
        int x = x0 - 1 + b, y = y0 - 1 + a;
        sh_v[a][b] = (y >= 1 && y <= height - 1 && x >= 1 && x <= width - 2) ? v_new[y * width + x] : __half(0.0f);
    }
    __syncthreads();
    for(int k = tid; k < 34 * 34; k += kThreads)
    {
        int a = k / 34, b = k % 34;
        sh_abs[a][b] = - __hmin(sh_u[a][b], 0)
                       + __hmax(sh_u[a][b + 1], 0)
                       - __hmin(sh_v[a][b], 0)
                       + __hmax(sh_v[a + 1][b], 0);
    }

    for(int ch = 0; ch < 5; ch++)
    {
        const __half* gk = gks + ch * plane;
        __half* gk_temp = gk_temps + ch * plane;
        __half* dk = dks + ch * plane;

        __syncthreads();   // sh_abs ready / previous pigment done with sh_w
        for(int k = tid; k < 34 * 34; k += kThreads)
        {
            int a = k / 34, b = k % 34;
            __half w = 0.0f;
            if(sh_water[a][b])
            {
                __half gk_old = gk[(y0 - 1 + a) * width + x0 - 1 + b];
                __half abs_uv_sum = sh_abs[a][b];
                if(__hgt(abs_uv_sum, 1.0f))
                    w = gk_old / abs_uv_sum;
                else
                    w = gk_old;
            }
            sh_w[a][b] = w;
        }
        __syncthreads();

        for(int ty = threadIdx.y; ty < kTile; ty += kThreadsY)
        {
            int a = ty + 1, b = threadIdx.x + 1;
            if(!sh_water[a][b]) continue;
            int pixel_idx = (y0 + ty) * width + x0 + threadIdx.x;
            __half gk_old = gk[pixel_idx];
            __half gk_new = gk_old;
            __half abs_uv_sum = sh_abs[a][b];
            if(!__hgt(abs_uv_sum, 1.0f))
                gk_old = __hmul_rn(gk_old, abs_uv_sum);

            gk_new += __hmax(__hmul_rn(sh_u[a][b], sh_w[a][b - 1]), 0)
                    - __hmin(__hmul_rn(sh_u[a][b + 1], sh_w[a][b + 1]), 0)
                    + __hmax(__hmul_rn(sh_v[a][b], sh_w[a - 1][b]), 0)
                    - __hmin(__hmul_rn(sh_v[a + 1][b], sh_w[a + 1][b]), 0);

            gk_new = __hsub(gk_new, gk_old);

            // Rounding as nvcc compiled UpdatePigment_Independent_5: the two
            // exchange terms are never rounded on their own but fused into
            // each sum.
            __half z_this = z[pixel_idx];
            __half dk_this = dk[pixel_idx];
            __half down = __hmul_rn(gk_new, __hfma(z_this, __hneg(__half(SWE_gamma)), __half(1)));
            __half up = __hmul_rn(dk_this, __hfma(__hsub(z_this, __half(1)), __half(SWE_gamma), __half(1)));
            const __half rou_down = __half(SWE_rou);
            const __half rou_up = __half(SWE_rou / SWE_omega);
            dk[pixel_idx] = __hfma(__hneg(up), rou_up, __hfma(down, rou_down, dk_this));
            gk_temp[pixel_idx] = __hfma(up, rou_up, __hfma(__hneg(down), rou_down, gk_new));
        }
    }
}
}

void WatercolorSimulator::InitZHalf()
{
    int n = width * height;
    HalfFromFloat<<<(n + 255) / 256, 256>>>(n, z, z_half);
}

void WatercolorSimulator::Simulation()
{
    SelectBuffers();

    StepFused<<<fused_grid, dim3(kThreadsX, kThreadsY)>>>(
        height, width, uv_grid_x, uv_grid_y,
        h2, h1, u2, u1, v2, v1, s2, s1, z_half,
        cell_cur, cell_nxt, wrf_cur, wrf_nxt,
        tile_flags + ((tick1 + 1) % 2) * num_tiles, tile_flags + (tick1 % 2) * num_tiles
    );
    std::swap(cell_cur, cell_nxt);
    std::swap(wrf_cur, wrf_nxt);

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
        PigmentFused<<<fused_grid, dim3(kThreadsX, kThreadsY)>>>(
            height, width, u1, v1, gk1, gk2, dks, cell_cur, z_half
        );
        tick2++;
    }
    tick1++;
}

void WatercolorSimulator::Flush()
{
    if(cell_cur != cell)
    {
        cudaMemcpyAsync(cell, cell_cur, (size_t)width * height, cudaMemcpyDeviceToDevice);
        cudaMemcpyAsync(water_region_flag, wrf_cur, (size_t)width * height, cudaMemcpyDeviceToDevice);
    }
    cell_cur = cell;
    cell_nxt = cell_alt;
    wrf_cur = water_region_flag;
    wrf_nxt = wrf_alt;
    // The buffers may be changed from outside before the next step: no tile
    // may be skipped until every tile has run twice.
    cudaMemsetAsync(tile_flags, 3, 2 * num_tiles);
}
