#include "render.h"

__global__ void GPU_Generator_InitCanvas(int width, int height, BGRu8* canvas, BGRu8* layer0_canvas)
{
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if(x >= 0 && x <= width - 1 && y >= 0 && y <= height - 1)
    {
        canvas[y * width + x] = {255, 255, 255};
        layer0_canvas[y * width + x] = {255, 255, 255};
    }
}

void Generator_InitCanvas(int width, int height, BGRu8* canvas, BGRu8* layer0_canvas)
{
    dim3 grid_size((width + 31) / 32, (height + 31) / 32);
    dim3 block_size(32, 32);

    GPU_Generator_InitCanvas<<<grid_size, block_size>>>(width, height, canvas, layer0_canvas);
}