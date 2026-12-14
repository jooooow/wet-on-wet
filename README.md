# wet-on-wet

GPU watercolorization of photographs. The image is painted with brush
strokes, then a shallow-water simulation lets the pigment flow and settle
into a textured paper, as watercolor does on wet paper.

![Source photos (top) and watercolor results (bottom)](docs/examples.jpg)

<sub>Top: source photos. Bottom: results with `--fineness 0.9 --saturation 2.0`.</sub>

## Requirements

- NVIDIA GPU and CUDA Toolkit (tested with 12.8)
- CMake 3.24 or later
- OpenCV 4 (`core`, `imgproc`, `imgcodecs`)
- C++17 compiler with OpenMP

## Build

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
```

The default target is compute capability 8.6. For other GPUs set
`-DCMAKE_CUDA_ARCHITECTURES`, e.g. `89` for RTX 4090.

## Usage

```sh
cd build
./watercolor -p ../examples/garden.jpg --fineness 0.9 --saturation 2.0
```

The result is written to `../output/result.png`.

| Option | Default | Description |
|---|---|---|
| `-p` | (required) | Input image |
| `--fineness` | `0.5` | Brush size from 0 (coarse) to 1 (fine) |
| `--saturation` | `2.6` | Color saturation of the rendering |
| `--simscale` | `1.0` | Scale of the number of simulation steps |
| `--data_dir` | `../data` | Paper textures and pigment table |
| `--SAVE_ROOT` | `../output/` | Output directory |

## License

MIT. `include/cmdline.h` is by Hideyuki Tanaka under a BSD-style license.
