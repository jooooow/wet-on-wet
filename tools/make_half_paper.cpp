// Downscale the 8000x8000 paper textures to the 4000x4000 "_half" versions
// the GPU program reads.
// Usage: make_half_paper <input.png> <output.png> [gray]
#include <opencv2/core.hpp>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>
#include <cstdio>
#include <cstring>

int main(int argc, char** argv)
{
    if (argc < 3)
    {
        std::fprintf(stderr, "usage: %s <input.png> <output.png> [gray]\n", argv[0]);
        return 2;
    }
    bool gray = argc >= 4 && std::strcmp(argv[3], "gray") == 0;
    // Same flags the simulator uses when it loads the file.
    cv::Mat src = cv::imread(argv[1], gray ? cv::IMREAD_GRAYSCALE : cv::IMREAD_COLOR);
    if (src.empty())
    {
        std::fprintf(stderr, "cannot read %s\n", argv[1]);
        return 1;
    }
    cv::Mat dst;
    cv::resize(src, dst, cv::Size(), 0.5, 0.5);  // default INTER_LINEAR
    if (!cv::imwrite(argv[2], dst))
    {
        std::fprintf(stderr, "cannot write %s\n", argv[2]);
        return 1;
    }
    std::printf("%s: %dx%d -> %s: %dx%d (%d ch)\n", argv[1], src.cols, src.rows,
                argv[2], dst.cols, dst.rows, dst.channels());
    return 0;
}
