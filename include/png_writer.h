#pragma once
#include <string>

// Write an 8-bit BGR image (rows packed, no padding) as an RGB PNG,
// compressing on all OpenMP threads. Returns false on failure.
bool WritePngParallel(const std::string& path, int width, int height, const unsigned char* bgr);
