// Multi-threaded PNG writer for 8-bit BGR images.
//
// libpng compresses on one thread, which takes ~0.4 s for a 3600x2600 result.
// Here the rows are split into bands that are deflated in parallel, each band
// but the last ending on a sync flush so the raw deflate streams can be
// concatenated (as pigz does); the zlib checksum is combined from the bands'.
// Filter (Sub) and strategy (RLE) match what OpenCV uses by default, so the
// file is about the same size; the pixels are identical.
#include "png_writer.h"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <vector>
#include <omp.h>
#include <zlib.h>

namespace
{
void PutU32(std::vector<unsigned char>& out, uint32_t v)
{
    out.push_back(v >> 24);
    out.push_back(v >> 16);
    out.push_back(v >> 8);
    out.push_back(v);
}

void WriteChunk(FILE* f, const char type[4], const unsigned char* data, size_t len)
{
    std::vector<unsigned char> head;
    PutU32(head, (uint32_t)len);
    head.insert(head.end(), type, type + 4);
    uLong crc = crc32(0, (const Bytef*)type, 4);
    // crc32 takes a uInt length: feed large chunks piecewise.
    for(size_t off = 0; off < len; off += 1u << 30)
        crc = crc32(crc, data + off, (uInt)std::min<size_t>(len - off, 1u << 30));
    std::vector<unsigned char> tail;
    PutU32(tail, (uint32_t)crc);
    fwrite(head.data(), 1, head.size(), f);
    if(len) fwrite(data, 1, len, f);
    fwrite(tail.data(), 1, tail.size(), f);
}

// Deflate one band of filtered rows into a raw deflate stream.
bool DeflateBand(const std::vector<unsigned char>& in, bool last, std::vector<unsigned char>& out)
{
    z_stream zs = {};
    if(deflateInit2(&zs, Z_BEST_SPEED, Z_DEFLATED, -15, 8, Z_RLE) != Z_OK) return false;
    out.resize(deflateBound(&zs, in.size()) + 16);
    zs.next_in = const_cast<Bytef*>(in.data());
    zs.avail_in = (uInt)in.size();
    zs.next_out = out.data();
    zs.avail_out = (uInt)out.size();
    int ret = deflate(&zs, last ? Z_FINISH : Z_SYNC_FLUSH);
    bool ok = last ? ret == Z_STREAM_END : (ret == Z_OK && zs.avail_in == 0);
    out.resize(out.size() - zs.avail_out);
    deflateEnd(&zs);
    return ok;
}
}

bool WritePngParallel(const std::string& path, int width, int height, const unsigned char* bgr)
{
    const size_t row_bytes = (size_t)width * 3;
    int bands = std::max(1, std::min(omp_get_max_threads() * 2, height / 16));
    std::vector<std::vector<unsigned char>> packed(bands);
    std::vector<uLong> adler(bands);
    std::vector<size_t> raw_len(bands);
    bool ok = true;

    #pragma omp parallel for schedule(dynamic, 1) reduction(&& : ok)
    for(int b = 0; b < bands; b++)
    {
        int y0 = (int)((long long)height * b / bands);
        int y1 = (int)((long long)height * (b + 1) / bands);
        // Each row: filter type 1 (Sub), then RGB bytes minus the pixel to
        // the left.
        std::vector<unsigned char> filtered((size_t)(y1 - y0) * (row_bytes + 1));
        unsigned char* dst = filtered.data();
        for(int y = y0; y < y1; y++)
        {
            const unsigned char* src = bgr + (size_t)y * row_bytes;
            *dst++ = 1;
            unsigned char prev[3] = {0, 0, 0};
            for(int x = 0; x < width; x++)
            {
                unsigned char rgb[3] = {src[3 * x + 2], src[3 * x + 1], src[3 * x]};
                for(int c = 0; c < 3; c++)
                {
                    *dst++ = (unsigned char)(rgb[c] - prev[c]);
                    prev[c] = rgb[c];
                }
            }
        }
        raw_len[b] = filtered.size();
        adler[b] = adler32(adler32(0, nullptr, 0), filtered.data(), (uInt)filtered.size());
        ok = DeflateBand(filtered, b == bands - 1, packed[b]) && ok;
    }
    if(!ok) return false;

    // zlib stream: header (deflate, 32K window, fastest), bands, Adler-32.
    std::vector<unsigned char> idat = {0x78, 0x01};
    uLong sum = adler[0];
    for(int b = 0; b < bands; b++)
    {
        idat.insert(idat.end(), packed[b].begin(), packed[b].end());
        if(b > 0) sum = adler32_combine(sum, adler[b], (z_off_t)raw_len[b]);
    }
    PutU32(idat, (uint32_t)sum);

    FILE* f = fopen(path.c_str(), "wb");
    if(!f) return false;
    static const unsigned char signature[8] = {0x89, 'P', 'N', 'G', '\r', '\n', 0x1a, '\n'};
    fwrite(signature, 1, 8, f);
    std::vector<unsigned char> ihdr;
    PutU32(ihdr, width);
    PutU32(ihdr, height);
    ihdr.insert(ihdr.end(), {8, 2, 0, 0, 0});  // 8-bit, RGB, deflate, adaptive filters, no interlace
    WriteChunk(f, "IHDR", ihdr.data(), ihdr.size());
    WriteChunk(f, "IDAT", idat.data(), idat.size());
    WriteChunk(f, "IEND", nullptr, 0);
    return fclose(f) == 0;
}
