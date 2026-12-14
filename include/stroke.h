#pragma once

#include "type.h"
#include <cuda_fp16.h>
#include "watercolor.h"

#define STROKE_SUBDIV 4
#define STROKE_SUBDIV_SCALE 10
#define STROKE_SUBDIVIDED_NUM STROKE_SUBDIV * STROKE_SUBDIV_SCALE

struct StrokeOverlapFlag
{
    //unsigned char flag[STROKE_SUBDIV * STROKE_SUBDIV];
    unsigned short flag;
};

struct StrokeProgressiveImprove
{
    double imp[STROKE_SUBDIV];
};

struct StrokeParitionState
{
    char sta[STROKE_SUBDIV];
};

int GetCandidateNumber(int width, int height, int r);

__host__ __device__ Pos CandidateIdx2Position(int width, int height, int r, int idx);

void CheckSaliency(int width, int height, int r, float* saliency, unsigned int* flags, float th);

void GetCandidates(unsigned int* prefix, int len, int* res);

void GetLibStrokeInfo(unsigned int* prefix, int len, StrokeInfo* stroke_info, StrokeInfo* lib_stroke_info);

void GetStrokeSizes(int stroke_num, StrokeInfo* lib_stroke_info, unsigned int* stroke_sizes);

void GeneratePathAndFlag(
    int width, 
    int height, 
    int r,
    int max_path_point_len,
    BGRu8* ref, 
    float* direction_field,
    float* saliency,
    BGRu8* canvas, 
    int generate_candidates_num, 
    int* generate_candidates,
    StrokeInfo* stroke_info,
    Pos* path_cache, 
    unsigned int* candidates_flag,
    float sth
);

void SwitchPhase(
    int len,
    unsigned int* prefix,
    int phase,
    int phase_size
);

void SwitchPhase2(
    int len,
    unsigned int* prefix,
    unsigned int* prefix_temp,
    int phase,
    int phase_size
);

void EliminateStroke(
    int width,
    int height,
    int r,
    BGRu8* ref,
    float* saliency,
    BGRu8* canvas,
    BGRu8* layer0_canvas,
    int max_path_point_len,
    int generate_candidates_num, 
    StrokeInfo* stroke_info,
    Pos* path_cache, 
    unsigned int* candidates_flag
);

void MakeStrokeArea(
    int width,
    int height,
    int r,
    int max_path_point_len,
    int stroke_num,
    int* stroke_lib_candidates, 
    StrokeInfo* stroke_info,
    Pos* path_cache,
    BGRu8* debug,
    unsigned int* stroke_sizes,
    unsigned char* stroke_areas,
    Pos* new_stroke_path
);

void CheckOverlap(
    int r,
    int stroke_num,
    StrokeOverlapFlag* overlap_flags,
    char* is_overlap,
    StrokeInfo* stroke_info,
    unsigned int* stroke_sizes,
    unsigned char* stroke_areas,
    Pos* new_stroke_path
);

void GetStrokeImproveValue(
    int r,
    int stroke_num,
    StrokeInfo* stroke_infos,
    unsigned int* stroke_sizes,
    unsigned char* stroke_areas,
    StrokeProgressiveImprove* stroke_improves,
    int width,
    BGRu8* refer,
    BGRu8* canvas
);

void SelectStroke(
    int r,
    int stroke_num,
    StrokeParitionState* stroke_state,
    char* is_overlap,
    StrokeOverlapFlag* overlap_flags,
    StrokeProgressiveImprove* stroke_improves,
    unsigned int* stroke_selected_flag,
    int* selected_stroke_partition,
    int* selected_num
);

void DeleteStroke(
    int stroke_num,
    StrokeParitionState* stroke_state,
    char* is_overlap,
    StrokeOverlapFlag* overlap_flags,
    StrokeProgressiveImprove* stroke_improves,
    unsigned int* stroke_selected_flag,
    int* selected_stroke_partition
);

void DrawStroke(
    int r,
    int draw_stroke_num,
    int* draw_stroke_idx,
    StrokeInfo* stroke_infos,
    unsigned int* stroke_sizes,
    unsigned char* stroke_areas,
    int* selected_stroke_partition,
    int width,
    int height,
    BGRu8* canvas,
    BGRu8* append,
    BGRu8* layer0,
    unsigned char* cell,
    unsigned char* water_region_flag,
    __half* h_old,
    __half* gks,
    Pigment* pigments
);
