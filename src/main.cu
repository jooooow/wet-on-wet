#include <iostream>
#include <filesystem>
#include <future>
#include <opencv2/opencv.hpp>
#include "cuda_runtime.h"
#include "device_launch_parameters.h"
#include "cmdline.h"
#include "tool.h"
#include "layer.h"
#include "stroke.h"
#include "render.h"
#include "direction.h"
#include "watercolor.h"
#include "png_writer.h"

#define LAYER_NUM 5

#define IMSHOW(a, b) cv::imwrite(SAVE_ROOT + std::string(a) + ".png", b)

int SLIC_N_arr[LAYER_NUM] = {-1, 300, 900, 3000, 9000};
float SALLIENCY_SIGMA2_arr[LAYER_NUM] = {-1, 0.2, 0.05, 0.015, 0.006};
float SALLIENCY_LAMBDA_arr[LAYER_NUM] = {-1, 9.0, 8.0, 6.0, 4.0};
float saliency_th_arr[LAYER_NUM] = {0.7, 0.25, 0.15, 0.15, 0.10};
int brush_r[5] = {40, 25, 13, 8, 4};
int render_time[5] = {750, 600, 450, 300, 150};
std::string SAVE_ROOT;

int main(int argc, char* argv[])
{
    TIME_BEGIN(exec);
    TIME_BEGIN(console_src);
    cmdline::parser cmd;
    cmd.add<int>("gpu_id", 'g', "GPU device id", false, 0);
    cmd.add<int>("radius", 'r', "GPU device id", false, 10);
    cmd.add<int>("check_idx", 0, "check_idx(debug)", false, 0);
    cmd.add<int>("max_pixel_len", 0, "max pixel length of a stroke", false, 170);
    cmd.add<std::string>("SAVE_ROOT", 0, "save root", false, "../output/");
    cmd.add<std::string>("img_path", 'p', "image path", true, "");
    cmd.add<float>("src_scale", 0, "src_scale", false, 1);
    cmd.add<int>("default_phase_size", 0, "default phase size", false, 1);
    //cmd.add<int>("layer_size", 0, "layer_size", false, 5);
    cmd.add<int>("ETF", 0, "ETF iteration", false, 3);
    cmd.add<float>("simscale", 0, "simulation scale", false, 1.0);
    cmd.add<float>("exposure", 0, "exposure", false, 1.8);
    cmd.add<float>("saturation", 0, "saturation", false, 2.6);
    cmd.add<int>("phase_divide_threshold", 0, "phase_divide_threshold", false, 40000);
    //cmd.add<int>("r_min", 0, "minimum brush radius", false, 4);
    cmd.add<float>("fineness", 0, "fineness", false, 0.5);
    cmd.add<std::string>("dump_sim_state", 0, "save the simulation state before every layer to this directory (for tools/sim_replay)", false, "");
    cmd.add("dump_layers", 0, "save stroke canvas and simulation result after every layer");
    cmd.add<std::string>("data_dir", 0, "directory with paper textures and pigment file", false, "../data");
    cmd.parse_check(argc, argv);

    // Check the data files up front, before any GPU work.
    const std::string data_dir = cmd.get<std::string>("data_dir");
    const std::string paper_height_path = data_dir + "/" + PAPER_HEIGHT_FILE;
    const std::string paper_image_path  = data_dir + "/" + PAPER_IMAGE_FILE;
    const std::string pigment_path      = data_dir + "/" + PIGMENT_FILE;
    for(const std::string& path : {paper_height_path, paper_image_path, pigment_path})
    {
        if(!std::filesystem::is_regular_file(path))
        {
            fprintf(stderr, "error: missing data file %s (set --data_dir)\n", path.c_str());
            return 1;
        }
    }
    printf("data_dir = %s\n", data_dir.c_str());
    const bool dump_layers = cmd.exist("dump_layers");
    const std::string dump_sim_state = cmd.get<std::string>("dump_sim_state");
    if(!dump_sim_state.empty())
        std::filesystem::create_directories(dump_sim_state);

    int gpu_id = cmd.get<int>("gpu_id");
    int r = cmd.get<int>("radius");
    int max_pixel_len = cmd.get<int>("max_pixel_len");
    int check_idx = cmd.get<int>("check_idx");
    int default_phase_size = cmd.get<int>("default_phase_size");
    float src_scale = cmd.get<float>("src_scale");
    int ETF_ITER_NUM = cmd.get<int>("ETF");
    float simscale = cmd.get<float>("simscale");
    float exposure = cmd.get<float>("exposure");
    float saturation = cmd.get<float>("saturation");
    //layer_size = MIN(layer_size, LAYER_NUM);
    SAVE_ROOT = cmd.get<std::string>("SAVE_ROOT");
    std::filesystem::create_directories(SAVE_ROOT);
    int phase_divide_threshold = cmd.get<int>("phase_divide_threshold");
    std::string img_path = cmd.get<std::string>("img_path");
    //int r_min = cmd.get<int>("r_min");
    float fineness = cmd.get<float>("fineness");

    std::cout<<"SAVE_ROOT = "<<SAVE_ROOT<<std::endl;
    printf("max_pixel_len = %d\n", max_pixel_len);
    printf("src_scale = %.2f\n", src_scale);
    printf("ETF_ITER_NUM = %d\n", ETF_ITER_NUM);
    printf("simscale = %.2f\n", simscale);
    printf("exposure = %.2f, saturation = %.2f\n", exposure, saturation);
    printf("phase_divide_threshold = %d\n", phase_divide_threshold);
    //printf("r_min = %d\n", r_min);
    printf("fineness = %.2f\n", fineness);

    // Decode the source photo and the paper textures on other threads while
    // the CUDA context starts; the textures are needed only after the
    // abstraction stage.
    std::future<cv::Mat> src_img_future = std::async(std::launch::async, [&img_path] { return cv::imread(img_path); });
    std::shared_future<PaperTextures> paper_textures = LoadPaperTexturesAsync(paper_height_path, paper_image_path);

    printf("use gpu[%d]\n", gpu_id);
    TIME_BEGIN(set_device);
    cudaSetDevice(gpu_id);
    cudaFree(0);  // create the context now, while the images decode
    TIME_END(set_device);
    printf("init CUDA context done\n");

    // read src image
    TIME_BEGIN(read_src_img);
    cv::Mat src_img = src_img_future.get();
    if(src_img.empty())
    {
        printf("image path error!\n");
        return 1;
    }
    if(src_scale != 1.0)
    {
        cv::resize(src_img, src_img, cv::Size(), src_scale, src_scale);
    }
    int width = src_img.size().width;
    int height = src_img.size().height;
    float max_img_size = 4000.0f - PAPER_PADDING * 2;
    if(width % 32 != 0 || height % 32 != 0 || width > max_img_size || height > max_img_size)
    {
        if(width > max_img_size)
        {
            height *= max_img_size / width;
            width = max_img_size;
        }
        if(height > max_img_size)
        {
            width *= max_img_size / height;
            height = max_img_size;
        }
        cv::resize(src_img, src_img, cv::Size(width, height));
        width = ((int)(width / 32)) * 32;
        height = ((int)(height / 32)) * 32;
        src_img = src_img(cv::Rect(0, 0, width, height)).clone();
    }
    printf("img_size[%d * %d]\n", width, height);
    TIME_END(read_src_img);

    
    int layer_size = 5;
    int layer_cnt = 0;
    int max_brush_r = 0.025 * MAX(width, height);
    int brush_r_largest = max_brush_r / 1.8;
    int brush_r_smallest = MAX(2, (int)(MAX(width, height) * 0.001));
    int brush_r_init = brush_r_smallest + (brush_r_largest - brush_r_smallest) * (1 - fineness);
    int r_min_temp = brush_r_init;
    printf("brush_r_init = %d\n", brush_r_init);
    for(int i = LAYER_NUM - 1; i >= 0; i--)
    {
        brush_r[i] = r_min_temp;
        layer_cnt++;
        r_min_temp *= 1.8;
        if(r_min_temp > max_brush_r)
            break;
    }
    printf("max_brush_r = %d\n", max_brush_r);
    printf("real layer_size = %d, use radii:\n", layer_cnt);
    for(int i = 0; i < layer_cnt; i++)
    {
        brush_r[i] = brush_r[i + layer_size - layer_cnt];
        printf("%d ", brush_r[i]);
    }
    printf("\n");
    layer_size = layer_cnt;

    TIME_END(console_src);	

    TIME_BEGIN_required(total);

    TIME_BEGIN(preprocess);
    Preprocess(src_img);

    //IMSHOW("preprocessed", src_img);
    TIME_END(preprocess);

    //BGRu8* gpu_debug;
    //cudaMalloc((void**)&gpu_debug, height * width * sizeof(BGRu8));
    //BGRu8* cpu_debug = new BGRu8[width * height];

    TIME_BEGIN(memory_abstraction_saliency);
    BGRu8* gpu_src;
    BGRu8* gpu_abst[LAYER_NUM];
    float* gpu_saliencys[LAYER_NUM];
    float** gpu_saliencys_pointer;
    cudaMalloc((void**)&gpu_src, height * width * sizeof(BGRu8));
    cudaMalloc((void**)&gpu_saliencys_pointer, LAYER_NUM * sizeof(float*));
    for(int i = 0; i < LAYER_NUM; i++)
    {
        cudaMalloc((void**)&(gpu_abst[i]), height * width * sizeof(BGRu8));
        cudaMalloc((void**)&(gpu_saliencys[i]), height * width * sizeof(float));
    }
    cudaMemcpy(gpu_src, src_img.data, height * width * sizeof(BGRu8), cudaMemcpyHostToDevice);
    cudaMemcpy(gpu_saliencys_pointer, gpu_saliencys, LAYER_NUM * sizeof(float*), cudaMemcpyHostToDevice);
    TIME_END(memory_abstraction_saliency);

    TIME_BEGIN(memory_direction_field);
    cv::Mat src_img_gray;
    cv::cvtColor(src_img, src_img_gray, cv::COLOR_BGR2GRAY);
    unsigned char* gpu_src_gray;
    float* gpu_direction_field;
    float* gpu_gradient_mag;
    cudaMalloc((void**)&gpu_src_gray, height * width * sizeof(unsigned char));
    cudaMalloc((void**)&gpu_direction_field, height * width * sizeof(float));
    cudaMalloc((void**)&gpu_gradient_mag, height * width * sizeof(float));
    cudaMemcpy(gpu_src_gray, src_img_gray.data, height * width * sizeof(unsigned char), cudaMemcpyHostToDevice);
    TIME_END(memory_direction_field);
    
    /********* abstraction_saliency_direction ********/
    TIME_BEGIN(abstraction_saliency_direction);

    for(int i = 1; i < LAYER_NUM; i++)
    {
        AbstractionSaliency(
            width, 
            height, 
            gpu_src, 
            gpu_abst[i], 
            gpu_saliencys[i],
            SLIC_N_arr[i],
            10,
            10,
            SALLIENCY_LAMBDA_arr[i],
            SALLIENCY_SIGMA2_arr[i] * 0.2 * 0.2
        );
    }
    AbstractionSaliencyFirst(width, height, gpu_saliencys_pointer);

    DirectionFieldSmooth(width, height, gpu_src_gray, gpu_direction_field, gpu_gradient_mag, ETF_ITER_NUM, 1);

    cudaMemcpy(gpu_abst[0], gpu_abst[1], width * height * sizeof(BGRu8), cudaMemcpyDeviceToDevice);

    TIME_END(abstraction_saliency_direction);
    /***************************************************/

    /*float* cpu_direction_field = new float[height * width];
    cudaMemcpy(cpu_direction_field, gpu_direction_field, height * width * sizeof(float), cudaMemcpyDeviceToHost);
    cv::Mat d1 = GetDiectionFieldImg(width, height, cpu_direction_field);
    IMSHOW("direction_field", d1);*/

    TIME_BEGIN(prepare_canvas_memory);
    BGRu8* gpu_ref = gpu_src;
    BGRu8* gpu_gcanvas;
    BGRu8* gpu_layer0_canvas;
    cudaMalloc((void**)&gpu_gcanvas, width * height * sizeof(BGRu8));
    cudaMalloc((void**)&gpu_layer0_canvas, width * height * sizeof(BGRu8));
    Generator_InitCanvas(width, height, gpu_gcanvas, gpu_layer0_canvas);
    BGRu8* cpu_gcanvas = new BGRu8[width * height];
    BGRu8* cpu_append = new BGRu8[width * height];
    TIME_END(prepare_canvas_memory);

    //simulation memory
    TIME_BEGIN(prepare_simulator);
    int sim_width = width + 2 * PAPER_PADDING;
    int sim_height = height + 2 * PAPER_PADDING;
    unsigned char* gpu_cell;
    unsigned char* gpu_water_region_flag;
    __half* gpu_h_old;
    __half* gpu_gks;
    
    cudaMalloc((void**)&gpu_cell, sim_height * sim_width * sizeof(unsigned char));
    cudaMalloc((void**)&gpu_water_region_flag, sim_height * sim_width * sizeof(unsigned char));
    cudaMalloc((void**)&gpu_h_old, sim_height * sim_width * sizeof(__half));
    cudaMalloc((void**)&gpu_gks, sim_height * sim_width * sizeof(__half) * 5);
    cudaMemset(gpu_gks, 0, sim_height * sim_width * sizeof(__half) * 5);
    cudaMemset(gpu_cell, BLOCK, sim_height * sim_width * sizeof(unsigned char));
    cudaMemset(gpu_water_region_flag, 0, sim_height * sim_width * sizeof(unsigned char));
    cudaMemset(gpu_h_old, 0, sim_height * sim_width * sizeof(__half));
    TIME_BEGIN_required(read_pigment_file);
    Pigments pigments(pigment_path);
    TIME_END_required(read_pigment_file);

    BGRu8* gpu_output_canvas;
    cudaMalloc((void**)&gpu_output_canvas, sim_width * sim_height * sizeof(BGRu8));
    WatercolorSimulator watercolor_simulator(
        sim_width,
        sim_height,
        gpu_output_canvas,
        gpu_cell,
        gpu_water_region_flag,
        gpu_h_old,
        gpu_gks,
        paper_textures.get()
    );
    TIME_END(prepare_simulator);

    TIME_BEGIN_required(compute);
    for(int layer_idx = 0; layer_idx < layer_size; layer_idx++)
    {
        TIME_BEGIN(layer_iteration);

        r = brush_r[layer_idx];
        printf("-----------------------------------------------layer_idx = %d, r = %d\n", layer_idx, r);

        TIME_BEGIN2(layer_prepare);
        if(layer_idx >= 1)
        {
            watercolor_simulator.Dry();
            watercolor_simulator.ResetS(layer_idx == 1);
        }
        float* gpu_saliency = gpu_saliencys[layer_idx];
        TIME_END2(layer_prepare);

        TIME_BEGIN(get_generate_candidate);
        printf("r = %d\n", r);
        int candidate_num = GetCandidateNumber(width, height, r);
        printf("candidate_num = %d\n", candidate_num);
        unsigned int* gpu_candidates_flag;
        cudaMalloc((void**)&gpu_candidates_flag, candidate_num * sizeof(unsigned int));

        CheckSaliency(width, height, r, gpu_saliency, gpu_candidates_flag, saliency_th_arr[layer_idx]);

        PrefixInclusive(candidate_num, gpu_candidates_flag);

        unsigned int generate_candidates_num;
        cudaMemcpy(&generate_candidates_num, gpu_candidates_flag + candidate_num - 1, 1 * sizeof(unsigned int), cudaMemcpyDeviceToHost);
        printf("generate_candidates_num = %u\n", generate_candidates_num);

        int* gpu_generate_candidates;
        cudaMalloc((void**)&gpu_generate_candidates, generate_candidates_num * sizeof(int));
        GetCandidates(gpu_candidates_flag, candidate_num, gpu_generate_candidates);
        //cudaDeviceSynchronize();
        TIME_END(get_generate_candidate);


        TIME_BEGIN(GeneratePathAndFlag);
        int max_path_point_len = GetMaxPathPointLen(max_pixel_len, r);
        printf("max_path_point_len = %d\n", max_path_point_len);
        Pos* gpu_path_cache;
        cudaMalloc((void**)&gpu_path_cache, generate_candidates_num * max_path_point_len * sizeof(Pos));
        unsigned int* gpu_generate_candidates_flag;
        cudaMalloc((void**)&gpu_generate_candidates_flag, generate_candidates_num * sizeof(unsigned int));
        StrokeInfo* gpu_stroke_info;
        cudaMalloc((void**)&gpu_stroke_info, generate_candidates_num * sizeof(StrokeInfo));
        GeneratePathAndFlag(
            width, 
            height, 
            r,
            max_path_point_len,
            gpu_ref, 
            gpu_direction_field,
            gpu_saliency, 
            gpu_gcanvas, 
            generate_candidates_num,
            gpu_generate_candidates,
            gpu_stroke_info,
            gpu_path_cache, 
            gpu_generate_candidates_flag,
            saliency_th_arr[layer_idx]
        );
        //cudaDeviceSynchronize();
        TIME_END(GeneratePathAndFlag);
        CHECK_CUDA_ERR(GeneratePathAndFlag);

        unsigned int* gpu_generate_candidates_flag_temp;
        cudaMalloc((void**)&gpu_generate_candidates_flag_temp, generate_candidates_num * sizeof(unsigned int));


        TIME_BEGIN2(eliminate_stroke);
        EliminateStroke(
            width,
            height,
            r,
            gpu_ref,
            gpu_saliency, 
            gpu_gcanvas, 
            layer_idx == 0 ? nullptr : gpu_layer0_canvas,
            max_path_point_len,
            generate_candidates_num,
            gpu_stroke_info,
            gpu_path_cache,
            gpu_generate_candidates_flag
        );
        //cudaDeviceSynchronize();
        TIME_END2(eliminate_stroke);

        TIME_BEGIN(make_stroke_area);
        PrefixInclusive(generate_candidates_num, gpu_generate_candidates_flag);

        unsigned int* prefix_cpu = new unsigned int[generate_candidates_num];
        cudaMemcpy(prefix_cpu, gpu_generate_candidates_flag, generate_candidates_num * sizeof(unsigned int), cudaMemcpyDeviceToHost);
        int total_stroke_num = prefix_cpu[generate_candidates_num - 1];
        //int total_stroke_num;
        //cudaMemcpy(&total_stroke_num, gpu_generate_candidates_flag + generate_candidates_num - 1, 1 * sizeof(unsigned int), cudaMemcpyDeviceToHost);

        CHECK_CUDA_ERR(before_phase);

        int max_stroke_num_by_gpu = phase_divide_threshold;
        int dynamic_phase_size = (total_stroke_num + max_stroke_num_by_gpu - 1) / max_stroke_num_by_gpu;
        int phase_size = MAX(default_phase_size, dynamic_phase_size);
        printf("total_stroke_num = %d, max_stroke_num_by_gpu = %d, phase_size = %d\n", total_stroke_num, max_stroke_num_by_gpu, phase_size);
        for(int phase = 0; phase < phase_size; phase++)
        {
            CHECK_CUDA_ERR(before_switch_phase);
            printf("------------------phase = %d / %d\n", phase, phase_size);
            //printf("generate_candidates_num = %d, prefix_cpu[last] = %d\n", generate_candidates_num, prefix_cpu[generate_candidates_num - 1]);
            cudaMemcpy(gpu_generate_candidates_flag, prefix_cpu, generate_candidates_num * sizeof(unsigned int), cudaMemcpyHostToDevice);
            //cudaMemcpy(gpu_generate_candidates_flag, gpu_generate_candidates_flag_temp, generate_candidates_num * sizeof(unsigned int), cudaMemcpyHostToDevice);
            SwitchPhase(generate_candidates_num, gpu_generate_candidates_flag, phase, phase_size);
            //SwitchPhase2(generate_candidates_num, gpu_generate_candidates_flag, gpu_generate_candidates_flag_temp, phase, phase_size);

            unsigned int stroke_num;
            cudaMemcpy(&stroke_num, gpu_generate_candidates_flag + generate_candidates_num - 1, 1 * sizeof(unsigned int), cudaMemcpyDeviceToHost);
            printf("stroke_num = %u\n", stroke_num);

            CHECK_CUDA_ERR(switch_phase);

            int* gpu_stroke_lib_candidates;
            StrokeInfo* gpu_lib_stroke_info;
            unsigned int* gpu_stroke_sizes;
            unsigned int total_stroke_size;
            cudaMalloc((void**)&gpu_stroke_lib_candidates, stroke_num * sizeof(int));
            cudaMalloc((void**)&gpu_lib_stroke_info, stroke_num * sizeof(StrokeInfo));
            cudaMalloc((void**)&gpu_stroke_sizes, stroke_num * sizeof(unsigned int));
            GetCandidates(gpu_generate_candidates_flag, generate_candidates_num, gpu_stroke_lib_candidates);
            GetLibStrokeInfo(gpu_generate_candidates_flag, generate_candidates_num, gpu_stroke_info, gpu_lib_stroke_info);
            GetStrokeSizes(stroke_num, gpu_lib_stroke_info, gpu_stroke_sizes);
            PrefixInclusive(stroke_num, gpu_stroke_sizes);
            cudaMemcpy(&total_stroke_size, gpu_stroke_sizes + stroke_num - 1, 1 * sizeof(unsigned int), cudaMemcpyDeviceToHost);
            printf("total_stroke_size = %u pixels\n", total_stroke_size);
            unsigned char* gpu_stroke_areas;
            cudaMalloc((void**)&gpu_stroke_areas, total_stroke_size * sizeof(unsigned char));
            cudaMemset(gpu_stroke_areas, 0, total_stroke_size * sizeof(unsigned char));
            Pos* gpu_new_stroke_path;
            cudaMalloc((void**)&gpu_new_stroke_path, stroke_num * STROKE_SUBDIVIDED_NUM * sizeof(Pos));
            CHECK_CUDA_ERR(make_stroke_area_memory);

            //size_t free_size, total_size;
            //cudaMemGetInfo(&free_size, &total_size);
            //std::cout << "free_size = " << free_size << " bytes, total_size = " << free_size << "bytes" << std::endl;

            TIME_BEGIN2(make_stroke_area_kernel);
            MakeStrokeArea(
                width,
                height,
                r,
                max_path_point_len,
                stroke_num,
                gpu_stroke_lib_candidates,
                gpu_lib_stroke_info,
                gpu_path_cache,
                nullptr,//gpu_debug,
                gpu_stroke_sizes,
                gpu_stroke_areas,
                gpu_new_stroke_path
            );
            TIME_END2(make_stroke_area_kernel);
            //cudaDeviceSynchronize();
            TIME_END(make_stroke_area);
            CHECK_CUDA_ERR(make_stroke_area);
            //cudaMemcpy(cpu_debug, gpu_debug, width * height * sizeof(BGRu8), cudaMemcpyDeviceToHost);
            //ShowBGRImg(width, height, cpu_debug, "debug");

            /*TIME_BEGIN(save_check);
            //int check_idx = 0;
            unsigned int* cpu_stroke_sizes = new unsigned int[stroke_num];
            StrokeInfo* cpu_stroke_infos = new StrokeInfo[stroke_num];
            unsigned char* cpu_stroke_areas = new unsigned char[total_stroke_size];
            cudaMemcpy(cpu_stroke_sizes, gpu_stroke_sizes , stroke_num * sizeof(unsigned int), cudaMemcpyDeviceToHost);
            cudaMemcpy(cpu_stroke_infos, gpu_lib_stroke_info, stroke_num * sizeof(StrokeInfo), cudaMemcpyDeviceToHost);
            cudaMemcpy(cpu_stroke_areas, gpu_stroke_areas, total_stroke_size * sizeof(unsigned char), cudaMemcpyDeviceToHost);
            unsigned int check_size = cpu_stroke_sizes[check_idx];
            BGRu8* check_stroke = new BGRu8[check_size];
            StrokeInfo* check_info = cpu_stroke_infos + check_idx;
            int check_width = check_info->width;
            int check_height = check_info->height;
            unsigned int check_offset = check_idx == 0 ? 0 : cpu_stroke_sizes[check_idx - 1];
            printf("check_idx = %d, check_size = %d(%d * %d), check_offset = %d\n", check_idx, check_size, check_width, check_height, check_offset);
            for(int j = 0; j < check_height; j++)
            {
                for(int i = 0; i < check_width; i++)
                {
                    unsigned char pixel = *(cpu_stroke_areas + check_offset + j * check_width + i);
                    if(pixel)
                    {
                        check_stroke[j * check_width + i] = {pixel * 40, pixel * 40, pixel * 40};
                    }
                    else
                    {
                        check_stroke[j * check_width + i] = {0,0,0};
                    }
                }
            }
            ShowBGRImg(check_width, check_height, check_stroke, "check_stroke");
            TIME_END(save_check);*/
            
            TIME_BEGIN(construct_graph);

            long long matrix_size = (long long)stroke_num * (long long)stroke_num;
            printf("matrix_size = %ld\n", matrix_size);
            StrokeOverlapFlag* gpu_overlap_flags;
            cudaMalloc((void**)&gpu_overlap_flags, matrix_size * sizeof(StrokeOverlapFlag));
            CHECK_CUDA_ERR(CheckOverlap_malloc1);
            cudaMemset(gpu_overlap_flags, 0, matrix_size * sizeof(StrokeOverlapFlag));
            CHECK_CUDA_ERR(CheckOverlap_malloc2);
            char* gpu_is_overlap;
            cudaMalloc((void**)&gpu_is_overlap, matrix_size);
            CHECK_CUDA_ERR(CheckOverlap_malloc3);
            cudaMemset(gpu_is_overlap, 0, matrix_size);
            CHECK_CUDA_ERR(CheckOverlap_malloc4);
            TIME_BEGIN2(check_overlap_kernel);
            CheckOverlap(
                r,
                (int)stroke_num,
                gpu_overlap_flags,
                gpu_is_overlap,
                gpu_lib_stroke_info,
                gpu_stroke_sizes,
                gpu_stroke_areas,
                gpu_new_stroke_path
            );
            CHECK_CUDA_ERR(CheckOverlap);
            TIME_END2(check_overlap_kernel);
        
            //cudaDeviceSynchronize();

            TIME_END(construct_graph);

            /*StrokeOverlapFlag* cpu_overlap_flags = new StrokeOverlapFlag[matrix_size];
            cudaMemcpy(cpu_overlap_flags, gpu_overlap_flags, matrix_size * sizeof(StrokeOverlapFlag), cudaMemcpyDeviceToHost);
            int checkj = 1509, checki = 1566;
            StrokeOverlapFlag check_flag = cpu_overlap_flags[checkj * stroke_num + checki];
            for(int j = 0; j < STROKE_SUBDIV; j++)
            {
                for(int i = 0; i < STROKE_SUBDIV; i++)
                {
                    printf("%d ", (int)check_flag.flag[j * STROKE_SUBDIV + i]);
                }
                printf("\n");
            }//*/

            TIME_BEGIN(draw_iteration);

            StrokeProgressiveImprove* gpu_stroke_improves;
            cudaMalloc((void**)&gpu_stroke_improves, stroke_num * sizeof(StrokeProgressiveImprove));

            unsigned int* gpu_stroke_selected_flag;
            cudaMalloc((void**)&gpu_stroke_selected_flag, stroke_num * sizeof(unsigned int));
            int* gpu_selected_stroke_partition;
            cudaMalloc((void**)&gpu_selected_stroke_partition, stroke_num * sizeof(int));
            StrokeParitionState* gpu_stroke_state;
            cudaMalloc((void**)&gpu_stroke_state, stroke_num * sizeof(StrokeParitionState));
            int* gpu_selected_num;
            cudaMalloc((void**)&gpu_selected_num, 1 * sizeof(int));
            int cpu_selected_num;
            CHECK_CUDA_ERR(select_stroke_memory1);

            //cudaMemGetInfo(&free_size, &total_size);
            //std::cout << "*free_size = " << free_size << " bytes, total_size = " << free_size << "bytes" << std::endl;


            int draw_stroke_num_iter = 0;
            for(int iter = 0; iter < 20; iter++)
            {
                //cudaMemset(gpu_append, 255, width * height * sizeof(BGRu8));
                //TIME_BEGIN(compute_improve);
                GetStrokeImproveValue(
                    r,
                    (int)stroke_num,
                    gpu_lib_stroke_info,
                    gpu_stroke_sizes,
                    gpu_stroke_areas,
                    gpu_stroke_improves,
                    width,
                    gpu_ref,
                    gpu_gcanvas
                );
                //cudaDeviceSynchronize();
                //TIME_END(compute_improve);

                int draw_stroke_num_cpu = 0;

                CHECK_CUDA_ERR(before_select_stroke);

                //TIME_BEGIN(select_stroke);
                cudaMemset(gpu_stroke_selected_flag, 0, stroke_num * sizeof(unsigned int));
                cudaMemset(gpu_selected_stroke_partition, 0, stroke_num * sizeof(int));
                cudaMemset(gpu_stroke_state, 0, stroke_num * sizeof(StrokeParitionState));
                CHECK_CUDA_ERR(select_stroke_memory2);
                for(int i = 0; ; i++)
                {
                    cudaMemset(gpu_selected_num, 0, 1 * sizeof(int));
                    CHECK_CUDA_ERR(select_stroke_cudaMemset);
                    SelectStroke(
                        r,
                        (int)stroke_num,
                        gpu_stroke_state,
                        gpu_is_overlap,
                        gpu_overlap_flags,
                        gpu_stroke_improves,
                        gpu_stroke_selected_flag,
                        gpu_selected_stroke_partition,
                        gpu_selected_num
                    );
                    CHECK_CUDA_ERR(select_stroke_kernel);
                    cudaMemcpy(&cpu_selected_num, gpu_selected_num, 1 * sizeof(int), cudaMemcpyDeviceToHost);
                    //printf("[%d] select %d strokes\n", i, cpu_selected_num);
                    draw_stroke_num_cpu += cpu_selected_num;
                    if(cpu_selected_num == 0)
                        break;
                    DeleteStroke(
                        (int)stroke_num,
                        gpu_stroke_state,
                        gpu_is_overlap,
                        gpu_overlap_flags,
                        gpu_stroke_improves,
                        gpu_stroke_selected_flag,
                        gpu_selected_stroke_partition
                    );
                    //cudaDeviceSynchronize();
                    CHECK_CUDA_ERR(delete_stroke_kernel);
                }
                //cudaDeviceSynchronize();
                CHECK_CUDA_ERR(select_stroke);
                //TIME_END(select_stroke);

                //TIME_BEGIN(draw_stroke);
                PrefixInclusive(stroke_num, gpu_stroke_selected_flag);
                int draw_stroke_num;
                cudaMemcpy(&draw_stroke_num, gpu_stroke_selected_flag + stroke_num - 1, 1 * sizeof(unsigned int), cudaMemcpyDeviceToHost);
                //printf("draw_stroke_num = %d, %d\n", draw_stroke_num, draw_stroke_num_cpu);
                //printf("draw_stroke_num_cpu = %d\n", draw_stroke_num_cpu);
                draw_stroke_num_iter += draw_stroke_num_cpu;
                if(draw_stroke_num_cpu == 0)
                    break;

                int* gpu_draw_stroke_idx;
                cudaMalloc((void**)&gpu_draw_stroke_idx, draw_stroke_num_cpu * sizeof(int));
                GetCandidates(gpu_stroke_selected_flag, stroke_num, gpu_draw_stroke_idx);
                DrawStroke(
                    r,
                    draw_stroke_num_cpu,
                    gpu_draw_stroke_idx,
                    gpu_lib_stroke_info,
                    gpu_stroke_sizes,
                    gpu_stroke_areas,
                    gpu_selected_stroke_partition,
                    width,
                    height,
                    gpu_gcanvas,
                    nullptr,//gpu_append,
                    layer_idx == 0 ? gpu_layer0_canvas : nullptr,
                    gpu_cell,
                    gpu_water_region_flag,
                    gpu_h_old,
                    gpu_gks,
                    pigments.gpu_pigments
                );
                //cudaDeviceSynchronize();
                CHECK_CUDA_ERR(draw_stroke);
                //cudaFree(gpu_draw_stroke_idx);

                //TIME_END(draw_stroke);

                /*cudaMemcpy(cpu_gcanvas, gpu_gcanvas, width * height * sizeof(BGRu8), cudaMemcpyDeviceToHost);
                ShowBGRImg(width, height, cpu_gcanvas, "cpu_gcanvas_" + std::to_string(layer_idx) + "_" + std::to_string(iter));
                cudaMemcpy(cpu_append, gpu_append, width * height * sizeof(BGRu8), cudaMemcpyDeviceToHost);
                ShowBGRImg(width, height, cpu_append, "debug/append_" + std::to_string(layer_idx) + "_" + std::to_string(iter));//*/

                //return;
            }
            std::cout<<"done"<<std::endl;
            printf("draw_stroke_num_iter = %d\n", draw_stroke_num_iter);
            if(draw_stroke_num_iter == 0)
            {
                continue;
            }
            //cudaDeviceSynchronize();
            TIME_END(draw_iteration);

            /*TIME_BEGIN(save_gcanvas_img);
            cudaMemcpy(cpu_gcanvas, gpu_gcanvas, width * height * sizeof(BGRu8), cudaMemcpyDeviceToHost);
            ShowBGRImg(width, height, cpu_gcanvas, "cpu_gcanvas_" + std::to_string(layer_idx));
            cudaMemcpy(cpu_append, gpu_append, width * height * sizeof(BGRu8), cudaMemcpyDeviceToHost);
            ShowBGRImg(width, height, cpu_append, "append_" + std::to_string(layer_idx));
            TIME_END(save_gcanvas_img);*/

            TIME_BEGIN(layer_cudaFree);

            cudaFree(gpu_stroke_lib_candidates);
            cudaFree(gpu_lib_stroke_info);
            cudaFree(gpu_stroke_sizes);
            cudaFree(gpu_stroke_areas);
            cudaFree(gpu_new_stroke_path);
            cudaFree(gpu_overlap_flags);
            cudaFree(gpu_is_overlap);
            cudaFree(gpu_stroke_selected_flag);
            cudaFree(gpu_selected_stroke_partition);
            cudaFree(gpu_stroke_state);
            cudaFree(gpu_selected_num);
            TIME_END(layer_cudaFree);
        }

        cudaFree(gpu_candidates_flag);
        cudaFree(gpu_generate_candidates);
        cudaFree(gpu_path_cache);
        cudaFree(gpu_generate_candidates_flag);
        cudaFree(gpu_stroke_info);

        CHECK_CUDA_ERR(layer);

        CHECK_CUDA_ERR(after_phase);


        /******************simulation*******************/
        TIME_BEGIN2(simulation);
        watercolor_simulator.cleartick2();
        if(!dump_sim_state.empty())
            watercolor_simulator.SaveState(dump_sim_state + "/layer_" + std::to_string(layer_idx) + ".bin");
        for(int t = 0; t < render_time[layer_idx] * simscale; t++)
        {
            watercolor_simulator.Simulation();
        }
        watercolor_simulator.Rendering(exposure, saturation);
        TIME_END2(simulation);

        if(dump_layers)
        {
            // Stroke canvas (what the strokes should look like) and the
            // simulated, rendered result after this layer.
            cudaMemcpy(cpu_gcanvas, gpu_gcanvas, width * height * sizeof(BGRu8), cudaMemcpyDeviceToHost);
            ShowBGRImg(width, height, cpu_gcanvas, "strokes_" + std::to_string(layer_idx));
            BGRu8* cpu_layer_result = new BGRu8[sim_width * sim_height];
            cudaMemcpy(cpu_layer_result, gpu_output_canvas, sim_width * sim_height * sizeof(BGRu8), cudaMemcpyDeviceToHost);
            ShowBGRImg(sim_width, sim_height, cpu_layer_result, "result_" + std::to_string(layer_idx));
            delete[] cpu_layer_result;
        }

        /*TIME_BEGIN(save_output_canvas);
        BGRu8* cpu_output_canvas = new BGRu8[sim_width * sim_height];
        cudaMemcpy(cpu_output_canvas, gpu_output_canvas, sim_width * sim_height * sizeof(BGRu8), cudaMemcpyDeviceToHost);
        ShowBGRImg(sim_width, sim_height, cpu_output_canvas, "result_" + std::to_string(layer_idx));
        TIME_END(save_output_canvas);*/

        //cudaDeviceSynchronize();

        TIME_END(layer_iteration);

        CHECK_CUDA_ERR(simulation);
    }
    cudaDeviceSynchronize();  // kernels are asynchronous: wait before stopping the clock
    TIME_END_required(compute);

    //ShowBGRImg(width, height, cpu_gcanvas, "cpu_gcanvas");
    
    /*TIME_BEGIN(save_abstraction_saliency);
    BGRu8* abst = new BGRu8[height * width];
    float* cpu_saliency = new float[height * width];
    for(int i = 0; i < LAYER_NUM; i++)
    {
        cudaMemcpy(abst, gpu_abst[i], height * width * sizeof(BGRu8), cudaMemcpyDeviceToHost);
        ShowBGRImg(width, height, abst, "abst_" + std::to_string(i));
        cudaMemcpy(cpu_saliency, gpu_saliencys[i], height * width * sizeof(float), cudaMemcpyDeviceToHost);
        ShowFloatImg(width, height, cpu_saliency, 255, "saliency_" + std::to_string(i));
    }
    TIME_END(save_abstraction_saliency);

    delete[] abst;
    delete[] cpu_saliency;*/

    /*BGRu8* cpu_layer0 = new BGRu8[width * height];
    cudaMemcpy(cpu_layer0, gpu_layer0_canvas, width * height * sizeof(BGRu8), cudaMemcpyDeviceToHost);
    ShowBGRImg(width, height, cpu_layer0, "glayer0");*/
    TIME_BEGIN(save_output_canvas);

    CHECK_CUDA_ERR_required(before_save);

    BGRu8* cpu_output_canvas = new BGRu8[sim_width * sim_height];
    cudaMemcpy(cpu_output_canvas, gpu_output_canvas, sim_width * sim_height * sizeof(BGRu8), cudaMemcpyDeviceToHost);
    if(!WritePngParallel(SAVE_ROOT + "result.png", sim_width, sim_height, (const unsigned char*)cpu_output_canvas))
    {
        fprintf(stderr, "error: cannot write %sresult.png\n", SAVE_ROOT.c_str());
        return 1;
    }
    TIME_END(save_output_canvas);

    //TIME_BEGIN(watercolor_simulation);
    
    //cudaDeviceSynchronize();
    //TIME_END(watercolor_simulation);

    CHECK_CUDA_ERR(general);

    TIME_END_required(total);
    //float comp_time = elapse_total.count() * 1e-9 - elapse_prepare_simulator.count() * 1e-9;
    //printf("computation time = %.2f s\n", comp_time);

    //float computation_time = (elapse_total.count() - ) * 1e-9 


    /*TIME_BEGIN(free_memory);
    cudaFree(gpu_src);
    for(int i = 0; i < LAYER_NUM; i++)
    {
        cudaFree(gpu_abst[i]);
        cudaFree(gpu_saliencys[i]);
    }

    cudaFree(gpu_gcanvas);
    cudaFree(gpu_src_gray);
    cudaFree(gpu_direction_field);
    cudaFree(gpu_gradient_mag);
    cudaFree(gpu_append);
    cudaFree(gpu_layer0_canvas);

    delete[] cpu_gcanvas;
    delete[] cpu_append;

    TIME_END(free_memory);*/

    TIME_END(exec);

    return 0;
}