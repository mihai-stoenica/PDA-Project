#define _CRT_SECURE_NO_WARNINGS
#include <iostream>
#include <vector>
#include <chrono>
#include <string>
#include <filesystem> 
#include <mpi.h>
#include <omp.h>

#define STB_IMAGE_IMPLEMENTATION
#include "stb_image.h"
#define STB_IMAGE_WRITE_IMPLEMENTATION
#include "stb_image_write.h"

namespace fs = std::filesystem; 

int main(int argc, char** argv) {
    int NO_IMAGES = 10;

    int provided;
    MPI_Init_thread(&argc, &argv, MPI_THREAD_FUNNELED, &provided);

    int rank, size;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    std::string input_dir = "input_images";
    std::string output_dir = "output_images";
    int successful_images = 0;

    std::vector<std::string> input_files;
    std::vector<std::string> output_files;
    int total_images = 0;

    if (rank == 0) {
        std::cout << "Starting Hybrid (MPI + OpenMP) Batch Processing in '" << input_dir << "' on " << size << " processes...\n";

        fs::create_directories(output_dir);

        for (const auto& entry : fs::directory_iterator(input_dir)) {
            if (!entry.is_regular_file()) continue;
            fs::path input_path = entry.path();
            std::string ext = input_path.extension().string();

            if (ext != ".jpg" && ext != ".jpeg" && ext != ".png") continue;

            input_files.push_back(input_path.string());
            output_files.push_back(output_dir + "/hybrid_" + input_path.filename().string());
        }

        if (input_files.size() > NO_IMAGES) {
            input_files.resize(NO_IMAGES);
            output_files.resize(NO_IMAGES);
        }

        total_images = input_files.size();
    }

    MPI_Bcast(&total_images, 1, MPI_INT, 0, MPI_COMM_WORLD);

    auto batch_start = std::chrono::high_resolution_clock::now();

    for (int i = 0; i < total_images; ++i) {
        std::string input_file;
        std::string output_file;
        int name_len[2] = { 0, 0 };

        if (rank == 0) {
            input_file = input_files[i];
            output_file = output_files[i];
            name_len[0] = input_file.length();
            name_len[1] = output_file.length();
        }

        MPI_Bcast(name_len, 2, MPI_INT, 0, MPI_COMM_WORLD);

        if (rank != 0) {
            input_file.resize(name_len[0]);
            output_file.resize(name_len[1]);
        }

        MPI_Bcast(const_cast<char*>(input_file.data()), name_len[0], MPI_CHAR, 0, MPI_COMM_WORLD);
        MPI_Bcast(const_cast<char*>(output_file.data()), name_len[1], MPI_CHAR, 0, MPI_COMM_WORLD);

        int width = 0, height = 0, channels = 0;
        unsigned char* img = nullptr;
        std::vector<unsigned char> img_vec;
        int load_success = 1;

        if (rank == 0) {
            img = stbi_load(input_file.c_str(), &width, &height, &channels, 0);
            if (!img) {
                std::cerr << "Failed to load " << input_file << ". Skipping...\n";
                load_success = 0;
            }
            else {
                successful_images++;
            }
        }

        MPI_Bcast(&load_success, 1, MPI_INT, 0, MPI_COMM_WORLD);
        if (load_success == 0) continue;

        MPI_Bcast(&width, 1, MPI_INT, 0, MPI_COMM_WORLD);
        MPI_Bcast(&height, 1, MPI_INT, 0, MPI_COMM_WORLD);
        MPI_Bcast(&channels, 1, MPI_INT, 0, MPI_COMM_WORLD);

        int img_size = width * height * channels;
        img_vec.resize(img_size);

        if (rank == 0) {
            std::copy(img, img + img_size, img_vec.begin());
        }
        MPI_Bcast(img_vec.data(), img_size, MPI_UNSIGNED_CHAR, 0, MPI_COMM_WORLD);

        int radius = 5;
        float weight = 1.0f / ((radius * 2 + 1) * (radius * 2 + 1));

        int rows_per_proc = height / size;
        int start_y = rank * rows_per_proc;
        int end_y = (rank == size - 1) ? height : start_y + rows_per_proc;

        if (start_y < radius) start_y = radius;
        if (end_y > height - radius) end_y = height - radius;

        int local_rows = end_y - start_y;
        if (local_rows < 0) local_rows = 0;

        int local_elements = local_rows * width * channels;
        std::vector<unsigned char> local_output(local_elements);

        #pragma omp parallel for
        for (int y = start_y; y < end_y; ++y) {
            for (int x = radius; x < width - radius; ++x) {
                for (int c = 0; c < channels; ++c) {
                    float sum = 0.0f;
                    for (int ky = -radius; ky <= radius; ++ky) {
                        for (int kx = -radius; kx <= radius; ++kx) {
                            int index = ((y + ky) * width + (x + kx)) * channels + c;
                            sum += img_vec[index] * weight;
                        }
                    }
                    int local_index = ((y - start_y) * width + x) * channels + c;
                    local_output[local_index] = static_cast<unsigned char>(sum);
                }
            }
        }

        std::vector<int> recvcounts(size);
        std::vector<int> displs(size);

        MPI_Gather(&local_elements, 1, MPI_INT, recvcounts.data(), 1, MPI_INT, 0, MPI_COMM_WORLD);

        if (rank == 0) {
            displs[0] = radius * width * channels;
            for (int p = 1; p < size; ++p) {
                displs[p] = displs[p - 1] + recvcounts[p - 1];
            }
        }

        std::vector<unsigned char> final_output(img_size);
        if (rank == 0) std::copy(img_vec.begin(), img_vec.end(), final_output.begin());

        MPI_Gatherv(local_output.data(), local_elements, MPI_UNSIGNED_CHAR,
            final_output.data(), recvcounts.data(), displs.data(), MPI_UNSIGNED_CHAR,
            0, MPI_COMM_WORLD);

        if (rank == 0) {
            stbi_write_jpg(output_file.c_str(), width, height, channels, final_output.data(), 100);
            stbi_image_free(img);
        }
    }

    if (rank == 0) {
        auto batch_end = std::chrono::high_resolution_clock::now();
        std::chrono::duration<double, std::milli> duration = batch_end - batch_start;

        std::cout << "\n========================================\n";
        std::cout << "HYBRID BATCH COMPLETE\n";
        std::cout << "Images Processed: " << successful_images << "\n";
        std::cout << "Total Batch Time: " << duration.count() / 1000.0 << " seconds (" << duration.count() << " ms)\n";
        if (successful_images > 0) {
            std::cout << "Avg. Time per Image: " << duration.count() / successful_images << " ms\n";
        }
        std::cout << "========================================\n";
    }

    MPI_Finalize();
    return 0;
}