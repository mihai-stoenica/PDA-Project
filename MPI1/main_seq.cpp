#define _CRT_SECURE_NO_WARNINGS
#include <iostream>
#include <vector>
#include <chrono>
#include <string>
#include <filesystem> 

#define STB_IMAGE_IMPLEMENTATION
#include "stb_image.h"
#define STB_IMAGE_WRITE_IMPLEMENTATION
#include "stb_image_write.h"

namespace fs = std::filesystem; 

int main() {
    int NO_IMAGES = 10;

    int successful_images = 0;
    std::string input_dir = "input_images";
    std::string output_dir = "output_images";

    fs::create_directories(output_dir);

    std::cout << "Starting SEQUENTIAL Batch Processing for images in '" << input_dir << "'...\n";
    std::cout << "This runs on a single CPU core. It might take a while!\n";

    auto batch_start = std::chrono::high_resolution_clock::now();

    int processed = 0;

    for (const auto& entry : fs::directory_iterator(input_dir)) {

        if (!entry.is_regular_file()) continue;
        fs::path input_path = entry.path();
        std::string ext = input_path.extension().string();
        if (ext != ".jpg" && ext != ".jpeg" && ext != ".png") continue;

        std::string input_file = input_path.string();
        std::string output_file = output_dir + "/seq_" + input_path.filename().string();

        int width, height, channels;
        unsigned char* img = stbi_load(input_file.c_str(), &width, &height, &channels, 0);

        if (!img) {
            std::cerr << "Failed to load " << input_file << ". Skipping...\n";
            continue;
        }

        successful_images++;
        processed++;

        std::vector<unsigned char> output(width * height * channels);

        for (int j = 0; j < width * height * channels; j++) {
            output[j] = img[j];
        }

        int radius = 5;
        float weight = 1.0f / ((radius * 2 + 1) * (radius * 2 + 1));

        for (int y = radius; y < height - radius; ++y) {
            for (int x = radius; x < width - radius; ++x) {
                for (int c = 0; c < channels; ++c) {
                    float sum = 0.0f;
                    for (int ky = -radius; ky <= radius; ++ky) {
                        for (int kx = -radius; kx <= radius; ++kx) {
                            int index = ((y + ky) * width + (x + kx)) * channels + c;
                            sum += img[index] * weight;
                        }
                    }
                    output[(y * width + x) * channels + c] = static_cast<unsigned char>(sum);
                }
            }
        }

        stbi_write_jpg(output_file.c_str(), width, height, channels, output.data(), 100);
        stbi_image_free(img);

        if (processed >= NO_IMAGES) {
            break;
        }
    }

    auto batch_end = std::chrono::high_resolution_clock::now();
    std::chrono::duration<double, std::milli> duration = batch_end - batch_start;

    std::cout << "\n========================================\n";
    std::cout << "SEQUENTIAL BATCH COMPLETE\n";
    std::cout << "Images Processed: " << successful_images << "\n";
    std::cout << "Total Batch Time: " << duration.count() / 1000.0 << " seconds (" << duration.count() << " ms)\n";
    if (successful_images > 0) {
        std::cout << "Avg. Time per Image: " << duration.count() / successful_images << " ms\n";
    }
    std::cout << "========================================\n";

    return 0;
}