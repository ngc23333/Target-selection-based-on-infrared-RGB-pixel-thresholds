#pragma once

#include <opencv2/core.hpp>

#include <cstdint>
#include <vector>

namespace brightness {

enum class Selection { All, Brightest };

struct Config {
    int low = 120;
    int high = 180;
    int min_area = 4;
    int min_strong = 2;
    int max_area = 0;  // Zero means no upper limit.
    int close_size = 0;  // Zero disables closing; otherwise a positive odd number.
    Selection select = Selection::All;
};

struct Detection {
    // Inclusive coordinates: width = xmax - xmin + 1.
    int xmin = 0;
    int ymin = 0;
    int xmax = 0;
    int ymax = 0;
    int area = 0;
    int strong_count = 0;
    int peak = 0;
    std::uint64_t sum_gray = 0;
};

// CV_8UC1 only. Non-contiguous matrices / row strides are supported.
// Closing affects connectivity only. All reported statistics use original
// pixels >= low, excluding pixels synthesized by morphology.
std::vector<Detection> detect(const cv::Mat& gray, const Config& config = {});

struct LetterboxResult {
    cv::Mat gray;
    int original_width = 0;
    int original_height = 0;
    int resized_width = 0;
    int resized_height = 0;
    int pad_left = 0;
    int pad_top = 0;
};

// Preserve aspect ratio; positive half-up rounding, zero padding.
// Use INTER_AREA for downsampling and INTER_LINEAR for upsampling.
// Returned boxes from detect(result.gray) are in the padded image coordinates.
LetterboxResult letterbox(const cv::Mat& gray, int width = 640, int height = 640);

}  // namespace brightness
