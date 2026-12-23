#include "detector.hpp"

#include <opencv2/imgproc.hpp>

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace brightness {
namespace {

void validate(const Config& config) {
    if (config.low < 1 || config.high > 255 || config.low > config.high) {
        throw std::invalid_argument("thresholds must satisfy 1 <= low <= high <= 255");
    }
    if (config.min_area < 1 || config.min_strong < 1 || config.max_area < 0 ||
        (config.max_area > 0 && config.max_area < config.min_area)) {
        throw std::invalid_argument("min_area/min_strong must be positive; max_area must be 0 or >= min_area");
    }
    if (config.close_size < 0 ||
        (config.close_size != 0 && config.close_size % 2 == 0)) {
        throw std::invalid_argument("close_size must be zero or a positive odd number");
    }
}

bool brighterFirst(const Detection& left, const Detection& right) {
    if (left.peak != right.peak) return left.peak > right.peak;
    if (left.sum_gray != right.sum_gray) return left.sum_gray > right.sum_gray;
    if (left.area != right.area) return left.area > right.area;
    if (left.xmin != right.xmin) return left.xmin < right.xmin;
    return left.ymin < right.ymin;
}

}  // namespace

std::vector<Detection> detect(const cv::Mat& gray, const Config& config) {
    validate(config);
    if (gray.empty()) return {};
    if (gray.type() != CV_8UC1) {
        throw std::invalid_argument("detect requires CV_8UC1 grayscale input");
    }

    cv::Mat low_mask;
    cv::compare(gray, config.low, low_mask, cv::CMP_GE);
    cv::Mat connectivity_mask = low_mask;
    if (config.close_size > 1) {
        connectivity_mask = cv::Mat();
        const auto kernel = cv::getStructuringElement(
            cv::MORPH_RECT, cv::Size(config.close_size, config.close_size));
        cv::morphologyEx(low_mask, connectivity_mask, cv::MORPH_CLOSE, kernel);
    }

    cv::Mat labels;
    const int count = cv::connectedComponents(connectivity_mask, labels, 8, CV_32S);
    std::vector<Detection> statistics(static_cast<std::size_t>(count));
    for (int y = 0; y < gray.rows; ++y) {
        const auto* values = gray.ptr<std::uint8_t>(y);
        const auto* original = low_mask.ptr<std::uint8_t>(y);
        const auto* row_labels = labels.ptr<int>(y);
        for (int x = 0; x < gray.cols; ++x) {
            const int label = row_labels[x];
            if (original[x] == 0 || label == 0) continue;
            auto& object = statistics[static_cast<std::size_t>(label)];
            if (object.area == 0) {
                object.xmin = object.xmax = x;
                object.ymin = object.ymax = y;
            } else {
                object.xmin = std::min(object.xmin, x);
                object.ymin = std::min(object.ymin, y);
                object.xmax = std::max(object.xmax, x);
                object.ymax = std::max(object.ymax, y);
            }
            ++object.area;
            if (values[x] >= config.high) ++object.strong_count;
            object.peak = std::max(object.peak, static_cast<int>(values[x]));
            object.sum_gray += values[x];
        }
    }

    std::vector<Detection> accepted;
    for (int label = 1; label < count; ++label) {
        const auto& object = statistics[static_cast<std::size_t>(label)];
        if (object.area >= config.min_area && object.strong_count >= config.min_strong &&
            (config.max_area == 0 || object.area <= config.max_area)) {
            accepted.push_back(object);
        }
    }
    std::sort(accepted.begin(), accepted.end(), brighterFirst);
    if (config.select == Selection::Brightest && accepted.size() > 1) {
        accepted.resize(1);
    }
    return accepted;
}

LetterboxResult letterbox(const cv::Mat& gray, int width, int height) {
    if (gray.empty() || gray.type() != CV_8UC1 || width <= 0 || height <= 0) {
        throw std::invalid_argument("letterbox requires nonempty CV_8UC1 input and positive output size");
    }
    LetterboxResult result;
    result.original_width = gray.cols;
    result.original_height = gray.rows;
    const double scale = std::min(static_cast<double>(width) / gray.cols,
                                  static_cast<double>(height) / gray.rows);
    result.resized_width = std::max(1, std::min(width, static_cast<int>(std::floor(gray.cols * scale + 0.5))));
    result.resized_height = std::max(1, std::min(height, static_cast<int>(std::floor(gray.rows * scale + 0.5))));
    result.pad_left = (width - result.resized_width) / 2;
    result.pad_top = (height - result.resized_height) / 2;
    result.gray = cv::Mat::zeros(height, width, CV_8UC1);
    cv::Mat resized;
    const int interpolation = scale < 1.0 ? cv::INTER_AREA : cv::INTER_LINEAR;
    cv::resize(gray, resized, cv::Size(result.resized_width, result.resized_height),
               0.0, 0.0, interpolation);
    resized.copyTo(result.gray(cv::Rect(result.pad_left, result.pad_top,
                                       result.resized_width, result.resized_height)));
    return result;
}

}  // namespace brightness
