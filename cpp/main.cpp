#include "detector.hpp"

#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>

#include <algorithm>
#include <chrono>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>

namespace {

void usage() {
    std::cerr << "Usage: brightness_demo INPUT [--output annotated.png] [--json result.json]\n"
              << "  [--low 120] [--high 180] [--min-area 4] [--min-strong 2]\n"
              << "  [--max-area 0] [--close-size 0] [--select all|brightest] [--benchmark N]\n"
              << "All boxes use inclusive coordinates in the 640x640 letterboxed grayscale image.\n"
              << "Set --low and --high equal for a single fixed threshold.\n";
}

int integer(const std::string& value) {
    std::size_t consumed = 0;
    const int parsed = std::stoi(value, &consumed);
    if (consumed != value.size()) throw std::invalid_argument("invalid integer: " + value);
    return parsed;
}

std::string escaped(const std::string& value) {
    std::ostringstream out;
    for (unsigned char character : value) {
        if (character == '"' || character == '\\') {
            out << '\\' << static_cast<char>(character);
        } else if (character < 0x20) {
            out << "\\u" << std::hex << std::setw(4) << std::setfill('0')
                << static_cast<int>(character) << std::dec;
        } else {
            out << static_cast<char>(character);
        }
    }
    return out.str();
}

}  // namespace

int main(int argc, char** argv) {
    try {
        if (argc < 2 || std::string(argv[1]) == "--help") {
            usage();
            return argc < 2 ? 1 : 0;
        }
        const std::string input = argv[1];
        std::string output_path;
        std::string json_path;
        brightness::Config config;
        int repetitions = 0;
        for (int i = 2; i < argc; ++i) {
            const std::string option = argv[i];
            if (i + 1 >= argc) throw std::invalid_argument("missing value for " + option);
            const std::string value = argv[++i];
            if (option == "--output") output_path = value;
            else if (option == "--json") json_path = value;
            else if (option == "--low") config.low = integer(value);
            else if (option == "--high") config.high = integer(value);
            else if (option == "--min-area") config.min_area = integer(value);
            else if (option == "--min-strong") config.min_strong = integer(value);
            else if (option == "--max-area") config.max_area = integer(value);
            else if (option == "--close-size") config.close_size = integer(value);
            else if (option == "--benchmark") repetitions = integer(value);
            else if (option == "--select") {
                if (value == "all") config.select = brightness::Selection::All;
                else if (value == "brightest") config.select = brightness::Selection::Brightest;
                else throw std::invalid_argument("select must be all or brightest");
            } else {
                throw std::invalid_argument("unknown option: " + option);
            }
        }
        if (repetitions < 0) throw std::invalid_argument("benchmark count must be nonnegative");
        const cv::Mat gray = cv::imread(input, cv::IMREAD_GRAYSCALE);
        if (gray.empty()) throw std::runtime_error("cannot read input image: " + input);
        const auto frame = brightness::letterbox(gray);
        const auto detections = brightness::detect(frame.gray, config);

        if (repetitions > 0) {
            for (int i = 0; i < 5; ++i) (void)brightness::detect(frame.gray, config);
            const auto begin = std::chrono::steady_clock::now();
            for (int i = 0; i < repetitions; ++i) (void)brightness::detect(frame.gray, config);
            const auto end = std::chrono::steady_clock::now();
            const double milliseconds = std::chrono::duration<double, std::milli>(end - begin).count() / repetitions;
            std::cerr << "Detector only: " << milliseconds << " ms/frame, "
                      << 1000.0 / milliseconds << " frames/s (" << repetitions << " iterations).\n"
                      << "Excludes capture, decoding, grayscale conversion, letterbox, drawing and output.\n";
        }

        if (!output_path.empty()) {
            cv::Mat annotated;
            cv::cvtColor(frame.gray, annotated, cv::COLOR_GRAY2BGR);
            for (std::size_t i = 0; i < detections.size(); ++i) {
                const auto& object = detections[i];
                cv::rectangle(annotated, cv::Point(object.xmin, object.ymin),
                              cv::Point(object.xmax, object.ymax), cv::Scalar(0, 255, 0), 1);
                cv::putText(annotated, std::to_string(i + 1),
                            cv::Point(object.xmin, std::max(12, object.ymin - 4)),
                            cv::FONT_HERSHEY_SIMPLEX, 0.4, cv::Scalar(0, 255, 0), 1);
            }
            if (!cv::imwrite(output_path, annotated)) {
                throw std::runtime_error("cannot write annotated image: " + output_path);
            }
        }

        std::ostringstream json;
        json << "{\n  \"input\": \"" << escaped(input) << "\",\n"
             << "  \"coordinate_system\": \"640x640 letterbox pixels; inclusive xmin,ymin,xmax,ymax\",\n"
             << "  \"original_size\": [" << frame.original_width << ", " << frame.original_height << "],\n"
             << "  \"resized_size\": [" << frame.resized_width << ", " << frame.resized_height << "],\n"
             << "  \"pad_left_top\": [" << frame.pad_left << ", " << frame.pad_top << "],\n"
             << "  \"config\": {\"low\": " << config.low << ", \"high\": " << config.high
             << ", \"min_area\": " << config.min_area << ", \"min_strong\": " << config.min_strong
             << ", \"max_area\": " << config.max_area << ", \"close_size\": " << config.close_size
             << ", \"select\": \"" << (config.select == brightness::Selection::All ? "all" : "brightest") << "\"},\n"
             << "  \"detections\": [";
        for (std::size_t i = 0; i < detections.size(); ++i) {
            const auto& object = detections[i];
            if (i != 0) json << ',';
            json << "\n    {\"bbox\": [" << object.xmin << ", " << object.ymin << ", "
                 << object.xmax << ", " << object.ymax << "], \"area\": " << object.area
                 << ", \"strong_count\": " << object.strong_count << ", \"peak\": " << object.peak
                 << ", \"sum_gray\": " << object.sum_gray << '}';
        }
        json << "\n  ]\n}\n";
        if (json_path.empty()) {
            std::cout << json.str();
        } else {
            std::ofstream file(json_path);
            if (!file) throw std::runtime_error("cannot open JSON output: " + json_path);
            file << json.str();
            file.close();
            if (!file) throw std::runtime_error("cannot write JSON output: " + json_path);
        }
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "Error: " << error.what() << '\n';
        return 1;
    }
}
