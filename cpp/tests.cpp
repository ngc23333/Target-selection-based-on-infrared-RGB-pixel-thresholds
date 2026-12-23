#include "detector.hpp"

#include <opencv2/imgproc.hpp>

#include <iostream>
#include <stdexcept>
#include <string>

namespace {

void require(bool condition, const std::string& message) {
    if (!condition) throw std::runtime_error(message);
}

void same(const brightness::Detection& left, const brightness::Detection& right) {
    require(left.xmin == right.xmin && left.ymin == right.ymin &&
            left.xmax == right.xmax && left.ymax == right.ymax &&
            left.area == right.area && left.strong_count == right.strong_count &&
            left.peak == right.peak && left.sum_gray == right.sum_gray,
            "non-contiguous image changed detection statistics");
}

void run() {
    brightness::Config config;
    config.close_size = 0;
    require(brightness::detect(cv::Mat(), config).empty(), "empty input must return no detections");
    cv::Mat image = cv::Mat::zeros(16, 16, CV_8UC1);
    require(brightness::detect(image, config).empty(), "black input must return no detections");
    image.at<unsigned char>(4, 4) = 255;
    require(brightness::detect(image, config).empty(), "isolated hot pixel must be rejected");

    image.setTo(0);
    image(cv::Rect(2, 3, 2, 2)).setTo(200);
    image(cv::Rect(10, 11, 3, 2)).setTo(230);
    auto objects = brightness::detect(image, config);
    require(objects.size() == 2, "two separated objects must remain separate");
    require(objects[0].xmin == 10 && objects[0].ymin == 11 &&
            objects[0].xmax == 12 && objects[0].ymax == 12 &&
            objects[0].area == 6 && objects[0].strong_count == 6 &&
            objects[0].peak == 230 && objects[0].sum_gray == 1380,
            "inclusive bbox and raw pixel statistics are incorrect");
    config.select = brightness::Selection::Brightest;
    const auto brightest = brightness::detect(image, config);
    require(brightest.size() == 1 && brightest[0].xmin == 10, "brightest selection is incorrect");
    config.select = brightness::Selection::All;

    // A view with extra bytes between rows must match its contiguous copy.
    cv::Mat backing = cv::Mat::zeros(20, 25, CV_8UC1);
    cv::Mat view = backing(cv::Rect(3, 2, 16, 16));
    image.copyTo(view);
    require(!view.isContinuous(), "stride test must use a non-contiguous view");
    const auto strided = brightness::detect(view, config);
    require(strided.size() == objects.size(), "stride changed the object count");
    for (std::size_t i = 0; i < objects.size(); ++i) same(objects[i], strided[i]);

    image.setTo(0);
    for (int i = 2; i < 6; ++i) image.at<unsigned char>(i, i) = 200;
    objects = brightness::detect(image, config);
    require(objects.size() == 1 && objects[0].area == 4,
            "diagonally touching pixels must use 8-connectivity");

    // A single-threshold mode includes pixels equal to the threshold.
    image.setTo(0);
    image(cv::Rect(5, 5, 2, 2)).setTo(120);
    require(brightness::detect(image, config).empty(), "weak-only component must be rejected");
    config.high = config.low;
    objects = brightness::detect(image, config);
    require(objects.size() == 1 && objects[0].strong_count == 4,
            "equal low/high thresholds must implement inclusive single-threshold mode");
    config.high = 180;

    // Closing fills the missing column; synthesized pixels must not count.
    image.setTo(0);
    image(cv::Rect(3, 5, 1, 2)).setTo(200);
    image(cv::Rect(5, 5, 1, 2)).setTo(200);
    require(brightness::detect(image, config).empty(), "small split pieces must fail min_area");
    config.close_size = 3;
    objects = brightness::detect(image, config);
    require(objects.size() == 1 && objects[0].xmin == 3 && objects[0].ymin == 5 &&
            objects[0].xmax == 5 && objects[0].ymax == 6 && objects[0].area == 4 &&
            objects[0].strong_count == 4 && objects[0].sum_gray == 800,
            "closing must join fragments without adding synthetic pixels to statistics");

    // With OpenCV's default border policy closing can extend a component to
    // an image boundary. Its reported box must still use only original pixels.
    image.setTo(0);
    image(cv::Rect(1, 1, 2, 2)).setTo(200);
    objects = brightness::detect(image, config);
    require(objects.size() == 1 && objects[0].xmin == 1 && objects[0].ymin == 1 &&
            objects[0].xmax == 2 && objects[0].ymax == 2 && objects[0].area == 4,
            "morphology must not enlarge the bbox to include invented border pixels");

    config.close_size = 0;
    image.setTo(0);
    image(cv::Rect(2, 3, 2, 2)).setTo(200);
    image(cv::Rect(10, 11, 2, 2)).setTo(200);
    config.select = brightness::Selection::Brightest;
    objects = brightness::detect(image, config);
    require(objects.size() == 1 && objects[0].xmin == 2,
            "equal brightness/area must resolve deterministically by xmin then ymin");

    cv::Mat source(3, 8, CV_8UC1, cv::Scalar(200));
    const auto boxed = brightness::letterbox(source, 4, 4);
    require(boxed.resized_width == 4 && boxed.resized_height == 2 &&
            boxed.pad_left == 0 && boxed.pad_top == 1 &&
            boxed.gray.at<unsigned char>(0, 0) == 0 &&
            boxed.gray.at<unsigned char>(1, 0) == 200,
            "letterbox must use half-up rounding and centered zero padding");
}

}  // namespace

int main() {
    try {
        run();
        std::cout << "All brightness detector tests passed.\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "Test failed: " << error.what() << '\n';
        return 1;
    }
}
