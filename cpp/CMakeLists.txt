cmake_minimum_required(VERSION 3.16)
project(brightness_detector LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

find_package(OpenCV REQUIRED COMPONENTS core imgproc imgcodecs)

add_library(brightness_detector detector.cpp)
target_include_directories(brightness_detector PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR} ${OpenCV_INCLUDE_DIRS})
target_link_libraries(brightness_detector PUBLIC ${OpenCV_LIBS})

add_executable(brightness_demo main.cpp)
target_link_libraries(brightness_demo PRIVATE brightness_detector)

include(CTest)
if(BUILD_TESTING)
    add_executable(brightness_tests tests.cpp)
    target_link_libraries(brightness_tests PRIVATE brightness_detector)
    add_test(NAME brightness_tests COMMAND brightness_tests)
endif()

if(MSVC)
    target_compile_options(brightness_detector PRIVATE /W4)
else()
    target_compile_options(brightness_detector PRIVATE -Wall -Wextra -Wpedantic)
endif()
