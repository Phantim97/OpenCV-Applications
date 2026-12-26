# Tests for the parts that need no OpenCV, dlib or libtorch:
#   cmake -S tests -B build-tests && cmake --build build-tests && ctest --test-dir build-tests
cmake_minimum_required(VERSION 3.14)
project(VisionTests LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 14) # same as the NeuralNet target
set(CMAKE_CXX_STANDARD_REQUIRED ON)
enable_testing()

add_executable(test_mnist_header test_mnist_header.cpp)
target_include_directories(test_mnist_header PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/../Neural Networks")
add_test(NAME test_mnist_header COMMAND test_mnist_header)
