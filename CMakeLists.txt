cmake_minimum_required(VERSION 3.18)
project(HeteroFlow LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

# Ubuntu's individual OpenCV development packages omit OpenCVConfig.cmake.
find_path(OPENCV_INCLUDE_DIR opencv2/imgcodecs.hpp PATH_SUFFIXES opencv4 REQUIRED)
find_library(OPENCV_CORE opencv_core REQUIRED)
find_library(OPENCV_IMGCODECS opencv_imgcodecs REQUIRED)

find_package(OpenMP REQUIRED)
add_library(heteroflow_cpu src/cpu.cpp)
target_include_directories(heteroflow_cpu PUBLIC src ${OPENCV_INCLUDE_DIR})
target_link_libraries(heteroflow_cpu PUBLIC ${OPENCV_CORE} PRIVATE OpenMP::OpenMP_CXX)

add_executable(heteroflow src/main.cpp)
target_link_libraries(heteroflow PRIVATE heteroflow_cpu ${OPENCV_IMGCODECS})

include(CTest)
if(BUILD_TESTING)
    add_executable(cpu_test tests/cpu_test.cpp)
    target_link_libraries(cpu_test PRIVATE heteroflow_cpu)
    add_test(NAME grayscale_pixels COMMAND cpu_test)
    add_executable(blur_test tests/blur_test.cpp)
    target_link_libraries(blur_test PRIVATE heteroflow_cpu)
    add_test(NAME blur_pixels COMMAND blur_test)

    add_executable(thread_test tests/thread_test.cpp)
    target_link_libraries(thread_test PRIVATE heteroflow_cpu OpenMP::OpenMP_CXX)
    add_test(NAME blur_and_thread_agreement COMMAND thread_test)
    set_tests_properties(blur_and_thread_agreement PROPERTIES
        ENVIRONMENT "OMP_DYNAMIC=FALSE" SKIP_RETURN_CODE 77)

    add_executable(compare_png tests/compare_png.cpp)
    target_include_directories(compare_png PRIVATE ${OPENCV_INCLUDE_DIR})
    target_link_libraries(compare_png PRIVATE ${OPENCV_IMGCODECS} ${OPENCV_CORE})
    add_test(NAME cli_images COMMAND ${CMAKE_COMMAND}
        "-DPROGRAM=$<TARGET_FILE:heteroflow>"
        "-DCOMPARE=$<TARGET_FILE:compare_png>"
        "-DSAMPLES=${CMAKE_CURRENT_SOURCE_DIR}/samples"
        -P "${CMAKE_CURRENT_SOURCE_DIR}/tests/cli_test.cmake")
endif()
