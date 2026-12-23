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

add_library(heteroflow_timing src/timing.cpp)
target_link_libraries(heteroflow_timing PUBLIC heteroflow_cpu ${OPENCV_IMGCODECS})
find_package(Threads REQUIRED)
add_executable(heteroflow src/main.cpp src/batch.cpp)
target_link_libraries(heteroflow PRIVATE heteroflow_timing ${OPENCV_IMGCODECS} Threads::Threads)

option(HETEROFLOW_CUDA "Build the NVIDIA GPU backend" OFF)
if(HETEROFLOW_CUDA)
    enable_language(CUDA)
    add_library(heteroflow_gpu src/kernels.cu)
    set_target_properties(heteroflow_gpu PROPERTIES CUDA_STANDARD 17 CUDA_STANDARD_REQUIRED ON)
    target_include_directories(heteroflow_gpu PUBLIC src ${OPENCV_INCLUDE_DIR})
    target_link_libraries(heteroflow_gpu PUBLIC ${OPENCV_CORE})
    target_link_libraries(heteroflow_timing PRIVATE heteroflow_gpu)
    target_compile_definitions(heteroflow_timing PUBLIC HETEROFLOW_CUDA)
    add_executable(blur_benchmark src/blur_benchmark.cpp)
    target_link_libraries(blur_benchmark PRIVATE heteroflow_timing)
endif()

include(CTest)
if(BUILD_TESTING)
    find_package(Python3 REQUIRED COMPONENTS Interpreter)
    add_executable(operation_policy_test tests/operation_policy_test.cpp)
    target_include_directories(operation_policy_test PRIVATE src)
    add_test(NAME operation_policy COMMAND operation_policy_test)
    add_executable(worker_count_test tests/worker_count_test.cpp)
    target_include_directories(worker_count_test PRIVATE src)
    target_link_libraries(worker_count_test PRIVATE OpenMP::OpenMP_CXX)
    add_test(NAME worker_selection COMMAND worker_count_test)
    add_test(NAME worker_limits COMMAND "${Python3_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/tests/worker_limits.py"
        "$<TARGET_FILE:heteroflow>" "${CMAKE_CURRENT_SOURCE_DIR}/samples/colors.png")
    add_executable(fallback_test tests/fallback_test.cpp)
    target_include_directories(fallback_test PRIVATE src)
    add_test(NAME fallback_gate COMMAND fallback_test)
    add_executable(pixel_model_test tests/pixel_model_test.cpp)
    target_include_directories(pixel_model_test PRIVATE src)
    add_test(NAME pixel_prediction COMMAND pixel_model_test)
    add_executable(uncertainty_test tests/uncertainty_test.cpp)
    target_include_directories(uncertainty_test PRIVATE src)
    add_test(NAME uncertainty_history COMMAND uncertainty_test)
    add_executable(median_test tests/median_test.cpp)
    target_link_libraries(median_test PRIVATE heteroflow_timing)
    add_test(NAME calibration_median COMMAND median_test)
    add_test(NAME calibration_csv COMMAND "${Python3_EXECUTABLE}"
        "${CMAKE_CURRENT_SOURCE_DIR}/tests/calibration_test.py"
        "$<TARGET_FILE:heteroflow>" "$<BOOL:${HETEROFLOW_CUDA}>")
    set_tests_properties(calibration_csv PROPERTIES ENVIRONMENT "OMP_DYNAMIC=FALSE")

    if(HETEROFLOW_CUDA)
        add_executable(queue_test tests/queue_test.cpp src/batch.cpp)
        target_link_libraries(queue_test PRIVATE heteroflow_timing ${OPENCV_IMGCODECS} Threads::Threads)
        add_test(NAME busy_queue_recovery COMMAND "${Python3_EXECUTABLE}"
            "${CMAKE_CURRENT_SOURCE_DIR}/tests/queue_test.py" "$<TARGET_FILE:queue_test>")
        add_test(NAME adaptive_queue_recovery COMMAND "${Python3_EXECUTABLE}"
            "${CMAKE_CURRENT_SOURCE_DIR}/tests/queue_test.py" "$<TARGET_FILE:queue_test>" adaptive)
        add_test(NAME balanced_queue_recovery COMMAND "${Python3_EXECUTABLE}"
            "${CMAKE_CURRENT_SOURCE_DIR}/tests/queue_test.py" "$<TARGET_FILE:queue_test>" balanced)
        add_test(NAME ready_queue_recovery COMMAND "${Python3_EXECUTABLE}"
            "${CMAKE_CURRENT_SOURCE_DIR}/tests/queue_test.py" "$<TARGET_FILE:queue_test>" ready)
        add_test(NAME guarded_queue_recovery COMMAND "${Python3_EXECUTABLE}"
            "${CMAKE_CURRENT_SOURCE_DIR}/tests/queue_test.py" "$<TARGET_FILE:queue_test>" guarded)
        add_test(NAME dynamic_queue_recovery COMMAND "${Python3_EXECUTABLE}"
            "${CMAKE_CURRENT_SOURCE_DIR}/tests/queue_test.py" "$<TARGET_FILE:queue_test>" dynamic)
        add_test(NAME pixel_queue_recovery COMMAND "${Python3_EXECUTABLE}"
            "${CMAKE_CURRENT_SOURCE_DIR}/tests/queue_test.py" "$<TARGET_FILE:queue_test>" pixel-dynamic)
        foreach(mode pressure pixel-pressure operation)
            add_test(NAME ${mode}_queue_recovery COMMAND "${Python3_EXECUTABLE}"
                "${CMAKE_CURRENT_SOURCE_DIR}/tests/queue_test.py" "$<TARGET_FILE:queue_test>" ${mode})
            set_tests_properties(${mode}_queue_recovery PROPERTIES TIMEOUT 60)
        endforeach()
        set_tests_properties(busy_queue_recovery adaptive_queue_recovery balanced_queue_recovery
            ready_queue_recovery guarded_queue_recovery dynamic_queue_recovery pixel_queue_recovery PROPERTIES TIMEOUT 60)

        add_executable(gpu_test tests/gpu_test.cpp)
        target_link_libraries(gpu_test PRIVATE heteroflow_cpu heteroflow_gpu)
        add_test(NAME gpu_pixels COMMAND gpu_test)
    endif()

    add_executable(cpu_test tests/cpu_test.cpp)
    target_link_libraries(cpu_test PRIVATE heteroflow_cpu)
    add_test(NAME grayscale_pixels COMMAND cpu_test)
    add_executable(blur_test tests/blur_test.cpp)
    target_link_libraries(blur_test PRIVATE heteroflow_cpu)
    add_test(NAME blur_pixels COMMAND blur_test)

    add_executable(sobel_test tests/sobel_test.cpp)
    target_link_libraries(sobel_test PRIVATE heteroflow_cpu)
    add_test(NAME sobel_pixels COMMAND sobel_test)

    add_executable(thread_test tests/thread_test.cpp)
    target_link_libraries(thread_test PRIVATE heteroflow_cpu OpenMP::OpenMP_CXX)
    add_test(NAME blur_and_thread_agreement COMMAND thread_test)
    set_tests_properties(blur_and_thread_agreement PROPERTIES
        ENVIRONMENT "OMP_DYNAMIC=FALSE" SKIP_RETURN_CODE 77)

    add_executable(compare_png tests/compare_png.cpp)
    target_include_directories(compare_png PRIVATE ${OPENCV_INCLUDE_DIR})
    target_link_libraries(compare_png PRIVATE ${OPENCV_IMGCODECS} ${OPENCV_CORE})
    add_test(NAME batch_routing COMMAND "${Python3_EXECUTABLE}"
        "${CMAKE_CURRENT_SOURCE_DIR}/tests/batch_test.py" "$<TARGET_FILE:heteroflow>"
        "$<TARGET_FILE:compare_png>" "${CMAKE_CURRENT_SOURCE_DIR}/samples" "$<BOOL:${HETEROFLOW_CUDA}>")
    set_tests_properties(batch_routing PROPERTIES TIMEOUT 90)
    add_test(NAME cli_images COMMAND ${CMAKE_COMMAND}
        "-DPROGRAM=$<TARGET_FILE:heteroflow>"
        "-DCOMPARE=$<TARGET_FILE:compare_png>"
        "-DSAMPLES=${CMAKE_CURRENT_SOURCE_DIR}/samples"
        -P "${CMAKE_CURRENT_SOURCE_DIR}/tests/cli_test.cmake")
endif()

if(BUILD_TESTING AND Python3_Interpreter_FOUND)
    add_test(NAME image_calibration_cli COMMAND "${Python3_EXECUTABLE}"
        "${CMAKE_CURRENT_SOURCE_DIR}/tests/image_calibration_test.py" "$<TARGET_FILE:heteroflow>")
endif()

if(HETEROFLOW_CUDA)
    add_executable(native_calibration src/native_calibration.cpp)
    target_link_libraries(native_calibration PRIVATE heteroflow_timing Threads::Threads)
endif()
