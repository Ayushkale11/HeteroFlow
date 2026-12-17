# HeteroFlow
HeteroFlow is a C++17 image processing engine designed to choose between the CPU and GPU for each image based on past processing times, queue delays, and data transfer costs. The current version uses OpenCV and OpenMP for grayscale conversion and Gaussian blur, with identical results verified across one and four CPU threads.
