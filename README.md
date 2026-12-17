# HeteroFlow

Would a small image finish processing on the CPU before it even reaches the GPU? What if the GPU already has a queue of 4K frames?

I’m building HeteroFlow to explore when it makes sense to send image processing work to a GPU. The first step is a CPU implementation I can check future CUDA results against, pixel by pixel.

The current C++17 program processes one image at a time. It converts color images to grayscale and can apply a 3 × 3 Gaussian blur. Both operations run with one or four CPU threads.

## Try it on Ubuntu

These commands work on Ubuntu 22.04, including under WSL 2. Start in the root of the repository.

```bash
sudo apt update
sudo apt install build-essential cmake libopencv-imgcodecs-dev
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j 2
```

Run both operations on the included color bars. The results go into the build directory so you can compare them with the samples below.

```bash
./build/heteroflow samples/colors.png build/gray.png
./build/heteroflow samples/colors.png build/blur.png blur 4
```

| Input | Grayscale | Gaussian blur |
| --- | --- | --- |
| ![Five color bars](samples/colors.png) | ![Five gray bars](samples/gray.png) | ![Gray bars with softened edges](samples/blur.png) |

The two gray images look almost identical at this scale. Zoom in where the red and green bars meet. Across four pixels, the sharp jump from `76, 76, 150, 150` becomes `76, 95, 132, 150`. The middle of each bar stays the same because all its neighbors have the same brightness.

## Run it on your own image

```text
./build/heteroflow <input-image> <output.png> [grayscale|blur] [1|4]
```

Use a PNG or JPEG as input and choose a separate PNG for the output. The defaults are `grayscale` and one thread. The `blur` option includes grayscale conversion, so you can pass the original color image directly.

## How the CPU work is split

OpenCV handles image files and pixel storage. The [pixel loops](src/cpu.cpp) do the conversion and blur. OpenMP divides the output rows among workers.

Grayscale is straightforward because each output pixel depends on just one input pixel. Blur gets a little more interesting. A worker processing its first row needs the row above it, which another worker may have converted. All workers finish grayscale before blur starts. They then read from the same grayscale image and write to separate rows of a new image.

At the outer edges, the blur repeats the nearest valid pixel. At a boundary between workers, it reads straight across into the neighboring row.

## Check the results

```bash
ctest --test-dir build --output-on-failure
```

The [grayscale test](tests/cpu_test.cpp) checks six known colors in a cropped image. The [blur test](tests/blur_test.cpp) checks a single pixel, a white dot on black, and an edge. It also compares every output pixel from one and four threads on a 641 × 479 image. The odd height is deliberate. Four workers can’t split 479 rows evenly, so this catches mistakes in how the last few rows are handled.

## Next experiment

I’ll implement the same operations in CUDA and measure the time to upload an image, run the kernel, and bring the result back. The goal is to use those measurements and the work already queued on each processor to predict which one will finish the next image first.
