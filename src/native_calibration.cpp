#include "timing.hpp"
#include "workers.hpp"
#include <opencv2/imgcodecs.hpp>
#include <atomic>
#include <future>
#include <thread>
#include <iostream>
#include <iomanip>
#include <vector>
#include <stdexcept>

int main(int argc, char** argv) {
    try {
        if (argc != 11) throw std::runtime_error("Supply exactly ten independent native PNG images");
        workers::team = workers::automatic();
        std::vector<cv::Mat> images, refs, last(10);
        for (int i=1;i<argc;++i) {
            auto image=cv::imread(argv[i]);
            if(image.empty()) throw std::runtime_error("Unreadable native image");
            images.push_back(image);
            refs.push_back(measure(image,Operation::Sobel,Backend::Single).image);
        }
        std::atomic<bool> stop{false};
        std::atomic<unsigned> completed{0};
        std::promise<void> ready;
        auto started=ready.get_future();
        std::exception_ptr failure;
        std::thread gpu([&] {
            bool announced=false;
            try {
                for(size_t i=0;i<images.size();++i) {
                    last[i]=measure(images[i],Operation::Sobel,Backend::Gpu).image;
                    if(cv::countNonZero(last[i]!=refs[i])) throw std::runtime_error("GPU warmup mismatch");
                }
                ready.set_value(); announced=true;
                size_t i=0;
                do {
                    last[i]=measure(images[i],Operation::Sobel,Backend::Gpu).image;
                    ++completed;
                    i=(i+1)%images.size();
                } while(!stop);
            } catch(...) {
                failure=std::current_exception();
                if(!announced) ready.set_exception(failure);
            }
        });
        try {
            started.get();
            for(const auto& image:images) measure(image,Operation::Sobel,Backend::Cpu);
            std::cout<<"trial,image,width,height,cpu_ms,workers,gpu_completed_begin,gpu_completed_end\n"<<std::setprecision(12);
            for(int trial=0;trial<3;++trial) for(int j=0;j<10;++j) {
                const int i=(j+trial*3)%10;
                unsigned before=completed;
                auto result=measure(images[i],Operation::Sobel,Backend::Cpu);
                unsigned after=completed;
                if(result.cpu_workers!=workers::count() || cv::countNonZero(result.image!=refs[i]))
                    throw std::runtime_error("Native CPU verification failed");
                std::cout<<trial<<','<<i<<','<<images[i].cols<<','<<images[i].rows<<','<<result.total_ms<<','<<result.cpu_workers<<','<<before<<','<<after<<'\n';
            }
        } catch(...) {stop=true;gpu.join();throw;}
        stop=true;gpu.join();
        if(failure) std::rethrow_exception(failure);
        if(completed==0) throw std::runtime_error("GPU load did not execute");
        for(size_t i=0;i<last.size();++i)
            if(cv::countNonZero(last[i]!=refs[i])) throw std::runtime_error("GPU load mismatch");
        return 0;
    } catch(const std::exception& e) {std::cerr<<e.what()<<'\n';return 1;}
}
