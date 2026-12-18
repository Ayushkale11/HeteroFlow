#pragma once

#include <stdexcept>
#include <string>

enum class Operation { Grayscale, Blur, Sobel };

inline Operation parse_operation(const std::string& name) {
    if (name == "grayscale") return Operation::Grayscale;
    if (name == "blur") return Operation::Blur;
    if (name == "sobel") return Operation::Sobel;
    throw std::invalid_argument("Choose grayscale, blur or sobel");
}
