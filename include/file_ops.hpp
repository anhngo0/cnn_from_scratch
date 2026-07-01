#pragma once

#include <iostream>
#include <fstream>
#include "lib.hpp"

class ImageOps {
    public:
    
        static TensorXf load_mnist_images( const std::string& path, bool padding=true);
        static MatrixXf load_mnist_labels(const std::string& path);
};