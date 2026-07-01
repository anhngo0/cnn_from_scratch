#pragma once
#include "../lib.hpp"

/*======================================================*/
/*             Convolutional Neural Network             */
/*======================================================*/

class Conv2D {
    public:
        static TensorXf correlation(
            const TensorXf& X, 
            const TensorXf& kernel,
            const std::vector<dtype>& bias,
            size_t padding, 
            size_t stride
        );

        static TensorXf correlation(
            const TensorXf& X, 
            const TensorXf& kernel,
            size_t padding, 
            size_t stride
        );
};

