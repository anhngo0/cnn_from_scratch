#pragma once
#include "../../lib.hpp"

class CNN_Layer {
    public:
        virtual ~CNN_Layer() = default;
        virtual TensorXf forward(const TensorXf& X) = 0;
        virtual TensorXf backward(const TensorXf& grad_ouuput, dtype learning_rate) = 0;

};