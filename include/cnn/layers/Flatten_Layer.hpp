#pragma once

#include "./layer_interface.hpp"

class Flatten_Layer {
    private:
        size_t batch;
        size_t depth;
        size_t height; 
        size_t width;
    public:
        MatrixXf forward(const TensorXf& X) ;
        TensorXf backward(const MatrixXf& grad_ouuput) ;

        Eigen::MatrixXf forward_eigen(const TensorXf& X);
        TensorXf backward_eigen(const Eigen::MatrixXf& grad_output);
};