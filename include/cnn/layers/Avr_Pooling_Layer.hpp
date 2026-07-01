#pragma once

#include "layer_interface.hpp"

class Avg_Pooling_Layer : public CNN_Layer {
    private:
        TensorXf Z; /*cache input*/
        size_t kernel_size_;
        size_t stride;
    public: 
        Avg_Pooling_Layer(size_t kernel_s, size_t stride): kernel_size_(kernel_s), stride(stride){};
        ~Avg_Pooling_Layer(){}

        TensorXf forward(const TensorXf& X) override;
        TensorXf backward(const TensorXf& grad_ouuput, dtype learning_rate) override;
};