#pragma once 

#include "./layer_interface.hpp"

class ReLU_Layer : public CNN_Layer {
    private:
        TensorXf Z;
    public:
        ~ReLU_Layer(){}
        TensorXf forward(const TensorXf& X) override;
        TensorXf backward(const TensorXf& grad_ouuput, dtype learning_rate) override;
};