#pragma once
#include "../layers/layer_interface.hpp"

class ConvNetStructure {
    private:
        std::vector<std::unique_ptr<CNN_Layer>> layers;
    public:
        ~ConvNetStructure() = default;
        void add( CNN_Layer* layer);
        TensorXf forward(TensorXf X);
        void backward(TensorXf grad, dtype lr);
        void save(const std::string& filename);
};
