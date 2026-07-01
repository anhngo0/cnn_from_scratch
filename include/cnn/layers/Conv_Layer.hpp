#pragma once
#include "./layer_interface.hpp"
#include "../Conv2D.hpp"

class Conv_Layer: public CNN_Layer {
    private:
        TensorXf input_cache;
        TensorXf W;
        std::vector<float> biases;
        size_t stride;
        size_t padding;

        /*extract this function separately so as to easier to see*/
        TensorXf gradient_backward_W(const TensorXf& dZ);
    public: 
        /*Initializing Weights and biases at the constructor*/
        Conv_Layer(
            size_t kernel_batch, 
            size_t kchannels, 
            size_t kheight, 
            size_t kwidth, 
            size_t p, 
            size_t s
        ){
            padding = p; 
            stride = s;  
            size_t fan_in = kchannels * kheight * kwidth;
            W = TensorXf::He_Initialization(kernel_batch, kchannels, kheight, kwidth, fan_in);

            biases.resize(kernel_batch);
            for(size_t i = 0; i < kernel_batch; i++)
                biases[i] = 0.0f;
        }
        ~Conv_Layer(){}
        TensorXf forward(const TensorXf& X) override;
        TensorXf backward(const TensorXf& grad_ouuput, dtype learning_rate) override;
        
};