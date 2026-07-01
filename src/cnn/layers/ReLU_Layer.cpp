#include "../../../include/cnn/layers/ReLU_Layer.hpp"


TensorXf ReLU_Layer::forward(const TensorXf& input){
    Z = input;
    
    const size_t batch = input.get_batch();
    const size_t channels = input.get_depth();
    const size_t height = input.get_height();
    const size_t width = input.get_width();
    const size_t total_idx = batch * channels * width * height;

    TensorXf A = TensorXf::Zero(batch, channels, height, width);
    
    dtype* ptrA = A.data();
    const dtype* ptr_input = input.data();
    
    for(size_t i = 0; i < total_idx; i++){
        if(ptr_input[i] > 0.0f)
            ptrA[i] = ptr_input[i];
    }
    return A;
}

TensorXf ReLU_Layer::backward(const TensorXf& grad_output, dtype lr){
    const size_t batch = Z.get_batch();
    const size_t channels = Z.get_depth();
    const size_t height = Z.get_height();
    const size_t width = Z.get_width();
    const size_t total_idx = batch * channels * width * height;

    TensorXf prop_grad = TensorXf::Zero(batch, channels, height, width);

    dtype* ptr_prop_grad = prop_grad.data();
    const dtype* ptrZ = Z.data();
    const dtype* ptr_grad_output = grad_output.data();

    for(size_t i = 0; i < total_idx; i++){
        if(ptrZ[i] > 0.0f)
            ptr_prop_grad[i] = ptr_grad_output[i];
    }

    return prop_grad;
}