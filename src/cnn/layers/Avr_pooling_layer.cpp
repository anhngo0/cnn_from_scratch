#include "../../../include/cnn/layers/Avr_Pooling_Layer.hpp"

TensorXf Avg_Pooling_Layer::forward(const TensorXf& input){
    Z = input;

    const size_t batch = input.get_batch();
    const size_t channels = input.get_depth();
    const size_t height = input.get_height();
    const size_t width = input.get_width();

    if(height < kernel_size_ || width < kernel_size_)
        throw std::runtime_error("Error!!! Pooling kernel larger than input in average pooling cnn layer\n");
    

    if(stride == 0)
        throw std::runtime_error("Error!!! stride = 0 in average pooling cnn layer\n");

    const size_t res_height = (height - kernel_size_) / stride + 1;
    const size_t res_width = (width - kernel_size_) / stride + 1;

    TensorXf A = TensorXf::Zero(batch, channels, res_height, res_width);

    #pragma omp parallel for collapse(4) schedule(static)
    for(size_t b = 0; b < batch; b++){
        for(size_t d = 0; d < channels; d++){
            for(size_t h = 0; h < res_height; h++){
                for(size_t w = 0; w < res_width; w++){
                    dtype sum = 0.0f;
                    for(size_t i = 0; i < kernel_size_; i++){
                        for(size_t j = 0; j < kernel_size_; j++)
                            sum += input(b,d,h * stride +i, w * stride +j);
                    }
                    A(b,d,h,w) = sum / (kernel_size_ * kernel_size_);
                }
            }
        }
    }

    return A;
}

TensorXf Avg_Pooling_Layer::backward(const TensorXf& grad_output, dtype lr){
    // std::cout << "start backward average poolong\n";
    const size_t batch = Z.get_batch();
    const size_t channels = Z.get_depth();
    const size_t height = Z.get_height();
    const size_t width = Z.get_width();
    TensorXf prop_grad = TensorXf::Zero(batch, channels, height, width);

    const size_t out_height = grad_output.get_height();
    const size_t out_width = grad_output.get_width();
    dtype scale = 1.0f / (kernel_size_ * kernel_size_);

    dtype* prop_grad_ptr = prop_grad.data();

    for(size_t b = 0; b < batch; b++){
        for(size_t d = 0; d < channels; d++){
            for(size_t h = 0; h < out_height; h++){
                for(size_t w = 0; w < out_width; w++){
                    
                    dtype grad = grad_output(b,d,h,w) * scale;
                    dtype sum = 0.0f;
                    for(size_t i = 0; i < kernel_size_; i++){
                        for(size_t j = 0; j < kernel_size_; j++){
                            size_t prop_grad_idx = ((b * channels + d) * height + h * stride + i) * width + w * stride + j;
                            prop_grad_ptr[prop_grad_idx] += grad;
                        }
                    }
                }
            }
        }
    }
    return prop_grad;
}