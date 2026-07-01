#include "../../../include/cnn/layers/Conv_Layer.hpp"
/*  dJ/dW = dJ/dZ * dZ/dW
    res = dJ/dW = (cout, c, hk, hw )
    dZ  = dJ/dZ = (b, cout, hz, wz )
    X   = dZ/dW = (b, c, h, w )
*/

TensorXf Conv_Layer::gradient_backward_W(const TensorXf& dZ){
    size_t batch  = input_cache.get_batch();
    size_t depth  = input_cache.get_depth();
    size_t height = input_cache.get_height();
    size_t width  = input_cache.get_width();

    size_t cout = dZ.get_depth();
    size_t hz = dZ.get_height();
    size_t wz = dZ.get_width();

    // kernel size
    size_t hk = W.get_height();
    size_t wk = W.get_width();

    TensorXf dW = TensorXf::Zero(cout,depth,hk,wk);
    dtype* dW_ptr = dW.data();
    const dtype* input_cache_ptr = input_cache.data();
    const dtype* dZ_ptr = dZ.data();

    // for(size_t b = 0; b< batch; b++){
    //     for(size_t d = 0; d < cout; d++){
    //         for(size_t h = 0; h < hz; h++){
    //             for(size_t w = 0; w < wz; w++){
    //                 size_t dZ_idx = ((b * cout + d) * hz + h) * wz + w;
    //                 dtype grad = dZ_ptr[dZ_idx];

    //                 for(size_t d_in = 0; d_in < depth; d_in++){
    //                     for(size_t kernel_h = 0; kernel_h < hk; kernel_h++){
    //                         for(size_t kernel_w = 0; kernel_w < wk; kernel_w++){
    //                             int ih =  h * stride + kernel_h - padding;
    //                             int iw = w * stride + kernel_w - padding;
    //                             if(ih<0 || iw<0 || ih>=(int)height || iw>=(int)width)
    //                                 continue;
    //                             size_t input_cache_idx = ((b*depth + d_in)*height + ih) * width + iw;
    //                             size_t dW_idx = ((d * depth + d_in) * hk + kernel_h) * wk + kernel_w;
    //                             dW_ptr[dW_idx] += grad*input_cache_ptr[input_cache_idx];
    //                         }
    //                     }
    //                 }
    //             }
    //         }
    //     }
    // }

    #pragma omp parallel for collapse(4)
    for(size_t d = 0; d < cout; d++){
        for(size_t d_in = 0; d_in < depth; d_in++){
            for(size_t kernel_h = 0; kernel_h < hk; kernel_h++){
                for(size_t kernel_w = 0; kernel_w < wk; kernel_w++){
                    float sum=0;
                    for(size_t b=0;b<batch;b++){
                        for(size_t h=0;h<hz;h++){
                            for(size_t w=0;w<wz;w++){
                                int ih =  h * stride + kernel_h - padding;
                                int iw = w * stride + kernel_w - padding;
                                if(ih<0 || iw<0 || ih>=(int)height || iw>=(int)width)
                                    continue;
                                size_t dZ_idx = ((b * cout + d) * hz + h) * wz + w;
                                size_t input_cache_idx = ((b*depth + d_in)*height + ih) * width + iw;
                                sum += dZ_ptr[dZ_idx] *input_cache_ptr[input_cache_idx];
                            }
                        }
                    }

                    size_t dW_idx = ((d * depth + d_in) * hk + kernel_h) * wk + kernel_w;
                    dW_ptr[dW_idx] = sum;
                }
            }
        }
    }
    return dW;
}

TensorXf Conv_Layer::forward(const TensorXf& input){
    input_cache = input;
    TensorXf Z = Conv2D::correlation(input, W, biases, padding, stride);
    return Z;
}

/* X --- (conv - W) ---> Z --- (f(.)) ---> A */
/*   <--dJ/dX              <--dJ/dZ          <--dJ/dA*/
/* grad_output = dJ/dZ
   dX          = dJ/dX = dJ/dZ * dZ/dX (* = conv)
   dW          = dJ/dW = dJ/dZ * dZ/dW = X * dJ/dZ 
*/
TensorXf Conv_Layer::backward(const TensorXf& grad_ouput, dtype learning_rate){
    
    TensorXf dX = Conv2D::correlation(grad_ouput, W.flip_kernel_transpose(), W.get_height() -1, stride);
    TensorXf dW = gradient_backward_W(grad_ouput);
    
    const size_t depth = grad_ouput.get_depth();
    const size_t batch = grad_ouput.get_batch();
    const size_t height = grad_ouput.get_height();
    const size_t width = grad_ouput.get_width();
    const dtype* grad_output_ptr = grad_ouput.data();

    /*C2 gradient biases - compare 2 ways after */
    for(size_t c=0;c<depth;c++){
        dtype sum=0;
        for(size_t b=0;b<batch;b++){
            for(size_t h=0;h<height;h++){
                for(size_t w=0;w<width;w++){
                    size_t idx = ((b * depth + c) * height + h) * width + w;
                    sum+= grad_output_ptr[idx];
                }
                    // sum += grad_ouput(b,c,h,w);
            }
        }
        biases[c] -= learning_rate * sum/batch;
    }
    W -= learning_rate * dW / batch;
    return dX;
}