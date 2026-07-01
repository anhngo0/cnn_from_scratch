#include "../../include/cnn/Conv2D.hpp"
/*======================================================*/
/*             Convolutional Neural Network             */
/*======================================================*/
TensorXf Conv2D::correlation(
    const TensorXf& X,
    const TensorXf& kernel,
    const std::vector<dtype>& bias,
    size_t padding, 
    size_t stride
) {
    size_t res_b = X.get_batch(); /*res batch*/
    size_t res_d = kernel.get_batch(); /*res channels/ kernels*/
    size_t res_h =  (X.get_height() + 2 * padding - kernel.get_height()) / stride + 1;
    size_t res_w = (X.get_width() - kernel.get_width() + padding * 2) / stride + 1;

    int x_height = (int)X.get_height();
    int x_width = (int)X.get_width();

    size_t kernel_depth = kernel.get_depth();
    size_t kernel_height = kernel.get_height();
    size_t kernel_width = kernel.get_width();

    if(kernel_depth != X.get_depth() ){
        std::ostringstream oss;
        oss << "[Conv2D::tensorXf ] "
            << "Dismension Mismatched in conv: ( " 
            << res_b << ", " << X.get_depth() << ", " << X.get_height() << ", " << X.get_width() << " ) x ("
            << res_d << ", " << kernel_depth << ", " << kernel_height << ", " << kernel_width << " )\n"
            << "Expected kernel depth(" << X.get_depth() << ") " 
            << " but dim is (" << res_d << ") ";
        throw std::runtime_error(oss.str());
    }

    TensorXf res(res_b, res_d, res_h, res_w);
    dtype* res_ptr = res.data();
    const dtype* X_ptr = X.data();
    const dtype* kernel_ptr = kernel.data();

    /*output[b][out_c][h][w] = \sum_{c,k_h,k_w} input[b][c][h][w] * kernel[out_c][c][k_h][k_w]*/
    /*v1 user 5440s using operator() of tensor*/
    /*v2 */
    #pragma omp parallel for collapse(4) schedule(static)
    for(size_t b = 0; b < res_b; b++){
        for(size_t d = 0; d < res_d; d++){ //out_c
            for(size_t h = 0; h < res_h; h++){ 
                for(size_t w = 0; w < res_w; w++){
                    dtype sum = 0.0;
                    for(size_t c = 0; c < kernel_depth; c++){
                        for(size_t k_h = 0; k_h < kernel_height; k_h++){
                            for(size_t k_w = 0; k_w < kernel_width; k_w++){
                                int index_h = h * stride + k_h - padding;
                                int index_w = w * stride + k_w - padding; 
                                if(index_h < 0 || index_h >= (int)x_height || index_w < 0 || index_w >= (int)x_width)
                                    continue; 
                                size_t X_ptr_idx = ((b * kernel_depth + c) * (size_t)x_height + index_h) * (size_t)x_width + index_w; 
                                size_t kernel_ptr_idx = ((d * kernel_depth + c) * kernel_height + k_h) * kernel_width + k_w;
                                sum += X_ptr[X_ptr_idx] * kernel_ptr[kernel_ptr_idx];
                            }
                        }   
                    }
                    size_t res_ptr_idx = ((b * res_d + d) * res_h + h) * res_w + w ;
                    res_ptr[res_ptr_idx] = sum + bias[d];
                }
            }
        }
    }

    return res;
}

TensorXf Conv2D::correlation(
    const TensorXf& X,
    const TensorXf& kernel,
    size_t padding, 
    size_t stride
) {
    size_t res_b = X.get_batch(); /*res batch*/
    size_t res_d = kernel.get_batch(); /*res channels/ kernels*/
    size_t res_h =  (X.get_height() + 2 * padding - kernel.get_height()) / stride + 1;
    size_t res_w = (X.get_width() - kernel.get_width() + padding * 2) / stride + 1;

    int x_height = (int)X.get_height();
    int x_width = (int)X.get_width();

    size_t kernel_depth = kernel.get_depth();
    size_t kernel_height = kernel.get_height();
    size_t kernel_width = kernel.get_width();

    if(kernel_depth != X.get_depth() ){
        std::ostringstream oss;
        oss << "[Conv2D::tensorXf ] "
            << "Dismension Mismatched in conv: ( " 
            << res_b << ", " << X.get_depth() << ", " << X.get_height() << ", " << X.get_width() << " ) x ("
            << res_d << ", " << kernel_depth << ", " << kernel_height << ", " << kernel_width << " )\n"
            << "Expected kernel depth(" << X.get_depth() << ") " 
            << " but dim is (" << res_d << ") ";
        throw std::runtime_error(oss.str());
    }

    TensorXf res(res_b, res_d, res_h, res_w);
    dtype* res_ptr = res.data();
    const dtype* X_ptr = X.data();
    const dtype* kernel_ptr = kernel.data();

    /*output[b][out_c][h][w] = \sum_{c,k_h,k_w} input[b][c][h][w] * kernel[out_c][c][k_h][k_w]*/
    #pragma omp parallel for collapse(4) schedule(static)
    for(size_t b = 0; b < res_b; b++){
        for(size_t d = 0; d < res_d; d++){ //out_c
            for(size_t h = 0; h < res_h; h++){ 
                for(size_t w = 0; w < res_w; w++){
                    dtype sum = 0.0;
                    for(size_t c = 0; c < kernel_depth; c++){
                        for(size_t k_h = 0; k_h < kernel_height; k_h++){
                            for(size_t k_w = 0; k_w < kernel_width; k_w++){
                                int index_h = h * stride + k_h - padding;
                                int index_w = w * stride + k_w - padding; 
                                if(index_h < 0 || index_h >= (int)x_height || index_w < 0 || index_w >= (int)x_width)
                                    continue; 
                                size_t X_ptr_idx = ((b * kernel_depth + c) * (size_t)x_height + index_h) * (size_t)x_width + index_w; 
                                size_t kernel_ptr_idx = ((d * kernel_depth + c) * kernel_height + k_h) * kernel_width + k_w;
                                sum += X_ptr[X_ptr_idx] * kernel_ptr[kernel_ptr_idx];
                            }
                        }   
                    }
                    size_t res_ptr_idx = ((b * res_d + d) * res_h + h) * res_w + w ;
                    res_ptr[res_ptr_idx] = sum;
                }
            }
        }
    }

    return res;
}
