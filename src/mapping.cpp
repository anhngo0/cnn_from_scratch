#include "../include/mapping.hpp"

TensorXf DataMapping::cvmatRGB_to_tensor(const cv::Mat& mat, bool normalize=true){
    CV_Assert(mat.channels() == 3);

    int mat_h = mat.rows;
    int mat_w = mat.cols;

    TensorXf tensor(1,3,mat_h,mat_w);
    for(int h = 0; h < mat_h; h++){
        for(int w = 0; w < mat_w; w++){
            cv::Vec3b pixel = mat.at<cv::Vec3b>(h,w);
            for(int c = 0; c < 3; c++){
                float value = static_cast<float>(pixel[c]);
                if(normalize)
                    value /= 255.0f; /*simple normalize*/
                tensor(0,c,h,w) = value;
            }
        }
    }
    return tensor;
}

TensorXf DataMapping::cvmatGray_to_tensor(const cv::Mat& mat, bool normalize=true){

    int mat_h = mat.rows;
    int mat_w = mat.cols;

    TensorXf tensor(1,1,mat_h,mat_w);
    for(int h = 0; h < mat_h; h++){
        for(int w = 0; w < mat_w; w++){
            unsigned char pixel = mat.at<unsigned char>(h,w);
            float value = static_cast<float>(pixel); 
            if(normalize)
                value /= 255.0f; /*simple normalize*/
            tensor(0,0,h,w) = value;
        }
    }
    return tensor;
}

cv::Mat DataMapping::tensor_to_cvmatRGB(const TensorXf& tensor, bool denormalize=true){
    int h = tensor.get_height();
    int w = tensor.get_width();
    // int c = tensor.get_depth();

    // CV_Assert(c == 3);
    cv::Mat mat(h,w,CV_8UC3);
    for(int y = 0; y < h; y++){
        for(int x = 0; x < w; x++){
            cv::Vec3b pixel;
            for(int ch = 0; ch < 3; ch++){
                float value = tensor(0, ch, y, x);
                if(denormalize)
                    value *= 255.0f; /*simple denormalize*/

                value = std::clamp( value, 0.0f, 255.0f );
                pixel[ch] = static_cast<unsigned char>(value);
            }
            mat.at<cv::Vec3b>(y,x) = pixel;
        }
    }

    return mat;
}

cv::Mat DataMapping::tensor_to_cvmatGray(const TensorXf& tensor, bool denormalize=true){
    int h = tensor.get_height();
    int w = tensor.get_width();
    // int c = tensor.get_depth();

    // CV_Assert(c == 3);
    cv::Mat mat(h,w,CV_8UC1);
    for(int y = 0; y < h; y++){
        for(int x = 0; x < w; x++){
            float value = tensor(0, 0, y, x);
            if(denormalize)
                value *= 255.0f; /*simple denormalize*/

            value = std::clamp( value, 0.0f, 255.0f );
            mat.at<unsigned char>(y,x) = value;
        }
    }

    return mat;
}

/*=====================================================================*/
/*===========                    IM2COL                    ============*/
/*=====================================================================*/
/* 
   (N x C x H x W)        *      (D x C x K x K)    =    (N x D x Hout x Wout)
        /\   ||                            ||                      /\
        ||   ||                            ||                      ||
 col2im ||   || im2col                     || reshape              || 
        ||   ||                            ||                      ||
        ||   \/                            \/                      ||
   ((K*K*C)x(N*Hout*Cout))        (D x (K*K*C))          (D x N x Hout x Cout)

   Hout = (H - K + 2 * padding)/stride + 1
   Wout = (W - K + 2 * padding)/stride + 1
   
*/
Eigen::MatrixXf DataMapping::im2col(
    const TensorXf& tensor,
    size_t kernel_h, 
    size_t kernel_w,
    size_t padding,
    size_t stride
){
    const size_t batch = tensor.get_batch();
    const size_t depth = tensor.get_depth();
    const size_t height = tensor.get_height();
    const size_t width = tensor.get_width();

    const size_t Hout = (height - kernel_h + 2 * padding) / stride + 1;
    const size_t Wout = (width - kernel_w + 2 * padding) / stride + 1;

    const size_t patch_size = depth * kernel_h * kernel_w;
    const size_t columns = batch * Hout * Wout;

    Eigen::MatrixXf mat(patch_size, columns);

    const dtype* tensor_ptr = tensor.data();

    /*loop thought each col*/
    for(size_t b = 0; b < batch; b++){
        for(size_t ho = 0; ho < Hout; ho++){
            for(size_t wo = 0; wo < Wout; wo++){
                size_t col_idx = ((b * Hout + ho) * Wout + wo);
                size_t row_idx = 0;

                /*loop through each row*/
                for(size_t c = 0; c < depth; c++){
                    for(size_t kh = 0; kh < kernel_h; kh++){
                        for(size_t kw = 0; kw < kernel_w; kw++){
                            int ih = ho*stride + kh - padding; /*real image pixel pos*/
                            int iw = wo*stride + kw - padding;

                            if(ih < 0 || iw < 0 || ih >= (int)height || iw >= (int)width)
                                mat(row_idx,col_idx)=0;
                            else {
                                size_t tensor_idx = ((b * depth + c) * height + ih) * width + iw;
                                mat(row_idx,col_idx) = tensor_ptr[tensor_idx];
                            }
                            row_idx++;
                        }
                    }
                }
            }
        }
    }
    return mat;
}

TensorXf DataMapping::col2im(
    const Eigen::MatrixXf& mat,
    size_t batch,
    size_t channel,
    size_t height,
    size_t width,
    size_t kernel_h,
    size_t kernel_w,
    size_t padding,
    size_t stride
){
    TensorXf res(batch, channel, height, width);
    const size_t Hout = (height - kernel_h + 2 * padding) / stride + 1;
    const size_t Wout = (width - kernel_w + 2 * padding) / stride + 1;
    dtype* res_ptr = res.data();

    for(size_t b = 0; b < batch; b++){
        for(size_t ho = 0; ho < Hout; ho++){
            for(size_t wo = 0; wo < Wout; wo++){
                size_t col_idx = ((b * Hout + ho) * Wout + wo);
                size_t row_idx = 0;

                /*loop through each row*/
                for(size_t c = 0; c < channel; c++){
                    for(size_t kh = 0; kh < kernel_h; kh++){
                        for(size_t kw = 0; kw < kernel_w; kw++){
                            int ih = ho*stride + kh - padding;
                            int iw = wo*stride + kw - padding;

                            if(ih < 0 || iw < 0 || ih >= (int)height || iw >= (int)width)
                               { row_idx++;continue;}
                            
                            size_t res_idx = ((b * channel + c) * height + ih) * width + iw;
                            res_ptr[res_idx] += mat(row_idx,col_idx);
                            
                            row_idx++;
                        }
                    }
                }
            }
        }
    }
    return res;
}

Eigen::MatrixXf DataMapping::kernel2Matrix(const TensorXf& kernel){
    const size_t batch = kernel.get_batch();
    const size_t depth = kernel.get_depth();
    const size_t height = kernel.get_height();
    const size_t width = kernel.get_width();

    const dtype* kernel_ptr = kernel.data();
    return MatrixMap(
        kernel_ptr,
        batch,
        depth * height * width
    );
}