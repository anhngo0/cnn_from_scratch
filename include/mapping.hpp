#pragma once

#include <opencv2/opencv.hpp>
#include "lib.hpp"

class DataMapping {

    public:
        /*============= between cv::Mat (OpenCV) and TensorXf =============*/
        /* single image */
        static TensorXf cvmatRGB_to_tensor(const cv::Mat& cvmat, bool normalize);
        static TensorXf cvmatGray_to_tensor(const cv::Mat& cvmat, bool normalize);
        static cv::Mat tensor_to_cvmatRGB(const TensorXf& tensor, bool denormalize);
        static cv::Mat tensor_to_cvmatGray(const TensorXf& tensor, bool denormalize);

        /*multi images*/
        static TensorXf cvmat_to_tensor(const std::vector<cv::Mat>& cvmat);
        static std::vector<cv::Mat> tensor_to_cvmat(const TensorXf& tensor);

        /*im2col*/
        static Eigen::MatrixXf im2col(
            const TensorXf& tensor,
            size_t kernel_h, 
            size_t kernel_w,
            size_t padding,
            size_t stride
        );
        static TensorXf col2im(
            const Eigen::MatrixXf& col,
            size_t batch,
            size_t channel,
            size_t height,
            size_t width,
            size_t kernel_h,
            size_t kernel_w,
            size_t padding,
            size_t stride
        );
        static Eigen::MatrixXf kernel2Matrix(const TensorXf& kernel);
};
