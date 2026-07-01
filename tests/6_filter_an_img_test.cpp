#include "../include/lib_test.hpp"
#include "../include/mapping.hpp"

TensorXf create_blur_kernel(size_t depth){
    TensorXf kernel = TensorXf::Ones(1, depth, 3, 3);
    kernel /= 9;
    return kernel;
    
}

TensorXf create_vertical_filter_kernel(size_t depth){
    TensorXf kernel = TensorXf::Zero(1, depth, 3,3);
    for(size_t d = 0; d < depth; d++){
        for(size_t i = 0; i < 3; i++){
            kernel(0,d, i, 0) = -1.0f;
            kernel(0,d, i, 2) = 1.0f;
        }
        kernel(0,d, 1,0) = -2.0f;
        kernel(0,d, 1,2) = 2.0f;
    }
    return kernel;
}

TensorXf create_light_filter_kernel(size_t depth){
    TensorXf kernel = TensorXf::Ones(1, depth, 3,3);
    for(size_t d = 0; d < depth; d++){
        for(size_t i = 0; i < 3; i++){
            kernel(0,d, i, 0) = -1.0f;
            kernel(0,d, i, 1) = -1.0f;
            kernel(0,d, i, 2) = -1.0f;
        }
        kernel(0,d, 1,1) = 8.0f;
    }
    return kernel;
}

void filter_single_image_test(){
    TensorXf blur_kernel = create_blur_kernel(1);
    TensorXf vertical_filter = create_vertical_filter_kernel(1);
    Tensor light_filter = create_light_filter_kernel(1);

    blur_kernel.print(0);
    vertical_filter.print(0);
    light_filter.print(0);

    cv::Mat img_mat = cv::imread("./img/ars_cnn.jpg", cv::IMREAD_COLOR);
    if (img_mat.empty()) {
        throw std::runtime_error("Error: Could not open or find the image!\n");
    }

    /*resize image*/
    // cv::Mat resized_img;
    // cv::resize(img_mat, resized_img, cv::Size(448,448), 0, 0 , cv::INTER_LINEAR);

    /*save image - rewrite*/
    // if (!cv::imwrite("./img/ars_cnn_448.jpg", resized_img)) {
    //     throw std::runtime_error("Error: Could not save resized image!\n");
    // }

     /*gray scale*/
    cv::Mat gray;
    cv::cvtColor(img_mat, gray, cv::COLOR_BGR2GRAY);

    TensorXf gray_tensor = DataMapping::cvmatGray_to_tensor(gray, true);
    TensorXf blur_tensor = Conv2D::correlation(gray_tensor, blur_kernel,1,1);
    cv::Mat blur_img = DataMapping::tensor_to_cvmatGray(blur_tensor, true);

    cv::namedWindow("Display Window", cv::WINDOW_AUTOSIZE);
    // cv::imshow("Display origial image", img_mat);
    cv::imshow("grayscale image", gray);
    cv::imshow("blue image", blur_img);

    // 4. Keep the window open until a user key is pressed
    cv::waitKey(0);
}