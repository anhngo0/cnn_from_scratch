#include "../../../include/cnn/layers/Flatten_Layer.hpp"


MatrixXf Flatten_Layer::forward(const TensorXf& X){
    batch = X.get_batch();
    depth = X.get_depth();
    height = X.get_height();
    width = X.get_width();;

    size_t row_total_idx = width * height * depth;
    MatrixXf res(row_total_idx, batch);

    // const dtype* ptr_x = X.data();
    // for(size_t b = 0; b < batch; b++){
    //     for(size_t idx = 0; idx < row_total_idx; idx++){
    //         size_t tens_idx = b * row_total_idx + idx;
    //         res(idx, b) = ptr_x[tens_idx];
    //     }
    // }

    size_t total_idx = row_total_idx * batch * sizeof(dtype);
    memcpy(
        res.data(),
        X.data(),
        total_idx
    );
    return res;
}

TensorXf Flatten_Layer::backward(const MatrixXf& mat){

    TensorXf res(batch, depth, height, width);

    // dtype* ptr_x = res.data();
    // for(size_t b = 0; b < batch; b++){
    //     for(size_t idx = 0; idx < row_total_idx; idx++){
    //         size_t tens_idx = b * row_total_idx + idx;
    //         ptr_x[tens_idx] = mat(idx, b);
    //     }
    // }

    size_t row_total_idx = width * height * depth * batch *  sizeof(dtype);
    memcpy(
        res.data(),
        mat.data(),
        row_total_idx 
    );

    return res;
}

Eigen::MatrixXf Flatten_Layer::forward_eigen(const TensorXf& X){
    const size_t batch = X.get_batch();
    const size_t depth = X.get_depth();
    const size_t height = X.get_height();
    const size_t width = X.get_width();

    const dtype* X_ptr = X.data();
    return MatrixMap(
        X_ptr,
        depth * height * width,
        batch
    );
}

TensorXf Flatten_Layer::backward_eigen(const Eigen::MatrixXf& grad_output){
    const size_t batch = grad_output.cols();
    const size_t features = grad_output.rows();

    if(features != depth*height*width)
        throw std::runtime_error("Flatten backward dimension mismatch");

    TensorXf grad_input(batch, depth, height, width);

    memcpy(
        grad_input.data(),
        grad_output.data(),
        sizeof(dtype) * batch * features
    );

    return grad_input;
}