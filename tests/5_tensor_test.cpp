#include "../include/lib_test.hpp"

/*example of a convolutional oepration at https://cs231n-github-io , convolution demo path*/
void tensor_test(){
    
    TensorXf kernel = TensorXf::Zero(2, 3, 3, 3);
    /*kernel w0*/
    kernel(0,0,0,0) = -1.0f; kernel(0,0,1,0) = -1.0f; kernel(0,0,2,0) = -1.0f;
    kernel(0,0,1,1) = -1.0f; kernel(0,0,1,2) = 1.0f;  kernel(0,0,2,1) = 1.0f;

    kernel(0,1,0,0) = -1.0f; kernel(0,1,1,0) = -1.0f; kernel(0,1,2,0) = 1.0f;
    kernel(0,1,2,1) =  1.0f; kernel(0,1,1,2) = -1.0f; kernel(0,1,2,2) = -1.0f;

    kernel(0,2,0,0) =  1.0f; kernel(0,2,1,0) = -1.0f; kernel(0,2,2,0) = 1.0f;
    kernel(0,2,0,1) =  1.0f; kernel(0,2,0,2) = -1.0f; kernel(0,2,1,2) = -1.0f;
    kernel(0,2,2,1) = 1.0f;

    /*kernel w1*/
    kernel(1,0,0,1) = -1.0f; kernel(1,0,1,0) = -1.0f; kernel(1,0,1,1) = 1.0f;
    kernel(1,0,0,2) =  1.0f; kernel(1,0,1,2) = 1.0f; 

    kernel(1,1,0,0) =  1.0f; kernel(1,1,0,2) = -1.0f; kernel(1,1,1,1) = -1.0f;
    kernel(1,1,2,1) =  1.0f; kernel(1,1,2,2) = -1.0f; 

    kernel(1,2,0,2) =  1.0f; kernel(1,2,1,0) = -1.0f; kernel(1,2,1,1) = 1.0f;
    kernel(1,2,2,0) = -1.0f; 
    
    kernel.print(0);

    TensorXf X = TensorXf::Zero(1,3,5,5);
    /*input volume channel 1*/
    X(0,0,0,0) = 2.0f; X(0,0,0,1) = 2.0f; X(0,0,0,2) = 1.0f; X(0,0,0,3) = 1.0f; X(0,0,0,4) = 2.0f;
    X(0,0,1,0) = 1.0f; X(0,0,1,2) = 1.0f; X(0,0,1,3) = 1.0f; X(0,0,1,4) = 2.0f;
    X(0,0,2,0) = 1.0f; X(0,0,2,1) = 2.0f; X(0,0,2,2) = 2.0f; X(0,0,2,3) = 2.0f; X(0,0,2,4) = 1.0f;
    X(0,0,3,0) = 2.0f; X(0,0,3,2) = 1.0f; X(0,0,3,3) = 1.0f; X(0,0,3,4) = 2.0f;
    X(0,0,4,1) = 1.0f; X(0,0,4,2) = 1.0f; X(0,0,4,3) = 2.0f;

    /*input volume channel 2*/
    X(0,1,0,0) = 1.0f; X(0,1,0,1) = 2.0f; X(0,1,0,2) = 2.0f; X(0,1,0,3) = 1.0f; X(0,1,0,4) = 1.0f;
    X(0,1,1,0) = 2.0f; X(0,1,1,3) = 1.0f; X(0,1,1,4) = 1.0f;
    X(0,1,2,0) = 2.0f; 
    X(0,1,3,0) = 2.0f; X(0,1,3,1) = 1.0f; X(0,1,3,2) = 2.0f;
    X(0,1,4,1) = 1.0f; X(0,1,4,2) = 1.0f;

    /*input volume channel 2*/
    X(0,2,0,0) = 1.0f; X(0,2,0,1) = 2.0f; X(0,2,0,3) = 1.0f; X(0,2,0,4) = 2.0f;
    X(0,2,1,0) = 2.0f; X(0,2,1,2) = 1.0f; X(0,2,1,3) = 2.0f; X(0,2,1,4) = 2.0f;
    X(0,2,2,0) = 1.0f; X(0,2,2,1) = 1.0f; X(0,2,2,2) = 2.0f; X(0,2,2,3) = 1.0f;
    X(0,2,3,0) = 1.0f;
    X(0,2,4,0) = 2.0f; X(0,2,4,1) = 1.0f; X(0,2,4,2) = 2.0f;
    
    X.print(0);

    std::vector<dtype> biases = {1,0};
    TensorXf res = Conv2D::correlation(X, kernel,biases, 1, 2);
    std::cout << "Res tensor is :\n";
    res.print(0);
}

