#pragma once
#include "./cnn/net/LeNet5.hpp"
#include "file_ops.hpp"
#include <opencv4/opencv2/opencv.hpp>

int test_vector_function();
void test_matrix_funtion();

/*softmax test*/
void create_softmax_data_and_labels();
void train_softmaxFC_layer();

/*neuron net test*/
void create_nn_data_and_labels();
void train_nn();

void tensor_test();

/*image test*/
// 1. test single kernel for an image
void filter_single_image_test();

// 2. LeNet-5
class LeNet_5_test{
    private:
        LeNet5 net;
    public:
        LeNet_5_test() = default;
        void test();
        void train();
};


