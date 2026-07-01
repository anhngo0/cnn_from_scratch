#include "../include/lib_test.hpp"

int main(){

    /*1 & 2: test vector and matrix*/
    // test_vector_function();
    // test_matrix_funtion();

    /*3: neuron net test*/
    // create_softmax_data_and_labels();
    // train_softmaxFC_layer();

    /*4: simple neural net test*/
    // create_nn_data_and_labels();
    // train_nn();

    /*5: tensor test*/
    // tensor_test();

    /*6: filter single image with different kernel test*/
    // filter_single_image_test();

    /*7: LeNet-5*/
    omp_set_num_threads(4);
    #pragma omp parallel
    {
        #pragma omp single
        {
            std::cout 
            << "OpenMP threads: "
            << omp_get_num_threads()
            << std::endl;
        }
    }
    LeNet_5_test testLeNet5;
    testLeNet5.train();
    testLeNet5.test();
}