#pragma once
#include "../layers/Avr_Pooling_Layer.hpp"
#include "../layers/Conv_Layer.hpp"
#include "../layers/Flatten_Layer.hpp"
#include "ConvNetStructure.hpp"
#include "../../neuron_net.hpp"

class LeNet5 {
    private:
        size_t true_pos;
        size_t false_pos;
        size_t true_neg;
        size_t false_neg;

        dtype lr = 0.05f;
        size_t epochs = 10;
        size_t batch = 32;

        Flatten_Layer flatten;
        ConvNetStructure structure;
        NeuralNetwork nn_struct;

        dtype compute_accuracy(){
            return (true_pos + true_neg) / (true_pos + false_pos + true_neg + false_neg);
        };
    public:
        LeNet5();

        void setLearningRate(dtype learning_r){lr = learning_r;}
        void setEpochs(size_t e){epochs = e;}
        void setBatch(size_t b){batch = b;}

        void train(const TensorXf& img_input, const MatrixXf& labels);
        void test(const TensorXf& img_test ,const MatrixXf& labels);
        
};