#pragma once
#include "lib.hpp"

/*========================================*/
/*             Neural Network             */
/*========================================*/
namespace nn_activation {
    VectorXf relu(const VectorXf& Z_j);
    MatrixXf relu(const MatrixXf& Z);
    VectorXf softmax(const VectorXf& Z_j);
    MatrixXf softmax(const MatrixXf& Z);
}

MatrixXf relu_derivation(const MatrixXf& Z);
dtype cross_entropy_loss(const MatrixXf& pred, const MatrixXf& label);

class Layer {
    public:
        virtual ~Layer() = default;
        virtual MatrixXf forward(const MatrixXf& input) = 0;
        virtual MatrixXf backward(const MatrixXf& grad_output, dtype lr) = 0;
        virtual json get_params() const = 0;
};

class FC_Layer : public Layer{
    protected:
        MatrixXf W; /*layer weights*/
        VectorXf b;
        MatrixXf input_cache;
    
    public:
        FC_Layer( size_t input_dim, size_t output_dim ) :
        W(input_dim, output_dim), b(output_dim){
            /*He Initialization*/
            W = MatrixXf::He_Initialization(input_dim, output_dim);
        }

        MatrixXf forward(const MatrixXf& X) override;
        MatrixXf backward(const MatrixXf& grad_output, dtype lr) override;
        json get_params() const override;

};

class ReLU_Layer : public Layer{
    private:
        MatrixXf A;
    public:
        MatrixXf forward(const MatrixXf& Z) override;
        MatrixXf backward(const MatrixXf& grad_output, dtype lr) override;
        json get_params() const override{
             json j;
            j["type"]="ReLU";
            return j;
        };
};

class NeuralNetwork
{
private:
    std::vector<std::unique_ptr<Layer>> layers;
public:
    ~NeuralNetwork() = default;
    void add( Layer* layer);
    MatrixXf forward(MatrixXf X);
    MatrixXf backward( MatrixXf grad, dtype lr);
    void save(const std::string& filename);
};

/*for softmax regression test*/
class SoftmaxFC_Layer {
    private:
        MatrixXf W; /*layer weights*/
        VectorXf b;
        MatrixXf A; /*output layer*/
        dtype lr = 0.0f;
        size_t batch = 0;
    public:
        SoftmaxFC_Layer(
            size_t input_dim, 
            size_t output_dim,
            dtype lr,
            size_t batch
        ): W(input_dim, output_dim), b(output_dim), A(output_dim, batch), lr(lr), batch(batch){
            dtype stddev = std::sqrt(2.0f / input_dim);

            for(size_t r = 0; r < W.rows(); r++){
                for(size_t c = 0; c < W.cols(); c++){
                    W(r,c) = normal(0.0f, stddev);
                }
            }

            for(size_t i = 0; i < b.size(); i++){
                b(i) = 0.0f;
            }
        };

        MatrixXf backward(const MatrixXf& batch_inputs, const MatrixXf& batch_labels); /*update weights, return dJ__dZ*/
        MatrixXf forward(const MatrixXf& X); /* Z = W^T X; return A = softmax(Z)*/
        const MatrixXf getWeights() const {return W;}
        const VectorXf getBias() const {return b;}
};




