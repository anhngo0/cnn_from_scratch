#include "../include/neuron_net.hpp"

VectorXf nn_activation::relu(const VectorXf& Z){
    VectorXf A = VectorXf::Zero(Z.size());
    for(size_t i = 0; i < Z.size(); i++)
        A(i) = std::max(0.0f, Z(i));
    return A;     
}

MatrixXf nn_activation::relu(const MatrixXf& Z){
    const size_t mat_cols = Z.cols();
    const size_t mat_rows = Z.rows();

    MatrixXf res = MatrixXf::Zero(mat_rows, mat_cols);
    
    for(size_t c = 0; c < mat_cols; c++){
        
        /*find max Z_i value in each sample*/
        for(size_t r = 0; r < mat_rows; r++){
            res(r,c) = std::max(0.0f, Z(r,c));
        }
    }
    return res;
}

VectorXf nn_activation::softmax(const VectorXf& Z){
    const size_t vsize = Z.size();
    VectorXf res = VectorXf::Zero(vsize);

    dtype max = 0.0f; 
    dtype sum_res = 0.0f;

    for(size_t i = 0; i < vsize; i++){
        if(max < std::exp(Z(i))) 
            max = std::exp(Z(i));
    }

    for(size_t i = 0; i < vsize; i++){
        sum_res += std::exp(Z(i) - max);
    }

    for(size_t i = 0; i < vsize; i++){
        res(i) = std::exp(Z(i) - max) / sum_res;
    }
    return res;
}

MatrixXf nn_activation::softmax(const MatrixXf& Z){
    const size_t mat_cols = Z.cols();
    const size_t mat_rows = Z.rows();

    MatrixXf res = MatrixXf::Zero(mat_rows, mat_cols);
    
    for(size_t c = 0; c < mat_cols; c++){
        
        dtype max_in_a_col = 0.0f;
        /*find max Z_i value in each sample*/
        for(size_t r = 0; r < mat_rows; r++){
            if(max_in_a_col < Z(r,c))    
                max_in_a_col = Z(r,c);
        }

        dtype sum_res = 0.0f;
        for(size_t r = 0; r < mat_rows; r++){
            sum_res += std::exp(Z(r,c) - max_in_a_col); 
        }

        for(size_t r = 0; r < mat_rows; r++){
            res(r,c) = std::exp(Z(r,c) - max_in_a_col) / sum_res;
        }
    }
    return res;
}

/*=============================================================================*/

MatrixXf SoftmaxFC_Layer::forward(const MatrixXf& X){
    MatrixXf Z = W.transpose() * X;

    for(size_t sample = 0; sample < Z.cols(); sample++){
        VectorXf Z_col = Z.col(sample) + b;
        Z.set_col(sample, Z_col);
    }

    A = nn_activation::softmax(Z);
    return A;
}

MatrixXf SoftmaxFC_Layer::backward(const MatrixXf& batch_inputs, const MatrixXf& batch_labels){
    MatrixXf dZ = A - batch_labels ;
    VectorXf b_temp = VectorXf::Zero(dZ.rows());
    for(size_t sample = 0; sample < dZ.cols(); sample++){
        b_temp += dZ.col(sample);
    }

    b -= b_temp * lr / batch;
    W -= (batch_inputs * dZ.transpose()) * lr / batch ;  

    return dZ;
}

/*=============================================================================*/
MatrixXf FC_Layer::forward(const MatrixXf& X){
    input_cache = X;

    MatrixXf Z = W.transpose() * X;
    for(size_t sample = 0; sample < input_cache.cols(); sample++){
        VectorXf Z_col =Z.col(sample) + b;
        Z.set_col(sample, Z_col);
    }
    
    return Z;
}

MatrixXf FC_Layer::backward(const MatrixXf& grad_output, dtype lr){

    size_t batch = grad_output.cols();
    VectorXf b_temp = VectorXf::Zero(grad_output.rows());
    for(size_t sample = 0; sample < batch; sample++){
        b_temp += grad_output.col(sample);
    }

    MatrixXf dW = input_cache * grad_output.transpose();

    MatrixXf dX = W * grad_output;
    b -= b_temp * lr / batch;
    W -= dW * lr / batch;  

    return dX;
}

MatrixXf ReLU_Layer::forward(const MatrixXf& Z){
    const size_t mat_cols = Z.cols();
    const size_t mat_rows = Z.rows();

    A = MatrixXf::Zero(mat_rows, mat_cols);
    
    for(size_t c = 0; c < mat_cols; c++){
        
        /*find max Z_i value in each sample*/
        for(size_t r = 0; r < mat_rows; r++){
            A(r,c) = std::max(0.0f, Z(r,c));
        }
    }
    
    return A;
}

MatrixXf ReLU_Layer::backward(const MatrixXf& grad_output, dtype lr){
    MatrixXf dA = grad_output;
    size_t rows = dA.rows();
    size_t cols = dA.cols();
    
    for(size_t i = 0; i < cols; i++){
        for(size_t j = 0; j < rows; j++){
            if(A(j,i) <= 0)
                dA(j,i) = 0.0f; 
        }
    }
    return dA;
}

dtype cross_entropy_loss(const MatrixXf& pred, const MatrixXf& label){
    float loss = 0.0f;
    size_t batch = pred.cols();
    for(size_t b = 0; b < batch; b++){
        for(size_t c = 0; c < pred.rows(); c++){
            loss -= label(c,b) * log(pred(c,b)+1e-8f);
        }
    }

    return loss / batch;
}

void NeuralNetwork::add(Layer* layer){
    layers.emplace_back(layer);
}

MatrixXf NeuralNetwork::forward(MatrixXf X)
{
    for(auto& layer: layers)
        X = layer->forward(X);
    return X;
}

MatrixXf NeuralNetwork::backward(MatrixXf grad, dtype lr)
{
    for(auto it=layers.rbegin(); it!=layers.rend(); ++it)
        grad =(*it)->backward(grad, lr);
    return grad;
}

json FC_Layer::get_params() const{
    json j;
    j["type"]="FC";
    j["weights"] = W.to_json();
    j["bias"] = b.to_json();
    return j;
};

void NeuralNetwork::save(const std::string& filename)
{
    json model;
    int id=0;
    for(auto& layer: layers)
    {
        model["layer_"+std::to_string(id)] = layer->get_params();
        id++;
    }
    std::ofstream file(filename);
    file << model.dump(4);
}
