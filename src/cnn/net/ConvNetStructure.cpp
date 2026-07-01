#include "../../../include/cnn/net/ConvNetStructure.hpp"

void ConvNetStructure::backward(TensorXf grad, dtype lr){
    for(auto it=layers.rbegin(); it!=layers.rend(); ++it)
        grad =(*it)->backward(grad, lr);
}


void ConvNetStructure::add( CNN_Layer* layer){
    layers.emplace_back(layer);
}

TensorXf ConvNetStructure::forward(TensorXf X){
    for(auto& layer:layers)
        X = layer->forward(X);
    return X;
}
