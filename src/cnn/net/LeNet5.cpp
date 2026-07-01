#include "../../../include/cnn/net/LeNet5.hpp"
#include <algorithm>

LeNet5::LeNet5(){
    Conv_Layer* Conv1 = new Conv_Layer(6,1,5,5,0,1);
    Avg_Pooling_Layer* pooling1 = new Avg_Pooling_Layer(2, 2);

    Conv_Layer* conv2 = new Conv_Layer(16,6,5,5,0,1);
    Avg_Pooling_Layer* pooling2 = new Avg_Pooling_Layer(2,2);

    Conv_Layer* conv3 = new Conv_Layer(120,16,5,5,0,1);

    FC_Layer* fc1 = new FC_Layer(120,84);
    ReLU_Layer* relu1 = new ReLU_Layer;

    FC_Layer* fc2 = new FC_Layer(84, 10);
    
    structure.add(Conv1);
    structure.add(pooling1);
    structure.add(conv2);
    structure.add(pooling2);
    structure.add(conv3);

    nn_struct.add(fc1);
    nn_struct.add(relu1);
    nn_struct.add(fc2);
}

/*thieu chia batch*/
void LeNet5::train(const TensorXf& imgs, const MatrixXf& labels){
    
    size_t num_samples = imgs.get_batch();
    size_t labels_rows = labels.rows();
    size_t num_batches = (num_samples + batch - 1)/batch;

    for(size_t e = 0; e < epochs; e++){
        float epoch_loss = 0;
        for(size_t start=0; start<num_samples; start+=batch){
            size_t current_batch = std::min(batch,imgs.get_batch()-start);

            TensorXf batch_imgs = imgs.copyBatchTensor(current_batch,start);
            MatrixXf batch_labels = labels.copyMatrix(labels_rows, current_batch, 0, start);

            /*forwarding*/
            auto cnn_feature = structure.forward(batch_imgs);
            MatrixXf flatten_feature = flatten.forward(cnn_feature);
            MatrixXf Z_softmax = nn_struct.forward(flatten_feature);
            auto pred = nn_activation::softmax(Z_softmax);
    
            epoch_loss += cross_entropy_loss(pred, batch_labels);
            auto grad = (pred - batch_labels) / current_batch;
            
            /*backwarding*/
            MatrixXf Z_softmax_back = nn_struct.backward(grad, lr);
            // std::cout<<"start deflatter\n";
            TensorXf delatten_feature = flatten.backward(Z_softmax_back);
            // std::cout << "deflatten feature dim (" 
            //             << delatten_feature.get_batch() << " x "
            //             << delatten_feature.get_depth() << " x "
            //             << delatten_feature.get_height() << " x "
            //             << delatten_feature.get_width()
            //             << " )\n";
            structure.backward(delatten_feature, lr);
            
    
        }
        std::cout << "epoch is " << e  << " | Loss is " << epoch_loss / num_batches << std::endl;
    }
}

void LeNet5::test(const TensorXf& imgs, const MatrixXf& labels){
    size_t num_samples = imgs.get_batch();
    size_t labels_rows = labels.rows();

    size_t correct = 0;

    for(size_t start=0; start<num_samples; start+=batch){
        size_t current_batch = std::min(batch,imgs.get_batch()-start);

        TensorXf batch_imgs = imgs.copyBatchTensor(current_batch,start);
        MatrixXf batch_labels = labels.copyMatrix(labels_rows, current_batch, 0, start);

        /*forwarding*/
        auto cnn_feature = structure.forward(batch_imgs);
        MatrixXf flatten_feature = flatten.forward(cnn_feature);
        MatrixXf Z_softmax = nn_struct.forward(flatten_feature);
        auto pred = nn_activation::softmax(Z_softmax);

        /*calculate accuracy*/
        for(size_t idx = 0; idx < current_batch; idx++){
    
            // prediction class - decode prediction to class value
            size_t pred_class = 0;
            float max_prob = pred(0,idx);
            for(size_t c=1;c<10;c++){
                if(pred(c,idx)>max_prob){
                    max_prob = pred(c,idx);
                    pred_class = c;
                }
            }

            /* decode labels form one-hot coding to value*/
            size_t true_class = 0;
    
            for(size_t c=0;c<10;c++){
                if(batch_labels(c,idx)==1){
                    true_class=c;
                    break;
                }
            }

            if(pred_class == true_class)
                correct++;
        }
    }

    float accuracy = float(correct) / num_samples;
    std::cout << "Accuracy: "<< accuracy*100 << "%"<< std::endl;
}