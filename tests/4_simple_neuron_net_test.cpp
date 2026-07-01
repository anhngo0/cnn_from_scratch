#include "../include/lib_test.hpp"

const std::string NN_DATA_FILE_NAME = "json/nn_data.json";
const std::string NN_LABEL_FILE_NAME = "json/nn_label.json";

/* 3 clusters, 500 particles, 2 dimesions data*/
const size_t N = 500;
const size_t C = 3;
const size_t D = 2;
const dtype lr = 0.01f;
const size_t epochs = 5000;

void create_nn_data_and_labels(){

    MatrixXf X(D, N * C);
    VectorXf y(N * C);

    /*create data value*/
    for(size_t j=0;j < C; j++){
        /*first and last data indexes*/
        size_t start = N * j; 
        size_t end = N * (j+1);

        for(size_t i = start; i < end; i++){
            /*local index inside class*/
            size_t k = i - start;

            dtype r = static_cast<dtype>(k) / (N - 1);;                                                                                                                                                                                                                             

            /*
                theta
                linspace(j*4,(j+1)*4,N)
                + noise
            */
            dtype t0 = j * 4.0;
            dtype t1 = (j + 1) * 4.0;
            dtype t = t0 + (t1 - t0) * k / (N - 1);

            /*gaussian noise*/
            t += normal(0.0, 0.2);

            /*
                x = r*sin(t)
                y = r*cos(t)
            */
            X(0, i) = r * std::sin(t);
            X(1, i) = r * std::cos(t);
            y(i) = j;
        }
    }

    /*save data in json file*/
    {

        json J;

        J["data"] = json::array();

        for(size_t i = 0; i < X.cols(); i++){

            J["data"].push_back({

                {"X", X(0, i)},
                {"Y", X(1, i)}
            });
        }

        std::ofstream file(NN_DATA_FILE_NAME);

        if(!file){

            throw std::runtime_error(
                "cannot open data json file"
            );
        }

        file << std::setw(4)
             << J
             << std::endl;
    }

    {

        json J;

        J["data"] = json::array();

        for(size_t i = 0; i < y.size(); i++){

            J["data"].push_back({

                {"label", y(i)}
            });
        }

        std::ofstream file(NN_LABEL_FILE_NAME);

        if(!file){

            throw std::runtime_error(
                "cannot open label json file"
            );
        }

        file << std::setw(4)
             << J
             << std::endl;
    }
}


void train_nn(){
     /*Adding bias into data and encoding labels*/
    MatrixXf X_bias = MatrixXf::Zero(D, C * N);
    MatrixXf Y = MatrixXf::Zero(C, C * N);

    /*read data and labels from files*/
    {
        std::ifstream ifs(NN_DATA_FILE_NAME);
        if(!ifs)
            throw std::runtime_error("can not open data file " + NN_DATA_FILE_NAME + " at function train()\n");
        json J_data_in;
        ifs >> J_data_in;
        size_t sample_count = 0;
        for(const auto& data : J_data_in.at("data")){
            X_bias(0, sample_count) = data["X"];
            X_bias(1, sample_count) = data["Y"];
            sample_count++;
        }
    }

    {
        std::ifstream ifs(NN_LABEL_FILE_NAME);
        if(!ifs)
            throw std::runtime_error("can not open label file " + NN_LABEL_FILE_NAME + " at function train()");
        json J_label_in;
        ifs >> J_label_in;
        size_t sample_count = 0;
        for(const auto& data : J_label_in.at("data")){
            const size_t idx = data["label"];
            Y(idx,sample_count) = 1;
            sample_count++;
        }
    }

    const size_t input_dim  = D;
    const size_t hidden_dim1 = 32;
    const size_t hidden_dim2 = 64;
    const size_t output_dim = C;

    const size_t samples = C * N;

    NeuralNetwork nn;
    nn.add(new FC_Layer(input_dim,hidden_dim1));
    nn.add(new ReLU_Layer());
    
    nn.add(new FC_Layer(hidden_dim1,hidden_dim2));
    nn.add(new ReLU_Layer());
    
    nn.add(new FC_Layer(hidden_dim2,output_dim));

    for(size_t epoch = 0; epoch < epochs; epoch++){
        if(epoch % 1000 == 0) 
            std::cout << "epoch is " << epoch  << std::endl;
        
        auto Z_softmax = nn.forward(X_bias);
        auto pred = nn_activation::softmax(Z_softmax);

        auto loss = cross_entropy_loss(pred, Y);
        auto grad = pred - Y;
        nn.backward(grad, lr);
    }   

    nn.save("json/nn_weights.json");
}