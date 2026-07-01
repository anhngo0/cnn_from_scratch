#include "../include/lib_test.hpp"

const std::string SOFTMAX_DATA_FILE_NAME = "json/softmax_data.json";
const std::string SOFTMAX_LABEL_FILE_NAME = "json/softmax_label.json";

/* 3 clusters, 500 particles, 2 dimesions data*/
const size_t N = 500;
const size_t C = 3;
const size_t D = 2;
const float learning_rate = 0.05f;
const size_t epochs = 5000;

std::vector<std::vector<dtype>> means = {
    {2.0, 2.0},
    {8.0, 3.0},
    {3.0, 6.0}
};

void create_softmax_data_and_labels(){

    /* Generate Gaussian distribution*/
    MatrixXf X0(2,N);
    MatrixXf X1(2,N);
    MatrixXf X2(2,N);

    for(size_t i = 0; i < N; i++){
        X0(0,i) = means[0][0] + normal(0.0, 1.0);
        X0(1,i) = means[0][1] + normal(0.0, 1.0);

        X1(0,i) = means[1][0] + normal(0.0, 1.0);
        X1(1,i) = means[1][1] + normal(0.0, 1.0);

        X2(0,i) = means[2][0] + normal(0.0, 1.0);
        X2(1,i) = means[2][1] + normal(0.0, 1.0);
    }

    /*We need to concatenate into a matrix 2x3N only instead of 3 matrix 2xN like this for ML processing*/
    /*The first 2 rows for inputs, the last row contains labels*/
    MatrixXf X(2, C*N);
    for(size_t i = 0; i < N; i++){
        X.set_col(i, X0.col(i));
        X.set_col(i + N, X1.col(i));
        X.set_col(i + 2*N, X2.col(i));
    }

    /*write data input file, put in a scope then ofstream and file automatically closes*/
    {    
        std::ofstream input_file(SOFTMAX_DATA_FILE_NAME);
        if(!input_file) 
            throw std::runtime_error(std::string("can not open input_file " + SOFTMAX_DATA_FILE_NAME));
        json J;
        for(size_t i = 0; i < C*N; i++){
            J["data"].push_back({
                {"X", X(0, i)},
                {"Y", X(1, i)}
            });
        }
        input_file << J.dump(4);
        }

        /*labels for those inputs*/
        VectorXf labels(C*N);
        for(size_t i = 0; i < N; i++){
            labels(i) = 0;
            labels(i+N) = 1;
            labels(i+2*N) = 2;
    }

    {
        std::ofstream label_file(SOFTMAX_LABEL_FILE_NAME);
        if(!label_file)
            throw std::runtime_error(std::string("can not open file " + SOFTMAX_LABEL_FILE_NAME));
        json J;
        for (size_t i = 0; i < C*N; i++){
            J["data"].push_back({
                {"label", labels(i)}
            });
        }
        label_file << J.dump(4);
    }
}


void train_softmaxFC_layer(){
    size_t samples = N * C;
    size_t input_dims_biased = D; /*number of input dimension including bias*/

    /*=== colume-based, each col is a sample becuase ram saved column based (Eigen default) 
    and cpu like access continously, striding make more time ===*/
    MatrixXf X = MatrixXf::Zero(input_dims_biased, samples); 
    MatrixXf A = MatrixXf::Zero(C, samples); /*each sample has C class - C values*/
    MatrixXf Y = MatrixXf::Zero(C, samples); /*each sample has C class, encoded 1,0*/
    
    SoftmaxFC_Layer softmax(input_dims_biased, C, learning_rate, samples);

    /* ==================== read data and label file ========================*/
    {
        json J_in;

        std::ifstream ifs(SOFTMAX_DATA_FILE_NAME);
        if(!ifs)
            throw std::runtime_error("can not open file " + SOFTMAX_DATA_FILE_NAME + " for reading data");
        ifs >> J_in;
        size_t i=0;
        for(auto& data: J_in.at("data")){
            X(0,i) = data["X"];
            X(1,i) = data["Y"];
            i++;
        }
    }

    // std::cout << "X1 is " << X(0,0) << " | " << X(1,0) << " | " << X(2,0) << std::endl;
    // std::cout <<  "X2 is " << X(0,1) << " | " << X(1,1) << " | " << X(2,1) << std::endl;
    // std::cout << "X final is " << X(0,samples-1) << " | " << X(1,samples-1) << " | " << X(2,samples-1) << std::endl;
    // std::cout << "X size is " << X.cols() << std::endl;

    {
        json J_in;

        std::ifstream ifs(SOFTMAX_LABEL_FILE_NAME);
        if(!ifs)
            throw std::runtime_error("can not open file " + SOFTMAX_LABEL_FILE_NAME + " for reading label");
        ifs >> J_in;
        size_t i=0;
        for(auto& data: J_in.at("data")){
            size_t label_value = data["label"];
            Y(label_value,i) = 1; 
            i++;
        }
    }

    for(size_t epoch = 0; epoch < epochs; epoch++){
        A = softmax.forward(X);
        softmax.backward(X, Y);   
    }

    MatrixXf W = softmax.getWeights();
    VectorXf b = softmax.getBias();

     /*prsize_t result weights in json file*/
    {
        std::ofstream ofs("json/softmax_weights.json");
        if(!ofs) 
            throw std::runtime_error("can not open file weights result");
        json J_out;

        J_out["b"] = json::array();
        for(size_t i = 0; i < b.size(); i++)
            J_out["b"].push_back(b(i));

        J_out["weights"] = json::array();
        for(size_t i = 0; i < W.cols(); i++){
            json row = json::array();
            for(size_t j = 0; j < W.rows(); j++){
                row.push_back(W(j,i)); // Eigen col-based -> locality good
            }
            J_out["weights"].push_back(row);
        }

        ofs << std::setw(4) << J_out << std::endl;
    }
}