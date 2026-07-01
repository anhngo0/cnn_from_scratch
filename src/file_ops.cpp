#include "../include/file_ops.hpp"

// Read a 4-byte integer from MNIST IDX file format.
// MNIST stores integers in big-endian order, while most CPUs (x86) use little-endian.
// Therefore, read each byte separately and combine them manually:
//
// Example:
// bytes: 00 00 08 03
//
// => (00 << 24) |
//    (00 << 16) |
//    (08 << 8 ) |
//     03
//
// => 2051 (magic number of image file)

int read_mnist_int(std::ifstream& file){
    unsigned char bytes[4];
    file.read((char*)bytes, 4);
    return ((int(bytes[0]) << 24) |
            (int(bytes[1]) << 16) |
            (int(bytes[2]) << 8) |
             int(bytes[3]));            
};

TensorXf ImageOps::load_mnist_images(
    const std::string& path,
    bool padding
){
    std::ifstream file(path, std::ios::binary);
    if(!file.is_open()) 
        throw std::runtime_error(std::string("can not open file ") + path);

    int magic = read_mnist_int(file);
    int num   = read_mnist_int(file);
    int rows  = read_mnist_int(file);
    int cols  = read_mnist_int(file);

    std::cout 
    << magic << "\n"
    << num << "\n"
    << rows << "\n"
    << cols << "\n";

    int h = padding ? 32 : 28;
    int r = padding ? 32 : 28;

    TensorXf imgs_tensor(num, 1, h, r);
    for(int n = 0 ; n < num; n++){
        for(int y = 0; y < rows; y++){
            for(int x = 0; x < cols; x++){
                unsigned char pixel;
                file.read((char*)&pixel, 1);
                float value = pixel / 255.0f;
                if(padding)
                    imgs_tensor(n,0,y+2,x+2) = value;
                else    
                    imgs_tensor(n,0,y,x) = value;
            }
        }
    }
    return imgs_tensor;
}

MatrixXf ImageOps::load_mnist_labels(
    const std::string& path
){
    std::ifstream file(path, std::ios::binary);

    if(!file.is_open()) 
        throw std::runtime_error(std::string("can not open file ") + path);
    int magic = read_mnist_int(file);
    int num   = read_mnist_int(file);
    MatrixXf labels = MatrixXf::Zero(10, num);

    for(int i = 0; i < num; i++){
        unsigned char label;
        file.read((char*)&label, 1);
        labels(label, i) = 1.0;
    }

    return labels;
}