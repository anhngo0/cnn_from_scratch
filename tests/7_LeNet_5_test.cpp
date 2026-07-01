/*Instead of implementing LeNet in original paper, 
I replace 2 last FC's activation function with ReLU and softmax respectively*/

/* dataset : MNIST*/

#include "../include/lib_test.hpp"

const std::string train_image_path = "/home/ngonhatanh/dataset/MNIST/train-images.idx3-ubyte";
const std::string train_label_path = "/home/ngonhatanh/dataset/MNIST/train-labels.idx1-ubyte";

const std::string test_image_path = "/home/ngonhatanh/dataset/MNIST/t10k-images.idx3-ubyte";
const std::string test_label_path = "/home/ngonhatanh/dataset/MNIST/t10k-labels.idx1-ubyte";

void LeNet_5_test::train(){
    TensorXf imgs_tensor = ImageOps::load_mnist_images(train_image_path, true);
    MatrixXf labels = ImageOps::load_mnist_labels(train_label_path);

    std::cout << "training image tensor dimension is (N x C x H x W) : (" 
                << imgs_tensor.get_batch() << ", "
                << imgs_tensor.get_depth() << ", "
                << imgs_tensor.get_height() << ", "
                << imgs_tensor.get_width() << ")\n";

    /*ConvNet here*/
    net.train(imgs_tensor, labels);
    
}

void LeNet_5_test::test(){
    TensorXf imgs_tensor = ImageOps::load_mnist_images(test_image_path, true);
    MatrixXf labels = ImageOps::load_mnist_labels(test_label_path);

    std::cout << "testing image tensor dimension is (N x C x H x W) : (" 
                << imgs_tensor.get_batch() << ", "
                << imgs_tensor.get_depth() << ", "
                << imgs_tensor.get_height() << ", "
                << imgs_tensor.get_width() << ")\n";
    
    /*conv net here*/
    net.test(imgs_tensor, labels);
    /*evaluation here*/
}

