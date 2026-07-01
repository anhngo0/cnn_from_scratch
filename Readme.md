# Neural Network Library (C++)

## 1. Description

This project is implemented in C++ from scratch, providing fundamental components for building and training simple machine learning models without using high-level deep learning frameworks.

The library includes:

- Basic linear algebra structures (`MatrixXf`, `VectorXf`, `TensorXf`).
- Neural network components including activation functions, fully connected layers, and softmax regression.
- CNN framework with customizable layers and network architectures.
- Image processing utilities and convolution operations.
- LeNet-5 implementation for handwritten digit classification (MNIST dataset).

OpenMP is used to parallelize convolution operations. The implemented LeNet-5 model achieves **93.48% accuracy on MNIST** with a training time of approximately **8 minutes**.

---

## 2. Project Structure

### 2.1 `include/`

Contains header files defining core data structures, neural network modules, and utility functions.

#### **lib.h**

Defines fundamental data structures:

- `MatrixXf`
- `VectorXf`
- `TensorXf`

and provides basic linear algebra operations used in machine learning tasks.


#### **neuron_net.h**

Defines basic neural network components:

- Activation functions.
- Fully connected layers.
- Softmax layer.
- Forward and backward propagation.


#### **lib_test.h**

Contains declarations for test functions used to validate library components.


#### **mapping.hpp**

Provides data transformation utilities for neural network operations.

Includes:

- Tensor/Matrix mapping.
- Data rearrangement.
- `im2col()` transformation for convolution optimization.


#### **file_ops**

Provides file and image processing utilities, including image loading and preprocessing.


#### **cnn/**

Contains modules for building convolutional neural networks.

##### `cnn/layers/`

Implementation of CNN layers:

- Convolution layer.
- Pooling layers.
- Activation layers.
- Fully connected layers.

Each layer supports forward propagation, backward propagation, and parameter updates.

##### `cnn/net/`

Defines CNN architectures and training pipelines.

Currently implemented:

- LeNet-5 network.


### 2.2 `src/`

Contains implementations of classes and functions declared in the `include/` directory.

### 2.3 `tests/`

Contains test programs for validating library functionality.

Examples include:

* Matrix and vector operations
* Softmax regression
* Feed-forward neural networks
* Tensor Operations
* Filter an Image with different kernel (blurring, vertical kernel)
* Training & testing LeNet5 with MNIST dataset installed from kaggle

### 2.4 `python/`

Contains Python scripts used for visualization.

These scripts can be used to:

* Plot datasets
* Visualize decision boundaries
* Display classification results

### 2.5 `json/`

Stores exported datasets, model parameters, and experimental results generated during training and testing.

---

## 3. Build and Run

### 3.1 Run Tests

```bash
make test
make run-test
```

### 3.2 Build and Run Main Program

```bash
make
make run
```

### 3.3 Clean Build Files

```bash
make clean
```

---

## 4. Performance Profiling

### 4.1 Execution Statistics

```bash
perf stat ./test
```

Displays:

* Execution time
* CPU utilization
* Instruction count

### 4.2 Function-Level Profiling

```bash
perf record -g ./test
perf report
```

Shows:

* Function execution time
* Performance bottlenecks

---
### Note: LeNet-5 Performance Optimization

The initial implementation of LeNet-5 achieved an accuracy of **93.48% on MNIST**, but the training process required approximately **1 hour and 30 minutes**.

Several optimizations were applied to improve execution performance:

1. **Direct memory indexing**
   - Replaced frequent calls to `operator()` with direct index calculation to reduce function call overhead during intensive tensor operations.

2. **Compiler optimization**
   - Increased the optimization level to allow more aggressive compiler optimizations.

3. **Memory copy optimization**
   - Replaced manual loops with `memcpy()` for contiguous memory copy operations to improve data transfer efficiency.

4. **OpenMP parallelization**
   - Parallelized convolution operations using OpenMP to accelerate the most computationally expensive part of CNN training.

After optimization, the training time was reduced from approximately **1 hour 30 minutes to around 8 minutes**, while maintaining the same accuracy of **93.48% on MNIST**.
