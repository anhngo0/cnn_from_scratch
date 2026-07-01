# Neural Network Library (C++)

## 1. Description

This project implements a simple neural network library in C++ for learning and experimenting with machine learning fundamentals.

---

## 2. Project Structure

### 2.1 `include/`

Contains header files with class and function declarations.

* **lib.h**

  * Defines fundamental data structures such as `MatrixXf`, `VectorXf` and `TensorXf`.
  * Provides basic linear algebra operations used in machine learning tasks.

* **neuron_net.h**

  * Defines neural network components
  * Includes activation functions, fully connected layers, and softmax layers (for Matrix type)

* **lib_test.h**

  * Declares test functions used by the test programs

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
* Analyze neural network training behavior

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
* Cache statistics
* Other performance metrics

### 4.2 Function-Level Profiling

```bash
perf record -g ./test
perf report
```

Shows:

* Function execution time
* Performance bottlenecks

---
