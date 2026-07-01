#pragma once

#include <vector>
#include <cmath>
#include <random>
#include <algorithm>
#include <string>


#include <iostream>
#include <fstream>
#include <sstream>

#include <nlohmann/json.hpp>

#include <opencv4/opencv2/core.hpp>
#include <Eigen/Dense>
#include <omp.h>

using json = nlohmann::json;

using dtype = float;

dtype normal(dtype mean,dtype stddev);

/*for converting Tensor to matrix type*/
using MatrixMap = Eigen::Map<
    const Eigen::Matrix<float, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>
>;

/*===========================================*/
/*           Mathematical operation          */
/*===========================================*/

template<typename T>
class Vector {
    private:
        size_t size_;
        std::vector<T> data_;
    public:
        Vector (size_t size) : size_(size),data_(size){};
        Vector(){};
        
        T* data();
        const T* data() const;
        
        T& operator()(size_t idx);
        const T& operator()(size_t idx) const;

        Vector operator+(const Vector& avect) const;
        Vector operator-(const Vector& avect) const;
        Vector operator*(T scalar) const;
        Vector operator/(T scalar) const;
        
        Vector& operator=(std::initializer_list<T> values);
        Vector& operator+=(const Vector& avect);
        Vector& operator-=(const Vector& avect);

        size_t size() const {return size_;};
        T dot(const Vector& avect) const;
        void resize(size_t size);
        T norm() const;
        Vector& normalize(); // change value itself (data_)
        Vector normalized() const; // no change in value itself(data_)

        /*static function factory*/
        static Vector Zero(size_t size);

        json to_json() const;
};

template<typename T>
class Matrix {
    private: 
        size_t rows_;
        size_t cols_;
        std::vector<T> data_;
    public:
    /* all these function need to check out dimensions before calculating*/
        Matrix(size_t row, size_t col) : rows_(row), cols_(col), data_(col*row){};
        Matrix(){rows_ = cols_ = 0;};

        T* data(){return data_.data();}
        const T* data() const {return data_.data();}

        size_t size() const{return data_.size();}

        /*Overloading Operators*/
        T& operator()(size_t r, size_t c);
        const T& operator()(size_t r, size_t c) const;

        Matrix operator+(const Matrix& mat) const; /*because C = A + B, no changes in A and B so using const*/
        Matrix operator-(const Matrix& mat) const;
        Matrix operator*(const Matrix& mat) const;
        Vector<T> operator*(const Vector<T>& vect) const;

        Matrix operator*(T scalar) const; // multiply with scalar
        Matrix operator/(T scalar) const;
        Matrix& operator/=(T scalar);

        Matrix& operator=(std::initializer_list<T> values);
        Matrix& operator+=(const Matrix& mat);// change values itself so remove const
        Matrix& operator-=(const Matrix& mat);

        Matrix hadamard(const Matrix& mat) const;
        
        /*functions for row and col*/
        size_t rows() const {return rows_;} /*return number of rows*/
        size_t cols() const {return cols_;} /*return number of columns*/

        Vector<T> row(size_t row_th) const; /*return a row of this matrix*/
        Vector<T> col(size_t col_th) const; /*return a col of this matrix*/

        void set_row(size_t row_th, const Vector<T>& vect);
        void set_col(size_t col_th, const Vector<T>& vect);

        /*function for transpose and reverse*/
        Matrix transpose() const;
        Matrix reverse() const;

        Matrix copyMatrix(size_t rows, size_t cols, size_t row_th, size_t col_th) const;
        void resize(size_t rows, size_t cols);

        /*static function factory*/
        static Matrix Zero(size_t rows, size_t cols) ;
        static Matrix Identity(size_t rows, size_t cols) ;
        static Matrix He_Initialization(size_t rows, size_t cols);

        /*for debugging*/
        void print() const;
        json to_json() const;
};

/* free function to complement operator**/
Matrix<dtype> operator*(
    dtype scalar,
    const Matrix<dtype>& A);

Vector<dtype> operator*(
    Vector<dtype> vect,
    const Matrix<dtype>& A);


/*========================================================*/
template<typename T>
class Tensor {
    private:
        size_t batch_;
        size_t depth_;
        size_t height_;
        size_t width_;
        std::vector<T> data_; /*row-based / contegious memory */
    public:
    Tensor(size_t b, size_t d, size_t h, size_t w):
    batch_(b), depth_(d), height_(h), width_(w), data_(b*d*h*w) {};
    Tensor(){batch_ = depth_ = height_ = width_ = 0;};

    ~Tensor() = default;

    size_t get_height() const{return height_;}
    size_t get_width() const{return width_;}
    size_t get_batch() const{return batch_;}
    size_t get_depth() const {return depth_;}
    size_t size() const{ return data_.size();}

    T* data(){return data_.data();}; /*return the pointer points to the first element of data*/
    const T* data() const {return data_.data();};

    T& operator()(size_t batch, size_t depth, size_t height, size_t width);
    const T& operator() (size_t batch, size_t depth, size_t height, size_t width) const; /**/
    Tensor operator*(T scalar) const;
    Tensor operator/(T scalar) const;
    Tensor& operator/=(T scalar);
    Tensor& operator-=(const Tensor& subtr);
    // Matrix<T> operator()(size_t batch, size_t depth) const; /*get kernel / channel*/

    Tensor flip_kernel_transpose() const; /*cnn backprop*/
    Tensor copyBatchTensor(size_t batch_size, size_t start_b) const;

    void print(size_t batch) const;

    static Tensor Zero(size_t b, size_t d, size_t h, size_t w);
    static Tensor Ones(size_t b, size_t d, size_t h, size_t w);
    static Tensor He_Initialization(size_t b, size_t d, size_t h, size_t w, size_t fan_in); /*fan_in : input connections of a sample = h * w * d*/
        
};

Tensor<dtype> operator*(dtype scalar, const Tensor<dtype>& tensor);

/*========================================================*/
using VectorXf = Vector<float>;
using MatrixXf = Matrix<float>;
using TensorXf = Tensor<float>;

/*========================================================*/
void print_matrix_on_console(const MatrixXf& mat);