#include "../include/lib.hpp"

void print_matrix_on_console(const MatrixXf& mat){
    std::cout << "[ \n";
    for(size_t r = 0; r < mat.rows(); r++){
        for(size_t c = 0; c < mat.cols(); c++)
            std::cout << mat(r,c) << ", ";
        std::cout << "\n";
    }
    std::cout << " ]\n";
}

dtype normal(dtype mean,dtype stddev){
    static thread_local std::mt19937 gen(std::random_device{}()); 
    std::normal_distribution<dtype> dist(mean, stddev);
    return dist(gen);
}

/*==================================================*/
/* === class VectorXf ===*/
/*==================================================*/

template<typename T>Vector<T> Vector<T>::Zero(size_t size){
    Vector<T> zero_v(size);
    std::fill(zero_v.data_.begin(), zero_v.data_.end(), 0.0f);
    return zero_v;
}

template<typename T> T& Vector<T>::operator()(size_t idx){
    if(idx >= size_){
        std::ostringstream oss;
        oss << "[VectorXf::operator() ]"
            << "Vector Access Error! "
            << "There is no value at index " << idx << ", vector's size is " << size_;
        throw std::runtime_error(oss.str());
    }
    return data_[idx];
}

template<typename T>const T& Vector<T>::operator()(size_t idx) const{
      if(idx >= size_){
        std::ostringstream oss;
        oss << "[VectorXf::operator() ]"
            << "Vector Access Error! "
            << "There is no value at index " << idx << ", vector's size is " << size_;
        throw std::runtime_error(oss.str());
    }
    return data_[idx];
}

template<typename T>Vector<T> Vector<T>::operator+(const Vector<T>& avect) const{

    if(this->size_ != avect.size()){
        std::ostringstream oss;
        oss << "[Vector<T>::operator+ ] "
            << "Dismension Mismatched: "
            << "Expected " << this->size_ << " but dim is " << avect.size();
        throw std::runtime_error(oss.str());
    }

    Vector<T> new_vect(size_);
    for(size_t i = 0; i < size_; i++){
        new_vect.data_[i] = this->data_[i] + avect.data_[i];
    }

    return new_vect;
}

template<typename T>Vector<T> Vector<T>::operator-(const Vector<T>& avect) const{
    
    if(this->size_ != avect.size()){
        std::ostringstream oss;
        oss << "[Vector<T>::operator- ] "
            << "Dismension Mismatched: "
            << "Expected " << this->size_ << " but dim is " << avect.size();
        throw std::runtime_error(oss.str());
    }

    Vector<T> new_vect(size_);
    for(size_t i = 0; i < size_; i++)
        new_vect.data_[i] = this->data_[i] - avect.data_[i];
    return new_vect;
}

template<typename T> Vector<T> Vector<T>::operator*(T scalar) const{
    Vector<T> new_vect(size_);
    for(size_t i = 0; i < size_; i++)
        new_vect.data_[i] = this->data_[i] * scalar;
    return new_vect;
}

template<typename T> Vector<T> Vector<T>::operator/(T scalar) const{
    Vector<T> new_vect(size_);
    for(size_t i = 0; i < size_; i++)
        new_vect.data_[i] = this->data_[i] / scalar;
    return new_vect;
}

template<typename T>Vector<T>& Vector<T>::operator=(std::initializer_list<T>values){
    if(this->size_ != values.size()){
        std::ostringstream oss;
        oss << "[Vector<T>::operator= ]"
            << "Dismension Mismatched: "
            << "Expected " << this->size_ << " but dim is " << values.size();
        throw std::runtime_error(oss.str());
    }

    std::copy(
        values.begin(),
        values.end(),
        data_.begin()
    );

    return *this;
}

template<typename T> Vector<T>& Vector<T>::operator+=(const Vector<T>& avect) {
    for(size_t i = 0; i < size_; i++)
        this->data_[i] += avect.data_[i]; 
    return *this;
}

template<typename T> Vector<T>& Vector<T>::operator-=(const Vector<T>& avect){
    for(size_t i = 0; i < size_; i++)
        this->data_[i] -= avect.data_[i];
    return *this;
}


template<typename T> T Vector<T>::dot(const Vector<T>& avect) const{

    if(avect.size() != this->size_){
        std::ostringstream oss;
        oss << "[Vector<T>::dot] "
            << "Dimension Mismatched: "
            << this->size() << " x " << avect.size(); 
        throw std::runtime_error(oss.str());
    }

    T res = 0.0f;

    for(size_t i = 0; i < size_; i++){
        res += this->data_[i] * avect.data_[i];
    }
    return res;
}

template<typename T> void Vector<T>::resize(size_t size){
    size_ = size;
    data_.resize(size);
}

template<typename T> T Vector<T>::norm() const{
    T res = 0.0f;
    for(size_t i = 0; i < size_; i++){
        res += data_[i] * data_[i];
    }
    res = static_cast<T> (std::sqrt(res));
    return res;
}

template<typename T> Vector<T>& Vector<T>::normalize(){
    T norm = this->norm();
    for(size_t i = 0; i < size_; i++)
        this->data_[i] /= norm;
    return *this;
}

template<typename T> Vector<T> Vector<T>::normalized() const{
    Vector<T> new_vect(size_);
    T norm = this->norm();
    for(size_t i = 0; i < size_; i++)
        new_vect.data_[i] = this->data_[i] / norm;
    return new_vect;
}

template<typename T> json Vector<T>::to_json() const
{
    json j = json::array();
    for(size_t i=0;i<size_;i++)
        j.push_back(data_[i]);
    return j;
}
/*==================================================*/
/* === class Matrix<T> ===*/
/*==================================================*/

template<typename T> T& Matrix<T>::operator()(size_t r, size_t c){
    if(r > rows_ || c > cols_){
        std::ostringstream oss;
        oss << "[ Matrix<T>::operator() ] "
            << "Matrix access error! " << "No value at ( " << r << ", " << c <<" )";
        throw std::runtime_error(oss.str());
    }

    return data_[c * rows_ + r];
}

template<typename T> const T& Matrix<T>::operator()(size_t r, size_t c) const{
     if(r > rows_ || c > cols_){
        std::ostringstream oss;
        oss << "[ Matrix<T>::operator() ] "
            << "Matrix access error! " << "No value at ( " << r << ", " << c <<" )";
        throw std::runtime_error(oss.str());
    }

    return data_[rows_ * c + r];
}

template<typename T> Matrix<T>& Matrix<T>::operator=(std::initializer_list<T> values){
    if(values.size() != rows_ * cols_){
        std::ostringstream oss;
        oss << "[ Matrix<T>::operator= ] "
            << "Dimension Mismatched! " 
            << "Expected size(" << rows_ * cols_ << " )"
            << "but input size is (" << values.size();
        throw std::runtime_error(oss.str());
    }

    std::vector<T> data_temp;
    data_temp.resize(rows_ * cols_);
    std::copy(values.begin(), values.end(), data_temp.begin());
    
    size_t i = 0;
    for(size_t c = 0; c < cols_; c++){
        for(size_t r = 0; r < rows_; r++){
            data_[i++] = data_temp[r * cols_ + c];
        }
    }

    return *this;
}

template<typename T> Matrix<T> Matrix<T>::operator+(const Matrix<T>& mat) const{
    if(this->rows_ != mat.rows_ || this->cols_ != mat.cols_){
        std::ostringstream oss;
        oss << "[Matrix<T>::operator+ ] "
            << "Dismension Mismatched: "
            << "Expected (" << this->rows_ << " x " << this->cols_ << ") " 
            << " but dim is (" << mat.rows_ << " x " << mat.cols_ << ") ";
        throw std::runtime_error(oss.str());
    }

    Matrix<T> res(rows_,cols_);
    for(size_t i = 0; i < rows_ * cols_; i++)
        res.data_[i] = data_[i] + mat.data_[i];
    return res;
}

template<typename T> Matrix<T> Matrix<T>::operator-(const Matrix<T>& mat) const{
    if(this->rows_ != mat.rows_ || this->cols_ != mat.cols_){
        std::ostringstream oss;
        oss << "[Matrix<T>::operator- ] "
            << "Dismension Mismatched: "
            << "Expected (" << this->rows_ << " x " << this->cols_ << ") " 
            << " but dim is (" << mat.rows_ << " x " << mat.cols_ << ") ";
        throw std::runtime_error(oss.str());
    }

    Matrix<T> res(rows_,cols_);
    for(size_t i = 0; i < rows_ * cols_; i++)
        res.data_[i] = data_[i] - mat.data_[i];
    return res;
}

template<typename T> Matrix<T> Matrix<T>::operator*(const Matrix<T>& mat) const{
    if(this->cols_ != mat.rows_){
        std::ostringstream oss;
        oss << "[Matrix<T>::operator* matrix] "
            << "Dismension Mismatched: "
            << "rhs (" << this->rows_ << " x " << this->cols_ << ") " 
            << " but lhs is (" << mat.rows_ << " x " << mat.cols_ << ") ";
        throw std::runtime_error(oss.str());
    }

    Matrix<T> res = Matrix<T>::Zero(rows_, mat.cols_);
    /* A * B: start from row 1 of A and col 1 of B, then next to col 2 of B. 
    After looping over all the columns of B, come to the next row of A*/
    for(size_t r = 0; r < rows_; r++){
        for(size_t c = 0; c < mat.cols_; c++){
            T temp = 0.0f;
            for(size_t i = 0; i < cols_; i++){
                 temp += data_[i * rows_ + r] * mat.data_[c * mat.rows_ + i]; 
            }
            res.data_[c* rows_ + r] = temp;
        }
    }

    /*V2 - worse in running time*/
    // for(size_t c=0;c<mat.cols_;c++)
    // {
    //     for(size_t i=0;i<cols_;i++)
    //     {
    //         T b = mat.data_[c*mat.rows_+i];
    //         for(size_t r=0;r<rows_;r++)
    //         {
    //             res.data_[c*rows_+r]
    //                 += data_[i*rows_+r] * b;
    //         }
    //     }
    // }
    return res;
}

template<typename T> Matrix<T> Matrix<T>::operator*(T scalar) const{
    Matrix<T> res(rows_,cols_);
    for(size_t i = 0; i < rows_ * cols_; i++){
        res.data_[i] = data_[i] * scalar;
    }
    return res;
}

template<typename T> Matrix<T> Matrix<T>::operator/(T scalar) const{
    Matrix<T> res(rows_,cols_);
    for(size_t i = 0; i < rows_ * cols_; i++){
        res.data_[i] = data_[i] / scalar;
    }
    return res;
}

template<typename T> Matrix<T>& Matrix<T>::operator/=(T scalar) {
    for(size_t i = 0; i < rows_ * cols_; i++){
        data_[i] /= scalar;
    }
    return *this;
}

template<typename T> Vector<T> Matrix<T>::operator* (const Vector<T>& avect) const {
    if(this->cols_ != avect.size()){
        std::ostringstream oss;
        oss << "[Matrix<T>::operator* vector ] "
            << "Dismension Mismatched: "
            << "Expected (" << this->cols_ << ") " 
            << " but dim is (" << avect.size() << ") ";
        throw std::runtime_error(oss.str());
    }
    Vector<T> res(rows_);

    for(size_t r = 0; r < rows_; r++){
        T temp = 0.0f;
        for(size_t i = 0; i < cols_; i++){
            temp += data_[i * rows_ + r] * avect(i);                                                                                                                                                                                                                                                                                                                                                                                                            
        }
        
        res(r) = temp;
    }
    return res;
}

template<typename T> Matrix<T>& Matrix<T>::operator+=(const Matrix<T>& mat){
    if(this->rows_ != mat.rows_ || this->cols_ != mat.cols_){
        std::ostringstream oss;
        oss << "[Matrix<T>::operator+= ] "
            << "Dismension Mismatched: "
            << "Expected (" << this->rows_ << " x " << this->cols_ << ") " 
            << " but dim is (" << mat.rows_ << " x " << mat.cols_ << ") ";
        throw std::runtime_error(oss.str());
    }

    for(size_t i = 0; i < rows_ * cols_; i++)
        data_[i] = data_[i] + mat.data_[i];
    return *this;
}

template<typename T> Matrix<T>& Matrix<T>::operator-=(const Matrix<T>& mat){
    if(this->rows_ != mat.rows_ || this->cols_ != mat.cols_){
        std::ostringstream oss;
        oss << "[Matrix<T>::operator-= ] "
            << "Dismension Mismatched: "
            << "Expected (" << this->rows_ << " x " << this->cols_ << ") " 
            << " but dim is (" << mat.rows_ << " x " << mat.cols_ << ") ";
        throw std::runtime_error(oss.str());
    }

    for(size_t i = 0; i < rows_ * cols_; i++)
        data_[i] = data_[i] - mat.data_[i];
    return *this;
}

template<typename T> Matrix<T> Matrix<T>::hadamard(const Matrix<T>& mat) const{
     if(this->rows_ != mat.rows_ || this->cols_ != mat.cols_){
        std::ostringstream oss;
        oss << "[Matrix<T>::operator* ] "
            << "Dismension Mismatched: "
            << "Expected (" << this->rows_ << " x " << this->cols_ << ") " 
            << " but dim is (" << mat.rows_ << " x " << mat.cols_ << ") ";
        throw std::runtime_error(oss.str());
    }
    Matrix<T> res(rows_, cols_);
    for(size_t i = 0; i < rows_ * cols_; i++){
        res.data_[i] = data_[i] * mat.data_[i];
    }
    return res;

}

/*return the r_th row of the matrix*/
template<typename T> Vector<T> Matrix<T>::row(size_t r) const{
    Vector<T> res(cols_);
    for(size_t i  = 0; i < cols_; i++){
        res(i) = data_[i * rows_ + r];
    }
    return res;
}

template<typename T> Vector<T> Matrix<T>::col(size_t c) const{
    Vector<T> res(rows_);
    for(size_t i = 0; i < rows_; i++){
        res(i) = data_[c * rows_ + i];
    }
    return res;
}

template<typename T> void Matrix<T>::set_row(size_t r, const Vector<T>& vect){
    if(this->cols_ != vect.size() ){
        std::ostringstream oss;
        oss << "[Matrix<T>::set_row ] "
            << "Dismension Mismatched: "
            << "Expected (" << this->cols_ << ") " 
            << " but dim is (" << vect.size() << ") ";
        throw std::runtime_error(oss.str());
    }

    for(size_t c = 0; c < cols(); c++){
        data_[c * rows_ + r] = vect(c);
    }
}

template<typename T> void Matrix<T>::set_col(size_t c, const Vector<T>& vect){
    if(this->rows_ != vect.size() ){
        std::ostringstream oss;
        oss << "[Matrix<T>::set_col ] "
            << "Dismension Mismatched: "
            << "Expected (" << this->rows_ << ") " 
            << " but dim is (" << vect.size() << ") ";
        throw std::runtime_error(oss.str());
    }

    for(size_t r = 0; r < rows(); r++){
        data_[c * rows_ + r] = vect(r);
    }
}

template<typename T> Matrix<T> Matrix<T>::transpose() const{
    Matrix<T> res(cols_, rows_);
    for(size_t c = 0; c < cols_; c++){
        for(size_t r = 0; r < rows_; r++){
            res.data_[r * cols_ + c] = data_[c * rows_ + r];
        }
    }
    return res;
}

template<typename T> Matrix<T> Matrix<T>::copyMatrix(
    size_t rows, 
    size_t cols, 
    size_t start_row, 
    size_t start_col) const
{
    Matrix<T> res(rows, cols);
    for(size_t c = 0; c< cols; c++){
        for(size_t r = 0; r < rows; r++){
            size_t data_idx = (start_col + c) * rows_ +  (start_row + r);  
            size_t res_idx = c * rows + r;
            res.data_[res_idx] = data_[data_idx];
        }
    }
    return res;
}

template<typename T> void Matrix<T>::resize(size_t r, size_t c){
    rows_ = r;
    cols_ = c;
    data_.resize(r * c);
}

template<typename T> Matrix<T> Matrix<T>::Zero(size_t r, size_t c){
    Matrix<T> new_mat(r,c);
    for(size_t i = 0; i < r * c; i++)
        new_mat.data_[i] = 0.0f;
    return new_mat;
}

template<typename T> Matrix<T> Matrix<T>::Identity(size_t r, size_t c){
    Matrix<T> new_mat(r,c);
    for(size_t i = 0; i < r; i++){
        new_mat(i,i) = 1.0f;
    }
    return new_mat;
}

template<typename T> Matrix<T> Matrix<T>::He_Initialization(size_t r, size_t c){
    Matrix<T> new_matrix(r,c);
    dtype stddev = sqrt(2.0f/static_cast<float>(r *c));
    for(size_t i = 0; i < r*c; i++){
        new_matrix.data()[i] = normal(0,stddev);
    }

    return new_matrix;
}

template<typename T> void Matrix<T>::print() const{
    std::cout << "[ \n";
    for(size_t r = 0; r < rows_; r++){
        for(size_t c = 0; c < cols_; c++)
            std::cout << (*this)(r,c) << ", ";
        std::cout << "\n";
    }
    std::cout << " ]\n";
}

/* free function to complement operator**/
Matrix<dtype> operator*(dtype scalar, const Matrix<dtype>& A)
{
    return A * scalar;
};

Vector<dtype> operator*( Vector<dtype> vect, const Matrix<dtype>& A)
{
    return A * vect;
};

template<typename T>json Matrix<T>::to_json() const
{
    json j = json::array();
    for(size_t r=0;r<rows_;r++)
    {
        json row = json::array();
        for(size_t c=0;c<cols_;c++)
            row.push_back((*this)(r,c));
        j.push_back(row);
    }
    return j;
}

/*==================================================*/
/* === class Tensor<T> ===*/
/*==================================================*/

template<typename T> T& Tensor<T>::operator()
(size_t b, size_t d, size_t h, size_t w) {
    return data_[((b*depth_ + d)*height_ + h)*width_ + w];
}

template<typename T> const T& Tensor<T>::operator() 
(size_t b, size_t d, size_t h, size_t w) const {

     if(h > height_ || w > width_){
        std::ostringstream oss;
        oss << "[ Tensor<T>::operator() ] "
            << "Tensor access error! " << "No value at ( height " << h << " or width " << w <<" )";
        throw std::runtime_error(oss.str());
    }

     if(b > batch_ || d > depth_){
        std::ostringstream oss;
        oss << "[ Tensor<T>::operator() ] "
            << "Tensor access error! " << "No value at ( channel" << d << " or batch " << b <<" )";
        throw std::runtime_error(oss.str());
    }

    return data_[((b*depth_ + d)*height_ + h)*width_ + w];
}

template<typename T> Tensor<T> Tensor<T>::operator*(T scalar) const{
    Tensor<T> res(batch_, depth_, height_, width_);
    
    for(size_t i = 0; i < data_.size(); i++)
        res.data_[i] = data_[i] * scalar;
    return res;
}

template<typename T> Tensor<T> Tensor<T>::operator/(T scalar) const{
    Tensor<T> res(batch_, depth_, height_, width_);

    for(size_t i = 0; i < data_.size(); i++)
        res.data_[i] = data_[i] / scalar;
    return res;
}

template<typename T> Tensor<T>& Tensor<T>::operator/=(T scalar){
    for(size_t i = 0; i < data_.size(); i++)
        data_[i] /= scalar;
    return *this;
}

template<typename T> Tensor<T>& Tensor<T>::operator-=(const Tensor<T>& subtr){
    for(size_t i = 0; i < data_.size(); i++)
        data_[i] -= subtr.data_[i];
    return *this;
}

template<typename T> Tensor<T> Tensor<T>::copyBatchTensor(size_t batch_size, size_t start_b) const{
    Tensor<T> batch_tensor(batch_size, depth_, height_, width_);
    const size_t batch_tensor_total = depth_ * height_ * width_;
    const size_t copy_tensor_size = sizeof(T) * batch_tensor_total * batch_size;

    if(start_b + batch_size > batch_)
        throw std::runtime_error("Batch out of range in copy BatchTensor()");
    memcpy(
        batch_tensor.data(),
        data_.data() + start_b * batch_tensor_total,
        copy_tensor_size
    );
    return batch_tensor;
}

template<typename T> Tensor<T> Tensor<T>::flip_kernel_transpose() const
{
    Tensor<T> cache(depth_, batch_, height_, width_);

    #pragma omp parallel for collapse(4)
    for(size_t out=0; out<batch_; out++){
        for(size_t in=0; in<depth_; in++){
            for(size_t h=0;h<height_;h++){
                for(size_t w=0;w<width_;w++){
                    size_t cache_idx = ((in * batch_ + out) * height_ + h) * width_ + w;
                    size_t idx = ((out * depth_ + in) * height_ + height_-1-h) * width_ + width_-1-w;
                    // cache.data_[cache_idx] = (*this)(out,in,height_-1-h,width_-1-w);
                    cache.data_[cache_idx] = data_[idx];
                }
            }
        }
    }

    return cache;
}

template<typename T> void Tensor<T>::print(size_t b) const{
    for(size_t d = 0; d < depth_; d++){
        std::cout << "{ \n";
        for(size_t h = 0; h < height_; h++){
            for(size_t w = 0; w < width_; w++){
                std::cout << "  " <<  data_[((b*depth_ + d)*height_ + h)*width_ + w];
            }
            std::cout << "\n";
        }
        std::cout << "}, ";
    }
}

template<typename T> Tensor<T> Tensor<T>::Zero(size_t b, size_t d, size_t h, size_t w){
    Tensor<T> new_tensor(b,d,h,w);
    for(size_t i = 0; i < b*d*h*w; i++)
        new_tensor.data_[i] = 0.0f;
    return new_tensor;
}

template<typename T> Tensor<T> Tensor<T>::Ones(size_t b, size_t d, size_t h, size_t w){
    Tensor<T> new_tensor(b,d,h,w);
    for(size_t i = 0; i < b*d*h*w; i++)
        new_tensor.data_[i] = 1.0f;
    return new_tensor;
}

template<typename T> Tensor<T> Tensor<T>::He_Initialization(size_t b, size_t d, size_t h, size_t w, size_t fan_in){
    Tensor<T> new_tensor(b,d,h,w);
    dtype stddev = sqrt(2.0f/static_cast<float>(fan_in));
    size_t total_idx = b*d*h*w;
    for(size_t i = 0; i < total_idx; i++){
        new_tensor.data_[i] = normal(0,stddev);
    }

    return new_tensor;
}

Tensor<dtype> operator*(dtype scalar, const Tensor<dtype>& tensor){
    return tensor * scalar;
}

/*===========================================*/
/*these lines tell compiler to generate code for Vector<class>
Without these following lines, compiling will fail*/
template class Vector<float>;
template class Matrix<float>;
template class Tensor<float>;