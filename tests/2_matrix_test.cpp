/* This file includes tests of functions in matrix class defined in lib.h*/

#include "../include/lib_test.hpp"

void test_matrix_funtion(){
    /*test initialization matrix: normal matrix, zero and identity respectively*/
    MatrixXf A(3,4);
    A = {
        1, 2, 3, 4,
        5, 6, 7, 8,
        9, 10, 11, 12 
    };

    MatrixXf B = MatrixXf::Zero(3,4);
    MatrixXf C = MatrixXf::Identity(4,4);

    MatrixXf D(3,4);
    D = {
        0, 1, 2, 3,
        1, 2, 3, 4,
        2, 3, 4, 5 
    };

    std::cout << "normal matrix A is :\n";
    A.print();

    std::cout << "normal matrix D is :\n";
    D.print();

    std::cout << "zero B is :\n";
    B.print();

    std::cout << "identity matrix C is :\n";
    C.print();

    /*test mathematical operation*/
    MatrixXf M1 = A + D;
    MatrixXf M2 = A - D;
    MatrixXf M3 = A * 2;
    MatrixXf M4 = A * C;
    // MatrixXf M5 = A.hadamard(C);
    MatrixXf M6 = A.transpose();

    VectorXf vect(4);
    vect = {1, 1, 1, 1};
    VectorXf res_vect = A * vect;

    std::cout << "matrix M1 = A + D is :\n";
    M1.print();

    std::cout << "matrix M2 = A - D is :\n";
    M2.print();

    std::cout << "matrix M3 = A * 2 is :\n";
    M3.print();

    std::cout << "matrix M4 = A * C is :\n";
    M4.print();

    std::cout << "vector res_vect = A * vect (1,1,1,1) is :\n [ ";
    for(size_t i = 0; i < A.rows(); i++){
        std::cout << res_vect(i) << ", ";
    }
    std::cout << "]\n";

    std::cout << "matrix M6 = A.transpose() is :\n";
    M6.print();

    /*test access / change row/col*/
    VectorXf V1 = A.col(1);
    std::cout << "V1 = col(1) of A is : ";
    for(size_t i  = 0; i < V1.size(); i++){
        std::cout << V1(i) << ", ";
    }
    std::cout << "\n";

    B.set_row(2,vect);
    std::cout << "matrix B after set row 2 all values 1 is :\n";
    B.print();

    /*resize*/
    C.resize(4,5);
    std::cout << "matrix C after resize (4x5) is :\n";
    C.print();

}
