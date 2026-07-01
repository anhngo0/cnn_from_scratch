#include "../include/lib_test.hpp"

int test_vector_function(){

    std::cout << "============================\n";
    std::cout << "TEST VECTOR CLASS FUNCTION\n";
    std::cout << "============================\n";
    
    /*======================= initialization  and assigment vector test ==================*/
    VectorXf A(5);
    VectorXf B(5);
    A = {1,2,0,4,5};
    B = {6,7,8,9,10};

    std::cout << "A is : [ ";
    for(size_t i = 0; i < A.size();i++ )
        std::cout << A(i) << (i != A.size() - 1 ? ", " : "");
    std::cout << " ]" << std::endl;

    A(2) = 3;
    std::cout << "new A is : [ ";
    for(size_t i = 0; i < A.size();i++ )
        std::cout << A(i) << (i != A.size() - 1 ? ", " : "");
    std::cout << " ]" << std::endl;

    std::cout << "B is : [ ";
    for(size_t i = 0; i < A.size();i++ )
        std::cout << A(i) << (i != A.size() - 1 ? ", " : "");
    std::cout << " ]" << std::endl;

    /*========================= math operation test ========================*/

    VectorXf C = A + B;                 // addition
    std::cout << "C = A + B is : [ ";
    for(size_t i = 0; i < C.size();i++ )
        std::cout << C(i) << (i != C.size() - 1 ? ", " : "");
    std::cout << " ]" << std::endl;

    VectorXf D = B - A;                 //substraction
    std::cout << "D = B - A is : [ ";
    for(size_t i = 0; i < D.size();i++ )
        std::cout << D(i) << (i != D.size() - 1 ? ", " : "");
    std::cout << " ]" << std::endl;

    float dot_res = A.dot(B);            //multiply a vector with a vector
    std::cout << "result of A * B is " << dot_res << std::endl;

    VectorXf E = A * 5.0f;               // multiply with scalar
    std::cout << "E = A * 5.0f is : [ ";
    for(size_t i = 0; i < E.size();i++ ) 
        std::cout << E(i) << (i != E.size() - 1 ? ", " : "");
    std::cout << " ]" << std::endl;

    VectorXf F = VectorXf::Zero(5);
    std::cout << "F (Zero vector) is : [ ";
    for(size_t i = 0; i < F.size();i++ ) 
        std::cout << F(i) << (i != F.size() - 1 ? ", " : "");
    std::cout << " ]" << std::endl;

    std::cout << " running successfully\n";
    std::cout << "============================\n";
    
    return 0;
}