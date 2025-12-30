cmake_minimum_required(VERSION 4.1)
project(untitled1)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

add_executable(untitled1 main.cpp
        "task 1.cpp"
        "task 2.cpp"
        "task 3.cpp"
        "task 4.cpp")

find_package(OpenMP REQUIRED)

if (OpenMP_CXX_FOUND)
    target_link_libraries(assignment1 PUBLIC OpenMP::OpenMP_CXX)
endif()
