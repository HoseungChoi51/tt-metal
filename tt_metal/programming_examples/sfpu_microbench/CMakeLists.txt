cmake_minimum_required(VERSION 3.22...3.30)
project(metal_example_sfpu_microbench)

add_executable(metal_example_sfpu_microbench)
target_sources(metal_example_sfpu_microbench PRIVATE sfpu_microbench.cpp)

if(NOT TARGET TT::Metalium)
    find_package(TT-Metalium REQUIRED)
endif()
target_link_libraries(metal_example_sfpu_microbench PUBLIC TT::Metalium)
