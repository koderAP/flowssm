cmake_minimum_required(VERSION 3.20)
project(flowssm_cpp LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

add_executable(build_shards
    src/build_shards.cpp
)

target_include_directories(build_shards PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/include
)

target_compile_options(build_shards PRIVATE
    -O3
    -Wall
    -Wextra
    -Wpedantic
)
