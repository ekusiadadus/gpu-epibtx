cmake_minimum_required(VERSION 3.20)
project(gpu_epibtx LANGUAGES CUDA)

add_library(epibtx_cuda SHARED native/epibtx.cu)
set_target_properties(epibtx_cuda PROPERTIES CUDA_STANDARD 17 CUDA_STANDARD_REQUIRED ON)
target_compile_options(epibtx_cuda PRIVATE --fmad=false)
