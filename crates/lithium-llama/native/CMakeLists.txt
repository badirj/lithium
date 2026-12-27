cmake_minimum_required(VERSION 3.18)
project(lithium_native C CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)
set(BUILD_SHARED_LIBS OFF CACHE BOOL "" FORCE)

foreach(opt COMMON TESTS TOOLS EXAMPLES SERVER APP UI)
  set(LLAMA_BUILD_${opt} OFF CACHE BOOL "" FORCE)
endforeach()

add_subdirectory(${LITHIUM_LLAMA_DIR} llama)

add_library(lithium_shim STATIC shim.cpp)
target_include_directories(lithium_shim PRIVATE ${LITHIUM_LLAMA_DIR}/ggml/src ${LITHIUM_LLAMA_DIR}/src)
target_link_libraries(lithium_shim PRIVATE llama)
