cmake_minimum_required(VERSION 3.27)
project(chess_engine)

set(CMAKE_OSX_ARCHITECTURES "arm64")
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_FLAGS_RELEASE "-O3 -march=native")
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

find_package(Threads REQUIRED)

# The default network is compiled into the engine (see nnue.hpp). Override at build time with
#   cmake -DEVALFILE=/abs/path/to/net.bin ...
# or at runtime with `--nnue <path>` / `setoption name NNUEPath value <path>`.
set(EVALFILE "${CMAKE_SOURCE_DIR}/nnue/quantised.bin" CACHE FILEPATH "Network embedded in chess_magic")
if(NOT EXISTS "${EVALFILE}")
  message(FATAL_ERROR "EVALFILE does not exist: ${EVALFILE}")
endif()

# The target keeps its historical name: scripts/ and the GCP runners build `chess_magic`.
add_executable(chess_magic main.cpp)
target_link_libraries(chess_magic PRIVATE Threads::Threads)
target_compile_definitions(chess_magic PRIVATE EVALFILE="${EVALFILE}")
# main.cpp only names the file inside an asm string, so tell the build system about the real dependency.
set_source_files_properties(main.cpp PROPERTIES OBJECT_DEPENDS "${EVALFILE}")

# Test targets that need no network of their own skip the 31 MB embed.
add_executable(test_nnue test/test_nnue.cpp)
target_compile_definitions(test_nnue PRIVATE NNUE_EMBEDDING_OFF)
add_executable(test_net_load test/test_net_load.cpp)
target_compile_definitions(test_net_load PRIVATE EVALFILE="${EVALFILE}")
set_source_files_properties(test/test_net_load.cpp PROPERTIES OBJECT_DEPENDS "${EVALFILE}")
add_executable(test_perft960 test/test_perft960.cpp)
target_compile_definitions(test_perft960 PRIVATE NNUE_EMBEDDING_OFF)
add_executable(test_perft_standard test/test_perft_standard.cpp)
target_compile_definitions(test_perft_standard PRIVATE NNUE_EMBEDDING_OFF)
add_executable(kbn_verify test/kbn_verify.cpp)
target_link_libraries(kbn_verify PRIVATE Threads::Threads)
add_executable(kbn_train test/kbn_train.cpp)
target_link_libraries(kbn_train PRIVATE Threads::Threads)
