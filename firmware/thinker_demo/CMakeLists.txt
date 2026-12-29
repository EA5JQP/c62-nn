# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 EA5JQP
#
# A neural network on the NPU with Thinker (github.com/LISTENAI/thinker):
# the model and test inputs that nn.sh made, run by Thinker's
# executor (built here from source) on the NPU. See README.md.
#
# SDK_PATH   a c62dsp checkout (SDK and board port), e.g. ../c62dsp
# NN_DIR     model.bin and input_N.bin (default out/ of this repository)
# THINKER_DIR Thinker's executor sources (default thinker/ of this
#            repository), the same version as the packer that made model.bin
cmake_minimum_required(VERSION 3.14)
include(${SDK_PATH}/cmake/sdk.cmake)

project(venus_cp C ASM)
add_binary_target(${PROJECT_NAME})

get_filename_component(NN_ROOT ${CMAKE_CURRENT_LIST_DIR}/../.. ABSOLUTE)
set(NN_DIR ${NN_ROOT}/out CACHE PATH "model.bin and input_N.bin")
set(THINKER_DIR ${NN_ROOT}/thinker CACHE PATH "Thinker sources (nn.sh)")
set(T ${THINKER_DIR}/executor)
if(NOT EXISTS ${NN_DIR}/model.bin OR NOT EXISTS ${T}/c_api)
    message(FATAL_ERROR "No model or Thinker sources: run ./nn.sh first")
endif()

# The model and the test inputs, in the image (64-byte aligned)
file(GLOB NN_INPUTS ${NN_DIR}/input_*.bin)
list(SORT NN_INPUTS COMPARE NATURAL)
list(LENGTH NN_INPUTS NN_COUNT)
set(S "\t.section .rodata.nn, \"a\"\n\t.balign 64\n\t.global nn_model, nn_model_end, nn_inputs, nn_inputs_end\n")
string(APPEND S "nn_model:\n\t.incbin \"${NN_DIR}/model.bin\"\nnn_model_end:\n\t.balign 64\nnn_inputs:\n")
foreach(f ${NN_INPUTS})
    string(APPEND S "\t.incbin \"${f}\"\n")
endforeach()
string(APPEND S "nn_inputs_end:\n")
file(WRITE ${CMAKE_CURRENT_BINARY_DIR}/nn_data.S "${S}")
set_property(SOURCE ${CMAKE_CURRENT_BINARY_DIR}/nn_data.S APPEND PROPERTY
             OBJECT_DEPENDS ${NN_DIR}/model.bin ${NN_INPUTS})

# Thinker's executor for venus (as its own CMakeLists.txt with
# THINKER_TARGET_PLATFORM=VENUS), and ListenAI's NPU library for the chip
file(GLOB TSRC ${T}/c_api/thinker_api.c ${T}/core/*.c ${T}/core/ops/*.c
     ${T}/core/comm/*.c ${T}/core/shape_infer/*.c ${T}/core/ops/venus/*.c)
target_sources(${PROJECT_NAME} PRIVATE main.c ${CMAKE_CURRENT_BINARY_DIR}/nn_data.S ${TSRC})
target_include_directories(${PROJECT_NAME} PRIVATE ${T} ${T}/include ${T}/include/thinker
    ${T}/core ${T}/core/comm ${T}/c_api ${T}/core/ops/venus/luna ${T}/core/ops/venus/hifi
    ${SDK_PATH}/third_party/luna/include)
# NN_DIR/stream (candidates.py --emit): input_N are consecutive frames of one stream,
# inputs 1.. of the model are states carried from one call to the next
if(EXISTS ${NN_DIR}/stream)
    # the result is the output as large as output_0.bin; the others are the states
    file(SIZE ${NN_DIR}/output_0.bin NN_YBYTES)
    target_compile_definitions(${PROJECT_NAME} PRIVATE NN_STREAM=1 NN_YBYTES=${NN_YBYTES})
endif()
target_compile_definitions(${PROJECT_NAME} PRIVATE NN_COUNT=${NN_COUNT}
    THINKER_USE_VENUS=1 THINKER_PARAM_CHECK=0 THINKER_RUNTIME_CHECK=0 THINKER_USE_MTQ=0)
if(XTENSA_TOOLCHAIN STREQUAL "gcc")
    # Thinker is written for clang: GCC 14 turns some of its warnings into
    # errors (int vs int32_t pointers, an undeclared RISC-V cycle counter).
    target_compile_options(${PROJECT_NAME} PRIVATE
        $<$<COMPILE_LANGUAGE:C>:-fpermissive>
        $<$<COMPILE_LANGUAGE:C>:-include$<SEMICOLON>${CMAKE_CURRENT_SOURCE_DIR}/thinker_gcc.h>)
endif()
target_link_libraries(${PROJECT_NAME} PRIVATE
    ${T}/libs/venus/chip/libluna.a ${T}/libs/venus/chip/libhifi.a bsp driver)

set_link_script(${PROJECT_NAME} ${SDK_PATH}/boards/c62)
