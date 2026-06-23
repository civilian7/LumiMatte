cmake_minimum_required(VERSION 3.20)
project(LumiMatte LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# onnxruntime-directml 경로 — 사용자 지정(-DONNXRUNTIME_DIR=...) 또는 환경변수 ONNXRUNTIME_DIR.
# 예: nuget 패키지 Microsoft.ML.OnnxRuntime.DirectML 1.24.4 의 build/native 폴더.
if(NOT DEFINED ONNXRUNTIME_DIR)
  set(ONNXRUNTIME_DIR "$ENV{ONNXRUNTIME_DIR}")
endif()
if(NOT ONNXRUNTIME_DIR)
  message(FATAL_ERROR "Set -DONNXRUNTIME_DIR=<path to onnxruntime-directml> (containing include/ and lib/).")
endif()

add_executable(LumiMatte
  LumiMatte.cpp
  rvm_infer.cpp
  ipc_channel.cpp
)
target_include_directories(LumiMatte PRIVATE
  "${ONNXRUNTIME_DIR}/include"
  "${CMAKE_CURRENT_SOURCE_DIR}")
target_compile_options(LumiMatte PRIVATE /utf-8)
target_link_libraries(LumiMatte PRIVATE "${ONNXRUNTIME_DIR}/lib/onnxruntime.lib")

# onnxruntime.dll 을 실행 파일 옆에 복사
add_custom_command(TARGET LumiMatte POST_BUILD
  COMMAND ${CMAKE_COMMAND} -E copy_if_different
    "${ONNXRUNTIME_DIR}/lib/onnxruntime.dll" "$<TARGET_FILE_DIR:LumiMatte>")
