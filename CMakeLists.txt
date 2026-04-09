cmake_minimum_required(VERSION 3.16)
project(DeepFakeImage LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

find_package(OpenCV REQUIRED)
set(OPENCV_LINK_LIBS ${OpenCV_LIBS})
if(NOT OPENCV_LINK_LIBS)
    set(OPENCV_LINK_LIBS ${OpenCV_LIBRARIES})
endif()

set(DEEPFAKE_SOURCES
    core/pipeline.cpp
    features/fft_analyzer.cpp
    features/prnu_extractor.cpp
    features/cfa_analyzer.cpp
    features/noise_analyzer.cpp
    features/jpeg_analyzer.cpp
    models/model_runner.cpp
    fusion/decision_engine.cpp
    utils/image_loader.cpp
)

add_library(deepfake_core ${DEEPFAKE_SOURCES})
target_include_directories(deepfake_core PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})
target_link_libraries(deepfake_core PUBLIC ${OPENCV_LINK_LIBS})

add_executable(deepfake_detector main.cpp)
target_link_libraries(deepfake_detector PRIVATE deepfake_core ${OPENCV_LINK_LIBS})

enable_testing()

function(add_deepfake_test test_name test_source)
    add_executable(${test_name} ${test_source})
    target_link_libraries(${test_name} PRIVATE deepfake_core ${OPENCV_LINK_LIBS})
    target_compile_definitions(${test_name} PRIVATE PROJECT_SOURCE_DIR="${CMAKE_SOURCE_DIR}")
    add_test(NAME ${test_name} COMMAND ${test_name})
endfunction()

add_deepfake_test(test_fft tests/test_fft.cpp)
add_deepfake_test(test_prnu tests/test_prnu.cpp)
add_deepfake_test(test_cfa tests/test_cfa.cpp)
add_deepfake_test(test_noise tests/test_noise.cpp)
add_deepfake_test(test_jpeg tests/test_jpeg.cpp)
add_deepfake_test(test_model_runner tests/test_model_runner.cpp)
add_deepfake_test(test_decision_engine tests/test_decision_engine.cpp)
add_deepfake_test(test_image_loader tests/test_image_loader.cpp)
add_deepfake_test(test_pipeline tests/test_pipeline.cpp)
