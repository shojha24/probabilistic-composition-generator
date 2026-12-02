cmake_minimum_required(VERSION 3.20)
project(pcg_native LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

find_package(Python 3.10 COMPONENTS Interpreter Development.Module REQUIRED)
find_package(nanobind CONFIG REQUIRED)
find_package(OpenSSL REQUIRED)

set(PCG_SOURCES
  src/audio_dsp.cpp
  src/synth_pool.cpp
  src/voicing.cpp
  src/voicing_guitar.cpp
  src/melody_beam.cpp
  src/midi_humanizer.cpp
  src/chord_sampler.cpp
  src/bindings.cpp
)

nanobind_add_module(pcg_native NB_STATIC ${PCG_SOURCES})

target_include_directories(pcg_native PRIVATE
  ${CMAKE_CURRENT_SOURCE_DIR}/include
)

target_link_libraries(pcg_native PRIVATE
  OpenSSL::Crypto
  dl
  pthread
)

# Per-TU optimization flags per SPEEDUP.md §2.2:
# DSP targets: -O3 -march=native -fno-trapping-math -fno-math-errno
# Symbolic targets: -O3 -march=native -fno-fast-math (preserve strict IEEE-754)
set_source_files_properties(
  src/audio_dsp.cpp
  src/synth_pool.cpp
  PROPERTIES COMPILE_OPTIONS "-O3;-march=native;-fno-trapping-math;-fno-math-errno;-Wall;-Wextra"
)

set_source_files_properties(
  src/voicing.cpp
  src/voicing_guitar.cpp
  src/melody_beam.cpp
  src/midi_humanizer.cpp
  src/chord_sampler.cpp
  src/bindings.cpp
  PROPERTIES COMPILE_OPTIONS "-O3;-march=native;-fno-fast-math;-ffp-contract=off;-Wall;-Wextra"
)
