cmake_minimum_required(VERSION 3.16)
project(turing_regex LANGUAGES C)

# Keep the vendor build local to this directory. In particular, Nodus builds
# DLLs and should not inherit our static linkage policy.
set(BUILD_SHARED_LIBS OFF)
set(BUILD_STATIC_LIBS ON)
set(PCRE2_BUILD_PCRE2_8 ON)
set(PCRE2_BUILD_PCRE2_16 OFF)
set(PCRE2_BUILD_PCRE2_32 OFF)
set(PCRE2_SUPPORT_UNICODE ON)
set(PCRE2_BUILD_TESTS OFF)
set(PCRE2_BUILD_PCRE2GREP OFF)
set(PCRE2_SUPPORT_JIT OFF)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)
add_subdirectory("${CMAKE_CURRENT_LIST_DIR}/../vendor/pcre2" pcre2 EXCLUDE_FROM_ALL)
# Turing's native compiler reads the exact generator-selected archive name.
file(GENERATE OUTPUT "${CMAKE_CURRENT_BINARY_DIR}/pcre2-$<CONFIG>.path"
     CONTENT "$<TARGET_FILE:pcre2-8-static>")
