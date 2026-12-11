# Fix a "bug" in VS11 (MSVC 2012):
if(MSVC)
    add_compile_definitions(_VARIADIC_MAX=10)
endif()

# Find or build GTest
if(NANOFLANN_USE_SYSTEM_GTEST)
    find_package(GTest REQUIRED)
    set(GTEST_TARGET GTest::gtest)
else()
    # EXCLUDE_FROM_ALL prevents gtest from being installed with your project
    add_subdirectory(gtest-1.8.0 EXCLUDE_FROM_ALL)

    set(GTEST_TARGET mygtest)

    # Mark local GTest headers as SYSTEM to suppress pedantic warnings from them
    if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
        target_include_directories(${GTEST_TARGET} SYSTEM INTERFACE "gtest-1.8.0/include")
    else()
        target_include_directories(${GTEST_TARGET} INTERFACE "gtest-1.8.0/include")
    endif()
endif()

# Test executable
# The shard-merge module is a Linux/POSIX (mmap/rename/mkstemp) C++17 add-on;
# add its gtest case only on Linux so the upstream cross-platform build is
# unaffected. scripts/verify_shard_merge.sh builds it directly with g++.
set(SHARD_MERGE_TEST_SOURCES "")
if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
    list(APPEND SHARD_MERGE_TEST_SOURCES test_shard_merge.cpp)
endif()

add_executable(nanoflann_unit_tests
  test_kdtree_basic.cpp
  test_kdtree_concurrent_build.cpp
  test_kdtree_dynamic.cpp
  test_kdtree_eigen.cpp
  test_kdtree_incremental.cpp
  test_kdtree_manifold.cpp
  test_kdtree_incremental_manifold.cpp
  test_kdtree_nodes.cpp
  ${SHARD_MERGE_TEST_SOURCES}
  test_main.cpp
)
set_target_properties(nanoflann_unit_tests PROPERTIES FOLDER "./")

# Optional: enable the KDTreeEigenMatrixAdaptor tests when Eigen3 is available.
# Without Eigen, test_kdtree_eigen.cpp compiles to an empty translation unit.
find_package(Eigen3 QUIET)
if(EIGEN3_FOUND OR Eigen3_FOUND)
    message(STATUS "nanoflann tests: Eigen3 found, enabling Eigen adaptor tests")
    target_compile_definitions(nanoflann_unit_tests PRIVATE NANOFLANN_HAS_EIGEN)
    target_link_libraries(nanoflann_unit_tests PRIVATE Eigen3::Eigen)
else()
    message(STATUS "nanoflann tests: Eigen3 NOT found, Eigen adaptor tests disabled")
endif()

if(MSVC)
    target_compile_options(nanoflann_unit_tests PRIVATE /W4)
else()
    target_compile_options(nanoflann_unit_tests PRIVATE
        -Wall -Wextra -Wpedantic -Wconversion -Wshadow
    )
endif()

find_package(Threads REQUIRED)

target_link_libraries(nanoflann_unit_tests
    PRIVATE
        ${GTEST_TARGET}
        nanoflann::nanoflann
        Threads::Threads
)

# test_shard_merge.cpp exercises the Linux/POSIX shard-merge module, which
# uses C++17 features (inline constexpr wire constants, make_unique).
if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
    target_compile_features(nanoflann_unit_tests PRIVATE cxx_std_17)
endif()

add_test(NAME nanoflann_unit_tests COMMAND nanoflann_unit_tests)