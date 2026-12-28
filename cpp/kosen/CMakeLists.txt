find_package(Threads REQUIRED)
add_library(kosen INTERFACE)
target_include_directories(kosen INTERFACE ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(kosen INTERFACE Threads::Threads)

add_executable(test_geometry tests/test_geometry.cpp)
target_link_libraries(test_geometry PRIVATE kosen)
add_test(NAME geometry COMMAND test_geometry)

add_executable(test_bvh tests/test_bvh.cpp)
target_link_libraries(test_bvh PRIVATE kosen)
add_test(NAME bvh COMMAND test_bvh)

add_executable(test_scene tests/test_scene.cpp)
target_link_libraries(test_scene PRIVATE kosen)
add_test(NAME scene COMMAND test_scene)

add_executable(test_parallel tests/test_parallel.cpp)
target_link_libraries(test_parallel PRIVATE kosen)
add_test(NAME parallel COMMAND test_parallel)
