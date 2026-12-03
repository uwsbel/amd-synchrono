cmake_minimum_required(VERSION 3.18)

project(amd_uw_synchrono_demos LANGUAGES CXX)

set(CHRONO_ROOT
    "/home/chrono-user/mountdir/chrono"
    CACHE PATH "Chrono source tree in the container")
set(CHRONO_BUILD_DIR
    "${CHRONO_ROOT}/build"
    CACHE PATH "Chrono build tree in the container")
set(UW_AMD_DATA_DIR
    "${CMAKE_CURRENT_SOURCE_DIR}/data"
    CACHE PATH "AMD-UW data directory")
set(UW_AMD_VEHICLE_DATA_DIR
    "${UW_AMD_DATA_DIR}/vehicle"
    CACHE PATH "AMD-UW Chrono::Vehicle data directory")
set(CHRONO_PACKAGE_DIR
    "/home/chrono-user/mountdir/packages"
    CACHE PATH "Chrono third-party package directory in the container")
set(OPTIX_INSTALL_DIR
    "${CHRONO_PACKAGE_DIR}/optix"
    CACHE PATH "OptiX SDK install directory")
set(OPTIX_INCLUDE_DIR
    "${OPTIX_INSTALL_DIR}/include"
    CACHE PATH "OptiX SDK include directory")

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

option(AMD_UW_ENABLE_ROS2 "Enable ROS2 command/state bridge" ON)
# Chrono::Sensor's OptiX ray tracer is CUDA-only, so on an NVIDIA host the demo links the
# CUDA runtime and the driver stubs alongside libChrono_sensor. Turn this OFF to build
# against a Chrono::Sensor that was compiled without CUDA -- which is the only thing that
# links on a ROCm host, where /usr/local/cuda does not exist at all. Rank 0's camera is a
# runtime concern (--no_sensor); this switch is purely about what gets linked.
option(AMD_UW_ENABLE_CUDA "Link the CUDA runtime and driver stubs used by a CUDA/OptiX Chrono::Sensor" ON)
option(AMD_UW_USE_SOLIDWORKS_IMPORTER "Build the LRV arm from the Chrono SolidWorks Python importer" OFF)

option(AMD_UW_ENABLE_CHRONO_SENSOR "Build rank 0's Chrono::Sensor (OptiX) global camera" ON)
option(AMD_UW_ENABLE_BATCH_RENDER "Build rank 0's Chrono Batch Render global view and replay_batch_render" OFF)

add_executable(demo_SYN_construction
    main.cpp
    src/BuilderRig.cpp
    src/LrvArm.cpp
    src/LunarSite.cpp
    src/MaterialUtils.cpp
    src/RobotRig.cpp
    src/RockField.cpp
    src/ScmRecorder.cpp
    src/SynAgents.cpp
    src/TrackSoilMesh.cpp
    src/TrajectoryRecorder.cpp)

if(AMD_UW_ENABLE_ROS2)
    find_package(ament_cmake QUIET)
    find_package(rclcpp QUIET)
    find_package(std_msgs QUIET)

    if(NOT rclcpp_FOUND OR NOT std_msgs_FOUND)
        message(FATAL_ERROR "AMD_UW_ENABLE_ROS2=ON requires ROS2 rclcpp and std_msgs. Source ROS2 or configure with -DAMD_UW_ENABLE_ROS2=OFF.")
    endif()

    target_sources(demo_SYN_construction PRIVATE
        src/BuilderArmRosBridge.cpp
        src/BuilderVehicleRosBridge.cpp
        src/RosArmBridge.cpp
        src/RosTrailerBridge.cpp
        src/RosControllerDriver.cpp)
    target_compile_definitions(demo_SYN_construction PRIVATE AMD_UW_ENABLE_ROS2)
    message(STATUS "ROS2 bridge enabled")
endif()

if(AMD_UW_ENABLE_CHRONO_SENSOR)
    target_compile_definitions(demo_SYN_construction
        PRIVATE
            AMD_UW_ENABLE_CHRONO_SENSOR
            CHRONO_USE_CUDA
            CH_API_COMPILE_SENSOR
            THRUST_DEVICE_SYSTEM=THRUST_DEVICE_SYSTEM_CUDA
            THRUST_HOST_SYSTEM=THRUST_HOST_SYSTEM_CPP
            USE_SENSOR_GLFW)
    target_include_directories(demo_SYN_construction PRIVATE "${OPTIX_INCLUDE_DIR}")
endif()

target_compile_definitions(demo_SYN_construction
    PRIVATE
        CH_IGNORE_DEPRECATED
        VSG_SHARED_LIBRARY
        VSGXCHANGE_SHARED_LIBRARY
        VSGIMGUI_SHARED_LIBRARY
        _ENABLE_EXTENDED_ALIGNED_STORAGE
        "CHRONO_DATA_DIR=\"${CHRONO_BUILD_DIR}/data/\""
        "CHRONO_VEHICLE_DATA_DIR=\"${CHRONO_BUILD_DIR}/bin/data/vehicle/\""
        "UW_AMD_DATA_DIR=\"${UW_AMD_DATA_DIR}\""
        "UW_AMD_VEHICLE_DATA_DIR=\"${UW_AMD_VEHICLE_DATA_DIR}\"")

set(AMD_UW_SCM_HEADER "${CHRONO_ROOT}/src/chrono_vehicle/terrain/SCMTerrain.h")
if(EXISTS "${AMD_UW_SCM_HEADER}")
    file(READ "${AMD_UW_SCM_HEADER}" AMD_UW_SCM_HEADER_TEXT)
    string(FIND "${AMD_UW_SCM_HEADER_TEXT}" "EnableRaycastGpuHip" AMD_UW_SCM_HIP_AT)
    if(NOT AMD_UW_SCM_HIP_AT EQUAL -1)
        target_compile_definitions(demo_SYN_construction PRIVATE AMD_UW_SCM_GPU_HIP_API)
    endif()
endif()

include(CheckCXXCompilerFlag)
check_cxx_compiler_flag(-Wno-template-body AMD_UW_HAS_WNO_TEMPLATE_BODY)
if(AMD_UW_HAS_WNO_TEMPLATE_BODY)
    target_compile_options(demo_SYN_construction PRIVATE -Wno-template-body)
endif()

if(AMD_UW_USE_SOLIDWORKS_IMPORTER)
    target_compile_definitions(demo_SYN_construction
        PRIVATE
            AMD_UW_USE_SOLIDWORKS_IMPORTER
            # So the embedded interpreter can `import pychrono` without the caller
            # having to export PYTHONPATH; the bindings live in the Chrono build's bin/.
            "PYCHRONO_MODULE_DIR=\"${CHRONO_BUILD_DIR}/bin\"")
    message(STATUS "LRV arm SolidWorks importer enabled")
endif()

target_include_directories(demo_SYN_construction
    PRIVATE
        "${CMAKE_CURRENT_SOURCE_DIR}/src"
        "${CHRONO_ROOT}/src"
        "${CHRONO_BUILD_DIR}"
        "${CHRONO_ROOT}/src/chrono/collision/bullet"
        "${CHRONO_ROOT}/src/chrono_thirdparty/HACDv2"
        "${CHRONO_ROOT}/src/chrono_thirdparty/yaml-cpp/include"
        "${CHRONO_ROOT}/src/chrono_thirdparty/flatbuffers/include")

# libgomp for whichever GCC actually compiles this, not a pinned version directory: the
# container ships 11 and 13, and Chrono itself is built with 13.
execute_process(COMMAND ${CMAKE_CXX_COMPILER} -print-file-name=libgomp.so
                OUTPUT_VARIABLE AMD_UW_LIBGOMP OUTPUT_STRIP_TRAILING_WHITESPACE)
if(NOT EXISTS "${AMD_UW_LIBGOMP}")
    set(AMD_UW_LIBGOMP gomp)
endif()
message(STATUS "libgomp: ${AMD_UW_LIBGOMP}")

target_include_directories(demo_SYN_construction
    SYSTEM PRIVATE
        /usr/include/eigen3
        /usr/local/cuda/include
        /usr/local/cuda/include/cccl
        "${CHRONO_PACKAGE_DIR}/vsg/include"
        /usr/include/irrlicht
        /usr/lib/x86_64-linux-gnu/openmpi/include
        /usr/lib/x86_64-linux-gnu/openmpi/include/openmpi)

target_compile_options(demo_SYN_construction
    PRIVATE
        -march=native
        -Wint-in-bool-context
        -Wno-sign-compare
        -Wno-reorder
        -Wno-unused-function
        -Wno-unused-parameter
        -Wno-unused-result
        -Wno-deprecated
        -Wno-stringop-overflow
        -fopenmp)

target_link_options(demo_SYN_construction
    PRIVATE
        "-Wl,--disable-new-dtags"
        "-Wl,-rpath,${CHRONO_BUILD_DIR}/lib:${CHRONO_PACKAGE_DIR}/vsg/lib:/usr/lib/x86_64-linux-gnu/openmpi/lib::::"
        "-Wl,-rpath-link,${CHRONO_PACKAGE_DIR}/vsg/lib")

set(AMD_UW_SENSOR_LIBS "")
if(AMD_UW_ENABLE_CHRONO_SENSOR)
    set(AMD_UW_SENSOR_LIBS
        "${CHRONO_BUILD_DIR}/lib/libChrono_sensor.so"
        /usr/lib/x86_64-linux-gnu/libGLEW.so
        /usr/lib/x86_64-linux-gnu/libglfw.so.3.3
        /usr/lib/x86_64-linux-gnu/libGLX.so
        /usr/lib/x86_64-linux-gnu/libOpenGL.so)
endif()
function(amd_uw_existing out)
    set(found "")
    foreach(lib IN LISTS ARGN)
        if(EXISTS "${lib}")
            list(APPEND found "${lib}")
        endif()
    endforeach()
    set(${out} "${found}" PARENT_SCOPE)
endfunction()
amd_uw_existing(AMD_UW_OPTIONAL_CHRONO_LIBS_A
    "${CHRONO_BUILD_DIR}/lib/libChrono_fsisph_vsg.so"
    "${CHRONO_BUILD_DIR}/lib/libChrono_vehicle_irrlicht.so")
amd_uw_existing(AMD_UW_OPTIONAL_CHRONO_LIBS_B "${CHRONO_BUILD_DIR}/lib/libChrono_fsisph.so")
amd_uw_existing(AMD_UW_OPTIONAL_CHRONO_LIBS_C "${CHRONO_BUILD_DIR}/lib/libChrono_fsi.so")
amd_uw_existing(AMD_UW_OPTIONAL_CHRONO_LIBS_D "${CHRONO_BUILD_DIR}/lib/libChrono_irrlicht.so")
amd_uw_existing(AMD_UW_IRRLICHT_LIB /usr/lib/x86_64-linux-gnu/libIrrlicht.so)
amd_uw_existing(AMD_UW_MPI_CXX_LIB /usr/lib/x86_64-linux-gnu/openmpi/lib/libmpi_cxx.so)

target_link_libraries(demo_SYN_construction
        # SolidWorks importer only: libChrono_parsers.so statically embeds and
        # globally re-exports its own tinyxml2. FastDDS (the ROS2 rmw) links the
        # system libtinyxml2.so.9 and parses XML profiles at DDS-participant/node
        # creation. With parsers loaded, ELF global-symbol interposition binds
        # FastDDS's tinyxml2 calls to Chrono's ABI-incompatible copy, so a virtual
        # call lands on a bad vtable slot and jumps to 0x0 (SIGSEGV during
        # rclcpp::Node creation). Force the system tinyxml2 to load first so it
        # wins global resolution; the SolidWorks import path never calls tinyxml2
        # (that is only Chrono's URDF parser), so Chrono is unaffected.
        # --no-as-needed keeps the (directly unreferenced) lib in DT_NEEDED.
        "$<$<BOOL:${AMD_UW_USE_SOLIDWORKS_IMPORTER}>:-Wl,--no-as-needed>"
        "$<$<BOOL:${AMD_UW_USE_SOLIDWORKS_IMPORTER}>:/usr/lib/x86_64-linux-gnu/libtinyxml2.so.9>"
        "$<$<BOOL:${AMD_UW_USE_SOLIDWORKS_IMPORTER}>:-Wl,--as-needed>"
        "${CHRONO_BUILD_DIR}/lib/libChrono_synchrono.so"
        "${CHRONO_BUILD_DIR}/lib/libChronoModels_vehicle.so"
        "${CHRONO_BUILD_DIR}/lib/libChronoModels_robot.so"
        "${CHRONO_BUILD_DIR}/lib/libChrono_vehicle_vsg.so"
        ${AMD_UW_SENSOR_LIBS}
        ${AMD_UW_OPTIONAL_CHRONO_LIBS_A}
        "${CHRONO_BUILD_DIR}/lib/libChrono_vehicle.so"
        ${AMD_UW_OPTIONAL_CHRONO_LIBS_B}
        "$<$<BOOL:${AMD_UW_ENABLE_CUDA}>:/usr/local/cuda/lib64/libcudart_static.a>"
        dl
        /usr/lib/x86_64-linux-gnu/librt.a
        "$<$<BOOL:${AMD_UW_ENABLE_CUDA}>:/usr/local/cuda/targets/x86_64-linux/lib/stubs/libnvrtc.so>"
        "$<$<BOOL:${AMD_UW_ENABLE_CUDA}>:/usr/local/cuda/targets/x86_64-linux/lib/stubs/libcuda.so>"
        "$<$<BOOL:${AMD_UW_ENABLE_CUDA}>:/usr/local/cuda/targets/x86_64-linux/lib/stubs/libcublas.so>"
        "$<$<BOOL:${AMD_UW_ENABLE_CUDA}>:/usr/local/cuda/targets/x86_64-linux/lib/stubs/libcusparse.so>"
        ${AMD_UW_OPTIONAL_CHRONO_LIBS_C}
        "${CHRONO_BUILD_DIR}/lib/libChrono_vsg.so"
        ${AMD_UW_OPTIONAL_CHRONO_LIBS_D}
        "${CHRONO_BUILD_DIR}/lib/libChrono_core.so"
        "${AMD_UW_LIBGOMP}"
        /usr/lib/x86_64-linux-gnu/libpthread.a
        pthread
        "${CHRONO_BUILD_DIR}/lib/libyaml-cpp.so.0.8.0"
        "${CHRONO_PACKAGE_DIR}/vsg/lib/libvsgXchange.so.1.1.12"
        "${CHRONO_PACKAGE_DIR}/vsg/lib/libvsgImGui.so.0.7.0"
        "${CHRONO_PACKAGE_DIR}/vsg/lib/libvsg.so.1.1.15"
        /usr/lib/x86_64-linux-gnu/libvulkan.so
        ${AMD_UW_IRRLICHT_LIB}
        ${AMD_UW_MPI_CXX_LIB}
        /usr/lib/x86_64-linux-gnu/openmpi/lib/libmpi.so)

if(AMD_UW_USE_SOLIDWORKS_IMPORTER)
    target_link_libraries(demo_SYN_construction "${CHRONO_BUILD_DIR}/lib/libChrono_parsers.so")
endif()

if(AMD_UW_ENABLE_ROS2)
    if(ament_cmake_FOUND AND COMMAND ament_target_dependencies)
        ament_target_dependencies(demo_SYN_construction rclcpp std_msgs)
    else()
        target_link_libraries(demo_SYN_construction rclcpp::rclcpp ${std_msgs_TARGETS})
    endif()
endif()

if(AMD_UW_ENABLE_BATCH_RENDER)
    find_package(chrono_batch_render CONFIG REQUIRED)
    message(STATUS "Chrono Batch Render: ${chrono_batch_render_DIR} (viewer: ${chrono_batch_render_viewer_FOUND})")

    target_sources(demo_SYN_construction PRIVATE src/BatchRenderView.cpp)
    target_compile_features(demo_SYN_construction PRIVATE cxx_std_20)
    target_compile_definitions(demo_SYN_construction PRIVATE AMD_UW_ENABLE_BATCH_RENDER)
    target_link_libraries(demo_SYN_construction chrono_batch_render::chrono_batch_render)

    add_executable(replay_batch_render
        src/ReplayMain.cpp
        src/BatchRenderView.cpp
        src/LunarSite.cpp
        src/MaterialUtils.cpp)
    target_compile_features(replay_batch_render PRIVATE cxx_std_20)
    target_compile_definitions(replay_batch_render
        PRIVATE
            AMD_UW_ENABLE_BATCH_RENDER
            "CHRONO_DATA_DIR=\"${CHRONO_BUILD_DIR}/data/\""
            "UW_AMD_DATA_DIR=\"${UW_AMD_DATA_DIR}\"")
    target_include_directories(replay_batch_render
        PRIVATE
            "${CMAKE_CURRENT_SOURCE_DIR}/src"
            "${CHRONO_ROOT}/src"
            "${CHRONO_BUILD_DIR}"
            "${CHRONO_ROOT}/src/chrono/collision/bullet"
            "${CHRONO_ROOT}/src/chrono_thirdparty/yaml-cpp/include")
    target_include_directories(replay_batch_render SYSTEM PRIVATE /usr/include/eigen3)
    target_link_options(replay_batch_render PRIVATE "-Wl,-rpath,${CHRONO_BUILD_DIR}/lib")
    target_link_libraries(replay_batch_render
        chrono_batch_render::chrono_batch_render
        "${CHRONO_BUILD_DIR}/lib/libChrono_vehicle.so"
        "${CHRONO_BUILD_DIR}/lib/libChrono_core.so"
        "${AMD_UW_LIBGOMP}"
        pthread)

    if(chrono_batch_render_viewer_FOUND)
        foreach(target demo_SYN_construction replay_batch_render)
            target_link_libraries(${target} chrono_batch_render::viewer)
            target_compile_definitions(${target} PRIVATE AMD_UW_BATCH_RENDER_VIEWER)
        endforeach()
    endif()
endif()
