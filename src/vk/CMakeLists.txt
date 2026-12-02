set(gen "${CMAKE_CURRENT_BINARY_DIR}/generated")
file(MAKE_DIRECTORY "${gen}")
foreach(entry PrepareAcousticQueries PackAcousticParams UnpackAcousticParams ResolveAcousticTargets SimulateMultiRoom TraceAcousticRays)
  add_custom_command(OUTPUT "${gen}/${entry}.spv" "${gen}/${entry}.hpp"
    COMMAND "${CYNNL_SLANGC}" "${CyNAC_SOURCE_DIR}/shaders/kernels/acoustics.slang" -target spirv -profile spirv_1_5 -entry ${entry} -stage compute -fvk-use-entrypoint-name -emit-spirv-directly -O2 -I "${CyNAC_SOURCE_DIR}/shaders/public" -o "${gen}/${entry}.spv"
    COMMAND "${CMAKE_COMMAND}" "-DINPUT=${gen}/${entry}.spv" "-DOUTPUT=${gen}/${entry}.hpp" "-DSYMBOL=${entry}" -P "${CyNAC_SOURCE_DIR}/cmake/Embed.cmake"
    DEPENDS "${CyNAC_SOURCE_DIR}/shaders/kernels/acoustics.slang" "${CyNAC_SOURCE_DIR}/shaders/public/cynac.slang" "${CyNAC_SOURCE_DIR}/cmake/Embed.cmake" VERBATIM)
  list(APPEND headers "${gen}/${entry}.hpp")
endforeach()
add_library(cynac_vk STATIC session.cpp ${headers})
add_library(cynac::vk ALIAS cynac_vk)
target_link_libraries(cynac_vk PUBLIC cynac::core cynnl::vk)
target_include_directories(cynac_vk PRIVATE "${gen}")
set_target_properties(cynac_vk PROPERTIES CYNAC_PUBLIC_SLANG_DIR "${CyNAC_SOURCE_DIR}/shaders/public")
cynac_warnings(cynac_vk)
