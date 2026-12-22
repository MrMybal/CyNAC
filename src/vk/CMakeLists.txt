add_library(cynac_vk STATIC session.cpp)
add_library(cynac::vk ALIAS cynac_vk)
target_link_libraries(cynac_vk PUBLIC cynac::core cynnl::vk)
set_target_properties(cynac_vk PROPERTIES EXPORT_NAME vk DEBUG_POSTFIX d)
# CyNNL Slang helper (0.3+): compiles each entry point, tracks imported modules (CyNNL's public
# Slang directory is always on the include path) and embeds the SPIR-V in a C++ header.
foreach(entry PrepareAcousticQueries PackAcousticParams UnpackAcousticParams ResolveAcousticTargets SimulateMultiRoom TraceAcousticRays ExtendReverbTail)
  cynnl_add_slang_shader(
    NAME ${entry}
    SOURCE "${CyNAC_SOURCE_DIR}/shaders/kernels/acoustics.slang"
    ENTRY ${entry}
    OUTPUT_DIR generated
    NAMESPACE cynac::shaders
    INCLUDE_DIRS "${CyNAC_SOURCE_DIR}/shaders/public"
    DEPENDS "${CyNAC_SOURCE_DIR}/shaders/public/cynac.slang"
    TARGET cynac_vk)
endforeach()
set_target_properties(cynac_vk PROPERTIES CYNAC_PUBLIC_SLANG_DIR "${CyNAC_SOURCE_DIR}/shaders/public")
cynac_warnings(cynac_vk)
