include_directories(${CMAKE_CURRENT_BINARY_DIR}/.. ${CMAKE_CURRENT_SOURCE_DIR}/..)

add_llvm_component_library(LLVMKGPUDisassembler
  KGPUDisassembler.cpp

  LINK_COMPONENTS
  CodeGenTypes
  KGPUDesc
  KGPUInfo
  MC
  MCDisassembler
  Support

  ADD_TO_COMPONENT
  KGPU
  )

add_dependencies(LLVMKGPUDisassembler KGPUCommonTableGen)
