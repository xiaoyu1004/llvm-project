include_directories(${CMAKE_CURRENT_BINARY_DIR}/.. ${CMAKE_CURRENT_SOURCE_DIR}/..)

add_llvm_component_library(LLVMKGPUAsmParser
  KGPUAsmParser.cpp

  LINK_COMPONENTS
  CodeGenTypes
  KGPUDesc
  KGPUInfo
  MC
  MCParser
  Support

  ADD_TO_COMPONENT
  KGPU
  )

add_dependencies(LLVMKGPUAsmParser KGPUCommonTableGen)
