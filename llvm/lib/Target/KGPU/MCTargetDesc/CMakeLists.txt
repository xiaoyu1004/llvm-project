include_directories(${CMAKE_CURRENT_BINARY_DIR}/.. ${CMAKE_CURRENT_SOURCE_DIR}/..)

add_llvm_component_library(LLVMKGPUDesc
  KGPUAsmBackend.cpp
  KGPUELFObjectWriter.cpp
  KGPUControl.cpp
  KGPUInstCodec.cpp
  KGPUInstParser.cpp
  KGPUInstPrinter.cpp
  KGPUMCAsmInfo.cpp
  KGPUMCCodeEmitter.cpp
  KGPUMCTargetDesc.cpp

  LINK_COMPONENTS
  KGPUInfo
  MC
  MCDisassembler
  Support
  TargetParser

  ADD_TO_COMPONENT
  KGPU
)
