include_directories(${LLVM_MAIN_SRC_DIR}/lib/Target/KGPU ${LLVM_MAIN_SRC_DIR}/lib/Target/KGPU/MCTargetDesc)
set(LLVM_LINK_COMPONENTS
  MC
  MCDisassembler
  MCParser
  Support
  TargetParser
  )

add_llvm_tool(kgpu-mc
  kgpu-mc.cpp
  KGPURawAssembler.cpp
  PARTIAL_SOURCES_INTENDED
  )
target_link_libraries(kgpu-mc PRIVATE
  LLVMKGPUDesc
  LLVMKGPUAsmParser
  LLVMKGPUDisassembler
  LLVMKGPUInfo
  )

add_llvm_tool(kgpu-emit
  kgpu-emit.cpp
  KGPURawAssembler.cpp
  PARTIAL_SOURCES_INTENDED
  )
target_link_libraries(kgpu-emit PRIVATE
  LLVMKGPUDesc
  LLVMKGPUAsmParser
  LLVMKGPUDisassembler
  LLVMKGPUInfo
  )

add_llvm_tool(kgpu-verify
  kgpu-verify.cpp
  KGPURawAssembler.cpp
  PARTIAL_SOURCES_INTENDED
  )
target_link_libraries(kgpu-verify PRIVATE
  LLVMKGPUDesc
  LLVMKGPUAsmParser
  LLVMKGPUDisassembler
  LLVMKGPUInfo
  )
