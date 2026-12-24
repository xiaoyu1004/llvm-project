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
  KGPUKgmod.cpp
  PARTIAL_SOURCES_INTENDED
  )
target_link_libraries(kgpu-verify PRIVATE
  LLVMKGPUDesc
  LLVMKGPUAsmParser
  LLVMKGPUDisassembler
  LLVMKGPUInfo
  )

add_llvm_tool(kgpu-pack
  kgpu-pack.cpp
  KGPUKgmod.cpp
  PARTIAL_SOURCES_INTENDED
  )
target_link_libraries(kgpu-pack PRIVATE
  LLVMKGPUDesc
  LLVMKGPUAsmParser
  LLVMKGPUDisassembler
  LLVMKGPUInfo
  )

add_llvm_tool(kgpu-objdump
  kgpu-objdump.cpp
  KGPURawAssembler.cpp
  KGPUKgmod.cpp
  PARTIAL_SOURCES_INTENDED
  )
target_link_libraries(kgpu-objdump PRIVATE
  LLVMKGPUDesc
  LLVMKGPUAsmParser
  LLVMKGPUDisassembler
  LLVMKGPUInfo
  )

llvm_map_components_to_libnames(KGPU_LINK_LLVM_LIBS
  Core
  Support
  BitReader
  BitWriter
  IRReader
  Linker
  Object
  Passes
  Analysis
  TransformUtils
  Target
  TargetParser
  MC
  MCDisassembler
  MCParser
  CodeGen
  AsmPrinter
  SelectionDAG
  GlobalISel
  )

add_llvm_tool(kgpu-index
  kgpu-index.cpp
  PARTIAL_SOURCES_INTENDED
  )
target_link_libraries(kgpu-index PRIVATE
  LLVMCore
  LLVMSupport
  LLVMBitReader
  LLVMIRReader
  )

add_llvm_tool(kgpu-link
  kgpu-link.cpp
  KGPURawAssembler.cpp
  KGPUKgmod.cpp
  PARTIAL_SOURCES_INTENDED
  )
target_link_libraries(kgpu-link PRIVATE
  LLVMKGPUCodeGen
  LLVMKGPUDesc
  LLVMKGPUAsmParser
  LLVMKGPUDisassembler
  LLVMKGPUInfo
  ${KGPU_LINK_LLVM_LIBS}
  LLVMX86CodeGen
  LLVMX86Desc
  LLVMX86Info
  LLVMX86AsmParser
  )
