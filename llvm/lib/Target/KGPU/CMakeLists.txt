add_llvm_component_group(KGPU)


set(LLVM_TARGET_DEFINITIONS KGPU.td)

tablegen(LLVM KGPUGenAsmMatcher.inc -gen-asm-matcher)
tablegen(LLVM KGPUGenAsmWriter.inc -gen-asm-writer)
tablegen(LLVM KGPUGenCallingConv.inc -gen-callingconv)
tablegen(LLVM KGPUGenDisassemblerTables.inc -gen-disassembler)
tablegen(LLVM KGPUGenInstrInfo.inc -gen-instr-info)
tablegen(LLVM KGPUGenMCCodeEmitter.inc -gen-emitter)
tablegen(LLVM KGPUGenRegisterInfo.inc -gen-register-info)
tablegen(LLVM KGPUGenSubtargetInfo.inc -gen-subtarget)

add_public_tablegen_target(KGPUCommonTableGen)

add_llvm_target(KGPUCodeGen
  KGPUAsmPrinter.cpp
  KGPUFrameLowering.cpp
  KGPUISel.cpp
  KGPUISelLowering.cpp
  KGPUIRPasses.cpp
  KGPUInstrInfo.cpp
  KGPUSchedSupport.cpp
  KGPUSchedulePasses.cpp
  KGPUMCInstLower.cpp
  KGPURegisterInfo.cpp
  KGPUSubtarget.cpp
  KGPUTargetMachine.cpp
  KGPUTargetTransformInfo.cpp

  DEPENDS
  intrinsics_gen
  KGPUCommonTableGen

  LINK_COMPONENTS
  Analysis
  CodeGen
  CodeGenTypes
  Core
  InstCombine
  KGPUAsmParser
  KGPUDesc
  KGPUInfo
  MC
  Scalar
  Support
  Target
  TargetParser
  TransformUtils

  ADD_TO_COMPONENT
  KGPU
  )

add_subdirectory(AsmParser)
add_subdirectory(Disassembler)
add_subdirectory(MCTargetDesc)
add_subdirectory(TargetInfo)
