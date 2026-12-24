//===- KGPU.td - Describe the KGPU Target Machine ---------*- tablegen -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

include "llvm/Target/Target.td"

include "KGPUInstrSched.td"
include "KGPURegisterInfo.td"
include "KGPUCallingConv.td"
include "KGPUInstrInfo.td"
include "KGPUSchedV1Bindings.td"

def KGPUInstrInfo : InstrInfo;

// K-ISA v1 processor.
def : ProcessorModel<"kgpu-v1", KGPUV1Model, []>;

def KGPUInstPrinter : AsmWriter {
  string AsmWriterClassName = "InstPrinter";
  bit isMCAsmWriter = 1;
  int Variant = 0;
}

def KGPU : Target {
  let InstructionSet = KGPUInstrInfo;
  let AssemblyWriters = [KGPUInstPrinter];
}
