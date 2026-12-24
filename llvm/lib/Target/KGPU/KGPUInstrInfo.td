//===- KGPUInstrInfo.td - K-GPU Instruction Definitions ---*- tablegen -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

include "KGPUInstrFormats.td"

// NOP (opcode 0x00), R format with Dst = RZ.
def NOP : KGPURFormat<(outs), (ins), "nop", 0x00> {
  let Dst = 127;
  let SchedRW = [KGPUWriteNOP];
}

// EXIT (opcode 0x34), I24 format with zero payload.
def EXIT : KGPUI24Format<(outs), (ins), "exit", 0x34> {
  let Dst = 0;
  let isTerminator = 1;
  let isReturn = 1;
}
