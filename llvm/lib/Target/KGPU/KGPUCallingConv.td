//===- KGPUCallingConv.td - K-GPU Calling Conventions ----*- tablegen -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// Minimal calling conventions for the KGPU target. The device ABI is defined
// in the compiler plan and is extended when code generation is implemented.
//
//===----------------------------------------------------------------------===//

def CC_KGPU : CallingConv<[
  CCIfType<[i32], CCAssignToReg<[R0, R1, R2, R3, R4, R5, R6, R7]>>,
  CCAssignToStack<4, 4>
]>;

def RetCC_KGPU : CallingConv<[
  CCIfType<[i32], CCAssignToReg<[R0, R1]>>
]>;

def CSR_KGPU : CalleeSavedRegs<(add)>;
