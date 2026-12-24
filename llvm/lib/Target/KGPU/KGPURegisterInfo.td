//===- KGPURegisterInfo.td - K-GPU Register Definitions ---*- tablegen -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// Defines the K-ISA register files:
//   R0..R126, RZ = R127        vector (per-lane) registers (7-bit encoding)
//   UR0..UR30, URZ = UR31      uniform registers (5-bit encoding)
//   P0..P6, PT = P7            vector predicates (3-bit encoding)
//   UP0..UP6, UPT = UP7        uniform predicates (3-bit encoding)
//
//===----------------------------------------------------------------------===//

class KGPUReg<bits<7> enc, string n, list<string> altNames = []>
    : Register<n, altNames> {
  let Namespace = "KGPU";
  let HWEncoding{6-0} = enc;
}

// Vector (per-lane) registers. R127 is the reserved zero register RZ.
foreach i = 0-126 in {
  def R#i : KGPUReg<i, "r"#i>;
}
def RZ : KGPUReg<127, "rz", ["r127"]> {
  let isConstant = true;
}

// Uniform registers. UR31 is the reserved zero register URZ.
foreach i = 0-30 in {
  def UR#i : KGPUReg<i, "ur"#i>;
}
def URZ : KGPUReg<31, "urz", ["ur31"]> {
  let isConstant = true;
}

// Vector predicate registers. P7 (PT) is the always-true predicate register.
foreach i = 0-6 in {
  def P#i : KGPUReg<i, "p"#i>;
}
def PT : KGPUReg<7, "pt", ["p7"]> {
  let isConstant = true;
}

// Uniform predicate registers. UP7 (UPT) is always true.
foreach i = 0-6 in {
  def UP#i : KGPUReg<i, "up"#i>;
}
def UPT : KGPUReg<7, "upt", ["up7"]> {
  let isConstant = true;
}

// Register classes include the reserved architectural zero/true registers so
// fixed operands such as RZ, URZ and PT pass the machine verifier. The
// reserved registers in KGPURegisterInfo::getReservedRegs keep the register
// allocator from assigning them to virtual registers.
def GPR32 : RegisterClass<"KGPU", [i32, f32], 32,
                          (add (sequence "R%i", 0, 126), RZ)>;
def UR32 : RegisterClass<"KGPU", [i32], 32,
                         (add (sequence "UR%i", 0, 30), URZ)>;
def PRED : RegisterClass<"KGPU", [i32], 32,
                         (add (sequence "P%i", 0, 6), PT)>;
def UPRED : RegisterClass<"KGPU", [i32], 32,
                          (add (sequence "UP%i", 0, 6), UPT)>;
