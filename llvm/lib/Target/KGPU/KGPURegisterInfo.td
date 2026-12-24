//===- KGPURegisterInfo.td - K-GPU Register Definitions ---*- tablegen -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// Defines the K-ISA register files:
//   R0..R126, RZ = R127        vector (per-lane) registers
//   UR0..UR30, URZ = UR31      uniform registers
//   P0..P6, PT = P7            vector predicates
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
def RZ : KGPUReg<127, "rz", ["r127"]>;

// Uniform registers. UR31 is the reserved zero register URZ.
foreach i = 0-30 in {
  def UR#i : KGPUReg<i, "ur"#i>;
}
def URZ : KGPUReg<31, "urz", ["ur31"]>;

// Predicate registers. P7 (PT) is the always-true predicate register.
foreach i = 0-6 in {
  def P#i : KGPUReg<i, "p"#i>;
}
def PT : KGPUReg<7, "pt", ["p7"]>;

// Allocatable register classes exclude the reserved special registers.
def GPR : RegisterClass<"KGPU", [i32], 32, (sequence "R%i", 0, 126)>;
def UGPR : RegisterClass<"KGPU", [i32], 32, (sequence "UR%i", 0, 30)>;
def PRED : RegisterClass<"KGPU", [i32], 32, (sequence "P%i", 0, 6)>;
