//===- KGPUInstrFormats.td - K-GPU Instruction Formats ----*- tablegen -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// All K-ISA instructions are 64 bits wide and share the control header:
//
//   [63:60] Stall
//   [59]    Yield
//   [58:56] WrSB
//   [55:53] RdSB
//   [52:47] WaitMask
//   [46:45] Reuse / LUT
//   [44:41] Pred (bit44 = invert, bits43:41 = predicate id)
//   [40:34] Opcode (0..63)
//   [33:0]  Payload
//
//===----------------------------------------------------------------------===//

class KGPUInst<dag outs, dag ins, string asmstr, list<dag> pattern = []>
    : Instruction, Sched<[KGPUWriteALU]> {
  field bits<64> Inst;
  field bits<64> SoftFail = 0;

  let Namespace = "KGPU";
  let DecoderNamespace = "KGPU";
  let Size = 8;

  bits<4> Stall = 1;
  bit Yield = 0;
  bits<3> WrSB = 7;
  bits<3> RdSB = 7;
  bits<6> WaitMask = 0;
  bits<2> Reuse = 0;
  bits<4> Pred = 7;
  bits<7> Opcode = 0;

  let Inst{63-60} = Stall;
  let Inst{59} = Yield;
  let Inst{58-56} = WrSB;
  let Inst{55-53} = RdSB;
  let Inst{52-47} = WaitMask;
  let Inst{46-45} = Reuse;
  let Inst{44-41} = Pred;
  let Inst{40-34} = Opcode;

  let OutOperandList = outs;
  let InOperandList = ins;
  let AsmString = asmstr;
  let Pattern = pattern;
}

// R format: 7-bit dst, three 7-bit sources, 6-bit sub-opcode.
class KGPURFormat<dag outs, dag ins, string asmstr, bits<7> opcode,
                  list<dag> pattern = []>
    : KGPUInst<outs, ins, asmstr, pattern> {
  bits<7> Dst = 0;
  bits<7> Src0 = 0;
  bits<7> Src1 = 0;
  bits<7> Src2 = 0;
  bits<6> Sub = 0;

  let Opcode = opcode;
  let Inst{33-27} = Dst;
  let Inst{26-20} = Src0;
  let Inst{19-13} = Src1;
  let Inst{12-6} = Src2;
  let Inst{5-0} = Sub;
}

// I16 format: 7-bit dst, 7-bit source, 16-bit immediate, 4-bit sub-opcode.
class KGPUI16Format<dag outs, dag ins, string asmstr, bits<7> opcode,
                    list<dag> pattern = []>
    : KGPUInst<outs, ins, asmstr, pattern> {
  bits<7> Dst = 0;
  bits<7> Src0 = 0;
  bits<16> Imm16 = 0;
  bits<4> Sub = 0;

  let Opcode = opcode;
  let Inst{33-27} = Dst;
  let Inst{26-20} = Src0;
  let Inst{19-4} = Imm16;
  let Inst{3-0} = Sub;
}

// I24 format: 7-bit dst, 24-bit immediate, 3-bit sub-opcode.
class KGPUI24Format<dag outs, dag ins, string asmstr, bits<7> opcode,
                    list<dag> pattern = []>
    : KGPUInst<outs, ins, asmstr, pattern> {
  bits<7> Dst = 0;
  bits<24> Imm24 = 0;
  bits<3> Sub = 0;

  let Opcode = opcode;
  let Inst{33-27} = Dst;
  let Inst{26-3} = Imm24;
  let Inst{2-0} = Sub;
}
