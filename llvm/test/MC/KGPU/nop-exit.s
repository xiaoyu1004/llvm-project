# RUN: rm -rf %t && split-file %s %t
# RUN: llvm-mc -triple=kgpu-unknown-none -mcpu=kgpu-v1 -show-encoding %t/ok.s | FileCheck %s --check-prefix=ENC
# RUN: llvm-mc -triple=kgpu-unknown-none -mcpu=kgpu-v1 --disassemble --hex %t/bytes.bin | FileCheck %s --check-prefix=DIS
# RUN: not llvm-mc -triple=kgpu-unknown-none -mcpu=kgpu-v2 %t/ok.s 2>&1 | FileCheck %s --check-prefix=CPU-ERROR
# RUN: not llvm-mc -triple=kgpu-unknown-none -mcpu=kgpu-v1 -show-encoding %t/bad-mnemonic.s 2>&1 | FileCheck %s --check-prefix=BAD-MNEMONIC
# RUN: not llvm-mc -triple=kgpu-unknown-none -mcpu=kgpu-v1 --disassemble --hex %t/bad-opcode.bin 2>&1 | FileCheck %s --check-prefix=BAD-OPCODE
# RUN: not llvm-mc -triple=kgpu-unknown-none -mcpu=kgpu-v1 --disassemble --hex %t/truncated.bin 2>&1 | FileCheck %s --check-prefix=TRUNCATED
# RUN: not llvm-mc -triple=kgpu-unknown-none -mcpu=kgpu-v1 --disassemble --hex %t/zeros.bin 2>&1 | FileCheck %s --check-prefix=BAD-ZERO
# RUN: not llvm-mc -triple=kgpu-unknown-none -mcpu=kgpu-v1 --disassemble --hex %t/unimplemented.bin 2>&1 | FileCheck %s --check-prefix=BAD-UNIMPL

#--- ok.s
# ENC: nop # encoding: [0x00,0x00,0x00,0xf8,0x03,0x0e,0xe0,0x17]
# ENC: exit # encoding: [0x00,0x00,0x00,0x00,0xd0,0x0e,0xe0,0x17]
nop
exit

#--- bytes.bin
000000f8030ee01700000000d00ee017
# DIS: {{^}}	nop
# DIS-NEXT: {{^}}	exit

#--- bad-mnemonic.s
# BAD-MNEMONIC: error: unrecognized instruction mnemonic
bogus

#--- bad-opcode.bin
# Opcode field is 0x7f (>= 64).
[000000f8ff0fe017]
# BAD-OPCODE: warning: invalid instruction encoding

#--- truncated.bin
# Only 4 bytes, K-ISA requires 8.
[00000000]
# TRUNCATED: warning: invalid instruction encoding

#--- zeros.bin
# All-zero bytes must not decode as NOP.
[0000000000000000]
# BAD-ZERO: warning: invalid instruction encoding

#--- unimplemented.bin
# Opcode 0x3f (SYS_CTRL_OP) with reserved subopcode 0xF.
[0f0000f8ff0ee017]
# BAD-UNIMPL: warning: invalid instruction encoding

#--- cpu-error.txt
# CPU-ERROR: LLVM ERROR: KGPU: unsupported CPU 'kgpu-v2', expected 'kgpu-v1'
