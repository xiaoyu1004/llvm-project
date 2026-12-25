# RUN: rm -rf %t && split-file %s %t
# RUN: llvm-mc -triple=kgpu-unknown-none -mcpu=kgpu-v1 -show-encoding %t/all.s | FileCheck %s --check-prefix=ENC
# RUN: llvm-mc -triple=kgpu-unknown-none -mcpu=kgpu-v1 --disassemble --hex %t/all.bin | FileCheck %s --check-prefix=DIS
# RUN: not llvm-mc -triple=kgpu-unknown-none -mcpu=kgpu-v1 -show-encoding %t/bad-reg.s 2>&1 | FileCheck %s --check-prefix=BAD-REG
# RUN: not llvm-mc -triple=kgpu-unknown-none -mcpu=kgpu-v1 -show-encoding %t/bad-offset.s 2>&1 | FileCheck %s --check-prefix=BAD-OFFSET
# RUN: not llvm-mc -triple=kgpu-unknown-none -mcpu=kgpu-v1 -show-encoding %t/bad-mod.s 2>&1 | FileCheck %s --check-prefix=BAD-MOD

#--- all.s
uldc ur0, [urz + 0]
s2r r0, SR_TID_X
s2ur ur1, SR_CTAID_X
ur2r r1, ur1
r2ur ur2, r1
mov.i r2, 5
mov.i.u r3, 0x123456
iadd3 r4, r0, rz, ur1
iadd3 r5, r0, r1, rz
uiadd3 ur2, ur1, ur2, urz
uimad ur3, ur1, ur2, urz
shf.i r6, r0, 2
shf.i.shr.u32 r7, r0, 2
isetp.lt.u32 p0, r0, ur2, pt
fadd r7, r4, r5
ldg.32 r8, [r0 + 0]
ldg.ur.32 r9, [ur0 + r1 + 0]
stg.32 r8, [r0 + 0]
stg.ur.32 r9, [ur0 + r1 + 0]
exit
@P0 shf.i r1, r0, 2
s2ur ur1, sr_warpid

# ENC: ULDC UR0, [URZ + 0] # encoding: [0x00,0x00,0xf0,0x01,0xa4,0x0e,0xe0,0x17]
# ENC: S2R R0, SR_TID_X # encoding: [0x50,0x00,0x00,0x00,0x84,0x0e,0xe0,0x17]
# ENC: S2UR UR1, SR_CTAID_X # encoding: [0x20,0x00,0x00,0x08,0xac,0x0e,0xe0,0x17]
# ENC: UR2R R1, UR1 # encoding: [0x00,0x00,0x10,0x08,0x80,0x0e,0xe0,0x17]
# ENC: R2UR UR2, R1 # encoding: [0x00,0x00,0x10,0x10,0xb0,0x0e,0xe0,0x17]
# ENC: MOV.I R2, 5 # encoding: [0x28,0x00,0x00,0x10,0x78,0x0e,0xe0,0x17]
# ENC: MOV.I.U R3, 1193046 # encoding: [0xb1,0xa2,0x91,0x18,0x78,0x0e,0xe0,0x17]
# ENC: IADD3 R4, R0, RZ, UR1 # encoding: [0x41,0xe0,0x0f,0x20,0x38,0x0e,0xe0,0x17]
# ENC: IADD3 R5, R0, R1, RZ # encoding: [0xc0,0x3f,0x00,0x28,0x38,0x0e,0xe0,0x17]
# ENC: UIADD3 UR2, UR1, UR2, URZ # encoding: [0xc0,0x47,0x10,0x10,0x8c,0x0e,0xe0,0x17]
# ENC: UIMAD UR3, UR1, UR2, URZ # encoding: [0xc0,0x47,0x10,0x18,0x94,0x0e,0xe0,0x17]
# ENC: SHF.I R6, R0, 2 # encoding: [0x20,0x00,0x00,0x30,0x54,0x0e,0xe0,0x17]
# ENC: SHF.I.SHR.U32 R7, R0, 2 # encoding: [0x21,0x00,0x00,0x38,0x54,0x0e,0xe0,0x17]
# ENC: ISETP.LT.U32 P0, R0, UR2, PT # encoding: [0xd1,0x41,0x00,0x00,0x6c,0x0e,0xe0,0x17]
# ENC: FADD R7, R4, R5 # encoding: [0x40,0xe1,0x4f,0x38,0x08,0x0e,0xe0,0x17]
# ENC: LDG.32 R8, [R0 + 0] # encoding: [0x04,0x00,0x00,0x40,0xd4,0x0e,0xe0,0x17]
# ENC: LDG.UR.32 R9, [UR0 + R1 + 0] # encoding: [0x04,0x20,0x00,0x48,0xd8,0x0e,0xe0,0x17]
# ENC: STG.32 R8, [R0 + 0] # encoding: [0x04,0x00,0x00,0x40,0xdc,0x0e,0xe0,0x17]
# ENC: STG.UR.32 R9, [UR0 + R1 + 0] # encoding: [0x04,0x20,0x00,0x48,0xe0,0x0e,0xe0,0x17]
# ENC: exit # encoding: [0x00,0x00,0x00,0x00,0xd0,0x0e,0xe0,0x17]
# ENC: @P0 SHF.I R1, R0, 2 # encoding: [0x20,0x00,0x00,0x08,0x54,0x00,0xe0,0x17]
# ENC: S2UR UR1, SR_WARPID # encoding: [0x10,0x00,0x00,0x08,0xac,0x0e,0xe0,0x17]

#--- all.bin
0000f001a40ee01750000000840ee01720000008ac0ee01700001008800ee01700001010b00ee01728000010780ee017b1a29118780ee01741e00f20380ee017c03f0028380ee017c04710108c0ee017c0471018940ee01720000030540ee01721000038540ee017d14100006c0ee01740e14f38080ee01704000040d40ee01704200048d80ee01704000040dc0ee01704200048e00ee01700000000d00ee017200000085400e01710000008ac0ee017
# DIS: {{^}}	ULDC UR0, [URZ + 0]
# DIS-NEXT: {{^}}	S2R R0, SR_TID_X
# DIS-NEXT: {{^}}	S2UR UR1, SR_CTAID_X
# DIS-NEXT: {{^}}	UR2R R1, UR1
# DIS-NEXT: {{^}}	R2UR UR2, R1
# DIS-NEXT: {{^}}	MOV.I R2, 5
# DIS-NEXT: {{^}}	MOV.I.U R3, 1193046
# DIS-NEXT: {{^}}	IADD3 R4, R0, RZ, UR1
# DIS-NEXT: {{^}}	IADD3 R5, R0, R1, RZ
# DIS-NEXT: {{^}}	UIADD3 UR2, UR1, UR2, URZ
# DIS-NEXT: {{^}}	UIMAD UR3, UR1, UR2, URZ
# DIS-NEXT: {{^}}	SHF.I R6, R0, 2
# DIS-NEXT: {{^}}	SHF.I.SHR.U32 R7, R0, 2
# DIS-NEXT: {{^}}	ISETP.LT.U32 P0, R0, UR2, PT
# DIS-NEXT: {{^}}	FADD R7, R4, R5
# DIS-NEXT: {{^}}	LDG.32 R8, [R0 + 0]
# DIS-NEXT: {{^}}	LDG.UR.32 R9, [UR0 + R1 + 0]
# DIS-NEXT: {{^}}	STG.32 R8, [R0 + 0]
# DIS-NEXT: {{^}}	STG.UR.32 R9, [UR0 + R1 + 0]
# DIS-NEXT: {{^}}	exit
# DIS-NEXT: {{^}}@P0 SHF.I R1, R0, 2
# DIS-NEXT: {{^}}	S2UR UR1, SR_WARPID

#--- bad-reg.s
# BAD-REG: error: invalid operand for instruction 'iadd3'
iadd3 r0, r1, r128, rz

#--- bad-offset.s
# BAD-OFFSET: error: invalid operand for instruction 'uldc'
uldc ur0, [urz + 2048]

#--- bad-mod.s
# BAD-MOD: error: invalid operand for instruction 'ldg.16'
ldg.16 r0, [r1 + 0]
