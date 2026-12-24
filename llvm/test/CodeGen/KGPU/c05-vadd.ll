; RUN: llc -mtriple=kgpu-unknown-none -mcpu=kgpu-v1 -verify-machineinstrs -filetype=asm %s -o - | FileCheck %s

target datalayout = "e-p:32:32-p1:32:32-p3:32:32-p4:32:32-p5:32:32-i64:64-v64:64-v128:128-n32-S64"
target triple = "kgpu-unknown-none"

define void @vadd(ptr addrspace(1) %A, ptr addrspace(1) %B, ptr addrspace(1) %C, i32 %n) #0 {
entry:
  %cid = call i32 @llvm.kgpu.read.ctaid.x()
  %ntid = call i32 @llvm.kgpu.read.ntid.x()
  %base = mul i32 %cid, %ntid
  %tid = call i32 @llvm.kgpu.read.tid.x()
  %idx = add i32 %base, %tid
  %cmp = icmp ult i32 %idx, %n
  br i1 %cmp, label %if.then, label %if.end

if.then:
  %pa = getelementptr float, ptr addrspace(1) %A, i32 %idx
  %va = load float, ptr addrspace(1) %pa, align 4
  %pb = getelementptr float, ptr addrspace(1) %B, i32 %idx
  %vb = load float, ptr addrspace(1) %pb, align 4
  %sum = fadd float %va, %vb
  %pc = getelementptr float, ptr addrspace(1) %C, i32 %idx
  store float %sum, ptr addrspace(1) %pc, align 4
  br label %if.end

if.end:
  ret void
}

declare i32 @llvm.kgpu.read.ctaid.x()
declare i32 @llvm.kgpu.read.ntid.x()
declare i32 @llvm.kgpu.read.tid.x()

attributes #0 = { "kgpu-kernel" }

!kgpu.kernels = !{!0}
!0 = !{!"kgpu.kernel.v1", !"vadd", ptr @vadd, i32 4, i32 16, !1, !2, !3, !4}
!1 = !{i32 0, !"ptr", i32 0, i32 4, i32 4, i32 1}
!2 = !{i32 1, !"ptr", i32 4, i32 4, i32 4, i32 1}
!3 = !{i32 2, !"ptr", i32 8, i32 4, i32 4, i32 1}
!4 = !{i32 3, !"u32", i32 12, i32 4, i32 4, i32 0}

; CHECK: .entry vadd
; CHECK-NEXT: .warps 2
; CHECK-NEXT: .regs 8
; CHECK-NEXT: .smem 0
; CHECK: ULDC UR0, [URZ + 0]
; CHECK: ULDC UR1, [URZ + 1]
; CHECK: ULDC UR2, [URZ + 2]
; CHECK: ULDC UR3, [URZ + 3]
; CHECK: S2UR UR4, SR_CTAID_X
; CHECK: ULDC UR5, [URZ + 11]
; CHECK: UIMAD UR4, UR4, UR5, URZ
; CHECK: S2R R0, SR_TID_X
; CHECK: IADD3 R0, R0, RZ, UR4
; CHECK: ISETP.LT.U32 P0, R0, UR3, PT
; CHECK: @P0 SHF.I R1, R0, 2
; CHECK: @P0 LDG.UR.32 R1, [UR0 + R1 + 0]
; CHECK: @P0 SHF.I R2, R0, 2
; CHECK: @P0 LDG.UR.32 R2, [UR1 + R2 + 0]
; CHECK: @P0 FADD R1, R1, R2
; CHECK: @P0 SHF.I R0, R0, 2
; CHECK: @P0 STG.UR.32 R1, [UR2 + R0 + 0]
; CHECK: exit
; CHECK: .endentry
; CHECK-NOT: %v
; CHECK-NOT: # 
