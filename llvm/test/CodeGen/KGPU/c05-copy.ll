; RUN: llc -mtriple=kgpu-unknown-none -mcpu=kgpu-v1 -verify-machineinstrs -filetype=asm %s -o - | FileCheck %s

target datalayout = "e-p:32:32-p1:32:32-p3:32:32-p4:32:32-p5:32:32-i64:64-v64:64-v128:128-n32-S64"
target triple = "kgpu-unknown-none"

define void @copy_kernel(ptr addrspace(1) %in, ptr addrspace(1) %out, i32 %n) #0 {
entry:
  %cid = call i32 @llvm.kgpu.read.ctaid.x()
  %ntid = call i32 @llvm.kgpu.read.ntid.x()
  %base = mul i32 %cid, %ntid
  %tid = call i32 @llvm.kgpu.read.tid.x()
  %idx = add i32 %base, %tid
  %cmp = icmp ult i32 %idx, %n
  br i1 %cmp, label %if.then, label %if.end

if.then:
  %src = getelementptr i32, ptr addrspace(1) %in, i32 %idx
  %v = load i32, ptr addrspace(1) %src, align 4
  %dst = getelementptr i32, ptr addrspace(1) %out, i32 %idx
  store i32 %v, ptr addrspace(1) %dst, align 4
  br label %if.end

if.end:
  ret void
}

declare i32 @llvm.kgpu.read.ctaid.x()
declare i32 @llvm.kgpu.read.ntid.x()
declare i32 @llvm.kgpu.read.tid.x()

attributes #0 = { "kgpu-kernel" }

!kgpu.kernels = !{!0}
!0 = !{!"kgpu.kernel.v1", !"copy_kernel", ptr @copy_kernel, i32 3, i32 12, !1, !2, !3}
!1 = !{i32 0, !"ptr", i32 0, i32 4, i32 4, i32 1}
!2 = !{i32 1, !"ptr", i32 4, i32 4, i32 4, i32 1}
!3 = !{i32 2, !"s32", i32 8, i32 4, i32 4, i32 0}

; CHECK: .entry copy_kernel
; CHECK-NEXT: .warps 2
; CHECK-NEXT: .regs 8
; CHECK-NEXT: .smem 0
; CHECK: S2UR UR3, SR_CTAID_X
; CHECK: ULDC UR4, [URZ + 11]
; CHECK: S2R R0, SR_TID_X
; CHECK: UIMAD UR3, UR3, UR4, URZ
; CHECK: ULDC UR2, [URZ + 2]
; CHECK: ULDC UR0, [URZ + 0]
; CHECK: IADD3 R0, R0, RZ, UR3
; CHECK: ULDC UR1, [URZ + 1]
; CHECK: ISETP.LT.U32 P0, R0, UR2, PT
; CHECK: @P0 SHF.I R1, R0, 2
; CHECK: @P0 SHF.I R0, R0, 2
; CHECK: @P0 LDG.UR.32 R1, [UR0 + R1 + 0]
; CHECK: @P0 STG.UR.32 R1, [UR1 + R0 + 0]
; CHECK: exit
; CHECK: .endentry
; CHECK-NOT: %v
; CHECK-NOT: # 
