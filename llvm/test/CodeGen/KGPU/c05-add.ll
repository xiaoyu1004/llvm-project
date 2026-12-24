; RUN: llc -mtriple=kgpu-unknown-none -mcpu=kgpu-v1 -verify-machineinstrs -filetype=asm %s -o - | FileCheck %s

target datalayout = "e-p:32:32-p1:32:32-p3:32:32-p4:32:32-p5:32:32-i64:64-v64:64-v128:128-n32-S64"
target triple = "kgpu-unknown-none"

define void @add_kernel(ptr addrspace(1) %a, ptr addrspace(1) %b, ptr addrspace(1) %out) #0 {
entry:
  %cid = call i32 @llvm.kgpu.read.ctaid.x()
  %ntid = call i32 @llvm.kgpu.read.ntid.x()
  %base = mul i32 %cid, %ntid
  %tid = call i32 @llvm.kgpu.read.tid.x()
  %idx = add i32 %base, %tid
  %pa = getelementptr i32, ptr addrspace(1) %a, i32 %idx
  %va = load i32, ptr addrspace(1) %pa, align 4
  %pb = getelementptr i32, ptr addrspace(1) %b, i32 %idx
  %vb = load i32, ptr addrspace(1) %pb, align 4
  %sum = add i32 %va, %vb
  %po = getelementptr i32, ptr addrspace(1) %out, i32 %idx
  store i32 %sum, ptr addrspace(1) %po, align 4
  ret void
}

declare i32 @llvm.kgpu.read.ctaid.x()
declare i32 @llvm.kgpu.read.ntid.x()
declare i32 @llvm.kgpu.read.tid.x()

attributes #0 = { "kgpu-kernel" }

!kgpu.kernels = !{!0}
!0 = !{!"kgpu.kernel.v1", !"add_kernel", ptr @add_kernel, i32 3, i32 12, !1, !2, !3}
!1 = !{i32 0, !"ptr", i32 0, i32 4, i32 4, i32 1}
!2 = !{i32 1, !"ptr", i32 4, i32 4, i32 4, i32 1}
!3 = !{i32 2, !"ptr", i32 8, i32 4, i32 4, i32 1}

; CHECK: .entry add_kernel
; CHECK-NEXT: .warps 2
; CHECK-NEXT: .regs 8
; CHECK-NEXT: .smem 0
; CHECK: ULDC UR0, [URZ + 0]
; CHECK: ULDC UR1, [URZ + 1]
; CHECK: ULDC UR2, [URZ + 2]
; CHECK: LDG.UR.32
; CHECK: LDG.UR.32
; CHECK: IADD3 R1, R1, R2, RZ
; CHECK: STG.UR.32
; CHECK: exit
; CHECK: .endentry
; CHECK-NOT: %v
; CHECK-NOT: # 
