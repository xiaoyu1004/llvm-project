; RUN: llc -mtriple=kgpu-unknown-none -mcpu=kgpu-v1 -verify-machineinstrs -filetype=asm %s -o - | FileCheck %s

target datalayout = "e-p:32:32-p1:32:32-p3:32:32-p4:32:32-p5:32:32-i64:64-v64:64-v128:128-n32-S64"
target triple = "kgpu-unknown-none"

@g = addrspace(1) global i32 5, align 4
@c = addrspace(4) constant [2 x i32] [i32 1, i32 2], align 4

define void @globals_tid(ptr addrspace(1) %out) #0 {
entry:
  %tid = call i32 @llvm.kgpu.read.tid.x()
  %gv = load i32, ptr addrspace(1) @g, align 4
  %sel = and i32 %tid, 1
  %cp = getelementptr [2 x i32], ptr addrspace(4) @c, i32 0, i32 %sel
  %cv = load i32, ptr addrspace(4) %cp, align 4
  %sum = add i32 %gv, %cv
  %dst = getelementptr i32, ptr addrspace(1) %out, i32 %tid
  store i32 %sum, ptr addrspace(1) %dst, align 4
  ret void
}

declare i32 @llvm.kgpu.read.tid.x()

attributes #0 = { "kgpu-kernel" }

!kgpu.kernels = !{!0}
!0 = !{!"kgpu.kernel.v1", !"globals_tid", ptr @globals_tid, i32 1, i32 4, !1}
!1 = !{i32 0, !"ptr", i32 0, i32 4, i32 4, i32 1}

; CHECK: .entry globals_tid
; CHECK-NEXT: .warps 2
; CHECK-NEXT: .regs 8
; CHECK-NEXT: .smem 0
; CHECK-NEXT: .hidden 1
; CHECK: S2R R0, SR_TID_X
; CHECK: ULDC UR{{[0-9]+}}, [URZ + 1]
; CHECK-DAG: LDG.UR.32
; CHECK-DAG: LOP.I.AND
; CHECK: STG.UR.32
; CHECK: exit
