; RUN: llc -mtriple=kgpu-unknown-none -mcpu=kgpu-v1 -verify-machineinstrs -filetype=asm %s -o - | FileCheck %s

target datalayout = "e-p:32:32-p1:32:32-p3:32:32-p4:32:32-p5:32:32-i64:64-v64:64-v128:128-n32-S64"
target triple = "kgpu-unknown-none"

declare i32 @llvm.kgpu.read.tid.x()

define void @bf16_kernel(ptr addrspace(1) %a, ptr addrspace(1) %out) #0 {
entry:
  %tid = call i32 @llvm.kgpu.read.tid.x()
  %pa = getelementptr float, ptr addrspace(1) %a, i32 %tid
  %x = load float, ptr addrspace(1) %pa, align 4
  %tr = fptrunc float %x to bfloat
  %ex = fpext bfloat %tr to float
  %pout = getelementptr float, ptr addrspace(1) %out, i32 %tid
  store float %ex, ptr addrspace(1) %pout, align 4
  ret void
}
attributes #0 = { "kgpu-kernel" }
!kgpu.kernels = !{!0}
!0 = !{!"kgpu.kernel.v1", !"bf16_kernel", ptr @bf16_kernel, i32 2, i32 8, !1, !2}
!1 = !{i32 0, !"ptr", i32 0, i32 4, i32 4, i32 1}
!2 = !{i32 1, !"ptr", i32 4, i32 4, i32 4, i32 1}

; CHECK: F2BF2
; CHECK: BF2F.LO
