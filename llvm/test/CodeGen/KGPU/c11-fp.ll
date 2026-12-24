; RUN: llc -mtriple=kgpu-unknown-none -mcpu=kgpu-v1 -verify-machineinstrs -filetype=asm %s -o - | FileCheck %s

target datalayout = "e-p:32:32-p1:32:32-p3:32:32-p4:32:32-p5:32:32-i64:64-v64:64-v128:128-n32-S64"
target triple = "kgpu-unknown-none"

declare float @llvm.fma.f32(float, float, float)
declare float @llvm.minnum.f32(float, float)
declare float @llvm.maxnum.f32(float, float)
declare float @llvm.fabs.f32(float)
declare float @llvm.copysign.f32(float, float)
declare float @llvm.kgpu.mufu.f32(float, i32)
declare i32 @llvm.kgpu.read.tid.x()

define void @fp_kernel(ptr addrspace(1) %a, ptr addrspace(1) %b,
                       ptr addrspace(1) %out) #0 {
entry:
  %tid = call i32 @llvm.kgpu.read.tid.x()
  %pa = getelementptr float, ptr addrspace(1) %a, i32 %tid
  %x = load float, ptr addrspace(1) %pa, align 4
  %pb = getelementptr float, ptr addrspace(1) %b, i32 %tid
  %y = load float, ptr addrspace(1) %pb, align 4
  %sum = fadd float %x, %y
  %dif = fsub float %x, %y
  %mul = fmul float %x, %y
  %fus = call float @llvm.fma.f32(float %x, float %y, float %sum)
  %mn = call float @llvm.minnum.f32(float %x, float %y)
  %mx = call float @llvm.maxnum.f32(float %x, float %y)
  %ab = call float @llvm.fabs.f32(float %x)
  %cs = call float @llvm.copysign.f32(float %x, float %y)
  %il = fcmp olt float %x, 1.0
  %ig = fcmp ogt float %x, %y
  %ii = zext i1 %il to i32
  %jj = zext i1 %ig to i32
  %f2i = fptosi float %x to i32
  %f2u = fptoui float %y to i32
  %i2f = uitofp i32 %f2i to float
  %ex2 = call float @llvm.kgpu.mufu.f32(float %x, i32 0)
  %lg2 = call float @llvm.kgpu.mufu.f32(float %x, i32 1)
  %rcp = call float @llvm.kgpu.mufu.f32(float %x, i32 2)
  %rsq = call float @llvm.kgpu.mufu.f32(float %x, i32 3)
  %tanh = call float @llvm.kgpu.mufu.f32(float %x, i32 4)
  %sn = call float @llvm.kgpu.mufu.f32(float %x, i32 5)
  %cs2 = call float @llvm.kgpu.mufu.f32(float %x, i32 6)
  %acc0 = fadd float %sum, %dif
  %acc1 = fadd float %acc0, %mul
  %acc2 = fadd float %acc1, %fus
  %acc3 = fadd float %acc2, %mn
  %acc4 = fadd float %acc3, %mx
  %acc5 = fadd float %acc4, %ab
  %acc6 = fadd float %acc5, %cs
  %acc7 = fadd float %acc6, %i2f
  %acc8 = fadd float %acc7, %ex2
  %acc9 = fadd float %acc8, %lg2
  %acc10 = fadd float %acc9, %rcp
  %acc11 = fadd float %acc10, %rsq
  %acc12 = fadd float %acc11, %tanh
  %acc13 = fadd float %acc12, %sn
  %acc14 = fadd float %acc13, %cs2
  %pout = getelementptr float, ptr addrspace(1) %out, i32 %tid
  store float %acc14, ptr addrspace(1) %pout, align 4
  %pout2 = getelementptr i32, ptr addrspace(1) %out, i32 %tid
  store i32 %ii, ptr addrspace(1) %pout2, align 4
  %pout3 = getelementptr i32, ptr addrspace(1) %out, i32 %tid
  store i32 %jj, ptr addrspace(1) %pout3, align 4
  %pout4 = getelementptr i32, ptr addrspace(1) %out, i32 %tid
  store i32 %f2u, ptr addrspace(1) %pout4, align 4
  ret void
}

attributes #0 = { "kgpu-kernel" }
!kgpu.kernels = !{!0}
!0 = !{!"kgpu.kernel.v1", !"fp_kernel", ptr @fp_kernel, i32 3, i32 12, !1, !2, !3}
!1 = !{i32 0, !"ptr", i32 0, i32 4, i32 4, i32 1}
!2 = !{i32 1, !"ptr", i32 4, i32 4, i32 4, i32 1}
!3 = !{i32 2, !"ptr", i32 8, i32 4, i32 4, i32 1}

; CHECK-DAG: FADD
; CHECK-DAG: FADD {{.*}}-
; CHECK-DAG: FMUL
; CHECK-DAG: FFMA
; CHECK-DAG: FMNMX.MIN
; CHECK-DAG: FMNMX.MAX
; CHECK-DAG: FSETP.LT.I
; CHECK-DAG: FSETP.GT
; CHECK-DAG: F2I.S32.RTZ
; CHECK-DAG: F2I.U32.RTZ
; CHECK-DAG: I2F.U32
; CHECK-DAG: MUFU.EX2
; CHECK-DAG: MUFU.LG2
; CHECK-DAG: MUFU.RCP
; CHECK-DAG: MUFU.RSQ
; CHECK-DAG: MUFU.TANH
; CHECK-DAG: MUFU.SIN
; CHECK-DAG: MUFU.COS
; CHECK-NOT: @PT FADD
