; RUN: opt -mtriple=kgpu-unknown-none -passes=kgpu-device-pipeline-o0 -S %s | FileCheck %s

target datalayout = "e-p:32:32-p1:32:32-p3:32:32-p4:32:32-p5:32:32-i64:64-v64:64-v128:128-n32-S64"
target triple = "kgpu-unknown-none"

define void @warp_ok() #0 {
entry:
  %tid = call i32 @llvm.kgpu.read.tid.x()
  %pred = and i32 %tid, 1
  %ballot = call i32 @llvm.kgpu.vote.ballot(i32 -1, i32 %pred)
  %shfl = call i32 @llvm.kgpu.shfl.i32(i32 -1, i32 %ballot, i32 1, i32 32, i32 0)
  ret void
}

declare i32 @llvm.kgpu.read.tid.x()
declare i32 @llvm.kgpu.vote.ballot(i32, i32)
declare i32 @llvm.kgpu.shfl.i32(i32, i32, i32, i32, i32)
attributes #0 = { "kgpu-kernel" }
!kgpu.kernels = !{!0}
!0 = !{!"kgpu.kernel.v1", !"warp_ok", ptr @warp_ok, i32 0, i32 0}

; CHECK: define {{.*}}void @warp_ok() #{{[0-9]+}} {
; CHECK: %ballot = call i32 @llvm.kgpu.vote.ballot(i32 -1, i32 %pred)
; CHECK: %shfl = call i32 @llvm.kgpu.shfl.i32(i32 -1, i32 %ballot, i32 1, i32 32, i32 0)
; CHECK: attributes #{{[0-9]+}} = { {{.*}}"kgpu.divergence"="uniform-branch"{{.*}}"kgpu.uniformity"="warp-uniform"
