; RUN: opt -mtriple=kgpu-unknown-none -passes=kgpu-device-pipeline-o0 -S %s | FileCheck %s

target datalayout = "e-p:32:32-p1:32:32-p3:32:32-p4:32:32-p5:32:32-i64:64-v64:64-v128:128-n32-S64"
target triple = "kgpu-unknown-none"

define void @atom_ok(ptr addrspace(1) %p, ptr addrspace(1) %out) #0 {
entry:
  %old1 = atomicrmw add ptr addrspace(1) %p, i32 1 syncscope("agent") release
  %old2 = atomicrmw add ptr addrspace(1) %p, i32 2 syncscope("agent") acquire
  %old3 = atomicrmw umax ptr addrspace(1) %p, i32 3 syncscope("agent") acq_rel
  %old4 = atomicrmw xchg ptr addrspace(1) %p, i32 4 syncscope("agent") monotonic
  %v = load i32, ptr addrspace(1) %out, align 4, !kgpu.cache !5
  store i32 %old1, ptr addrspace(1) %out, align 4, !kgpu.cache !6
  fence syncscope("workgroup") release
  fence syncscope("agent") acquire
  ret void
}

attributes #0 = { "kgpu-kernel" }
!kgpu.kernels = !{!0}
!0 = !{!"kgpu.kernel.v1", !"atom_ok", ptr @atom_ok, i32 2, i32 8, !1, !2}
!1 = !{i32 0, !"ptr", i32 0, i32 4, i32 4, i32 1}
!2 = !{i32 1, !"ptr", i32 4, i32 4, i32 4, i32 1}
!5 = !{!"cg"}
!6 = !{!"wt"}

; CHECK: define {{.*}}void @atom_ok(
; CHECK: call void @llvm.kgpu.membar.gpu()
; CHECK: %old1 = atomicrmw add ptr addrspace(1) %{{.*}}, i32 1 syncscope("agent") monotonic
; CHECK: %old2 = atomicrmw add ptr addrspace(1) %{{.*}}, i32 2 syncscope("agent") monotonic
; CHECK: call void @llvm.kgpu.membar.gpu()
; CHECK: call void @llvm.kgpu.membar.gpu()
; CHECK: %old3 = atomicrmw umax ptr addrspace(1) %{{.*}}, i32 3 syncscope("agent") monotonic
; CHECK: call void @llvm.kgpu.membar.gpu()
; CHECK: %old4 = atomicrmw xchg ptr addrspace(1) %{{.*}}, i32 4 syncscope("agent") monotonic
; CHECK: %v = load i32, ptr addrspace(1) %{{.*}}, align 4, !kgpu.cache ![[CG:[0-9]+]]
; CHECK: store i32 %old1, ptr addrspace(1) %{{.*}}, align 4, !kgpu.cache ![[WT:[0-9]+]]
; CHECK: call void @llvm.kgpu.membar.cta()
; CHECK: call void @llvm.kgpu.membar.gpu()
; CHECK: ![[CG]] = !{!"cg"}
; CHECK: ![[WT]] = !{!"wt"}
