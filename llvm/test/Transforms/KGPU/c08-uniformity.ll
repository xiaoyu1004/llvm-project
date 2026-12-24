; RUN: opt -mtriple=kgpu-unknown-none -passes='kgpu-uniformity-analysis,kgpu-prepare-simt,kgpu-lower-divergence' -S %s | FileCheck %s

target datalayout = "e-p:32:32-p1:32:32-p3:32:32-p4:32:32-p5:32:32-i64:64-v64:64-v128:128-n32-S64"
target triple = "kgpu-unknown-none"

define void @uniform_branch(i32 %n) #0 {
entry:
  %c = icmp sgt i32 %n, 10
  br i1 %c, label %then, label %end
then:
  br label %end
end:
  ret void
}

define void @divergent_branch() #0 {
entry:
  %tid = call i32 @llvm.kgpu.read.tid.x()
  %c = icmp ult i32 %tid, 16
  br i1 %c, label %then, label %end
then:
  br label %end
end:
  ret void
}

declare i32 @llvm.kgpu.read.tid.x()

attributes #0 = { "kgpu-kernel" }
!kgpu.kernels = !{!0, !1}
!0 = !{!"kgpu.kernel.v1", !"uniform_branch", ptr @uniform_branch, i32 1, i32 1}
!1 = !{!"kgpu.kernel.v1", !"divergent_branch", ptr @divergent_branch, i32 0, i32 0}

; CHECK-DAG: "kgpu.divergence"="per-lane-state-machine"
; CHECK-DAG: "kgpu.divergence"="uniform-branch"
; CHECK-DAG: "kgpu.uniformity"="varying"
; CHECK-DAG: "kgpu.uniformity"="warp-uniform"
; CHECK-DAG: !kgpu.uniformity = !{![[U:[0-9]+]], ![[D:[0-9]+]]}
; CHECK-DAG: ![[U]] = !{!"uniform_branch:uniform=1:uniform_cond=1:divergent_cond=0"}
; CHECK-DAG: ![[D]] = !{!"divergent_branch:uniform=0:uniform_cond=0:divergent_cond=1"}
