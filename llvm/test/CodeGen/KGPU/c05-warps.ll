; RUN: llc -mtriple=kgpu-unknown-none -mcpu=kgpu-v1 -verify-machineinstrs -filetype=asm %s -o - | FileCheck %s

target datalayout = "e-p:32:32-p1:32:32-p3:32:32-p4:32:32-p5:32:32-i64:64-v64:64-v128:128-n32-S64"
target triple = "kgpu-unknown-none"

define void @warp_override() #0 {
entry:
  ret void
}

attributes #0 = { "kgpu-kernel" "kgpu-warps"="4" }

!kgpu.kernels = !{!0}
!0 = !{!"kgpu.kernel.v1", !"warp_override", ptr @warp_override, i32 0, i32 0}

; CHECK: .entry warp_override
; CHECK-NEXT: .warps 4
; CHECK-NEXT: .regs 8
; CHECK-NEXT: .smem 0
; CHECK-NEXT: {{^}}	exit
; CHECK-NEXT: .endentry
