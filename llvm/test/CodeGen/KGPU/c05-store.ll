; RUN: llc -mtriple=kgpu-unknown-none -mcpu=kgpu-v1 -verify-machineinstrs -filetype=asm %s -o - | FileCheck %s

target datalayout = "e-p:32:32-p1:32:32-p3:32:32-p4:32:32-p5:32:32-i64:64-v64:64-v128:128-n32-S64"
target triple = "kgpu-unknown-none"

define void @store_tid(ptr addrspace(1) %out) #0 {
entry:
  %cid = call i32 @llvm.kgpu.read.ctaid.x()
  %ntid = call i32 @llvm.kgpu.read.ntid.x()
  %base = mul i32 %cid, %ntid
  %tid = call i32 @llvm.kgpu.read.tid.x()
  %idx = add i32 %base, %tid
  %addr = getelementptr i32, ptr addrspace(1) %out, i32 %idx
  store i32 %idx, ptr addrspace(1) %addr, align 4
  ret void
}

declare i32 @llvm.kgpu.read.ctaid.x()
declare i32 @llvm.kgpu.read.ntid.x()
declare i32 @llvm.kgpu.read.tid.x()

attributes #0 = { "kgpu-kernel" }

!kgpu.kernels = !{!0}
!0 = !{!"kgpu.kernel.v1", !"store_tid", ptr @store_tid, i32 1, i32 4, !1}
!1 = !{i32 0, !"ptr", i32 0, i32 4, i32 4, i32 1}

; CHECK: .entry store_tid
; CHECK-NEXT: .warps 2
; CHECK-NEXT: .regs 8
; CHECK-NEXT: .smem 0
; CHECK: S2UR UR1, SR_CTAID_X
; CHECK: ULDC UR2, [URZ + 11]
; CHECK: S2R R0, SR_TID_X
; CHECK: UIMAD UR1, UR1, UR2, URZ
; CHECK: ULDC UR0, [URZ + 0]
; CHECK: IADD3 R0, R0, RZ, UR1
; CHECK: SHF.I R1, R0, 2
; CHECK: STG.UR.32 R0, [UR0 + R1 + 0]
; CHECK: exit
; CHECK: .endentry
; CHECK-NOT: %v
; CHECK-NOT: # 
