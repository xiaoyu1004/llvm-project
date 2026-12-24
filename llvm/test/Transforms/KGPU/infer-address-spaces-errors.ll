; RUN: split-file %s %t
; RUN: not opt -mtriple=kgpu-unknown-none -passes='kgpu-device-pipeline' -disable-output %t/as0.ll 2>&1 | FileCheck %s --check-prefix=AS0
; RUN: not opt -mtriple=kgpu-unknown-none -passes='kgpu-verify-input,kgpu-infer-address-spaces' -disable-output %t/cast.ll 2>&1 | FileCheck %s --check-prefix=CAST

; AS0: error: KGPU: memory access through store pointer has unknown address space (AS0 generic pointer without proven provenance)
; CAST: error: KGPU: addrspacecast from unknown generic pointer (AS0 provenance not proven)

;--- as0.ll
target datalayout = "e-p:32:32-p1:32:32-p3:32:32-p4:32:32-p5:32:32-i64:64-v64:64-v128:128-n32-S64"
target triple = "kgpu-unknown-none"
define dso_local void @bad_as0(i32 %i) #0 {
entry:
  %p = inttoptr i32 %i to ptr
  store i32 1, ptr %p
  ret void
}
attributes #0 = { "kgpu-kernel" }
!kgpu.kernels = !{!0}
!0 = !{!"kgpu.kernel.v1", !"bad_as0", ptr @bad_as0, i32 1, i32 4, !1}
!1 = !{i32 0, !"u32", i32 0, i32 4, i32 4, i32 0}

;--- cast.ll
target datalayout = "e-p:32:32-p1:32:32-p3:32:32-p4:32:32-p5:32:32-i64:64-v64:64-v128:128-n32-S64"
target triple = "kgpu-unknown-none"
@out = addrspace(1) global i32 zeroinitializer
define dso_local void @bad_cast(i32 %i) #0 {
entry:
  %p = inttoptr i32 %i to ptr
  %q = addrspacecast ptr %p to ptr addrspace(1)
  store i32 1, ptr addrspace(1) %q
  ret void
}
attributes #0 = { "kgpu-kernel" }
!kgpu.kernels = !{!0}
!0 = !{!"kgpu.kernel.v1", !"bad_cast", ptr @bad_cast, i32 1, i32 4, !1}
!1 = !{i32 0, !"u32", i32 0, i32 4, i32 4, i32 0}