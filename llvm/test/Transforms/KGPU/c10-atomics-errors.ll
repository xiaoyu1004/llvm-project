; RUN: split-file %s %t
; RUN: not opt -mtriple=kgpu-unknown-none -passes='kgpu-lower-atomics-and-fences' -disable-output %t/cas.ll 2>&1 | FileCheck %s --check-prefix=CAS
; RUN: not opt -mtriple=kgpu-unknown-none -passes='kgpu-lower-atomics-and-fences' -disable-output %t/shared.ll 2>&1 | FileCheck %s --check-prefix=SHARED
; RUN: not opt -mtriple=kgpu-unknown-none -passes='kgpu-lower-atomics-and-fences' -disable-output %t/fence.ll 2>&1 | FileCheck %s --check-prefix=FENCE
; RUN: not opt -mtriple=kgpu-unknown-none -passes='kgpu-lower-atomics-and-fences' -disable-output %t/order.ll 2>&1 | FileCheck %s --check-prefix=ORDER
; RUN: not opt -mtriple=kgpu-unknown-none -passes='kgpu-lower-atomics-and-fences' -disable-output %t/cache.ll 2>&1 | FileCheck %s --check-prefix=CACHE

; CAS: KGPU: cmpxchg is not supported
; SHARED: KGPU: shared-memory atomicrmw is not supported
; FENCE: KGPU: system-scope fence is not supported
; ORDER: KGPU: seq_cst atomicrmw is not supported
; CACHE: KGPU: unsupported cache policy 'wt' on load

;--- cas.ll
target datalayout = "e-p:32:32-p1:32:32-p3:32:32-p4:32:32-p5:32:32-i64:64-v64:64-v128:128-n32-S64"
target triple = "kgpu-unknown-none"
@g = internal addrspace(1) global i32 0, align 4
define void @bad() #0 {
entry:
  %r = cmpxchg ptr addrspace(1) @g, i32 0, i32 1 syncscope("agent") monotonic monotonic
  ret void
}
attributes #0 = { "kgpu-kernel" }
!kgpu.kernels = !{!0}
!0 = !{!"kgpu.kernel.v1", !"bad", ptr @bad, i32 0, i32 0}

;--- shared.ll
target datalayout = "e-p:32:32-p1:32:32-p3:32:32-p4:32:32-p5:32:32-i64:64-v64:64-v128:128-n32-S64"
target triple = "kgpu-unknown-none"
@sm = internal addrspace(3) global i32 0, align 4
define void @bad() #0 {
entry:
  %r = atomicrmw add ptr addrspace(3) @sm, i32 1 syncscope("agent") monotonic
  ret void
}
attributes #0 = { "kgpu-kernel" }
!kgpu.kernels = !{!0}
!0 = !{!"kgpu.kernel.v1", !"bad", ptr @bad, i32 0, i32 0}

;--- fence.ll
target datalayout = "e-p:32:32-p1:32:32-p3:32:32-p4:32:32-p5:32:32-i64:64-v64:64-v128:128-n32-S64"
target triple = "kgpu-unknown-none"
define void @bad() #0 {
entry:
  fence syncscope("system") acquire
  ret void
}
attributes #0 = { "kgpu-kernel" }
!kgpu.kernels = !{!0}
!0 = !{!"kgpu.kernel.v1", !"bad", ptr @bad, i32 0, i32 0}

;--- order.ll
target datalayout = "e-p:32:32-p1:32:32-p3:32:32-p4:32:32-p5:32:32-i64:64-v64:64-v128:128-n32-S64"
target triple = "kgpu-unknown-none"
@g = internal addrspace(1) global i32 0, align 4
define void @bad() #0 {
entry:
  %r = atomicrmw add ptr addrspace(1) @g, i32 1 syncscope("agent") seq_cst
  ret void
}
attributes #0 = { "kgpu-kernel" }
!kgpu.kernels = !{!0}
!0 = !{!"kgpu.kernel.v1", !"bad", ptr @bad, i32 0, i32 0}

;--- cache.ll
target datalayout = "e-p:32:32-p1:32:32-p3:32:32-p4:32:32-p5:32:32-i64:64-v64:64-v128:128-n32-S64"
target triple = "kgpu-unknown-none"
@g = internal addrspace(1) global i32 0, align 4
define void @bad() #0 {
entry:
  %x = load i32, ptr addrspace(1) @g, align 4, !kgpu.cache !1
  ret void
}
attributes #0 = { "kgpu-kernel" }
!kgpu.kernels = !{!0}
!0 = !{!"kgpu.kernel.v1", !"bad", ptr @bad, i32 0, i32 0}
!1 = !{!"wt"}
