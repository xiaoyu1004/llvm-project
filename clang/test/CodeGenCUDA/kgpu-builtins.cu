// RUN: %clang_cc1 -triple kgpu-unknown-none -aux-triple x86_64-unknown-linux-gnu \
// RUN:   -x cuda -fcuda-is-device -fkgpu-cuda -emit-llvm -o - %s | FileCheck %s

#define __device__ __attribute__((device))
#define __global__ __attribute__((global))

// CHECK: target datalayout = "e-p:32:32-p1:32:32-p3:32:32-p4:32:32-p5:32:32-i64:64-v64:64-v128:128-n32-S64"
// CHECK: target triple = "kgpu-unknown-none"
__global__ void kernel(unsigned int *out, unsigned int n) {
  unsigned int idx = __builtin_kgpu_read_ctaid_x() * __builtin_kgpu_read_ntid_x() +
                     __builtin_kgpu_read_tid_x();
  if (idx < n)
    out[idx] = idx;
}

// CHECK-LABEL: define dso_local void @_Z6kernelPjj
// CHECK: call i32 @llvm.kgpu.read.ctaid.x()
// CHECK: call i32 @llvm.kgpu.read.ntid.x()
// CHECK: call i32 @llvm.kgpu.read.tid.x()
// CHECK: "kgpu-kernel"
// CHECK: !kgpu.kernels = !{![[KERNEL:[0-9]+]]}
// CHECK: ![[KERNEL]] = !{!"kgpu.kernel.v1", !"kernel",
