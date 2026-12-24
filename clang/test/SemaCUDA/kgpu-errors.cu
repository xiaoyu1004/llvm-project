// RUN: %clang_cc1 -triple kgpu-unknown-none -aux-triple x86_64-unknown-linux-gnu \
// RUN:   -x cuda -fcuda-is-device -fkgpu-cuda -fsyntax-only -verify %s

#define __device__ __attribute__((device))
#define __global__ __attribute__((global))
#define __host__ __attribute__((host))

__host__ int host_only(); // expected-note {{candidate function not viable: call to __host__ function from __device__ function}}
__device__ int device_calls_host() { return host_only(); } // expected-error {{no matching function for call to 'host_only'}}

__device__ int recurse(int n) { return n ? recurse(n - 1) : 0; } // expected-error {{recursion is not supported in KGPU device code}}

__device__ int unknown() { return __builtin_kgpu_bogus(); } // expected-error {{use of undeclared identifier '__builtin_kgpu_bogus'}}

__global__ void bad_param(double x) {} // expected-error {{unsupported KGPU kernel parameter 1st of type 'double'}}
