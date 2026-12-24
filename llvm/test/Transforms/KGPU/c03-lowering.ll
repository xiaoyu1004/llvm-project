; RUN: opt -mtriple=kgpu-unknown-none -passes='kgpu-device-pipeline-o0' -S %S/Inputs/c03-empty.ll | FileCheck %s --check-prefix=EMPTY
; RUN: opt -mtriple=kgpu-unknown-none -passes='kgpu-device-pipeline-o0' -S %S/Inputs/c03-store_tid.ll | FileCheck %s --check-prefix=STORE
; RUN: opt -mtriple=kgpu-unknown-none -passes='kgpu-device-pipeline-o0' -S %S/Inputs/c03-vadd.ll | FileCheck %s --check-prefix=VADD
; RUN: opt -mtriple=kgpu-unknown-none -passes='kgpu-device-pipeline-o2' -S %S/Inputs/c03-vadd.ll | FileCheck %s --check-prefix=O2

EMPTY-LABEL: define dso_local void @_Z12empty_kernelv() #{{[0-9]+}} {
EMPTY-NOT: llvm.kgpu.param.load
EMPTY: ret void
EMPTY: !kgpu.kernels = !{![[K:[0-9]+]]}
EMPTY: ![[K]] = !{!"kgpu.kernel.v1", !"empty_kernel", ptr @_Z12empty_kernelv, i32 0, i32 0}

STORE-LABEL: define dso_local void @_Z9store_tidPj() #{{[0-9]+}} {
STORE: call i32 @llvm.kgpu.param.load.i32(i32 0)
STORE-NOT: param.load.i32(i32 8)
STORE: inttoptr i32 %{{[^ ]+}} to ptr addrspace(1)
STORE: alloca ptr addrspace(1), align 4, addrspace(5)
STORE: call noundef i32 @llvm.kgpu.read.ctaid.x()
STORE: call noundef i32 @llvm.kgpu.read.ntid.x()
STORE: call noundef i32 @llvm.kgpu.read.tid.x()
STORE: getelementptr inbounds nuw i32, ptr addrspace(1)
STORE: store i32 %{{[^ ]+}}, ptr addrspace(1)
STORE: call noundef i32 @llvm.kgpu.read.nctaid.y()
STORE: call noundef i32 @llvm.kgpu.read.ctaid.z()
STORE: call noundef i32 @llvm.kgpu.read.ntid.z()
STORE: call noundef i32 @llvm.kgpu.read.nctaid.x()
STORE: !kgpu.kernels = !{![[K1:[0-9]+]], ![[K2:[0-9]+]]}
STORE: ![[K1]] = !{!"kgpu.kernel.v1", !"store_tid", ptr @_Z9store_tidPj, i32 1, i32 4, !{{[0-9]+}}}
STORE: ![[K2]] = !{!"kgpu.kernel.v1", !"store_dim_products", ptr @_Z18store_dim_productsPj, i32 1, i32 4, !{{[0-9]+}}}

VADD-LABEL: define dso_local void @_Z4vaddPKfS0_Pfj() #{{[0-9]+}} {
VADD: call i32 @llvm.kgpu.param.load.i32(i32 0)
VADD: inttoptr i32 %{{[^ ]+}} to ptr addrspace(1)
VADD: call i32 @llvm.kgpu.param.load.i32(i32 1)
VADD: inttoptr i32 %{{[^ ]+}} to ptr addrspace(1)
VADD: call i32 @llvm.kgpu.param.load.i32(i32 2)
VADD: inttoptr i32 %{{[^ ]+}} to ptr addrspace(1)
VADD: call i32 @llvm.kgpu.param.load.i32(i32 3)
VADD: call noundef i32 @llvm.kgpu.read.ctaid.x()
VADD: call noundef i32 @llvm.kgpu.read.ntid.x()
VADD: call noundef i32 @llvm.kgpu.read.tid.x()
VADD: fadd contract float
VADD: store float %{{[^ ]+}}, ptr addrspace(1)
VADD-NOT: call {{.*}}@_Z
VADD: !kgpu.kernels = !{![[VK:[0-9]+]], !{{[0-9]+}}}
VADD: ![[VK]] = !{!"kgpu.kernel.v1", !"vadd", ptr @_Z4vaddPKfS0_Pfj, i32 4, i32 16, !{{[0-9]+}}, !{{[0-9]+}}, !{{[0-9]+}}, !{{[0-9]+}}}

O2-LABEL: define dso_local void @_Z4vaddPKfS0_Pfj() #{{[0-9]+}} {
O2-NOT: alloca
O2: call i32 @llvm.kgpu.param.load.i32(i32 0)
O2: call i32 @llvm.kgpu.param.load.i32(i32 1)
O2: call i32 @llvm.kgpu.param.load.i32(i32 2)
O2: call i32 @llvm.kgpu.param.load.i32(i32 3)
O2: fadd contract float
O2: store float %{{[^ ]+}}, ptr addrspace(1)
