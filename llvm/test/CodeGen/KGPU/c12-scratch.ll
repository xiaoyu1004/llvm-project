; RUN: llc -mtriple=kgpu-unknown-none -mcpu=kgpu-v1 -verify-machineinstrs -filetype=asm %s -o - | FileCheck %s

; ModuleID = '/tmp/c10t/spill.raw.ll'
source_filename = "tests/compiler/c12/spill.cu"
target datalayout = "e-p:32:32-p1:32:32-p3:32:32-p4:32:32-p5:32:32-i64:64-v64:64-v128:128-n32-S64"
target triple = "kgpu-unknown-none"

%struct.__kgpu_builtin_threadIdx_t = type { i8 }

@threadIdx = extern_weak addrspace(1) global %struct.__kgpu_builtin_threadIdx_t, align 1
@llvm.used = appending global [1 x ptr] [ptr @spill_kernel], section "llvm.metadata"

; Function Attrs: nounwind memory(none)
declare i32 @llvm.kgpu.read.tid.x() #0

; Function Attrs: nounwind
declare void @llvm.kgpu.membar.gpu() #1

; Function Attrs: nounwind
declare void @llvm.kgpu.membar.cta() #1

; Function Attrs: nounwind memory(none)
declare i32 @llvm.kgpu.param.load.i32(i32) #0

; Function Attrs: convergent mustprogress noinline norecurse nounwind
define dso_local void @spill_kernel() #2 {
entry:
  %kgpu.param = call i32 @llvm.kgpu.param.load.i32(i32 0)
  %kgpu.param1 = call i32 @llvm.kgpu.param.load.i32(i32 1)
  %kgpu.param3 = call i32 @llvm.kgpu.param.load.i32(i32 2)
  %kgpu.read.i = call noundef i32 @llvm.kgpu.read.tid.x()
  %cmp = icmp ult i32 %kgpu.read.i, %kgpu.param3
  br i1 %cmp, label %if.then, label %if.end

if.then:                                          ; preds = %entry
  %kgpu.arg.ptr2 = inttoptr i32 %kgpu.param1 to ptr addrspace(1)
  %kgpu.arg.ptr = inttoptr i32 %kgpu.param to ptr addrspace(1)
  %mul = mul i32 %kgpu.read.i, 130
  %arrayidx = getelementptr inbounds nuw float, ptr addrspace(1) %kgpu.arg.ptr, i32 %mul
  %0 = load volatile float, ptr addrspace(1) %arrayidx, align 4
  %add1 = or disjoint i32 %mul, 1
  %arrayidx2 = getelementptr inbounds nuw float, ptr addrspace(1) %kgpu.arg.ptr, i32 %add1
  %1 = load volatile float, ptr addrspace(1) %arrayidx2, align 4
  %arrayidx4 = getelementptr i8, ptr addrspace(1) %arrayidx, i32 8
  %2 = load volatile float, ptr addrspace(1) %arrayidx4, align 4
  %arrayidx6 = getelementptr i8, ptr addrspace(1) %arrayidx, i32 12
  %3 = load volatile float, ptr addrspace(1) %arrayidx6, align 4
  %arrayidx8 = getelementptr i8, ptr addrspace(1) %arrayidx, i32 16
  %4 = load volatile float, ptr addrspace(1) %arrayidx8, align 4
  %arrayidx10 = getelementptr i8, ptr addrspace(1) %arrayidx, i32 20
  %5 = load volatile float, ptr addrspace(1) %arrayidx10, align 4
  %arrayidx12 = getelementptr i8, ptr addrspace(1) %arrayidx, i32 24
  %6 = load volatile float, ptr addrspace(1) %arrayidx12, align 4
  %arrayidx14 = getelementptr i8, ptr addrspace(1) %arrayidx, i32 28
  %7 = load volatile float, ptr addrspace(1) %arrayidx14, align 4
  %arrayidx16 = getelementptr i8, ptr addrspace(1) %arrayidx, i32 32
  %8 = load volatile float, ptr addrspace(1) %arrayidx16, align 4
  %arrayidx18 = getelementptr i8, ptr addrspace(1) %arrayidx, i32 36
  %9 = load volatile float, ptr addrspace(1) %arrayidx18, align 4
  %arrayidx20 = getelementptr i8, ptr addrspace(1) %arrayidx, i32 40
  %10 = load volatile float, ptr addrspace(1) %arrayidx20, align 4
  %arrayidx22 = getelementptr i8, ptr addrspace(1) %arrayidx, i32 44
  %11 = load volatile float, ptr addrspace(1) %arrayidx22, align 4
  %arrayidx24 = getelementptr i8, ptr addrspace(1) %arrayidx, i32 48
  %12 = load volatile float, ptr addrspace(1) %arrayidx24, align 4
  %arrayidx26 = getelementptr i8, ptr addrspace(1) %arrayidx, i32 52
  %13 = load volatile float, ptr addrspace(1) %arrayidx26, align 4
  %arrayidx28 = getelementptr i8, ptr addrspace(1) %arrayidx, i32 56
  %14 = load volatile float, ptr addrspace(1) %arrayidx28, align 4
  %arrayidx30 = getelementptr i8, ptr addrspace(1) %arrayidx, i32 60
  %15 = load volatile float, ptr addrspace(1) %arrayidx30, align 4
  %arrayidx32 = getelementptr i8, ptr addrspace(1) %arrayidx, i32 64
  %16 = load volatile float, ptr addrspace(1) %arrayidx32, align 4
  %arrayidx34 = getelementptr i8, ptr addrspace(1) %arrayidx, i32 68
  %17 = load volatile float, ptr addrspace(1) %arrayidx34, align 4
  %arrayidx36 = getelementptr i8, ptr addrspace(1) %arrayidx, i32 72
  %18 = load volatile float, ptr addrspace(1) %arrayidx36, align 4
  %arrayidx38 = getelementptr i8, ptr addrspace(1) %arrayidx, i32 76
  %19 = load volatile float, ptr addrspace(1) %arrayidx38, align 4
  %arrayidx40 = getelementptr i8, ptr addrspace(1) %arrayidx, i32 80
  %20 = load volatile float, ptr addrspace(1) %arrayidx40, align 4
  %arrayidx42 = getelementptr i8, ptr addrspace(1) %arrayidx, i32 84
  %21 = load volatile float, ptr addrspace(1) %arrayidx42, align 4
  %arrayidx44 = getelementptr i8, ptr addrspace(1) %arrayidx, i32 88
  %22 = load volatile float, ptr addrspace(1) %arrayidx44, align 4
  %arrayidx46 = getelementptr i8, ptr addrspace(1) %arrayidx, i32 92
  %23 = load volatile float, ptr addrspace(1) %arrayidx46, align 4
  %arrayidx48 = getelementptr i8, ptr addrspace(1) %arrayidx, i32 96
  %24 = load volatile float, ptr addrspace(1) %arrayidx48, align 4
  %arrayidx50 = getelementptr i8, ptr addrspace(1) %arrayidx, i32 100
  %25 = load volatile float, ptr addrspace(1) %arrayidx50, align 4
  %arrayidx52 = getelementptr i8, ptr addrspace(1) %arrayidx, i32 104
  %26 = load volatile float, ptr addrspace(1) %arrayidx52, align 4
  %arrayidx54 = getelementptr i8, ptr addrspace(1) %arrayidx, i32 108
  %27 = load volatile float, ptr addrspace(1) %arrayidx54, align 4
  %arrayidx56 = getelementptr i8, ptr addrspace(1) %arrayidx, i32 112
  %28 = load volatile float, ptr addrspace(1) %arrayidx56, align 4
  %arrayidx58 = getelementptr i8, ptr addrspace(1) %arrayidx, i32 116
  %29 = load volatile float, ptr addrspace(1) %arrayidx58, align 4
  %arrayidx60 = getelementptr i8, ptr addrspace(1) %arrayidx, i32 120
  %30 = load volatile float, ptr addrspace(1) %arrayidx60, align 4
  %arrayidx62 = getelementptr i8, ptr addrspace(1) %arrayidx, i32 124
  %31 = load volatile float, ptr addrspace(1) %arrayidx62, align 4
  %arrayidx64 = getelementptr i8, ptr addrspace(1) %arrayidx, i32 128
  %32 = load volatile float, ptr addrspace(1) %arrayidx64, align 4
  %arrayidx66 = getelementptr i8, ptr addrspace(1) %arrayidx, i32 132
  %33 = load volatile float, ptr addrspace(1) %arrayidx66, align 4
  %arrayidx68 = getelementptr i8, ptr addrspace(1) %arrayidx, i32 136
  %34 = load volatile float, ptr addrspace(1) %arrayidx68, align 4
  %arrayidx70 = getelementptr i8, ptr addrspace(1) %arrayidx, i32 140
  %35 = load volatile float, ptr addrspace(1) %arrayidx70, align 4
  %arrayidx72 = getelementptr i8, ptr addrspace(1) %arrayidx, i32 144
  %36 = load volatile float, ptr addrspace(1) %arrayidx72, align 4
  %arrayidx74 = getelementptr i8, ptr addrspace(1) %arrayidx, i32 148
  %37 = load volatile float, ptr addrspace(1) %arrayidx74, align 4
  %arrayidx76 = getelementptr i8, ptr addrspace(1) %arrayidx, i32 152
  %38 = load volatile float, ptr addrspace(1) %arrayidx76, align 4
  %arrayidx78 = getelementptr i8, ptr addrspace(1) %arrayidx, i32 156
  %39 = load volatile float, ptr addrspace(1) %arrayidx78, align 4
  %arrayidx80 = getelementptr i8, ptr addrspace(1) %arrayidx, i32 160
  %40 = load volatile float, ptr addrspace(1) %arrayidx80, align 4
  %arrayidx82 = getelementptr i8, ptr addrspace(1) %arrayidx, i32 164
  %41 = load volatile float, ptr addrspace(1) %arrayidx82, align 4
  %arrayidx84 = getelementptr i8, ptr addrspace(1) %arrayidx, i32 168
  %42 = load volatile float, ptr addrspace(1) %arrayidx84, align 4
  %arrayidx86 = getelementptr i8, ptr addrspace(1) %arrayidx, i32 172
  %43 = load volatile float, ptr addrspace(1) %arrayidx86, align 4
  %arrayidx88 = getelementptr i8, ptr addrspace(1) %arrayidx, i32 176
  %44 = load volatile float, ptr addrspace(1) %arrayidx88, align 4
  %arrayidx90 = getelementptr i8, ptr addrspace(1) %arrayidx, i32 180
  %45 = load volatile float, ptr addrspace(1) %arrayidx90, align 4
  %arrayidx92 = getelementptr i8, ptr addrspace(1) %arrayidx, i32 184
  %46 = load volatile float, ptr addrspace(1) %arrayidx92, align 4
  %arrayidx94 = getelementptr i8, ptr addrspace(1) %arrayidx, i32 188
  %47 = load volatile float, ptr addrspace(1) %arrayidx94, align 4
  %arrayidx96 = getelementptr i8, ptr addrspace(1) %arrayidx, i32 192
  %48 = load volatile float, ptr addrspace(1) %arrayidx96, align 4
  %arrayidx98 = getelementptr i8, ptr addrspace(1) %arrayidx, i32 196
  %49 = load volatile float, ptr addrspace(1) %arrayidx98, align 4
  %arrayidx100 = getelementptr i8, ptr addrspace(1) %arrayidx, i32 200
  %50 = load volatile float, ptr addrspace(1) %arrayidx100, align 4
  %arrayidx102 = getelementptr i8, ptr addrspace(1) %arrayidx, i32 204
  %51 = load volatile float, ptr addrspace(1) %arrayidx102, align 4
  %arrayidx104 = getelementptr i8, ptr addrspace(1) %arrayidx, i32 208
  %52 = load volatile float, ptr addrspace(1) %arrayidx104, align 4
  %arrayidx106 = getelementptr i8, ptr addrspace(1) %arrayidx, i32 212
  %53 = load volatile float, ptr addrspace(1) %arrayidx106, align 4
  %arrayidx108 = getelementptr i8, ptr addrspace(1) %arrayidx, i32 216
  %54 = load volatile float, ptr addrspace(1) %arrayidx108, align 4
  %arrayidx110 = getelementptr i8, ptr addrspace(1) %arrayidx, i32 220
  %55 = load volatile float, ptr addrspace(1) %arrayidx110, align 4
  %arrayidx112 = getelementptr i8, ptr addrspace(1) %arrayidx, i32 224
  %56 = load volatile float, ptr addrspace(1) %arrayidx112, align 4
  %arrayidx114 = getelementptr i8, ptr addrspace(1) %arrayidx, i32 228
  %57 = load volatile float, ptr addrspace(1) %arrayidx114, align 4
  %arrayidx116 = getelementptr i8, ptr addrspace(1) %arrayidx, i32 232
  %58 = load volatile float, ptr addrspace(1) %arrayidx116, align 4
  %arrayidx118 = getelementptr i8, ptr addrspace(1) %arrayidx, i32 236
  %59 = load volatile float, ptr addrspace(1) %arrayidx118, align 4
  %arrayidx120 = getelementptr i8, ptr addrspace(1) %arrayidx, i32 240
  %60 = load volatile float, ptr addrspace(1) %arrayidx120, align 4
  %arrayidx122 = getelementptr i8, ptr addrspace(1) %arrayidx, i32 244
  %61 = load volatile float, ptr addrspace(1) %arrayidx122, align 4
  %arrayidx124 = getelementptr i8, ptr addrspace(1) %arrayidx, i32 248
  %62 = load volatile float, ptr addrspace(1) %arrayidx124, align 4
  %arrayidx126 = getelementptr i8, ptr addrspace(1) %arrayidx, i32 252
  %63 = load volatile float, ptr addrspace(1) %arrayidx126, align 4
  %arrayidx128 = getelementptr i8, ptr addrspace(1) %arrayidx, i32 256
  %64 = load volatile float, ptr addrspace(1) %arrayidx128, align 4
  %arrayidx130 = getelementptr i8, ptr addrspace(1) %arrayidx, i32 260
  %65 = load volatile float, ptr addrspace(1) %arrayidx130, align 4
  %arrayidx132 = getelementptr i8, ptr addrspace(1) %arrayidx, i32 264
  %66 = load volatile float, ptr addrspace(1) %arrayidx132, align 4
  %arrayidx134 = getelementptr i8, ptr addrspace(1) %arrayidx, i32 268
  %67 = load volatile float, ptr addrspace(1) %arrayidx134, align 4
  %arrayidx136 = getelementptr i8, ptr addrspace(1) %arrayidx, i32 272
  %68 = load volatile float, ptr addrspace(1) %arrayidx136, align 4
  %arrayidx138 = getelementptr i8, ptr addrspace(1) %arrayidx, i32 276
  %69 = load volatile float, ptr addrspace(1) %arrayidx138, align 4
  %arrayidx140 = getelementptr i8, ptr addrspace(1) %arrayidx, i32 280
  %70 = load volatile float, ptr addrspace(1) %arrayidx140, align 4
  %arrayidx142 = getelementptr i8, ptr addrspace(1) %arrayidx, i32 284
  %71 = load volatile float, ptr addrspace(1) %arrayidx142, align 4
  %arrayidx144 = getelementptr i8, ptr addrspace(1) %arrayidx, i32 288
  %72 = load volatile float, ptr addrspace(1) %arrayidx144, align 4
  %arrayidx146 = getelementptr i8, ptr addrspace(1) %arrayidx, i32 292
  %73 = load volatile float, ptr addrspace(1) %arrayidx146, align 4
  %arrayidx148 = getelementptr i8, ptr addrspace(1) %arrayidx, i32 296
  %74 = load volatile float, ptr addrspace(1) %arrayidx148, align 4
  %arrayidx150 = getelementptr i8, ptr addrspace(1) %arrayidx, i32 300
  %75 = load volatile float, ptr addrspace(1) %arrayidx150, align 4
  %arrayidx152 = getelementptr i8, ptr addrspace(1) %arrayidx, i32 304
  %76 = load volatile float, ptr addrspace(1) %arrayidx152, align 4
  %arrayidx154 = getelementptr i8, ptr addrspace(1) %arrayidx, i32 308
  %77 = load volatile float, ptr addrspace(1) %arrayidx154, align 4
  %arrayidx156 = getelementptr i8, ptr addrspace(1) %arrayidx, i32 312
  %78 = load volatile float, ptr addrspace(1) %arrayidx156, align 4
  %arrayidx158 = getelementptr i8, ptr addrspace(1) %arrayidx, i32 316
  %79 = load volatile float, ptr addrspace(1) %arrayidx158, align 4
  %arrayidx160 = getelementptr i8, ptr addrspace(1) %arrayidx, i32 320
  %80 = load volatile float, ptr addrspace(1) %arrayidx160, align 4
  %arrayidx162 = getelementptr i8, ptr addrspace(1) %arrayidx, i32 324
  %81 = load volatile float, ptr addrspace(1) %arrayidx162, align 4
  %arrayidx164 = getelementptr i8, ptr addrspace(1) %arrayidx, i32 328
  %82 = load volatile float, ptr addrspace(1) %arrayidx164, align 4
  %arrayidx166 = getelementptr i8, ptr addrspace(1) %arrayidx, i32 332
  %83 = load volatile float, ptr addrspace(1) %arrayidx166, align 4
  %arrayidx168 = getelementptr i8, ptr addrspace(1) %arrayidx, i32 336
  %84 = load volatile float, ptr addrspace(1) %arrayidx168, align 4
  %arrayidx170 = getelementptr i8, ptr addrspace(1) %arrayidx, i32 340
  %85 = load volatile float, ptr addrspace(1) %arrayidx170, align 4
  %arrayidx172 = getelementptr i8, ptr addrspace(1) %arrayidx, i32 344
  %86 = load volatile float, ptr addrspace(1) %arrayidx172, align 4
  %arrayidx174 = getelementptr i8, ptr addrspace(1) %arrayidx, i32 348
  %87 = load volatile float, ptr addrspace(1) %arrayidx174, align 4
  %arrayidx176 = getelementptr i8, ptr addrspace(1) %arrayidx, i32 352
  %88 = load volatile float, ptr addrspace(1) %arrayidx176, align 4
  %arrayidx178 = getelementptr i8, ptr addrspace(1) %arrayidx, i32 356
  %89 = load volatile float, ptr addrspace(1) %arrayidx178, align 4
  %arrayidx180 = getelementptr i8, ptr addrspace(1) %arrayidx, i32 360
  %90 = load volatile float, ptr addrspace(1) %arrayidx180, align 4
  %arrayidx182 = getelementptr i8, ptr addrspace(1) %arrayidx, i32 364
  %91 = load volatile float, ptr addrspace(1) %arrayidx182, align 4
  %arrayidx184 = getelementptr i8, ptr addrspace(1) %arrayidx, i32 368
  %92 = load volatile float, ptr addrspace(1) %arrayidx184, align 4
  %arrayidx186 = getelementptr i8, ptr addrspace(1) %arrayidx, i32 372
  %93 = load volatile float, ptr addrspace(1) %arrayidx186, align 4
  %arrayidx188 = getelementptr i8, ptr addrspace(1) %arrayidx, i32 376
  %94 = load volatile float, ptr addrspace(1) %arrayidx188, align 4
  %arrayidx190 = getelementptr i8, ptr addrspace(1) %arrayidx, i32 380
  %95 = load volatile float, ptr addrspace(1) %arrayidx190, align 4
  %arrayidx192 = getelementptr i8, ptr addrspace(1) %arrayidx, i32 384
  %96 = load volatile float, ptr addrspace(1) %arrayidx192, align 4
  %arrayidx194 = getelementptr i8, ptr addrspace(1) %arrayidx, i32 388
  %97 = load volatile float, ptr addrspace(1) %arrayidx194, align 4
  %arrayidx196 = getelementptr i8, ptr addrspace(1) %arrayidx, i32 392
  %98 = load volatile float, ptr addrspace(1) %arrayidx196, align 4
  %arrayidx198 = getelementptr i8, ptr addrspace(1) %arrayidx, i32 396
  %99 = load volatile float, ptr addrspace(1) %arrayidx198, align 4
  %arrayidx200 = getelementptr i8, ptr addrspace(1) %arrayidx, i32 400
  %100 = load volatile float, ptr addrspace(1) %arrayidx200, align 4
  %arrayidx202 = getelementptr i8, ptr addrspace(1) %arrayidx, i32 404
  %101 = load volatile float, ptr addrspace(1) %arrayidx202, align 4
  %arrayidx204 = getelementptr i8, ptr addrspace(1) %arrayidx, i32 408
  %102 = load volatile float, ptr addrspace(1) %arrayidx204, align 4
  %arrayidx206 = getelementptr i8, ptr addrspace(1) %arrayidx, i32 412
  %103 = load volatile float, ptr addrspace(1) %arrayidx206, align 4
  %arrayidx208 = getelementptr i8, ptr addrspace(1) %arrayidx, i32 416
  %104 = load volatile float, ptr addrspace(1) %arrayidx208, align 4
  %arrayidx210 = getelementptr i8, ptr addrspace(1) %arrayidx, i32 420
  %105 = load volatile float, ptr addrspace(1) %arrayidx210, align 4
  %arrayidx212 = getelementptr i8, ptr addrspace(1) %arrayidx, i32 424
  %106 = load volatile float, ptr addrspace(1) %arrayidx212, align 4
  %arrayidx214 = getelementptr i8, ptr addrspace(1) %arrayidx, i32 428
  %107 = load volatile float, ptr addrspace(1) %arrayidx214, align 4
  %arrayidx216 = getelementptr i8, ptr addrspace(1) %arrayidx, i32 432
  %108 = load volatile float, ptr addrspace(1) %arrayidx216, align 4
  %arrayidx218 = getelementptr i8, ptr addrspace(1) %arrayidx, i32 436
  %109 = load volatile float, ptr addrspace(1) %arrayidx218, align 4
  %arrayidx220 = getelementptr i8, ptr addrspace(1) %arrayidx, i32 440
  %110 = load volatile float, ptr addrspace(1) %arrayidx220, align 4
  %arrayidx222 = getelementptr i8, ptr addrspace(1) %arrayidx, i32 444
  %111 = load volatile float, ptr addrspace(1) %arrayidx222, align 4
  %arrayidx224 = getelementptr i8, ptr addrspace(1) %arrayidx, i32 448
  %112 = load volatile float, ptr addrspace(1) %arrayidx224, align 4
  %arrayidx226 = getelementptr i8, ptr addrspace(1) %arrayidx, i32 452
  %113 = load volatile float, ptr addrspace(1) %arrayidx226, align 4
  %arrayidx228 = getelementptr i8, ptr addrspace(1) %arrayidx, i32 456
  %114 = load volatile float, ptr addrspace(1) %arrayidx228, align 4
  %arrayidx230 = getelementptr i8, ptr addrspace(1) %arrayidx, i32 460
  %115 = load volatile float, ptr addrspace(1) %arrayidx230, align 4
  %arrayidx232 = getelementptr i8, ptr addrspace(1) %arrayidx, i32 464
  %116 = load volatile float, ptr addrspace(1) %arrayidx232, align 4
  %arrayidx234 = getelementptr i8, ptr addrspace(1) %arrayidx, i32 468
  %117 = load volatile float, ptr addrspace(1) %arrayidx234, align 4
  %arrayidx236 = getelementptr i8, ptr addrspace(1) %arrayidx, i32 472
  %118 = load volatile float, ptr addrspace(1) %arrayidx236, align 4
  %arrayidx238 = getelementptr i8, ptr addrspace(1) %arrayidx, i32 476
  %119 = load volatile float, ptr addrspace(1) %arrayidx238, align 4
  %arrayidx240 = getelementptr i8, ptr addrspace(1) %arrayidx, i32 480
  %120 = load volatile float, ptr addrspace(1) %arrayidx240, align 4
  %arrayidx242 = getelementptr i8, ptr addrspace(1) %arrayidx, i32 484
  %121 = load volatile float, ptr addrspace(1) %arrayidx242, align 4
  %arrayidx244 = getelementptr i8, ptr addrspace(1) %arrayidx, i32 488
  %122 = load volatile float, ptr addrspace(1) %arrayidx244, align 4
  %arrayidx246 = getelementptr i8, ptr addrspace(1) %arrayidx, i32 492
  %123 = load volatile float, ptr addrspace(1) %arrayidx246, align 4
  %arrayidx248 = getelementptr i8, ptr addrspace(1) %arrayidx, i32 496
  %124 = load volatile float, ptr addrspace(1) %arrayidx248, align 4
  %arrayidx250 = getelementptr i8, ptr addrspace(1) %arrayidx, i32 500
  %125 = load volatile float, ptr addrspace(1) %arrayidx250, align 4
  %arrayidx252 = getelementptr i8, ptr addrspace(1) %arrayidx, i32 504
  %126 = load volatile float, ptr addrspace(1) %arrayidx252, align 4
  %arrayidx254 = getelementptr i8, ptr addrspace(1) %arrayidx, i32 508
  %127 = load volatile float, ptr addrspace(1) %arrayidx254, align 4
  %arrayidx256 = getelementptr i8, ptr addrspace(1) %arrayidx, i32 512
  %128 = load volatile float, ptr addrspace(1) %arrayidx256, align 4
  %arrayidx258 = getelementptr i8, ptr addrspace(1) %arrayidx, i32 516
  %129 = load volatile float, ptr addrspace(1) %arrayidx258, align 4
  %arrayidx260 = getelementptr inbounds nuw float, ptr addrspace(1) %kgpu.arg.ptr2, i32 %mul
  store volatile float %0, ptr addrspace(1) %arrayidx260, align 4
  %arrayidx262 = getelementptr inbounds nuw float, ptr addrspace(1) %kgpu.arg.ptr2, i32 %add1
  store volatile float %1, ptr addrspace(1) %arrayidx262, align 4
  %arrayidx264 = getelementptr i8, ptr addrspace(1) %arrayidx260, i32 8
  store volatile float %2, ptr addrspace(1) %arrayidx264, align 4
  %arrayidx266 = getelementptr i8, ptr addrspace(1) %arrayidx260, i32 12
  store volatile float %3, ptr addrspace(1) %arrayidx266, align 4
  %arrayidx268 = getelementptr i8, ptr addrspace(1) %arrayidx260, i32 16
  store volatile float %4, ptr addrspace(1) %arrayidx268, align 4
  %arrayidx270 = getelementptr i8, ptr addrspace(1) %arrayidx260, i32 20
  store volatile float %5, ptr addrspace(1) %arrayidx270, align 4
  %arrayidx272 = getelementptr i8, ptr addrspace(1) %arrayidx260, i32 24
  store volatile float %6, ptr addrspace(1) %arrayidx272, align 4
  %arrayidx274 = getelementptr i8, ptr addrspace(1) %arrayidx260, i32 28
  store volatile float %7, ptr addrspace(1) %arrayidx274, align 4
  %arrayidx276 = getelementptr i8, ptr addrspace(1) %arrayidx260, i32 32
  store volatile float %8, ptr addrspace(1) %arrayidx276, align 4
  %arrayidx278 = getelementptr i8, ptr addrspace(1) %arrayidx260, i32 36
  store volatile float %9, ptr addrspace(1) %arrayidx278, align 4
  %arrayidx280 = getelementptr i8, ptr addrspace(1) %arrayidx260, i32 40
  store volatile float %10, ptr addrspace(1) %arrayidx280, align 4
  %arrayidx282 = getelementptr i8, ptr addrspace(1) %arrayidx260, i32 44
  store volatile float %11, ptr addrspace(1) %arrayidx282, align 4
  %arrayidx284 = getelementptr i8, ptr addrspace(1) %arrayidx260, i32 48
  store volatile float %12, ptr addrspace(1) %arrayidx284, align 4
  %arrayidx286 = getelementptr i8, ptr addrspace(1) %arrayidx260, i32 52
  store volatile float %13, ptr addrspace(1) %arrayidx286, align 4
  %arrayidx288 = getelementptr i8, ptr addrspace(1) %arrayidx260, i32 56
  store volatile float %14, ptr addrspace(1) %arrayidx288, align 4
  %arrayidx290 = getelementptr i8, ptr addrspace(1) %arrayidx260, i32 60
  store volatile float %15, ptr addrspace(1) %arrayidx290, align 4
  %arrayidx292 = getelementptr i8, ptr addrspace(1) %arrayidx260, i32 64
  store volatile float %16, ptr addrspace(1) %arrayidx292, align 4
  %arrayidx294 = getelementptr i8, ptr addrspace(1) %arrayidx260, i32 68
  store volatile float %17, ptr addrspace(1) %arrayidx294, align 4
  %arrayidx296 = getelementptr i8, ptr addrspace(1) %arrayidx260, i32 72
  store volatile float %18, ptr addrspace(1) %arrayidx296, align 4
  %arrayidx298 = getelementptr i8, ptr addrspace(1) %arrayidx260, i32 76
  store volatile float %19, ptr addrspace(1) %arrayidx298, align 4
  %arrayidx300 = getelementptr i8, ptr addrspace(1) %arrayidx260, i32 80
  store volatile float %20, ptr addrspace(1) %arrayidx300, align 4
  %arrayidx302 = getelementptr i8, ptr addrspace(1) %arrayidx260, i32 84
  store volatile float %21, ptr addrspace(1) %arrayidx302, align 4
  %arrayidx304 = getelementptr i8, ptr addrspace(1) %arrayidx260, i32 88
  store volatile float %22, ptr addrspace(1) %arrayidx304, align 4
  %arrayidx306 = getelementptr i8, ptr addrspace(1) %arrayidx260, i32 92
  store volatile float %23, ptr addrspace(1) %arrayidx306, align 4
  %arrayidx308 = getelementptr i8, ptr addrspace(1) %arrayidx260, i32 96
  store volatile float %24, ptr addrspace(1) %arrayidx308, align 4
  %arrayidx310 = getelementptr i8, ptr addrspace(1) %arrayidx260, i32 100
  store volatile float %25, ptr addrspace(1) %arrayidx310, align 4
  %arrayidx312 = getelementptr i8, ptr addrspace(1) %arrayidx260, i32 104
  store volatile float %26, ptr addrspace(1) %arrayidx312, align 4
  %arrayidx314 = getelementptr i8, ptr addrspace(1) %arrayidx260, i32 108
  store volatile float %27, ptr addrspace(1) %arrayidx314, align 4
  %arrayidx316 = getelementptr i8, ptr addrspace(1) %arrayidx260, i32 112
  store volatile float %28, ptr addrspace(1) %arrayidx316, align 4
  %arrayidx318 = getelementptr i8, ptr addrspace(1) %arrayidx260, i32 116
  store volatile float %29, ptr addrspace(1) %arrayidx318, align 4
  %arrayidx320 = getelementptr i8, ptr addrspace(1) %arrayidx260, i32 120
  store volatile float %30, ptr addrspace(1) %arrayidx320, align 4
  %arrayidx322 = getelementptr i8, ptr addrspace(1) %arrayidx260, i32 124
  store volatile float %31, ptr addrspace(1) %arrayidx322, align 4
  %arrayidx324 = getelementptr i8, ptr addrspace(1) %arrayidx260, i32 128
  store volatile float %32, ptr addrspace(1) %arrayidx324, align 4
  %arrayidx326 = getelementptr i8, ptr addrspace(1) %arrayidx260, i32 132
  store volatile float %33, ptr addrspace(1) %arrayidx326, align 4
  %arrayidx328 = getelementptr i8, ptr addrspace(1) %arrayidx260, i32 136
  store volatile float %34, ptr addrspace(1) %arrayidx328, align 4
  %arrayidx330 = getelementptr i8, ptr addrspace(1) %arrayidx260, i32 140
  store volatile float %35, ptr addrspace(1) %arrayidx330, align 4
  %arrayidx332 = getelementptr i8, ptr addrspace(1) %arrayidx260, i32 144
  store volatile float %36, ptr addrspace(1) %arrayidx332, align 4
  %arrayidx334 = getelementptr i8, ptr addrspace(1) %arrayidx260, i32 148
  store volatile float %37, ptr addrspace(1) %arrayidx334, align 4
  %arrayidx336 = getelementptr i8, ptr addrspace(1) %arrayidx260, i32 152
  store volatile float %38, ptr addrspace(1) %arrayidx336, align 4
  %arrayidx338 = getelementptr i8, ptr addrspace(1) %arrayidx260, i32 156
  store volatile float %39, ptr addrspace(1) %arrayidx338, align 4
  %arrayidx340 = getelementptr i8, ptr addrspace(1) %arrayidx260, i32 160
  store volatile float %40, ptr addrspace(1) %arrayidx340, align 4
  %arrayidx342 = getelementptr i8, ptr addrspace(1) %arrayidx260, i32 164
  store volatile float %41, ptr addrspace(1) %arrayidx342, align 4
  %arrayidx344 = getelementptr i8, ptr addrspace(1) %arrayidx260, i32 168
  store volatile float %42, ptr addrspace(1) %arrayidx344, align 4
  %arrayidx346 = getelementptr i8, ptr addrspace(1) %arrayidx260, i32 172
  store volatile float %43, ptr addrspace(1) %arrayidx346, align 4
  %arrayidx348 = getelementptr i8, ptr addrspace(1) %arrayidx260, i32 176
  store volatile float %44, ptr addrspace(1) %arrayidx348, align 4
  %arrayidx350 = getelementptr i8, ptr addrspace(1) %arrayidx260, i32 180
  store volatile float %45, ptr addrspace(1) %arrayidx350, align 4
  %arrayidx352 = getelementptr i8, ptr addrspace(1) %arrayidx260, i32 184
  store volatile float %46, ptr addrspace(1) %arrayidx352, align 4
  %arrayidx354 = getelementptr i8, ptr addrspace(1) %arrayidx260, i32 188
  store volatile float %47, ptr addrspace(1) %arrayidx354, align 4
  %arrayidx356 = getelementptr i8, ptr addrspace(1) %arrayidx260, i32 192
  store volatile float %48, ptr addrspace(1) %arrayidx356, align 4
  %arrayidx358 = getelementptr i8, ptr addrspace(1) %arrayidx260, i32 196
  store volatile float %49, ptr addrspace(1) %arrayidx358, align 4
  %arrayidx360 = getelementptr i8, ptr addrspace(1) %arrayidx260, i32 200
  store volatile float %50, ptr addrspace(1) %arrayidx360, align 4
  %arrayidx362 = getelementptr i8, ptr addrspace(1) %arrayidx260, i32 204
  store volatile float %51, ptr addrspace(1) %arrayidx362, align 4
  %arrayidx364 = getelementptr i8, ptr addrspace(1) %arrayidx260, i32 208
  store volatile float %52, ptr addrspace(1) %arrayidx364, align 4
  %arrayidx366 = getelementptr i8, ptr addrspace(1) %arrayidx260, i32 212
  store volatile float %53, ptr addrspace(1) %arrayidx366, align 4
  %arrayidx368 = getelementptr i8, ptr addrspace(1) %arrayidx260, i32 216
  store volatile float %54, ptr addrspace(1) %arrayidx368, align 4
  %arrayidx370 = getelementptr i8, ptr addrspace(1) %arrayidx260, i32 220
  store volatile float %55, ptr addrspace(1) %arrayidx370, align 4
  %arrayidx372 = getelementptr i8, ptr addrspace(1) %arrayidx260, i32 224
  store volatile float %56, ptr addrspace(1) %arrayidx372, align 4
  %arrayidx374 = getelementptr i8, ptr addrspace(1) %arrayidx260, i32 228
  store volatile float %57, ptr addrspace(1) %arrayidx374, align 4
  %arrayidx376 = getelementptr i8, ptr addrspace(1) %arrayidx260, i32 232
  store volatile float %58, ptr addrspace(1) %arrayidx376, align 4
  %arrayidx378 = getelementptr i8, ptr addrspace(1) %arrayidx260, i32 236
  store volatile float %59, ptr addrspace(1) %arrayidx378, align 4
  %arrayidx380 = getelementptr i8, ptr addrspace(1) %arrayidx260, i32 240
  store volatile float %60, ptr addrspace(1) %arrayidx380, align 4
  %arrayidx382 = getelementptr i8, ptr addrspace(1) %arrayidx260, i32 244
  store volatile float %61, ptr addrspace(1) %arrayidx382, align 4
  %arrayidx384 = getelementptr i8, ptr addrspace(1) %arrayidx260, i32 248
  store volatile float %62, ptr addrspace(1) %arrayidx384, align 4
  %arrayidx386 = getelementptr i8, ptr addrspace(1) %arrayidx260, i32 252
  store volatile float %63, ptr addrspace(1) %arrayidx386, align 4
  %arrayidx388 = getelementptr i8, ptr addrspace(1) %arrayidx260, i32 256
  store volatile float %64, ptr addrspace(1) %arrayidx388, align 4
  %arrayidx390 = getelementptr i8, ptr addrspace(1) %arrayidx260, i32 260
  store volatile float %65, ptr addrspace(1) %arrayidx390, align 4
  %arrayidx392 = getelementptr i8, ptr addrspace(1) %arrayidx260, i32 264
  store volatile float %66, ptr addrspace(1) %arrayidx392, align 4
  %arrayidx394 = getelementptr i8, ptr addrspace(1) %arrayidx260, i32 268
  store volatile float %67, ptr addrspace(1) %arrayidx394, align 4
  %arrayidx396 = getelementptr i8, ptr addrspace(1) %arrayidx260, i32 272
  store volatile float %68, ptr addrspace(1) %arrayidx396, align 4
  %arrayidx398 = getelementptr i8, ptr addrspace(1) %arrayidx260, i32 276
  store volatile float %69, ptr addrspace(1) %arrayidx398, align 4
  %arrayidx400 = getelementptr i8, ptr addrspace(1) %arrayidx260, i32 280
  store volatile float %70, ptr addrspace(1) %arrayidx400, align 4
  %arrayidx402 = getelementptr i8, ptr addrspace(1) %arrayidx260, i32 284
  store volatile float %71, ptr addrspace(1) %arrayidx402, align 4
  %arrayidx404 = getelementptr i8, ptr addrspace(1) %arrayidx260, i32 288
  store volatile float %72, ptr addrspace(1) %arrayidx404, align 4
  %arrayidx406 = getelementptr i8, ptr addrspace(1) %arrayidx260, i32 292
  store volatile float %73, ptr addrspace(1) %arrayidx406, align 4
  %arrayidx408 = getelementptr i8, ptr addrspace(1) %arrayidx260, i32 296
  store volatile float %74, ptr addrspace(1) %arrayidx408, align 4
  %arrayidx410 = getelementptr i8, ptr addrspace(1) %arrayidx260, i32 300
  store volatile float %75, ptr addrspace(1) %arrayidx410, align 4
  %arrayidx412 = getelementptr i8, ptr addrspace(1) %arrayidx260, i32 304
  store volatile float %76, ptr addrspace(1) %arrayidx412, align 4
  %arrayidx414 = getelementptr i8, ptr addrspace(1) %arrayidx260, i32 308
  store volatile float %77, ptr addrspace(1) %arrayidx414, align 4
  %arrayidx416 = getelementptr i8, ptr addrspace(1) %arrayidx260, i32 312
  store volatile float %78, ptr addrspace(1) %arrayidx416, align 4
  %arrayidx418 = getelementptr i8, ptr addrspace(1) %arrayidx260, i32 316
  store volatile float %79, ptr addrspace(1) %arrayidx418, align 4
  %arrayidx420 = getelementptr i8, ptr addrspace(1) %arrayidx260, i32 320
  store volatile float %80, ptr addrspace(1) %arrayidx420, align 4
  %arrayidx422 = getelementptr i8, ptr addrspace(1) %arrayidx260, i32 324
  store volatile float %81, ptr addrspace(1) %arrayidx422, align 4
  %arrayidx424 = getelementptr i8, ptr addrspace(1) %arrayidx260, i32 328
  store volatile float %82, ptr addrspace(1) %arrayidx424, align 4
  %arrayidx426 = getelementptr i8, ptr addrspace(1) %arrayidx260, i32 332
  store volatile float %83, ptr addrspace(1) %arrayidx426, align 4
  %arrayidx428 = getelementptr i8, ptr addrspace(1) %arrayidx260, i32 336
  store volatile float %84, ptr addrspace(1) %arrayidx428, align 4
  %arrayidx430 = getelementptr i8, ptr addrspace(1) %arrayidx260, i32 340
  store volatile float %85, ptr addrspace(1) %arrayidx430, align 4
  %arrayidx432 = getelementptr i8, ptr addrspace(1) %arrayidx260, i32 344
  store volatile float %86, ptr addrspace(1) %arrayidx432, align 4
  %arrayidx434 = getelementptr i8, ptr addrspace(1) %arrayidx260, i32 348
  store volatile float %87, ptr addrspace(1) %arrayidx434, align 4
  %arrayidx436 = getelementptr i8, ptr addrspace(1) %arrayidx260, i32 352
  store volatile float %88, ptr addrspace(1) %arrayidx436, align 4
  %arrayidx438 = getelementptr i8, ptr addrspace(1) %arrayidx260, i32 356
  store volatile float %89, ptr addrspace(1) %arrayidx438, align 4
  %arrayidx440 = getelementptr i8, ptr addrspace(1) %arrayidx260, i32 360
  store volatile float %90, ptr addrspace(1) %arrayidx440, align 4
  %arrayidx442 = getelementptr i8, ptr addrspace(1) %arrayidx260, i32 364
  store volatile float %91, ptr addrspace(1) %arrayidx442, align 4
  %arrayidx444 = getelementptr i8, ptr addrspace(1) %arrayidx260, i32 368
  store volatile float %92, ptr addrspace(1) %arrayidx444, align 4
  %arrayidx446 = getelementptr i8, ptr addrspace(1) %arrayidx260, i32 372
  store volatile float %93, ptr addrspace(1) %arrayidx446, align 4
  %arrayidx448 = getelementptr i8, ptr addrspace(1) %arrayidx260, i32 376
  store volatile float %94, ptr addrspace(1) %arrayidx448, align 4
  %arrayidx450 = getelementptr i8, ptr addrspace(1) %arrayidx260, i32 380
  store volatile float %95, ptr addrspace(1) %arrayidx450, align 4
  %arrayidx452 = getelementptr i8, ptr addrspace(1) %arrayidx260, i32 384
  store volatile float %96, ptr addrspace(1) %arrayidx452, align 4
  %arrayidx454 = getelementptr i8, ptr addrspace(1) %arrayidx260, i32 388
  store volatile float %97, ptr addrspace(1) %arrayidx454, align 4
  %arrayidx456 = getelementptr i8, ptr addrspace(1) %arrayidx260, i32 392
  store volatile float %98, ptr addrspace(1) %arrayidx456, align 4
  %arrayidx458 = getelementptr i8, ptr addrspace(1) %arrayidx260, i32 396
  store volatile float %99, ptr addrspace(1) %arrayidx458, align 4
  %arrayidx460 = getelementptr i8, ptr addrspace(1) %arrayidx260, i32 400
  store volatile float %100, ptr addrspace(1) %arrayidx460, align 4
  %arrayidx462 = getelementptr i8, ptr addrspace(1) %arrayidx260, i32 404
  store volatile float %101, ptr addrspace(1) %arrayidx462, align 4
  %arrayidx464 = getelementptr i8, ptr addrspace(1) %arrayidx260, i32 408
  store volatile float %102, ptr addrspace(1) %arrayidx464, align 4
  %arrayidx466 = getelementptr i8, ptr addrspace(1) %arrayidx260, i32 412
  store volatile float %103, ptr addrspace(1) %arrayidx466, align 4
  %arrayidx468 = getelementptr i8, ptr addrspace(1) %arrayidx260, i32 416
  store volatile float %104, ptr addrspace(1) %arrayidx468, align 4
  %arrayidx470 = getelementptr i8, ptr addrspace(1) %arrayidx260, i32 420
  store volatile float %105, ptr addrspace(1) %arrayidx470, align 4
  %arrayidx472 = getelementptr i8, ptr addrspace(1) %arrayidx260, i32 424
  store volatile float %106, ptr addrspace(1) %arrayidx472, align 4
  %arrayidx474 = getelementptr i8, ptr addrspace(1) %arrayidx260, i32 428
  store volatile float %107, ptr addrspace(1) %arrayidx474, align 4
  %arrayidx476 = getelementptr i8, ptr addrspace(1) %arrayidx260, i32 432
  store volatile float %108, ptr addrspace(1) %arrayidx476, align 4
  %arrayidx478 = getelementptr i8, ptr addrspace(1) %arrayidx260, i32 436
  store volatile float %109, ptr addrspace(1) %arrayidx478, align 4
  %arrayidx480 = getelementptr i8, ptr addrspace(1) %arrayidx260, i32 440
  store volatile float %110, ptr addrspace(1) %arrayidx480, align 4
  %arrayidx482 = getelementptr i8, ptr addrspace(1) %arrayidx260, i32 444
  store volatile float %111, ptr addrspace(1) %arrayidx482, align 4
  %arrayidx484 = getelementptr i8, ptr addrspace(1) %arrayidx260, i32 448
  store volatile float %112, ptr addrspace(1) %arrayidx484, align 4
  %arrayidx486 = getelementptr i8, ptr addrspace(1) %arrayidx260, i32 452
  store volatile float %113, ptr addrspace(1) %arrayidx486, align 4
  %arrayidx488 = getelementptr i8, ptr addrspace(1) %arrayidx260, i32 456
  store volatile float %114, ptr addrspace(1) %arrayidx488, align 4
  %arrayidx490 = getelementptr i8, ptr addrspace(1) %arrayidx260, i32 460
  store volatile float %115, ptr addrspace(1) %arrayidx490, align 4
  %arrayidx492 = getelementptr i8, ptr addrspace(1) %arrayidx260, i32 464
  store volatile float %116, ptr addrspace(1) %arrayidx492, align 4
  %arrayidx494 = getelementptr i8, ptr addrspace(1) %arrayidx260, i32 468
  store volatile float %117, ptr addrspace(1) %arrayidx494, align 4
  %arrayidx496 = getelementptr i8, ptr addrspace(1) %arrayidx260, i32 472
  store volatile float %118, ptr addrspace(1) %arrayidx496, align 4
  %arrayidx498 = getelementptr i8, ptr addrspace(1) %arrayidx260, i32 476
  store volatile float %119, ptr addrspace(1) %arrayidx498, align 4
  %arrayidx500 = getelementptr i8, ptr addrspace(1) %arrayidx260, i32 480
  store volatile float %120, ptr addrspace(1) %arrayidx500, align 4
  %arrayidx502 = getelementptr i8, ptr addrspace(1) %arrayidx260, i32 484
  store volatile float %121, ptr addrspace(1) %arrayidx502, align 4
  %arrayidx504 = getelementptr i8, ptr addrspace(1) %arrayidx260, i32 488
  store volatile float %122, ptr addrspace(1) %arrayidx504, align 4
  %arrayidx506 = getelementptr i8, ptr addrspace(1) %arrayidx260, i32 492
  store volatile float %123, ptr addrspace(1) %arrayidx506, align 4
  %arrayidx508 = getelementptr i8, ptr addrspace(1) %arrayidx260, i32 496
  store volatile float %124, ptr addrspace(1) %arrayidx508, align 4
  %arrayidx510 = getelementptr i8, ptr addrspace(1) %arrayidx260, i32 500
  store volatile float %125, ptr addrspace(1) %arrayidx510, align 4
  %arrayidx512 = getelementptr i8, ptr addrspace(1) %arrayidx260, i32 504
  store volatile float %126, ptr addrspace(1) %arrayidx512, align 4
  %arrayidx514 = getelementptr i8, ptr addrspace(1) %arrayidx260, i32 508
  store volatile float %127, ptr addrspace(1) %arrayidx514, align 4
  %arrayidx516 = getelementptr i8, ptr addrspace(1) %arrayidx260, i32 512
  store volatile float %128, ptr addrspace(1) %arrayidx516, align 4
  %arrayidx518 = getelementptr i8, ptr addrspace(1) %arrayidx260, i32 516
  store volatile float %129, ptr addrspace(1) %arrayidx518, align 4
  br label %if.end

if.end:                                           ; preds = %if.then, %entry
  ret void
}

attributes #0 = { nounwind memory(none) }
attributes #1 = { nounwind }
attributes #2 = { convergent mustprogress noinline norecurse nounwind "denormal-fp-math"="preserve-sign,preserve-sign" "denormal-fp-math-f32"="preserve-sign,preserve-sign" "kgpu-kernel" "kgpu.divergence"="per-lane-state-machine" "kgpu.param.words"="3" "kgpu.uniformity"="varying" "no-builtins" "no-infs-fp-math"="false" "no-nans-fp-math"="false" "no-trapping-math"="true" "stack-protector-buffer-size"="8" "target-cpu"="kgpu-v1" "target-features"="+fedp4,+tcu,+tma,+tmem" "uniform-work-group-size"="true" "unsafe-fp-math"="false" }

!llvm.module.flags = !{!0}
!llvm.ident = !{!1}
!kgpu.kernels = !{!2}
!kgpu.uniformity = !{!6}

!0 = !{i32 1, !"wchar_size", i32 4}
!1 = !{!"clang version 20.1.8 (git@github.com:xiaoyu1004/llvm-project.git d74d338e1abfc339cce1182a7aca15f451610ee2)"}
!2 = !{!"kgpu.kernel.v1", !"spill_kernel", ptr @spill_kernel, i32 3, i32 12, !3, !4, !5}
!3 = !{i32 0, !"ptr", i32 0, i32 4, i32 4, i32 1}
!4 = !{i32 1, !"ptr", i32 4, i32 4, i32 4, i32 1}
!5 = !{i32 2, !"u32", i32 8, i32 4, i32 4, i32 0}
!6 = !{!"spill_kernel:uniform=0:uniform_cond=0:divergent_cond=1"}

; CHECK: .entry spill_kernel
; CHECK: .scratch 15
; CHECK: .hidden 2
; CHECK-NEXT: ULDC UR0, [URZ + 8]
; CHECK-NEXT: ULDC UR1, [URZ + 9]
; CHECK-NEXT: ULDC UR2, [URZ + 4]
; CHECK: LDG
; CHECK: STG
