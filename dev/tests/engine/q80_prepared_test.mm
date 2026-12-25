// Compare the production Q8_0 path against the original MMA on synthetic planes.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <cstdio>
#include <cstring>
#include <random>
#include <stdexcept>
#include <vector>

int main(int argc, char **argv) {
  @autoreleasepool {
    if (argc != 2) return 2;
    auto device = MTLCreateSystemDefaultDevice();
    auto queue = [device newCommandQueue];
    NSError *err = nil;
    auto url = [NSURL fileURLWithPath:[NSString stringWithUTF8String:argv[1]]];
    auto library = [device newLibraryWithURL:url error:&err];
    if (!library) { NSLog(@"%@", err); return 1; }
    auto pipeline = [&](NSString *name) {
      auto f = [library newFunctionWithName:name];
      if (!f) throw std::runtime_error(name.UTF8String);
      NSError *error = nil;
      auto result = [device newComputePipelineStateWithFunction:f error:&error];
      if (!result) throw std::runtime_error(error.description.UTF8String);
      return result;
    };
    auto original = pipeline(@"gguf_prefill_mma_q80_a");
    auto packX = pipeline(@"gguf_q4k_activations");
    auto packW = pipeline(@"gguf_q80_prepare");
    auto multiply = pipeline(@"gguf_q4k_prepared_a");
    printf("GPU %s\n", device.name.UTF8String);
    std::mt19937 rng(425);
    // Both sets from the original standalone Q8_0 output checks, including guard columns.
    struct Shape { unsigned rows, k, n, offset, stride; };
    for (Shape s : {Shape{1024, 2048, 1024, 256, 1536}, Shape{2048, 2048, 8192, 0, 8448},
                    Shape{2048, 4096, 2048, 512, 2816}, Shape{2048, 256, 8192, 0, 8192},
                    Shape{2048, 2048, 512, 8192, 9216}, Shape{2048, 2048, 512, 8704, 9216}}) {
      @autoreleasepool {
        if (s.k == 256) rng.seed(425);
        const unsigned stride = s.stride;
        const unsigned params[4] = {s.k,s.rows,stride,s.offset};
        auto buf = [&](size_t size) { return [device newBufferWithLength:size options:MTLResourceStorageModeShared]; };
        auto x=buf(s.rows*s.k*2), w=buf(s.n*s.k), meta=buf(s.n*s.k/16);
        auto xf=buf(x.length*2), wf=buf(w.length*2);
        auto reference=buf(stride*s.rows*2), output=buf(reference.length);
        memset(reference.contents, 0x55, reference.length);
        memset(output.contents, 0x55, output.length);
        for (size_t i=0; i<x.length/2; ++i)
          static_cast<uint16_t*>(x.contents)[i] = (rng()&0x807f) | ((116+(rng()%17))<<7);
        for (size_t i=0; i<w.length/4; ++i) static_cast<uint32_t*>(w.contents)[i]=rng();
        for (size_t i=0; i<meta.length/2; ++i)
          static_cast<uint16_t*>(meta.contents)[i] = (rng()&0x83ff) | ((6+(rng()%6))<<10);
        const auto dispatch = [&](bool prepared) {
          auto cb=[queue commandBuffer];
          auto ce=[cb computeCommandEncoder];
          auto run=[&](id<MTLComputePipelineState> p, NSArray<id<MTLBuffer>>* buffers,
                       unsigned gx,unsigned gy,unsigned threads) {
            [ce setComputePipelineState:p];
            NSUInteger index=0;
            for (id<MTLBuffer> b in buffers) [ce setBuffer:b offset:0 atIndex:index++];
            [ce setBytes:params length:sizeof(params) atIndex:index];
            [ce dispatchThreadgroups:MTLSizeMake(gx,gy,1) threadsPerThreadgroup:MTLSizeMake(threads,1,1)];
          };
          if (!prepared) {
            run(original,@[x,w,w,meta,reference],s.rows/64,s.n/64,128);
          } else {
            run(packX,@[x,xf],s.k/32,s.rows/32,128);
            run(packW,@[w,meta,wf],s.k/32,s.n/64,64);
            [ce memoryBarrierWithScope:MTLBarrierScopeBuffers];
            run(multiply,@[xf,wf,output],s.rows/16,s.n/256,128);
          }
          [ce endEncoding]; [cb commit]; [cb waitUntilCompleted];
          if (cb.error) { NSLog(@"%@",cb.error); throw std::runtime_error("GPU command failed"); }
        };
        dispatch(false);
        dispatch(true);
        size_t mismatch=0;
        for (size_t i=0;i<output.length/2;++i) {
          const unsigned col=i%stride;
          const auto a=static_cast<uint16_t*>(reference.contents)[i], b=static_cast<uint16_t*>(output.contents)[i];
          if (a!=b || ((col<s.offset || col>=s.offset+s.n) && b!=0x5555)) ++mismatch;
        }
        printf("rows %u K %u N %u offset %u BF16 outputs %u mismatches including guards %zu\n",
               s.rows,s.k,s.n,s.offset,s.rows*s.n,mismatch);
        if (mismatch) return 1;
      }
    }
  }
  return 0;
}
