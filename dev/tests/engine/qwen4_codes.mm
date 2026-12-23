// Untimed bitwise comparison for Qwen4's m8 gated experts on Apple7.
// From the checkout:
// xcrun -sdk macosx metal -std=metal4.0 -O3 -Wall -Wextra -Werror -Iruntime -mmacosx-version-min=26.4 -c dev/tests/engine/qwen4_code_pairs.metal -o build/qwen4_code_pairs.air
// xcrun -sdk macosx metallib build/qwen4_code_pairs.air -o build/qwen4_code_pairs.metallib
// xcrun clang++ -std=c++20 -O2 -Iruntime -fobjc-arc -framework Metal -framework Foundation dev/tests/engine/qwen4_codes.mm -o build/check_codes
// build/check_codes ../v1/build/splash.metallib build/splash.metallib build/qwen4_code_pairs.metallib
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include "metal/abi/MoE.h"
#include <array>
#include <vector>
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <stdexcept>
using Buffer = id<MTLBuffer>;
struct Planes { Buffer first, second, meta; };
int main(int argc, char **argv) {
  @autoreleasepool {
    if (argc != 4) return 2;
    auto dev=MTLCreateSystemDefaultDevice();
    auto queue=[dev newCommandQueue];
    std::printf("GPU %s\n",dev.name.UTF8String);
    auto load=[&](const char *file) {
      NSError *error=nil;
      auto library=[dev newLibraryWithURL:[NSURL fileURLWithPath:[NSString stringWithUTF8String:file]] error:&error];
      if (!library) throw std::runtime_error(error.description.UTF8String);
      return library;
    };
    auto ref=load(argv[1]), candidate=load(argv[2]);
    constexpr unsigned experts=256, floor=15;
    std::mt19937 rng(186);
    auto buffer=[&](size_t size, const void *source=nullptr) {
      auto b=[dev newBufferWithLength:size options:MTLResourceStorageModeShared];
      if (!b) throw std::runtime_error("Allocation failed");
      if (source) std::memcpy(b.contents,source,size);
      return b;
    };
    // Both packed halfwords span all codes 0..31, including every Q4_K pair.
    // Cover all 64*64 sub-block scales and minima for each header, including
    // cancellation, unequal scales, zero, negative scale, and small half inputs.
    {
      auto probe=load(argv[3]);
      NSError *error=nil;
      auto function=[probe newFunctionWithName:@"qwen4_code_pairs"];
      if (!function) throw std::runtime_error("Missing pair fixture");
      auto state=[dev newComputePipelineStateWithFunction:function error:&error];
      if (!state) throw std::runtime_error(error.description.UTF8String);
      constexpr uint32_t pairs=1u<<22;
      constexpr uint32_t headers[]={0x00003c00,0x3c003c00,0x38003555,0x10001234,0x04000001,0x00000000,0x11118001,0x1444b800};
      auto results=buffer(pairs*2*sizeof(uint32_t));
      for (uint32_t header:headers) {
        std::memset(results.contents,0x55,results.length);
        auto cmd=[queue commandBuffer];
        auto e=[cmd computeCommandEncoder];
        [e setComputePipelineState:state];
        [e setBuffer:results offset:0 atIndex:0];
        [e setBytes:&header length:sizeof(header) atIndex:1];
        [e dispatchThreadgroups:MTLSizeMake(pairs/128,1,1) threadsPerThreadgroup:MTLSizeMake(128,1,1)];
        [e endEncoding]; [cmd commit]; [cmd waitUntilCompleted];
        if (cmd.error) throw std::runtime_error(cmd.error.description.UTF8String);
        auto ptr=static_cast<const uint32_t*>(results.contents);
        for (unsigned i=0;i<pairs;++i) {
          if (ptr[2*i]!=ptr[2*i+1]) {
            std::fprintf(stderr,"header %08x pair %u v1 %08x candidate %08x\n",header,i,ptr[2*i],ptr[2*i+1]);
            return 1;
          }
        }
        // Independent sentinel for conversion of codes 1 and 31 under a unit scale.
        if (header==0x00003c00 && ptr[2*((1u<<10)+(31u<<5)+1u)+1]!=0x4fc03c00u)
          throw std::runtime_error("Unit scale 1,31 pair did not survive");
      }
      std::printf("Raw half pairs %zu mismatches 0, unit scale codes 1 and 31 correct\n",sizeof(headers)/sizeof(uint32_t)*pairs);
    }
    std::array<uint32_t,experts> slots{};
    // Qwen4 dispatches eight verified rows of eight routed experts plus a shared expert.
    // Exercise every height, including both column tiles and the unchanged matrix tiles.
    constexpr unsigned heights[floor]={1,2,3,4,5,6,7,8,1,2,3,4,5,6,7};
    std::array<float,experts*3> scales{};
    for (auto &scale: scales) scale=0.6f+0.0001f*float(rng()%7000);
    uint32_t rows=1;
    std::vector<MoeTileDescriptor> tiles;
    for (unsigned i=0;i<floor;++i) {
      const unsigned id=3+16*i;
      slots[id]=(7*i+3)%floor;
      tiles.push_back({id,heights[i],rows});
      rows+=heights[i];
    }
    if (rows!=1+8*8) return 1;
    tiles.push_back({experts,8,rows});
    rows+=8;
    Buffer slotBuf=buffer(sizeof(slots),slots.data()), scaleBuf=buffer(sizeof(scales),scales.data());
    MoeTileCount count{};
    count.resident=8;
    count.tiles=tiles.size();
    Buffer descriptors=buffer(tiles.size()*sizeof(MoeTileDescriptor),tiles.data()), counts=buffer(sizeof(count),&count);
    for (unsigned mode=0;mode<6;++mode) @autoreleasepool {
      const bool down=mode>=3;
      const unsigned K=down ? 512 : 2048, N=down ? 2048 : 512;
      const uint32_t fmt=std::array<unsigned,6>{GGUF_FMT_Q4K,GGUF_FMT_Q5K,GGUF_FMT_IQ4XS,GGUF_FMT_Q5K,GGUF_FMT_Q6K,GGUF_FMT_Q4K}[mode];
      const uint32_t sf=GGUF_FMT_Q80;
      auto planes=[&](uint32_t format,unsigned n) {
        const auto &q=kQuantFormats[format];
        size_t groups=n*N*(K/32);
        auto data=[&](size_t size) {
          Buffer b=buffer(size);
          for (size_t i=0;i<size/4;++i) static_cast<uint32_t*>(b.contents)[i]=rng();
          return b;
        };
        Buffer first=data(groups*q.plane0_bytes), meta=data(groups/q.meta_groups*q.meta_bytes);
        Buffer second=q.plane1_bytes ? data(groups*q.plane1_bytes) : meta;
        for (size_t i=0;i<meta.length/2;i+=q.meta_bytes/2) {
          auto h=static_cast<uint16_t*>(meta.contents)+i;
          h[format==GGUF_FMT_Q6K ? 8 : 0]=0x1000u|(rng()&0x3ffu);
          if (format==GGUF_FMT_Q4K || format==GGUF_FMT_Q5K) h[1]=0x1200u|(rng()&0x3ffu);
        }
        return Planes{first,second,meta};
      };
      auto input=buffer((rows+32)*K*2);
      for (unsigned i=0;i<input.length/2;i++)
        static_cast<uint16_t*>(input.contents)[i]=(rng()&0x807f)|((120+(rng()&7))<<7);
      auto a=planes(fmt,floor), b=planes(fmt,floor), sa=planes(sf,1), sb=planes(sf,1);
      uint64_t addresses[MOE_EXPERT_CHUNK_ADDRESSES]={
          a.first.gpuAddress,a.second.gpuAddress,a.meta.gpuAddress,
          b.first.gpuAddress,b.second.gpuAddress,b.meta.gpuAddress,
          a.first.gpuAddress,a.second.gpuAddress,a.meta.gpuAddress};
      auto constants=[MTLFunctionConstantValues new];
      uint32_t formats[]={std::min(fmt,sf),std::max(fmt,sf),std::max(fmt,sf),std::max(fmt,sf)};
      for (NSUInteger i=0;i<(down ? 2u:4u);i++)
        [constants setConstantValue:&formats[i] type:MTLDataTypeUInt atIndex:i];
      NSString *name=down ? @"moe_expert_gguf_mma_m8_down" : @"moe_expert_gguf_mma_m8_gate_up";
      const bool split=!down && moe_mma_split_format(fmt,8) && moe_mma_split_format(sf,8);
      auto dispatch=[&](id<MTLLibrary> lib, uint32_t range) {
        NSError *error=nil;
        auto function=[lib newFunctionWithName:name constantValues:constants error:&error];
        if (!function) throw std::runtime_error(error.description.UTF8String);
        auto state=[dev newComputePipelineStateWithFunction:function error:&error];
        if (!state) throw std::runtime_error(error.description.UTF8String);
        auto cmd=[queue commandBuffer];
        auto e=[cmd computeCommandEncoder];
        auto output=buffer((rows+32)*N*2);
        std::memset(output.contents,0x55,output.length);
        [e setComputePipelineState:state];
        NSArray *bound=down ? @[input,descriptors,counts,sa.first,sa.second,sa.meta,output,slotBuf,scaleBuf]
          : @[input,descriptors,counts,sa.first,sa.second,sa.meta,sb.first,sb.second,sb.meta,output,slotBuf,scaleBuf];
        NSUInteger index=0;
        for (Buffer buf in bound) [e setBuffer:buf offset:0 atIndex:index++];
        const MoeGgufGateUpParams gateParams{K,N,experts,fmt,sf,fmt,sf,floor,1,range,0,9};
        const MoeGgufExpertParams downParams{K,N,experts,fmt,sf,floor,1,range};
        if (down) [e setBytes:&downParams length:sizeof(downParams) atIndex:index];
        else [e setBytes:&gateParams length:sizeof(gateParams) atIndex:index];
        [e setBytes:addresses length:sizeof(addresses) atIndex:index+1];
        for (Buffer buf in @[a.first,a.second,a.meta,b.first,b.second,b.meta]) [e useResource:buf usage:MTLResourceUsageRead];
        unsigned grid=range==MOE_TILES_ALL ? count.tiles : range==MOE_TILES_LOADED ? count.tiles-count.resident : count.resident;
        [e dispatchThreadgroups:MTLSizeMake(N/(down?64:32)*(split ? MOE_MMA_SPLIT : 1),grid,1) threadsPerThreadgroup:MTLSizeMake(64,1,1)];
        [e endEncoding]; [cmd commit]; [cmd waitUntilCompleted];
        if (cmd.error) throw std::runtime_error(cmd.error.description.UTF8String);
        return output;
      };
      auto reference=dispatch(ref,MOE_TILES_ALL);
      if (mode==1 && !split) throw std::runtime_error("Q5_K split path missing");
      for (auto range:{MOE_TILES_ALL,MOE_TILES_RESIDENT,MOE_TILES_LOADED}) {
        auto got=dispatch(candidate,range);
        unsigned diff=0,written=0;
        unsigned lo=range==MOE_TILES_LOADED ? tiles[count.resident].first_row : 1;
        unsigned hi=range==MOE_TILES_RESIDENT ? tiles[count.resident].first_row : rows;
        for (uint32_t i=0;i<got.length/2;i++) {
          uint16_t x=static_cast<uint16_t*>(reference.contents)[i],y=static_cast<uint16_t*>(got.contents)[i];
          bool guard=i<lo*N || i>=hi*N;
          diff+=guard ? y!=0x5555 : x!=y;
          written+=!guard && y!=0x5555;
        }
        std::printf("%s %s range %u checked %u mismatches including guard rows %u\n",name.UTF8String,
                    kQuantFormats[fmt].name,range,written,diff);
        if (diff || written!=(hi-lo)*N) return 1;
      }
    }
    return 0;
  }
}
