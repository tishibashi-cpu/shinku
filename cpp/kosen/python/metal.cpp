// Optional macOS extension. Build as Objective-C++ with ARC.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <algorithm>
#include <cstdint>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace py = pybind11;
using Array = py::array_t<double, py::array::c_style | py::array::forcecast>;
struct Pair { float x, y; };
struct Segment { Pair p, d; };

static const char* source = R"MSL(
#include <metal_stdlib>
using namespace metal;
kernel void count_edges(device const uint *keys [[buffer(0)]],
                        device atomic_uint *counts [[buffer(1)]],
                        constant uint &bins [[buffer(2)]],
                        uint i [[thread_position_in_grid]]) {
  uint k=keys[i];
  if (k<bins) atomic_fetch_add_explicit(counts+k, 1u, memory_order_relaxed);
}

kernel void nearest(device const float4 *edge [[buffer(0)]],
                    device const float2 *point [[buffer(1)]],
                    device const float2 *dir [[buffer(2)]],
                    device int *out [[buffer(3)]],
                    constant uint2 &size [[buffer(4)]],
                    uint i [[thread_position_in_grid]]) {
  float2 o = point[i % size.x], v = dir[i];
  float best = INFINITY;
  int winner = -1;
  bool unsure = false;
  for (uint j = 0; j < size.y; ++j) {
    float4 seg = edge[j];
    float2 e = seg.xy - o, d = seg.zw;
    float det = v.x*d.y - v.y*d.x;
    float f = e.x*v.y - e.y*v.x;
    float t = e.x*d.y - e.y*d.x;
    float tol = 4e-6f * (abs(e.x)+abs(e.y)+abs(d.x)+abs(d.y));
    if (min(abs(f),abs(f-det)) <= tol || abs(t) <= tol*(abs(d.x)+abs(d.y)))
      unsure = true;
    if ((det > 0 && f >= 0 && f <= det && t > 0) ||
        (det < 0 && f <= 0 && f >= det && t < 0)) {
      float distance = t/det;
      if (distance < best) { best = distance; winner = int(j); }
    }
  }
  out[i] = unsure ? -1 : winner;
}
)MSL";

static double cross(double a, double b, double c, double d) {
  volatile double x = a*d;
  volatile double y = b*c;
  return x-y;
}

struct Engine {
  id<MTLDevice> device;
  id<MTLComputePipelineState> pipeline;
  id<MTLCommandQueue> queue;

  explicit Engine(const char* name="nearest") {
    device = MTLCreateSystemDefaultDevice();
    if (!device) throw std::runtime_error("No Metal device");
    NSError* err = nil;
    MTLCompileOptions* options = [MTLCompileOptions new];
    options.fastMathEnabled = NO;
    auto lib = [device newLibraryWithSource:[NSString stringWithUTF8String:source]
                                   options:options error:&err];
    if (!lib) throw std::runtime_error(err.localizedDescription.UTF8String);
    pipeline = [device newComputePipelineStateWithFunction:[lib newFunctionWithName:[NSString stringWithUTF8String:name]]
                                                    error:&err];
    if (!pipeline) throw std::runtime_error(err.localizedDescription.UTF8String);
    queue = [device newCommandQueue];
    if (!queue) throw std::runtime_error("Metal command queue unavailable");
  }
  id<MTLBuffer> buffer(size_t bytes) {
    auto b = [device newBufferWithLength:bytes options:MTLResourceStorageModeShared];
    if (!b) throw std::bad_alloc();
    return b;
  }
};

static py::tuple paths(Array vertices, Array edges, Array points, Array cosine, Array sine) {
  @autoreleasepool {
    auto p=vertices.unchecked<2>(), d=edges.unchecked<2>(), x=points.unchecked<2>();
    auto c=cosine.unchecked<2>(), s=sine.unchecked<2>();
    const auto n=x.shape(0), m=p.shape(0), rows=c.shape(0);
    if (m < 3 || m > 1000000 || n < 1 || n > 4000000 || rows < 1 || rows > 64 ||
        rows*n > 4000000 || p.shape(1)!=2 || d.shape(0)!=m || d.shape(1)!=2 ||
        x.shape(1)!=2 || c.shape(1)!=n || s.shape(0)!=rows || s.shape(1)!=n)
      throw std::invalid_argument("invalid Metal batch dimensions");
    static Engine engine;
    Array result({rows,n});
    auto r=result.mutable_unchecked<2>();
    size_t fallback=0;
    auto a=engine.buffer(m*sizeof(Segment)), b=engine.buffer(n*sizeof(Pair));
    auto v=engine.buffer(rows*n*sizeof(Pair)), out=engine.buffer(rows*n*sizeof(int32_t));
    const double ox=p(0,0), oy=p(0,1);
    for (int j=0; j<m; ++j)
      static_cast<Segment*>(a.contents)[j]={{float(p(j,0)-ox),float(p(j,1)-oy)},
                                            {float(d(j,0)),float(d(j,1))}};
    for (int i=0; i<n; ++i)
      static_cast<Pair*>(b.contents)[i]={float(x(i,0)-ox),float(x(i,1)-oy)};
    auto dirs=static_cast<Pair*>(v.contents);
    for (int k=0; k<rows; ++k)
      for (int i=0; i<n; ++i) dirs[k*n+i]={float(c(k,i)),float(s(k,i))};
    auto cmd=[engine.queue commandBuffer];
    auto enc=[cmd computeCommandEncoder];
    if (!enc) throw std::runtime_error("Metal encoder unavailable");
    [enc setComputePipelineState:engine.pipeline];
    [enc setBuffer:a offset:0 atIndex:0];
    [enc setBuffer:b offset:0 atIndex:1];
    [enc setBuffer:v offset:0 atIndex:2];
    [enc setBuffer:out offset:0 atIndex:3];
    uint32_t size[]={uint32_t(n),uint32_t(m)};
    [enc setBytes:size length:sizeof(size) atIndex:4];
    [enc dispatchThreads:MTLSizeMake(rows*n,1,1)
        threadsPerThreadgroup:MTLSizeMake(std::min<NSUInteger>(256,engine.pipeline.maxTotalThreadsPerThreadgroup),1,1)];
    [enc endEncoding];
    [cmd commit];
    [cmd waitUntilCompleted];
    if (cmd.status != MTLCommandBufferStatusCompleted)
      throw std::runtime_error("Metal dispatch failed");
    const auto hits=static_cast<const int32_t*>(out.contents);
    for (int k=0; k<rows; ++k) for (int i=0; i<n; ++i) {
      int j=hits[k*n+i];
      double best=std::numeric_limits<double>::infinity();
      auto test=[&](int h) {
        double dx=d(h,0), dy=d(h,1), ex=p(h,0)-x(i,0), ey=p(h,1)-x(i,1);
        double det=cross(c(k,i),s(k,i),dx,dy);
        if (det == 0) return;
        double f=cross(ex,ey,c(k,i),s(k,i))/det;
        if (f>=0 && f<=1) {
          double t=cross(ex,ey,dx,dy)/det;
          if (t>0 && t<best) best=t;
        }
      };
      if (j>=0 && j<m) test(j);
      if (!std::isfinite(best)) {
        ++fallback;
        for (int h=0; h<m; ++h) test(h);
      }
      r(k,i)=best;
    }
    double seconds = 0;
    if (@available(macOS 10.15, *)) seconds = cmd.GPUEndTime - cmd.GPUStartTime;
    return py::make_tuple(result, fallback, std::string(engine.device.name.UTF8String), seconds);
  }
}

#include "rays.hpp"
using Matrix = py::array_t<float, py::array::c_style | py::array::forcecast>;

class RayEngine {
  id<MTLDevice> device;
  id<MTLComputePipelineState> pipeline;
  id<MTLCommandQueue> queue;
  id<MTLBuffer> nodes, tris;
  id<MTLBuffer> in = nil, out = nil;
  std::mutex scratch;
  int nb, nt;

 public:
  RayEngine(Matrix boxes, Matrix triangles) {
    @autoreleasepool {
      for (const auto* m : {&boxes, &triangles}) {
        if (m->ndim()!=2 || m->shape(1)!=(m==&boxes ? 9 : 12) || m->shape(0)<1 || m->shape(0)>16777215)
          throw std::invalid_argument("invalid BVH dimensions");
      }
      nb=boxes.shape(0); nt=triangles.shape(0);
      device=MTLCreateSystemDefaultDevice();
      if (!device) throw std::runtime_error("No Metal device");
      NSError* err=nil;
      auto opt=[MTLCompileOptions new];
      opt.fastMathEnabled=NO;
      auto lib=[device newLibraryWithSource:[NSString stringWithUTF8String:rays_source]
                                    options:opt error:&err];
      if (!lib) throw std::runtime_error(err.localizedDescription.UTF8String);
      pipeline=[device newComputePipelineStateWithFunction:[lib newFunctionWithName:@"rays"] error:&err];
      if (!pipeline) throw std::runtime_error(err.localizedDescription.UTF8String);
      queue=[device newCommandQueue];
      nodes=[device newBufferWithBytes:boxes.data() length:boxes.nbytes() options:MTLResourceStorageModeShared];
      tris=[device newBufferWithBytes:triangles.data() length:triangles.nbytes() options:MTLResourceStorageModeShared];
      if (!queue || !nodes || !tris) throw std::bad_alloc();
    }
  }
  py::array_t<int> predict(Matrix rays, int depth, float eps) {
    @autoreleasepool {
      if (rays.ndim()!=2 || rays.shape(1)!=9 || rays.shape(0)<1 || rays.shape(0)>1000000 ||
          depth<1 || depth>32) throw std::invalid_argument("invalid ray batch");
      int n=rays.shape(0), sizes[4]={nb,nt,n,depth};
      py::array_t<int> result({depth,n});
      auto src=rays.data();
      auto dst=result.mutable_data();
      const size_t inputBytes=rays.nbytes(), outputBytes=result.nbytes();
      {
      py::gil_scoped_release release;
      std::lock_guard<std::mutex> lock(scratch);
      if (!in || in.length<inputBytes)
        in=[device newBufferWithLength:inputBytes options:MTLResourceStorageModeShared];
      if (!out || out.length<outputBytes)
        out=[device newBufferWithLength:outputBytes options:MTLResourceStorageModeShared];
      if (!in || !out) throw std::bad_alloc();
      std::memcpy(in.contents,src,inputBytes);
      auto cmd=[queue commandBuffer];
      auto enc=[cmd computeCommandEncoder];
      if (!enc) throw std::runtime_error("Metal encoder unavailable");
      [enc setComputePipelineState:pipeline];
      [enc setBuffer:nodes offset:0 atIndex:0];
      [enc setBuffer:tris offset:0 atIndex:1];
      [enc setBuffer:in offset:0 atIndex:2];
      [enc setBuffer:out offset:0 atIndex:3];
      [enc setBytes:sizes length:sizeof(sizes) atIndex:4];
      [enc setBytes:&eps length:sizeof(eps) atIndex:5];
      [enc dispatchThreads:MTLSizeMake(n,1,1) threadsPerThreadgroup:MTLSizeMake(128,1,1)];
      [enc endEncoding];
      [cmd commit];
      [cmd waitUntilCompleted];
      if (cmd.status!=MTLCommandBufferStatusCompleted) throw std::runtime_error("Metal trace failed");
      std::memcpy(dst,out.contents,outputBytes);
      }
      return result;
    }
  }
};

using Keys = py::array_t<std::uint32_t, py::array::c_style | py::array::forcecast>;

// Count patch transitions in integer arithmetic. FP64 weights stay on host.
static Keys transitions(Keys keys, int bins) {
  @autoreleasepool {
    if (keys.ndim()!=1 || keys.size()<1 || keys.size()>8000000 ||
        bins<1 || bins>4194304) throw std::invalid_argument("invalid transition batch");
    static Engine engine("count_edges");
    int n=keys.size();
    Keys result(bins);
    auto in=engine.buffer(keys.nbytes());
    auto out=engine.buffer(result.nbytes());
    std::memcpy(in.contents, keys.data(), keys.nbytes());
    std::memset(out.contents, 0, result.nbytes());
    auto cmd=[engine.queue commandBuffer];
    auto enc=[cmd computeCommandEncoder];
    if (!enc) throw std::runtime_error("transition encoder unavailable");
    [enc setComputePipelineState:engine.pipeline];
    [enc setBuffer:in offset:0 atIndex:0];
    [enc setBuffer:out offset:0 atIndex:1];
    [enc setBytes:&bins length:sizeof(bins) atIndex:2];
    [enc dispatchThreads:MTLSizeMake(n,1,1) threadsPerThreadgroup:MTLSizeMake(128,1,1)];
    [enc endEncoding];
    [cmd commit];
    { py::gil_scoped_release release; [cmd waitUntilCompleted]; }
    if (cmd.status!=MTLCommandBufferStatusCompleted)
      throw std::runtime_error("transition count failed");
    std::memcpy(result.mutable_data(),out.contents,result.nbytes());
    return result;
  }
}

PYBIND11_MODULE(_metal, m) {
  m.def("transitions", &transitions);
  py::class_<RayEngine>(m, "RayEngine").def(py::init<Matrix, Matrix>()).def("predict", &RayEngine::predict);
  m.def("paths", &paths);
}
