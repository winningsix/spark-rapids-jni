/*
 * Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "program.hpp"
#include "source.hpp"

#include <nvJitLink.h>
#include <nvrtc.h>

#include <fstream>
#include <random>
#include <sstream>

namespace cudf_spark::expr {
namespace {
std::string generate(Plan const& plan)
{
  std::ostringstream s;
  s << device_source << R"(
using namespace cudf_spark::expr;
extern "C" __global__ void evaluate(Launch l,int work) {
 int i=blockIdx.x*blockDim.x+threadIdx.x;
 int row=l.keys ? (i<work?i:-1) : selected(l,i);
 Value v[max_nodes];
 if(row>=0) {
)";
  for (int i = 0; i < plan.count; ++i) {
    auto const& n = plan.nodes[i];
    s << "v[" << i << "]=step(ExprIR{" << n.kind << "," << n.op << "," << n.type << "," << n.source
      << "," << n.mode << "," << n.guard << "," << n.a << "," << n.b << "," << n.c << ",(long long)"
      << uint64_t(n.imm) << "ULL},v,l,row);\n";
  }
  s << "}\n";
  for (int j = 0; j < plan.outputs; ++j) {
    int root = plan.roots[j];
    s << "if(l.keys){if(row>=0) l.keys[(unsigned long long)i*" << plan.outputs << "+" << j << "]=v["
      << root << "];}"
      << "else emit(l,i,row," << j << "," << plan.nodes[root].type << ",row>=0?v[" << root
      << "]:Value{});\n";
  }
  return s.str() + "}\n";
}
struct Compiler {
  nvrtcProgram prog{};
  nvJitLinkHandle link{};
  ~Compiler()
  {
    if (prog) nvrtcDestroyProgram(&prog);
    if (link) nvJitLinkDestroy(&link);
  }
  std::vector<char> run(std::string const& source, std::string const& arch)
  {
    auto check = [](nvrtcResult r) {
      if (r != NVRTC_SUCCESS) throw std::runtime_error(nvrtcGetErrorString(r));
    };
    check(nvrtcCreateProgram(&prog, source.c_str(), "expression.cu", 0, nullptr, nullptr));
    auto gpu              = "--gpu-architecture=compute_" + arch;
    char const* options[] = {
      "--std=c++17", "-dlto", "--device-int128", "--fmad=false", gpu.c_str()};
    if (nvrtcCompileProgram(prog, 5, options) != NVRTC_SUCCESS) {
      size_t n;
      check(nvrtcGetProgramLogSize(prog, &n));
      std::string log(n, ' ');
      check(nvrtcGetProgramLog(prog, log.data()));
      throw std::runtime_error(log);
    }
    size_t n;
    check(nvrtcGetLTOIRSize(prog, &n));
    std::vector<char> ir(n);
    check(nvrtcGetLTOIR(prog, ir.data()));
    auto sm            = "-arch=sm_" + arch;
    char const* opts[] = {sm.c_str(), "-lto"};
    auto linked        = [](nvJitLinkResult r) {
      if (r != NVJITLINK_SUCCESS)
        throw std::runtime_error("LTO link failed " + std::to_string(int(r)));
    };
    linked(nvJitLinkCreate(&link, 2, opts));
    linked(nvJitLinkAddData(link, NVJITLINK_INPUT_LTOIR, ir.data(), ir.size(), "expression"));
    linked(nvJitLinkComplete(link));
    linked(nvJitLinkGetLinkedCubinSize(link, &n));
    std::vector<char> image(n);
    linked(nvJitLinkGetLinkedCubin(link, image.data()));
    return image;
  }
};
}  // namespace

bool specialize(Program& p, std::filesystem::path const& dir)
{
  int device, major, minor, rt_major, rt_minor;
  CUDF_CUDA_TRY(cudaGetDevice(&device));
  CUDF_CUDA_TRY(cudaSetDevice(device));
  CUDF_CUDA_TRY(cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, device));
  CUDF_CUDA_TRY(cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, device));
  nvrtcVersion(&rt_major, &rt_minor);
  std::string arch = std::to_string(major) + std::to_string(minor);
  auto source      = generate(p.plan);
  auto key  = std::to_string(rt_major) + "." + std::to_string(rt_minor) + "-" + arch + "-" + source;
  auto file = dir / (std::to_string(std::hash<std::string>{}(key)) + ".cubin");
  std::filesystem::create_directories(dir);
  auto load = [&](std::vector<char> const& image) {
    auto mod = std::make_shared<Module>();
    if (cuModuleLoadData(&mod->module, image.data()) != CUDA_SUCCESS ||
        cuModuleGetFunction(&mod->kernel, mod->module, "evaluate") != CUDA_SUCCESS)
      return false;
    p.module = mod;
    return true;
  };
  // Compare the complete key to protect against collisions. Publish only a
  // closed file so concurrent compiles never observe partially written code.
  std::ifstream in(file, std::ios::binary);
  std::string stored(key.size(), ' ');
  uint64_t size = 0;
  if (in.read(stored.data(), stored.size()) && stored == key &&
      in.read(reinterpret_cast<char*>(&size), sizeof(size)) && size > 0 && size < (64u << 20)) {
    std::vector<char> image(size);
    if (in.read(image.data(), size) && load(image)) return true;
  }
  auto image = Compiler{}.run(source, arch);
  CUDF_EXPECTS(load(image), "Cannot load compiled CUDA kernel");
  auto tmp = file.string() + "." + std::to_string(std::random_device{}());
  std::ofstream out(tmp, std::ios::binary);
  size = image.size();
  out.write(key.data(), key.size())
    .write(reinterpret_cast<char*>(&size), sizeof(size))
    .write(image.data(), size);
  out.close();
  CUDF_EXPECTS(out, "Cannot write expression cache");
  std::filesystem::rename(tmp, file);
  return false;
}
}  // namespace cudf_spark::expr
