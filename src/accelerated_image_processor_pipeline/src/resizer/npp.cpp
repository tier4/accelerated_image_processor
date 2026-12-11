// Copyright 2026 TIER IV, Inc.
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

#include "accelerated_image_processor_pipeline/resizer.hpp"

#include <memory>

#ifdef NPP_AVAILABLE
#include <cuda_runtime.h>
#include <npp.h>
#include <nppdefs.h>
#include <nppi.h>

#include <cstddef>
#include <iostream>
#endif

namespace accelerated_image_processor::pipeline
{
#ifdef NPP_AVAILABLE
/**
 * @brief Resizer using NPP.
 *
 * The device buffers are allocated on the first image and reallocated only when the input or
 * output size changes. Each instance owns its CUDA stream and passes it to NPP explicitly, so it
 * does not depend on, or disturb, the process-wide NPP stream.
 */
class NppResizer final : public Resizer
{
public:
  NppResizer() : Resizer(ResizerBackend::NPP) {}

  ~NppResizer() override { release(); }

private:
  common::Image process_impl(const common::Image & image) override
  {
    const auto size = output_size(image.width, image.height);
    if (!size || !is_supported(image)) {
      return {};
    }

    const ImageSize src_size{image.width, image.height};
    if (!prepare(src_size, *size)) {
      return {};
    }

    common::Image result = make_output(image, *size);

    const NppiSize npp_src_size{
      static_cast<int>(src_size.width), static_cast<int>(src_size.height)};
    const NppiRect npp_src_roi{0, 0, npp_src_size.width, npp_src_size.height};
    const NppiSize npp_dst_size{static_cast<int>(size->width), static_cast<int>(size->height)};
    const NppiRect npp_dst_roi{0, 0, npp_dst_size.width, npp_dst_size.height};

    // Super-sampling averages over the source area, which NPP defines for downscaling only.
    const bool is_downscale = size->width <= src_size.width && size->height <= src_size.height;
    const int mode = (interpolation() == ResizeInterpolation::AREA && is_downscale)
                       ? NPPI_INTER_SUPER
                       : NPPI_INTER_LINEAR;

    const cudaError_t upload = cudaMemcpy2DAsync(
      src_, src_step_, image.data.data(), image.step, image.width * 3, image.height,
      cudaMemcpyHostToDevice, stream_);
    if (upload != cudaSuccess) {
      return fail("upload", cudaGetErrorName(upload));
    }

    const NppStatus status = nppiResize_8u_C3R_Ctx(
      src_, src_step_, npp_src_size, npp_src_roi, dst_, dst_step_, npp_dst_size, npp_dst_roi, mode,
      context_);
    if (status != NPP_SUCCESS) {
      return fail("nppiResize_8u_C3R_Ctx", status);
    }

    const cudaError_t download = cudaMemcpy2DAsync(
      result.data.data(), result.step, dst_, dst_step_, result.width * 3, result.height,
      cudaMemcpyDeviceToHost, stream_);
    if (download != cudaSuccess) {
      return fail("download", cudaGetErrorName(download));
    }

    const cudaError_t sync = cudaStreamSynchronize(stream_);
    if (sync != cudaSuccess) {
      return fail("synchronize", cudaGetErrorName(sync));
    }

    return result;
  }

  /**
   * @brief Make the stream, the NPP stream context and the device buffers match the given sizes.
   */
  bool prepare(const ImageSize & src_size, const ImageSize & dst_size)
  {
    if (
      src_ != nullptr && src_size.width == src_size_.width && src_size.height == src_size_.height &&
      dst_size.width == dst_size_.width && dst_size.height == dst_size_.height) {
      return true;
    }

    release();

    if (cudaStreamCreateWithFlags(&stream_, cudaStreamNonBlocking) != cudaSuccess) {
      stream_ = nullptr;
      return false;
    }

    // Filled in by hand: nppGetStreamContext() is no longer available in recent NPP releases.
    cudaDeviceProp properties{};
    context_ = NppStreamContext{};
    context_.hStream = stream_;
    if (
      cudaGetDevice(&context_.nCudaDeviceId) != cudaSuccess ||
      cudaGetDeviceProperties(&properties, context_.nCudaDeviceId) != cudaSuccess ||
      cudaStreamGetFlags(stream_, &context_.nStreamFlags) != cudaSuccess) {
      release();
      return false;
    }
    context_.nMultiProcessorCount = properties.multiProcessorCount;
    context_.nMaxThreadsPerMultiProcessor = properties.maxThreadsPerMultiProcessor;
    context_.nMaxThreadsPerBlock = properties.maxThreadsPerBlock;
    context_.nSharedMemPerBlock = properties.sharedMemPerBlock;
    context_.nCudaDevAttrComputeCapabilityMajor = properties.major;
    context_.nCudaDevAttrComputeCapabilityMinor = properties.minor;

    src_ = nppiMalloc_8u_C3(
      static_cast<int>(src_size.width), static_cast<int>(src_size.height), &src_step_);
    dst_ = nppiMalloc_8u_C3(
      static_cast<int>(dst_size.width), static_cast<int>(dst_size.height), &dst_step_);
    if (src_ == nullptr || dst_ == nullptr) {
      release();
      return false;
    }

    src_size_ = src_size;
    dst_size_ = dst_size;
    return true;
  }

  void release()
  {
    if (src_ != nullptr) {
      nppiFree(src_);
      src_ = nullptr;
    }
    if (dst_ != nullptr) {
      nppiFree(dst_);
      dst_ = nullptr;
    }
    if (stream_ != nullptr) {
      cudaStreamDestroy(stream_);
      stream_ = nullptr;
    }
    src_size_ = {0, 0};
    dst_size_ = {0, 0};
  }

  /**
   * @brief Report a failed step and return an invalid image, which makes process() return
   * std::nullopt.
   *
   * Only the first failure and then every 100th one are printed, so that an error that repeats
   * on every frame does not flood the log.
   */
  template <typename T>
  common::Image fail(const char * step, const T & detail)
  {
    constexpr size_t report_every = 100;
    if (failure_count_++ % report_every == 0) {
      std::cerr << "NppResizer: " << step << " failed: " << detail << " (failure " << failure_count_
                << ")" << std::endl;
    }
    return {};
  }

  cudaStream_t stream_{nullptr};
  NppStreamContext context_{};
  Npp8u * src_{nullptr};
  Npp8u * dst_{nullptr};
  int src_step_{0};
  int dst_step_{0};
  ImageSize src_size_{0, 0};
  ImageSize dst_size_{0, 0};
  size_t failure_count_{0};
};

std::unique_ptr<Resizer> make_npp_resizer()
{
  return std::make_unique<NppResizer>();
}
#else
std::unique_ptr<Resizer> make_npp_resizer()
{
  return nullptr;
}
#endif  // NPP_AVAILABLE
}  // namespace accelerated_image_processor::pipeline
