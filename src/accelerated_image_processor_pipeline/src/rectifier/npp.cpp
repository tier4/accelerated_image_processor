// Copyright 2025 TIER IV, Inc.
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

#include "accelerated_image_processor_pipeline/rectifier.hpp"
#include "utility.hpp"

#include <accelerated_image_processor_common/helper.hpp>

#include <memory>

#ifdef NPP_AVAILABLE
#include <cuda_runtime.h>
#include <npp.h>
#include <nppdefs.h>
#include <nppi.h>
#endif

namespace accelerated_image_processor::pipeline
{
#ifdef NPP_AVAILABLE
namespace
{
/**
 * @brief The NPP stream context for a CUDA stream on the current device, for the NPP functions
 * with the _Ctx suffix. CUDA 13 removed the NPP functions without it, and nppSetStream with them;
 * the _Ctx functions and NppStreamContext are the same from CUDA 10.1 on (CUDA 12 and 13 alike).
 */
NppStreamContext make_npp_stream_context(cudaStream_t stream)
{
  NppStreamContext ctx{};
  ctx.hStream = stream;
  CHECK_CUDA(cudaGetDevice(&ctx.nCudaDeviceId));
  CHECK_CUDA(cudaDeviceGetAttribute(
    &ctx.nMultiProcessorCount, cudaDevAttrMultiProcessorCount, ctx.nCudaDeviceId));
  CHECK_CUDA(cudaDeviceGetAttribute(
    &ctx.nMaxThreadsPerMultiProcessor, cudaDevAttrMaxThreadsPerMultiProcessor, ctx.nCudaDeviceId));
  CHECK_CUDA(cudaDeviceGetAttribute(
    &ctx.nMaxThreadsPerBlock, cudaDevAttrMaxThreadsPerBlock, ctx.nCudaDeviceId));
  int shared_mem_per_block = 0;
  CHECK_CUDA(cudaDeviceGetAttribute(
    &shared_mem_per_block, cudaDevAttrMaxSharedMemoryPerBlock, ctx.nCudaDeviceId));
  ctx.nSharedMemPerBlock = static_cast<size_t>(shared_mem_per_block);
  CHECK_CUDA(cudaDeviceGetAttribute(
    &ctx.nCudaDevAttrComputeCapabilityMajor, cudaDevAttrComputeCapabilityMajor,
    ctx.nCudaDeviceId));
  CHECK_CUDA(cudaDeviceGetAttribute(
    &ctx.nCudaDevAttrComputeCapabilityMinor, cudaDevAttrComputeCapabilityMinor,
    ctx.nCudaDeviceId));
  CHECK_CUDA(cudaStreamGetFlags(ctx.hStream, &ctx.nStreamFlags));
  return ctx;
}
}  // namespace

/**
 * @brief Rectifier using NPP.
 */
class NppRectifier final : public Rectifier
{
public:
  NppRectifier() : Rectifier(RectifierBackend::NPP)
  {
    cudaStreamCreateWithFlags(&stream_, cudaStreamNonBlocking);
    npp_stream_ctx_ = make_npp_stream_context(stream_);
  }
  ~NppRectifier() override
  {
    if (map_x_ != nullptr) {
      nppiFree(map_x_);
      map_x_ = nullptr;
    }
    if (map_y_ != nullptr) {
      nppiFree(map_y_);
      map_y_ = nullptr;
    }
    if (src_ != nullptr) {
      nppiFree(src_);
      src_ = nullptr;
    }
    if (dst_ != nullptr) {
      nppiFree(dst_);
      dst_ = nullptr;
    }
    cudaStreamDestroy(stream_);
  }

private:
  common::Image process_impl(const common::Image & image) override
  {
    common::Image result;
    result.frame_id = image.frame_id;
    result.timestamp = image.timestamp;
    result.height = image.height;
    result.width = image.width;
    result.step = image.step;
    result.encoding = image.encoding;
    result.format = image.format;
    result.data.resize(image.data.size());

    NppiRect src_roi = {0, 0, static_cast<int>(image.width), static_cast<int>(image.height)};
    NppiSize src_size = {static_cast<int>(image.width), static_cast<int>(image.height)};
    NppiSize dst_roi_size = {static_cast<int>(image.width), static_cast<int>(image.height)};

    CHECK_CUDA(cudaMemcpy2DAsync(
      src_, src_step_, image.data.data(), image.step, image.width * 3, image.height,
      cudaMemcpyHostToDevice, stream_));

    CHECK_NPP(nppiRemap_8u_C3R_Ctx(
      src_, src_size, src_step_, src_roi, map_x_, map_x_step_, map_y_, map_y_step_, dst_, dst_step_,
      dst_roi_size, NPPI_INTER_LINEAR, npp_stream_ctx_));

    CHECK_CUDA(cudaMemcpy2DAsync(
      static_cast<void *>(result.data.data()), result.step, static_cast<const void *>(dst_),
      dst_step_,
      image.width * 3 * sizeof(Npp8u),  // in byte
      image.height, cudaMemcpyDeviceToHost, stream_));

    CHECK_CUDA(cudaStreamSynchronize(stream_));

    return result;
  }

  common::CameraInfo prepare_maps(const common::CameraInfo & camera_info) override
  {
    map_x_ = nppiMalloc_32f_C1(camera_info.width, camera_info.height, &map_x_step_);
    map_y_ = nppiMalloc_32f_C1(camera_info.width, camera_info.height, &map_y_step_);

    src_ = nppiMalloc_8u_C3(camera_info.width, camera_info.height, &src_step_);
    dst_ = nppiMalloc_8u_C3(camera_info.width, camera_info.height, &dst_step_);

    float * map_x = new float[camera_info.width * camera_info.height];
    float * map_y = new float[camera_info.width * camera_info.height];

    common::CameraInfo camera_info_rect = compute_maps(camera_info, map_x, map_y, alpha());

    CHECK_CUDA(cudaMemcpy2DAsync(
      map_x_, map_x_step_, map_x, camera_info.width * sizeof(float),
      camera_info.width * sizeof(float), camera_info.height, cudaMemcpyHostToDevice, stream_));
    CHECK_CUDA(cudaMemcpy2DAsync(
      map_y_, map_y_step_, map_y, camera_info.width * sizeof(float),
      camera_info.width * sizeof(float), camera_info.height, cudaMemcpyHostToDevice, stream_));

    CHECK_CUDA(cudaStreamSynchronize(stream_));

    delete[] map_x;
    delete[] map_y;

    return camera_info_rect;
  }

  Npp32f * map_x_{nullptr};
  Npp32f * map_y_{nullptr};
  int map_x_step_{0};
  int map_y_step_{0};
  Npp8u * src_{nullptr};
  Npp8u * dst_{nullptr};
  int src_step_{0};
  int dst_step_{0};
  cudaStream_t stream_;
  NppStreamContext npp_stream_ctx_{};
};

std::unique_ptr<Rectifier> make_npp_rectifier()
{
  return std::make_unique<NppRectifier>();
}
#else
std::unique_ptr<Rectifier> make_npp_rectifier()
{
  return nullptr;
}
#endif  // NPP_AVAILABLE
}  // namespace accelerated_image_processor::pipeline
