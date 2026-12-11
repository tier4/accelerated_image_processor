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

#include <opencv2/core.hpp>
#include <opencv2/imgproc.hpp>

#include <memory>

namespace accelerated_image_processor::pipeline
{
/**
 * @brief Resizer using OpenCV CPU.
 */
class CpuResizer final : public Resizer
{
public:
  CpuResizer() : Resizer(ResizerBackend::CPU) {}
  ~CpuResizer() override = default;

private:
  common::Image process_impl(const common::Image & image) override
  {
    const auto size = output_size(image.width, image.height);
    if (!size || !is_supported(image)) {
      return {};
    }

    common::Image result = make_output(image, *size);

    // cv::Mat has no const view; the source is only read.
    const cv::Mat src(
      image.height, image.width, CV_8UC3, const_cast<unsigned char *>(image.data.data()),
      image.step);
    cv::Mat dst(result.height, result.width, CV_8UC3, result.data.data(), result.step);

    cv::resize(
      src, dst, dst.size(), 0, 0,
      interpolation() == ResizeInterpolation::AREA ? cv::INTER_AREA : cv::INTER_LINEAR);

    return result;
  }
};

std::unique_ptr<Resizer> make_cpu_resizer()
{
  return std::make_unique<CpuResizer>();
}
}  // namespace accelerated_image_processor::pipeline
