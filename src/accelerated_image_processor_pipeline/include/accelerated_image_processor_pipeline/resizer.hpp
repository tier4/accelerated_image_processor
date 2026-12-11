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

#pragma once

#include <accelerated_image_processor_common/datatype.hpp>
#include <accelerated_image_processor_common/parameter.hpp>
#include <accelerated_image_processor_common/processor.hpp>

#include <cstdint>
#include <memory>
#include <optional>
#include <string>

namespace accelerated_image_processor::pipeline
{
/**
 * @brief Resizer backend.
 */
enum class ResizerBackend : uint8_t { NPP, CPU };

/**
 * @brief Interpolation used for resizing.
 */
enum class ResizeInterpolation : uint8_t {
  AREA,   //!< Average over the source area of each output pixel. Suited to downscaling.
  LINEAR  //!< Bilinear interpolation.
};

/**
 * @brief Image size in pixels.
 */
struct ImageSize
{
  uint32_t width;
  uint32_t height;
};

/**
 * @brief Abstract base class for resizers.
 *
 * A resizer scales raw 3-channel 8-bit images to the size given by the `width` and `height`
 * parameters. If one of them is 0 it is derived from the other so that the aspect ratio of the
 * input is kept. The resizer is not ready while both are 0.
 */
class Resizer : public common::BaseProcessor
{
public:
  explicit Resizer(ResizerBackend backend, common::ParameterMap dedicated_parameters = {})
  : BaseProcessor(
      dedicated_parameters +=
      {{"width", 0}, {"height", 0}, {"interpolation", std::string("area")}}),
    backend_(backend)
  {
  }

  ~Resizer() override = default;

  /**
   * @brief Return the resizing backend.
   */
  ResizerBackend backend() const { return backend_; }

  /**
   * @brief Return the interpolation selected by the `interpolation` parameter.
   * @throw std::invalid_argument if the parameter is neither "area" nor "linear".
   */
  ResizeInterpolation interpolation() const;

  /**
   * @brief Return the output size for an input of the given size, or std::nullopt if the
   * parameters do not define one (both 0, a negative value, or an empty input).
   */
  std::optional<ImageSize> output_size(uint32_t input_width, uint32_t input_height) const;

  /**
   * @brief Return the camera information of the resized image for the camera information of the
   * input image, or std::nullopt if no output size is defined for it.
   *
   * `K`, `P` and the ROI are scaled by the resize factors, and `width` and `height` are replaced.
   * Everything else, including the distortion coefficients, is unchanged by a pure scaling.
   */
  std::optional<common::CameraInfo> resize_camera_info(
    const common::CameraInfo & camera_info) const;

  /**
   * @brief Return true if at least one of `width` and `height` is positive and neither is negative.
   */
  bool is_ready() const override;

protected:
  /**
   * @brief Check that the image is a raw 3-channel 8-bit image whose buffer covers every row.
   */
  static bool is_supported(const common::Image & image);

  /**
   * @brief Return an image of the given size that carries over the metadata of the input and has
   * its buffer allocated.
   */
  static common::Image make_output(const common::Image & image, const ImageSize & size);

private:
  const ResizerBackend backend_;  //!< Resizing backend type.
};

//!< @brief Factory function to create a NppResizer. Returns nullptr if NPP is unavailable.
std::unique_ptr<Resizer> make_npp_resizer();
//!< @brief Factory function to create a CpuResizer.
std::unique_ptr<Resizer> make_cpu_resizer();
}  // namespace accelerated_image_processor::pipeline
