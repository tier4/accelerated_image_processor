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

#include <cmath>
#include <cstddef>
#include <optional>
#include <stdexcept>
#include <string>

namespace accelerated_image_processor::pipeline
{
ResizeInterpolation Resizer::interpolation() const
{
  const auto & name = this->parameter_value<std::string>("interpolation");
  if (name == "area") {
    return ResizeInterpolation::AREA;
  } else if (name == "linear") {
    return ResizeInterpolation::LINEAR;
  }
  throw std::invalid_argument("Unsupported interpolation: " + name + " (expected area or linear)");
}

std::optional<ImageSize> Resizer::output_size(uint32_t input_width, uint32_t input_height) const
{
  if (!is_ready() || input_width == 0 || input_height == 0) {
    return std::nullopt;
  }

  auto width = static_cast<uint32_t>(this->parameter_value<int>("width"));
  auto height = static_cast<uint32_t>(this->parameter_value<int>("height"));
  if (width == 0) {
    width =
      static_cast<uint32_t>(std::lround(static_cast<double>(input_width) * height / input_height));
  } else if (height == 0) {
    height =
      static_cast<uint32_t>(std::lround(static_cast<double>(input_height) * width / input_width));
  }

  // An extreme aspect ratio can round the derived side down to nothing.
  if (width == 0 || height == 0) {
    return std::nullopt;
  }
  return ImageSize{width, height};
}

std::optional<common::CameraInfo> Resizer::resize_camera_info(
  const common::CameraInfo & camera_info) const
{
  const auto size = output_size(camera_info.width, camera_info.height);
  if (!size) {
    return std::nullopt;
  }

  const double scale_x = static_cast<double>(size->width) / camera_info.width;
  const double scale_y = static_cast<double>(size->height) / camera_info.height;

  common::CameraInfo resized = camera_info;
  resized.width = size->width;
  resized.height = size->height;

  resized.k[0] *= scale_x;  // fx
  resized.k[2] *= scale_x;  // cx
  resized.k[4] *= scale_y;  // fy
  resized.k[5] *= scale_y;  // cy

  resized.p[0] *= scale_x;  // fx'
  resized.p[2] *= scale_x;  // cx'
  resized.p[3] *= scale_x;  // Tx
  resized.p[5] *= scale_y;  // fy'
  resized.p[6] *= scale_y;  // cy'
  resized.p[7] *= scale_y;  // Ty

  resized.roi.x_offset = static_cast<uint32_t>(std::lround(camera_info.roi.x_offset * scale_x));
  resized.roi.y_offset = static_cast<uint32_t>(std::lround(camera_info.roi.y_offset * scale_y));
  resized.roi.width = static_cast<uint32_t>(std::lround(camera_info.roi.width * scale_x));
  resized.roi.height = static_cast<uint32_t>(std::lround(camera_info.roi.height * scale_y));

  return resized;
}

bool Resizer::is_ready() const
{
  const auto width = this->parameter_value<int>("width");
  const auto height = this->parameter_value<int>("height");
  return width >= 0 && height >= 0 && (width > 0 || height > 0);
}

bool Resizer::is_supported(const common::Image & image)
{
  return image.format == common::ImageFormat::RAW && image.width > 0 && image.height > 0 &&
         image.step >= image.width * 3 &&
         image.data.size() >= static_cast<size_t>(image.step) * image.height;
}

common::Image Resizer::make_output(const common::Image & image, const ImageSize & size)
{
  common::Image result;
  result.frame_id = image.frame_id;
  result.timestamp = image.timestamp;
  result.height = size.height;
  result.width = size.width;
  result.format = image.format;
  result.is_bigendian = image.is_bigendian;
  result.step = size.width * 3;
  result.encoding = image.encoding;
  result.data.resize(static_cast<size_t>(result.step) * result.height);
  return result;
}
}  // namespace accelerated_image_processor::pipeline
