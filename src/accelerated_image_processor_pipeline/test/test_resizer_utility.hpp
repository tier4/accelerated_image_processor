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

#include "accelerated_image_processor_pipeline/resizer.hpp"

#include <accelerated_image_processor_common/datatype.hpp>

#include <gtest/gtest.h>

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <string>

namespace accelerated_image_processor::pipeline
{
inline constexpr char test_frame_id[] = "camera";
inline constexpr int64_t test_timestamp = 123456789;

/**
 * @brief Return a raw RGB image whose channels are smooth ramps. `padding` extra bytes are appended
 * to every row and filled with 255, so that a resizer that ignored `step` would be noticed.
 */
inline common::Image make_ramp_image(uint32_t width, uint32_t height, uint32_t padding = 0)
{
  common::Image image{};
  image.frame_id = test_frame_id;
  image.timestamp = test_timestamp;
  image.width = width;
  image.height = height;
  image.step = width * 3 + padding;
  image.encoding = common::ImageEncoding::RGB;
  image.format = common::ImageFormat::RAW;
  image.data.assign(static_cast<size_t>(image.step) * height, 255);
  for (uint32_t y = 0; y < height; ++y) {
    for (uint32_t x = 0; x < width; ++x) {
      uint8_t * pixel = &image.data[static_cast<size_t>(y) * image.step + x * 3];
      pixel[0] = static_cast<uint8_t>(x * 200 / width);
      pixel[1] = static_cast<uint8_t>(y * 200 / height);
      pixel[2] = static_cast<uint8_t>((x + y) * 200 / (width + height));
    }
  }
  return image;
}

/**
 * @brief Return a raw RGB image filled with one color.
 */
inline common::Image make_uniform_image(
  uint32_t width, uint32_t height, uint8_t r, uint8_t g, uint8_t b)
{
  common::Image image = make_ramp_image(width, height);
  for (size_t i = 0; i < image.data.size(); i += 3) {
    image.data[i + 0] = r;
    image.data[i + 1] = g;
    image.data[i + 2] = b;
  }
  return image;
}

inline void set_size(Resizer & resizer, int width, int height)
{
  resizer.parameter_value<int>("width") = width;
  resizer.parameter_value<int>("height") = height;
}

/**
 * @brief Check the size and that the metadata of the input is carried over.
 */
inline void expect_resized(
  const common::Image & result, const common::Image & input, uint32_t width, uint32_t height)
{
  EXPECT_EQ(result.width, width);
  EXPECT_EQ(result.height, height);
  EXPECT_EQ(result.step, width * 3);
  EXPECT_EQ(result.data.size(), static_cast<size_t>(width) * height * 3);
  EXPECT_EQ(result.frame_id, input.frame_id);
  EXPECT_EQ(result.timestamp, input.timestamp);
  EXPECT_EQ(result.encoding, input.encoding);
  EXPECT_EQ(result.format, input.format);
}

/**
 * @brief Return the largest absolute difference between two buffers of the same size.
 */
inline int max_abs_difference(const common::Image & lhs, const common::Image & rhs)
{
  EXPECT_EQ(lhs.data.size(), rhs.data.size());
  int result = 0;
  for (size_t i = 0; i < std::min(lhs.data.size(), rhs.data.size()); ++i) {
    result = std::max(result, std::abs(static_cast<int>(lhs.data[i]) - rhs.data[i]));
  }
  return result;
}
}  // namespace accelerated_image_processor::pipeline
