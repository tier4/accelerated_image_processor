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
#include "test_resizer_utility.hpp"

#include <gtest/gtest.h>

#include <stdexcept>
#include <string>

namespace accelerated_image_processor::pipeline
{
TEST(TestCpuResizer, NotReadyWithoutSize)
{
  auto resizer = make_cpu_resizer();
  ASSERT_NE(resizer, nullptr);
  EXPECT_EQ(resizer->backend(), ResizerBackend::CPU);
  EXPECT_FALSE(resizer->is_ready());
  EXPECT_FALSE(resizer->process(make_ramp_image(64, 48)).has_value());

  set_size(*resizer, -1, 48);
  EXPECT_FALSE(resizer->is_ready());
}

TEST(TestCpuResizer, OutputSize)
{
  auto resizer = make_cpu_resizer();

  // Height only: the width follows the aspect ratio (2880 * 480 / 1860 = 743.2).
  set_size(*resizer, 0, 480);
  auto size = resizer->output_size(2880, 1860);
  ASSERT_TRUE(size.has_value());
  EXPECT_EQ(size->width, 743u);
  EXPECT_EQ(size->height, 480u);

  // Width only.
  set_size(*resizer, 960, 0);
  size = resizer->output_size(1920, 1080);
  ASSERT_TRUE(size.has_value());
  EXPECT_EQ(size->width, 960u);
  EXPECT_EQ(size->height, 540u);

  // Both: taken as they are, the aspect ratio is not kept.
  set_size(*resizer, 960, 960);
  size = resizer->output_size(1920, 1080);
  ASSERT_TRUE(size.has_value());
  EXPECT_EQ(size->width, 960u);
  EXPECT_EQ(size->height, 960u);

  EXPECT_FALSE(resizer->output_size(0, 1080).has_value());
}

TEST(TestCpuResizer, KeepsMetadataAndAspectRatio)
{
  auto resizer = make_cpu_resizer();
  set_size(*resizer, 0, 480);

  const auto input = make_ramp_image(2880, 1860);
  const auto result = resizer->process(input);
  ASSERT_TRUE(result.has_value());
  expect_resized(*result, input, 743, 480);
}

TEST(TestCpuResizer, AreaAveragesSourcePixels)
{
  auto resizer = make_cpu_resizer();
  set_size(*resizer, 2, 1);

  // One row of four pixels; halving the width averages neighbouring pairs.
  auto input = make_uniform_image(4, 1, 0, 0, 0);
  const uint8_t red[4] = {10, 30, 100, 200};
  for (int x = 0; x < 4; ++x) {
    input.data[x * 3] = red[x];
  }

  const auto result = resizer->process(input);
  ASSERT_TRUE(result.has_value());
  expect_resized(*result, input, 2, 1);
  EXPECT_EQ(result->data[0], 20);
  EXPECT_EQ(result->data[3], 150);
}

TEST(TestCpuResizer, UniformImageStaysUniform)
{
  for (const std::string interpolation : {"area", "linear"}) {
    auto resizer = make_cpu_resizer();
    set_size(*resizer, 0, 100);
    resizer->parameter_value<std::string>("interpolation") = interpolation;

    const auto input = make_uniform_image(640, 480, 12, 134, 250);
    const auto result = resizer->process(input);
    ASSERT_TRUE(result.has_value());
    EXPECT_EQ(max_abs_difference(*result, make_uniform_image(133, 100, 12, 134, 250)), 0)
      << interpolation;
  }
}

TEST(TestCpuResizer, HonorsRowPadding)
{
  auto resizer = make_cpu_resizer();
  set_size(*resizer, 320, 240);

  const auto packed = resizer->process(make_ramp_image(640, 480));
  const auto padded = resizer->process(make_ramp_image(640, 480, 5));
  ASSERT_TRUE(packed.has_value());
  ASSERT_TRUE(padded.has_value());
  EXPECT_EQ(max_abs_difference(*packed, *padded), 0);
}

TEST(TestCpuResizer, RejectsUnsupportedImages)
{
  auto resizer = make_cpu_resizer();
  set_size(*resizer, 32, 24);

  auto compressed = make_ramp_image(64, 48);
  compressed.format = common::ImageFormat::JPEG;
  EXPECT_FALSE(resizer->process(compressed).has_value());

  auto truncated = make_ramp_image(64, 48);
  truncated.data.resize(truncated.data.size() - 1);
  EXPECT_FALSE(resizer->process(truncated).has_value());
}

TEST(TestCpuResizer, InvalidInterpolationThrows)
{
  auto resizer = make_cpu_resizer();
  EXPECT_EQ(resizer->interpolation(), ResizeInterpolation::AREA);
  resizer->parameter_value<std::string>("interpolation") = "linear";
  EXPECT_EQ(resizer->interpolation(), ResizeInterpolation::LINEAR);
  resizer->parameter_value<std::string>("interpolation") = "cubic";
  EXPECT_THROW(resizer->interpolation(), std::invalid_argument);
}

TEST(TestCpuResizer, CallsPostprocess)
{
  struct Counter
  {
    void count(const common::Image & image)
    {
      ++calls;
      width = image.width;
    }
    int calls{0};
    uint32_t width{0};
  } counter;

  auto resizer = make_cpu_resizer();
  resizer->register_postprocess<Counter, &Counter::count>(&counter);
  set_size(*resizer, 32, 24);
  resizer->process(make_ramp_image(64, 48));
  EXPECT_EQ(counter.calls, 1);
  EXPECT_EQ(counter.width, 32u);
}

TEST(TestResizerCameraInfo, ScalesIntrinsicsAndRoi)
{
  auto resizer = make_cpu_resizer();

  common::CameraInfo info{};
  info.frame_id = test_frame_id;
  info.timestamp = test_timestamp;
  info.width = 2880;
  info.height = 1860;
  info.distortion_model = common::DistortionModel::PLUMB_BOB;
  info.d = {0.1, -0.2, 0.001, 0.002, 0.03};
  info.k = {1000.0, 0.0, 1440.0, 0.0, 1100.0, 930.0, 0.0, 0.0, 1.0};
  info.r = {1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0};
  info.p = {900.0, 0.0, 1400.0, -50.0, 0.0, 950.0, 900.0, 20.0, 0.0, 0.0, 1.0, 0.0};
  info.binning_x = 1;
  info.binning_y = 1;
  info.roi = {288, 186, 1440, 930, false};

  // No output size defined yet.
  EXPECT_FALSE(resizer->resize_camera_info(info).has_value());

  set_size(*resizer, 1440, 465);  // x0.5 horizontally, x0.25 vertically
  const auto resized = resizer->resize_camera_info(info);
  ASSERT_TRUE(resized.has_value());

  EXPECT_EQ(resized->width, 1440u);
  EXPECT_EQ(resized->height, 465u);
  EXPECT_DOUBLE_EQ(resized->k[0], 500.0);
  EXPECT_DOUBLE_EQ(resized->k[2], 720.0);
  EXPECT_DOUBLE_EQ(resized->k[4], 275.0);
  EXPECT_DOUBLE_EQ(resized->k[5], 232.5);
  EXPECT_DOUBLE_EQ(resized->k[8], 1.0);
  EXPECT_DOUBLE_EQ(resized->p[0], 450.0);
  EXPECT_DOUBLE_EQ(resized->p[2], 700.0);
  EXPECT_DOUBLE_EQ(resized->p[3], -25.0);
  EXPECT_DOUBLE_EQ(resized->p[5], 237.5);
  EXPECT_DOUBLE_EQ(resized->p[6], 225.0);
  EXPECT_DOUBLE_EQ(resized->p[7], 5.0);
  EXPECT_DOUBLE_EQ(resized->p[10], 1.0);
  EXPECT_EQ(resized->roi.x_offset, 144u);
  EXPECT_EQ(resized->roi.y_offset, 47u);  // 46.5 rounds up
  EXPECT_EQ(resized->roi.width, 720u);
  EXPECT_EQ(resized->roi.height, 233u);  // 232.5 rounds up

  // Unaffected by a pure scaling.
  EXPECT_EQ(resized->frame_id, info.frame_id);
  EXPECT_EQ(resized->timestamp, info.timestamp);
  EXPECT_EQ(resized->distortion_model, info.distortion_model);
  EXPECT_EQ(resized->d, info.d);
  EXPECT_EQ(resized->r, info.r);
  EXPECT_EQ(resized->binning_x, info.binning_x);
  EXPECT_EQ(resized->binning_y, info.binning_y);
}
}  // namespace accelerated_image_processor::pipeline

int main(int argc, char ** argv)
{
  ::testing::InitGoogleTest(&argc, argv);
  return RUN_ALL_TESTS();
}
