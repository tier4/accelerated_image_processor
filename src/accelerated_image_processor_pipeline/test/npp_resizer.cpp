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

#include <string>
#include <tuple>

#ifdef NPP_AVAILABLE
namespace accelerated_image_processor::pipeline
{
TEST(TestNppResizer, NotReadyWithoutSize)
{
  auto resizer = make_npp_resizer();
  ASSERT_NE(resizer, nullptr);
  EXPECT_EQ(resizer->backend(), ResizerBackend::NPP);
  EXPECT_FALSE(resizer->is_ready());
  EXPECT_FALSE(resizer->process(make_ramp_image(64, 48)).has_value());
}

TEST(TestNppResizer, KeepsMetadataAndAspectRatio)
{
  auto resizer = make_npp_resizer();
  set_size(*resizer, 0, 480);

  const auto input = make_ramp_image(2880, 1860);
  const auto result = resizer->process(input);
  ASSERT_TRUE(result.has_value());
  expect_resized(*result, input, 743, 480);
}

TEST(TestNppResizer, UniformImageStaysUniform)
{
  for (const std::string interpolation : {"area", "linear"}) {
    auto resizer = make_npp_resizer();
    set_size(*resizer, 0, 100);
    resizer->parameter_value<std::string>("interpolation") = interpolation;

    const auto input = make_uniform_image(640, 480, 12, 134, 250);
    const auto result = resizer->process(input);
    ASSERT_TRUE(result.has_value());
    EXPECT_EQ(max_abs_difference(*result, make_uniform_image(133, 100, 12, 134, 250)), 0)
      << interpolation;
  }
}

TEST(TestNppResizer, MatchesCpuResizer)
{
  // Both backends average the covered source area; they may round differently.
  constexpr int tolerance = 1;

  for (const uint32_t padding : {0u, 5u}) {
    auto npp_resizer = make_npp_resizer();
    auto cpu_resizer = make_cpu_resizer();
    set_size(*npp_resizer, 0, 480);
    set_size(*cpu_resizer, 0, 480);

    const auto input = make_ramp_image(2880, 1860, padding);
    const auto npp_result = npp_resizer->process(input);
    const auto cpu_result = cpu_resizer->process(input);
    ASSERT_TRUE(npp_result.has_value());
    ASSERT_TRUE(cpu_result.has_value());
    EXPECT_LE(max_abs_difference(*npp_result, *cpu_result), tolerance) << "padding " << padding;
  }
}

TEST(TestNppResizer, FollowsInputSizeChanges)
{
  auto resizer = make_npp_resizer();
  set_size(*resizer, 0, 240);

  for (const auto & [width, height, expected_width] :
       {std::tuple{1920u, 1080u, 427u}, std::tuple{1280u, 960u, 320u},
        std::tuple{1920u, 1080u, 427u}}) {
    const auto input = make_ramp_image(width, height);
    const auto result = resizer->process(input);
    ASSERT_TRUE(result.has_value());
    expect_resized(*result, input, expected_width, 240);
  }
}

TEST(TestNppResizer, UpscalesWithLinearInterpolation)
{
  // "area" is defined for downscaling only; an upscale must still succeed.
  auto resizer = make_npp_resizer();
  set_size(*resizer, 128, 96);

  const auto input = make_ramp_image(64, 48);
  const auto result = resizer->process(input);
  ASSERT_TRUE(result.has_value());
  expect_resized(*result, input, 128, 96);
}

TEST(TestNppResizer, RejectsUnsupportedImages)
{
  auto resizer = make_npp_resizer();
  set_size(*resizer, 32, 24);

  auto truncated = make_ramp_image(64, 48);
  truncated.data.resize(truncated.data.size() - 1);
  EXPECT_FALSE(resizer->process(truncated).has_value());
}
}  // namespace accelerated_image_processor::pipeline
#else
TEST(NppResizerSkip, NppUnavailable)
{
  GTEST_SKIP() << "NPP not available. Skipping NppResizer tests.";
}
#endif

int main(int argc, char ** argv)
{
  ::testing::InitGoogleTest(&argc, argv);
  return RUN_ALL_TESTS();
}
