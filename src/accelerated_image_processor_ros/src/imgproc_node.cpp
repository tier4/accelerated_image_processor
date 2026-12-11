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

#include "imgproc_node.hpp"

#include "accelerated_image_processor_ros/conversion.hpp"
#include "accelerated_image_processor_ros/parameter.hpp"
#include "accelerated_image_processor_ros/qos.hpp"

#include <sensor_msgs/distortion_models.hpp>

#include <chrono>
#include <exception>
#include <memory>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>

namespace accelerated_image_processor::ros
{
ImgProcNode::ImgProcNode(const rclcpp::NodeOptions & options) : Node("imgproc_node", options)
{
  auto max_task_length = this->declare_parameter<int>("max_task_length");
  auto compression_type = this->declare_parameter<std::string>("compressor.type");
  auto do_rectify = this->declare_parameter<bool>("rectifier.do_rectify");
  // Declared with a default so that parameter files written before the resizer keep working.
  auto do_resize = this->declare_parameter<bool>("resizer.do_resize", false);

  use_jpeg_compression_ =
    compression::to_compression_type(compression_type) == compression::CompressionType::JPEG;

  // raw compressor
  {
    raw_compressor_ = compression::create_compressor<ImgProcNode, &ImgProcNode::publish_compressed>(
      compression_type, this);
    fetch_parameters(this, raw_compressor_.get(), "compressor");
  }

  // rectifier (rectification & compression)
  if (do_rectify) {
    // TODO(ktro2828):
    // - Implement composable processor that embraces multiple processors
    // - Enable to share a CUDA stream across multiple processors
    raw_rectifier_ =
      pipeline::create_rectifier<ImgProcNode, &ImgProcNode::publish_rectified_raw>(this);
    rectified_compressor_ =
      compression::create_compressor<ImgProcNode, &ImgProcNode::publish_rectified_compressed>(
        compression_type, this);

    fetch_parameters(this, raw_rectifier_.get(), "rectifier");
    fetch_parameters(this, rectified_compressor_.get(), "compressor");
  }

  // resizer
  if (do_resize) {
    raw_resizer_ = pipeline::create_resizer<ImgProcNode, &ImgProcNode::publish_resized>(this);
    fetch_parameters(this, raw_resizer_.get(), "resizer");

    // Fail at startup instead of in the worker thread.
    raw_resizer_->interpolation();
    if (!raw_resizer_->is_ready()) {
      throw std::invalid_argument(
        "resizer.do_resize is true, but neither resizer.width nor resizer.height is positive");
    }
  }

  qos_request_timer_ = rclcpp::create_timer(
    this, this->get_clock(), std::chrono::milliseconds(100),
    [this, do_rectify, max_task_length]() { this->determine_qos(do_rectify, max_task_length); });
}

void ImgProcNode::determine_qos(const bool do_rectify, const int max_task_length)
{
  auto image_topic = this->get_node_topics_interface()->resolve_topic_name("image_raw", false);
  auto info_topic = this->get_node_topics_interface()->resolve_topic_name("camera_info", false);

  const bool do_resize = raw_resizer_ != nullptr;

  rclcpp::QoS info_qos(1);
  constexpr int throttle_period_ms = 1000;
  const bool has_info_qos =
    (do_rectify || do_resize) && find_qos(this, info_topic, info_qos, throttle_period_ms);

  // Compression and rectification start as soon as their inputs are there. The resizer is set up
  // separately below, so that a missing camera info delays only the resized image.
  if (!image_subscription_) {
    rclcpp::QoS image_qos(1);
    if (
      !find_qos(this, image_topic, image_qos, throttle_period_ms) ||
      (do_rectify && !has_info_qos)) {
      RCLCPP_ERROR_THROTTLE(
        this->get_logger(), *this->get_clock(), throttle_period_ms,
        "Failed to find image QoS settings");
      return;
    }
    image_qos_ = image_qos;
    setup_image_pipeline(do_rectify, max_task_length, image_topic, info_topic, image_qos, info_qos);
  }

  if (do_resize) {
    if (!has_info_qos) {
      RCLCPP_WARN_THROTTLE(
        this->get_logger(), *this->get_clock(), 5000,
        "Waiting for a camera info publisher before resizing; other outputs are not affected");
      return;
    }

    if (!info_subscription_) {
      info_subscription_ = this->create_subscription<sensor_msgs::msg::CameraInfo>(
        info_topic, info_qos, [this](const sensor_msgs::msg::CameraInfo::ConstSharedPtr msg) {
          this->on_camera_info(msg);
        });
    }

    resized_raw_publisher_ =
      this->create_publisher<sensor_msgs::msg::Image>("image_resized", image_qos_.value());
    resized_info_publisher_ =
      this->create_publisher<sensor_msgs::msg::CameraInfo>("image_resized/camera_info", info_qos);

    // The resized image feeds consumers that want the newest frame, so a frame that is still
    // waiting when the next one arrives is dropped instead of queued up to max_task_length.
    constexpr size_t resize_queue_length = 1;
    // on_image may already be subscribed at this point and reads resize_worker_. That is safe
    // also with a multi-threaded executor: this timer and the image subscription are both in the
    // node's default callback group, which is MutuallyExclusive, so they never run at the same
    // time. Keep them in the same group.
    resize_worker_.emplace(resize_queue_length);
  }

  // once all queries received, stop the timer callback
  qos_request_timer_->cancel();
}

void ImgProcNode::setup_image_pipeline(
  const bool do_rectify, const int max_task_length, const std::string & image_topic,
  const std::string & info_topic, const rclcpp::QoS & image_qos, const rclcpp::QoS & info_qos)
{
  image_subscription_ = this->create_subscription<sensor_msgs::msg::Image>(
    image_topic, image_qos,
    [this](const sensor_msgs::msg::Image::ConstSharedPtr msg) { this->on_image(msg); });

  if (use_jpeg_compression_) {
    compressed_publisher_ =
      this->create_publisher<sensor_msgs::msg::CompressedImage>("image_raw/compressed", image_qos);
  } else {
    compressed_publisher_ = this->create_publisher<ffmpeg_image_transport_msgs::msg::FFMPEGPacket>(
      "image_raw/compressed", image_qos);
  }

  compression_worker_.emplace(max_task_length);

  if (do_rectify) {
    info_subscription_ = this->create_subscription<sensor_msgs::msg::CameraInfo>(
      info_topic, info_qos, [this](const sensor_msgs::msg::CameraInfo::ConstSharedPtr msg) {
        this->on_camera_info(msg);
      });

    rectified_raw_publisher_ =
      this->create_publisher<sensor_msgs::msg::Image>("image_rect", image_qos);
    rectified_info_publisher_ =
      this->create_publisher<sensor_msgs::msg::CameraInfo>("image_rect/camera_info", info_qos);
    if (use_jpeg_compression_) {
      rectified_compressed_publisher_ = this->create_publisher<sensor_msgs::msg::CompressedImage>(
        "image_rect/compressed", image_qos);
    } else {
      rectified_compressed_publisher_ =
        this->create_publisher<ffmpeg_image_transport_msgs::msg::FFMPEGPacket>(
          "image_rect/compressed", image_qos);
    }

    rectification_worker_.emplace(max_task_length);
  }
}

void ImgProcNode::on_image(const sensor_msgs::msg::Image::ConstSharedPtr msg)
{
  // Try to catch the compressor exception before proceeding with the new frame
  if (raw_compressor_) {
    if (auto exception_ptr = raw_compressor_->exception_ptr(); exception_ptr) {
      std::rethrow_exception(exception_ptr);
    }
  }

  if (rectified_compressor_) {
    if (auto exception_ptr = rectified_compressor_->exception_ptr(); exception_ptr) {
      std::rethrow_exception(exception_ptr);
    }
  }

  const auto image = std::make_shared<const common::Image>(from_ros_raw(*msg));

  // raw image compression
  if (compression_worker_) {
    // NOTE: capture `msg` by value to extend the lifetime of the shared pointer at least until the
    // task is completed
    compression_worker_->add_task([this, image, msg]() { raw_compressor_->process(*image); });
  }

  // raw image rectification and compression
  if (rectification_worker_) {
    // NOTE: capture `msg` by value to extend the lifetime of the shared pointer at least until the
    // task is completed
    rectification_worker_->add_task([this, image, msg]() {
      const auto rectified = raw_rectifier_->process(*image);
      if (rectified) {
        rectified_compressor_->process(rectified.value());
      }
    });
  }

  // raw image resizing
  if (resize_worker_) {
    resize_worker_->add_task([this, image]() { raw_resizer_->process(*image); });
  }
}

void ImgProcNode::on_camera_info(const sensor_msgs::msg::CameraInfo::ConstSharedPtr msg)
{
  if (raw_rectifier_ && !raw_rectifier_->is_ready()) {
    raw_rectifier_->set_camera_info(from_ros_info(*msg));
  }

  if (!raw_resizer_) {
    // The rectifier needs the camera info only once.
    info_subscription_.reset();
    return;
  }

  std::lock_guard<std::mutex> lock(raw_camera_info_mtx_);
  raw_camera_info_ = msg;
}

void ImgProcNode::publish_compressed(const common::Image & image)
{
  if (use_jpeg_compression_) {
    auto compressed = to_ros_compressed(image);
    std::dynamic_pointer_cast<rclcpp::Publisher<sensor_msgs::msg::CompressedImage>>(
      compressed_publisher_)
      ->publish(std::move(compressed));
  } else {
    auto compressed = to_ros_ffmpeg(image);
    std::dynamic_pointer_cast<rclcpp::Publisher<ffmpeg_image_transport_msgs::msg::FFMPEGPacket>>(
      compressed_publisher_)
      ->publish(std::move(compressed));
  }
}

void ImgProcNode::publish_rectified_raw(const common::Image & image)
{
  auto raw = to_ros_raw(image);
  auto info = to_ros_info(raw_rectifier_->camera_info().value());
  rectified_raw_publisher_->publish(std::move(raw));
  rectified_info_publisher_->publish(std::move(info));
}

void ImgProcNode::publish_rectified_compressed(const common::Image & image)
{
  if (use_jpeg_compression_) {
    auto compressed = to_ros_compressed(image);
    std::dynamic_pointer_cast<rclcpp::Publisher<sensor_msgs::msg::CompressedImage>>(
      rectified_compressed_publisher_)
      ->publish(std::move(compressed));
  } else {
    auto compressed = to_ros_ffmpeg(image);
    std::dynamic_pointer_cast<rclcpp::Publisher<ffmpeg_image_transport_msgs::msg::FFMPEGPacket>>(
      rectified_compressed_publisher_)
      ->publish(std::move(compressed));
  }
}

void ImgProcNode::publish_resized(const common::Image & image)
{
  auto raw = std::make_unique<sensor_msgs::msg::Image>(to_ros_raw(image));
  const auto header = raw->header;
  resized_raw_publisher_->publish(std::move(raw));

  sensor_msgs::msg::CameraInfo::ConstSharedPtr raw_info;
  {
    std::lock_guard<std::mutex> lock(raw_camera_info_mtx_);
    raw_info = raw_camera_info_;
  }

  std::optional<common::CameraInfo> resized_info;
  if (raw_info) {
    // Resizing scales the size, K, P and the ROI and does not look at the distortion model. The
    // conversion rejects models the common package does not know, including the empty one of an
    // uncalibrated camera, so a known model stands in here and the original is put back below.
    auto geometry = *raw_info;
    geometry.distortion_model = sensor_msgs::distortion_models::PLUMB_BOB;
    resized_info = raw_resizer_->resize_camera_info(from_ros_info(geometry));
  }

  constexpr int throttle_period_ms = 5000;
  if (!resized_info) {
    RCLCPP_WARN_THROTTLE(
      this->get_logger(), *this->get_clock(), throttle_period_ms,
      "No camera info received yet; publishing the resized image without it");
    return;
  }
  if (resized_info->width != image.width || resized_info->height != image.height) {
    RCLCPP_WARN_THROTTLE(
      this->get_logger(), *this->get_clock(), throttle_period_ms,
      "Camera info does not match the image size (resized: %ux%u vs %ux%u); not publishing it",
      resized_info->width, resized_info->height, image.width, image.height);
    return;
  }

  // The camera info describes the frame that was just published, so it carries its header.
  auto info = std::make_unique<sensor_msgs::msg::CameraInfo>(to_ros_info(resized_info.value()));
  info->header = header;
  info->distortion_model = raw_info->distortion_model;
  resized_info_publisher_->publish(std::move(info));
}
}  // namespace accelerated_image_processor::ros

#include <rclcpp_components/register_node_macro.hpp>
RCLCPP_COMPONENTS_REGISTER_NODE(accelerated_image_processor::ros::ImgProcNode)
