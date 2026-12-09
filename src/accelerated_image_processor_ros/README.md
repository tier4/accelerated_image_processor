# accelerated_image_processor_ros

This package provides ROS-related nodes or plugins using the other accelerated image processor packages.

## `ImgProcNode`

`ImgProcNode` is a comprehensive image processing node that performs various image processing tasks such as image compression, rectification and resizing in a single node.

### Launch Standalone Node

```shell
ros2 launch accelerated_image_processor_ros imgproc.launch.xml
```

### I/O Topics

#### Inputs

| Name          | Type                     | Description                                                                            |
| ------------- | ------------------------ | -------------------------------------------------------------------------------------- |
| `image_raw`   | `sensor_msgs/Image`      | Input raw image                                                                        |
| `camera_info` | `sensor_msgs/CameraInfo` | Camera info (Required only if `rectifier.do_rectify=true` or `resizer.do_resize=true`) |

#### Outputs

| Name                        | Type                          | Description                                                                   |
| --------------------------- | ----------------------------- | ----------------------------------------------------------------------------- |
| `image_raw/compressed`      | `sensor_msgs/CompressedImage` | Compressed image                                                              |
| `image_rect`                | `sensor_msgs/Image`           | Rectified image (Published only if `rectifier.do_rectify=true`)               |
| `image_rect/camera_info`    | `sensor_msgs/CameraInfo`      | Rectified camera info (Published only if `rectifier.do_rectify=true`)         |
| `image_rect/compressed`     | `sensor_msgs/CompressedImage` | Compressed rectified image (Published only if `rectifier.do_rectify=true`)    |
| `image_resized`             | `sensor_msgs/Image`           | Resized raw image (Published only if `resizer.do_resize=true`)                |
| `image_resized/camera_info` | `sensor_msgs/CameraInfo`      | Camera info of the resized image (Published only if `resizer.do_resize=true`) |

For details on how the rectified camera info published to `image_rect/camera_info` is computed, see [Rectified Camera Info](../accelerated_image_processor_pipeline/README.md#rectified-camera-info).

### Parameters

| Name                    | Type     | Default | Description                                                      |
| ----------------------- | -------- | ------- | ---------------------------------------------------------------- |
| `max_task_length`       | `int`    | `5`     | Maximum number of tasks to process in parallel                   |
| `compressor.type`       | `string` | `jpeg`  | Compression type [jpeg, video]                                   |
| `compressor.quality`    | `int`    | `80`    | Compression quality                                              |
| `rectifier.do_rectify`  | `bool`   | `true`  | Whether to rectify the image                                     |
| `rectifier.alpha`       | `double` | `0.0`   | Rectification alpha parameter                                    |
| `resizer.do_resize`     | `bool`   | `false` | Whether to publish a resized copy of the raw image               |
| `resizer.width`         | `int`    | `0`     | Width of the resized image. `0` derives it from `resizer.height` |
| `resizer.height`        | `int`    | `0`     | Height of the resized image. `0` derives it from `resizer.width` |
| `resizer.interpolation` | `string` | `area`  | Interpolation used for resizing [area, linear]                   |

### Resizing

With `resizer.do_resize=true` the node publishes a scaled copy of `image_raw` on `image_resized`, together with the matching camera info on `image_resized/camera_info`. Both carry the header of the input image, so consumers that match images by timestamp can use the resized stream as a drop-in replacement for the raw one.

This is meant for consumers that downscale the image anyway, such as a detector with a fixed network input size. A full-size raw image is expensive to move between processes and hosts; when the node shares a component container with the camera driver, it takes the raw image through intra-process communication and only the small image leaves the container.

Set at least one of `resizer.width` and `resizer.height`. If only one is set, the other follows from the aspect ratio of the input. The node refuses to start if resizing is enabled and both are `0`.

Resizing starts once a publisher of `camera_info` is found. Until then the node logs a warning and `image_resized` is not published; compression of `image_raw` is not held back by this.

The resized image is always made from the raw image, not from the rectified one. See [Resizing](../accelerated_image_processor_pipeline/README.md#resizing) for the interpolation modes and for how the camera info is scaled.

Unlike compression and rectification, which queue up to `max_task_length` frames, a frame that is still waiting to be resized is dropped as soon as a newer one arrives.
