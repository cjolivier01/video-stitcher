# reco-cli friction

## `ffmpeg-next` does not compile against the locally detected Jetson FFmpeg

`cargo build --release -p reco-cli` fails in `ffmpeg-next 8.1.0` when the
generated FFmpeg bindings include `AV_PIX_FMT_NVBUFSURFACE`. The dependency
also cannot import `software::scaling::SwsFlags` from those bindings.

The repository's `make cargo` target builds against compatible distribution
headers using a private prefix. Jetson file stitching uses the NVIDIA
GStreamer codecs for video and libavformat for MP4 muxing and audio copy.
