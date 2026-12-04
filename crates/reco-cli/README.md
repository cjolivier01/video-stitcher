# reco-cli

Terminal consumer binary. Proves the workspace API is thin enough for each command to stay ~100 lines.

## Commands

| Command | Purpose |
|---|---|
| `reco stitch` | Batch: stitch two files to a panoramic output, optionally with AI tracking + replay |
| `reco calibrate` | Compute L-shape placement from two videos, write `match.json` |
| `reco preview` | Interactive GPU preview (winit window) with keyboard pan/zoom |
| `reco camera` | Live stitching from two GStreamer sources (Jetson CSI, V4L2) |
| `reco analyze` | Run detection on a video, emit JSON ball track (no stitching) |
| `reco info` | Report GPU backend + capabilities, supported formats |

## Build

```bash
cargo build --release -p reco-cli                                  # default (ort-backed detection)
cargo build --release -p reco-cli --features tensorrt-native       # Jetson
cargo build --release -p reco-cli --features gstreamer,profiling   # live + tracing
```

## Jetson file stitching

On Jetson AGX Orin, build with `make cargo ARGS='build --release -p reco-cli --features gstreamer'`.
Use `reco stitch left.mp4 right.mp4 -c match.json --jetson --codec hevc -o game.mp4`
to require NVIDIA hardware decoding and encoding. This path accepts H.264 and
HEVC MP4 chapters (semicolon-separated paths per camera) and writes H.264 or
HEVC MP4 with camera audio passthrough. It converts decoded surfaces to 8-bit
I420 for wgpu upload and passes the stitched NV12 readback to the native encoder.
Use `--max-frames 120` for a short export.

## Output containers

`--container mp4` (default), `mp4-fragmented`, `mkv`, `mov`. MKV is the recommended live-record container: partial files survive unclean shutdowns.

## Reference

See [../../README.md](../../README.md) for the workspace-level architecture + install path. Per-command help: `reco <command> --help`.
