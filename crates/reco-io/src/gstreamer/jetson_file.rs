//! Jetson file stitching. NVIDIA's decoder produces NVMM surfaces. The VIC
//! converts Main10/P010 to host I420 for Reco's existing wgpu input path.

mod encode;
pub(crate) use encode::encoder;

use anyhow::{Context, Result, anyhow, ensure};
use gstreamer as gst;
use gstreamer_app::AppSink;
use gstreamer_video::{VideoFrameRef, VideoInfo, prelude::*};
use reco_core::source::{FramePair, SourceError, SourceInfo, YuvData};
use std::path::{Path, PathBuf};

/// Own the pipeline state even if negotiation fails partway through open.
struct Pipeline(gst::Pipeline);

impl Pipeline {
    fn new(description: &str) -> Result<Self> {
        gst::init()?;
        let pipeline = gst::parse::launch(description)?
            .downcast::<gst::Pipeline>()
            .map_err(|_| anyhow!("expected a GStreamer pipeline"))?;
        Ok(Self(pipeline))
    }

    fn error(&self) -> Result<()> {
        if let Some(msg) = self
            .0
            .bus()
            .context("missing pipeline bus")?
            .pop_filtered(&[gst::MessageType::Error])
            && let gst::MessageView::Error(e) = msg.view()
        {
            anyhow::bail!("{} ({:?})", e.error(), e.debug());
        }
        Ok(())
    }

    fn sink(&self) -> Result<AppSink> {
        self.0
            .by_name("sink")
            .and_then(|e| e.downcast().ok())
            .context("missing appsink")
    }
}

impl Drop for Pipeline {
    fn drop(&mut self) {
        let _ = self.0.set_state(gst::State::Null);
    }
}

struct Chapter {
    pipeline: Pipeline,
    sink: AppSink,
}

impl Chapter {
    fn open(path: &Path) -> Result<Self> {
        reco_core::source::validate_input_path(path)?;
        let input = ffmpeg_next::format::input(path)?;
        let stream = input
            .streams()
            .best(ffmpeg_next::media::Type::Video)
            .context("no video stream")?;
        let parser = match stream.parameters().id() {
            ffmpeg_next::codec::Id::HEVC => "h265parse",
            ffmpeg_next::codec::Id::H264 => "h264parse",
            id => anyhow::bail!("unsupported Jetson file codec {id:?}"),
        };
        let rotation = stream
            .side_data()
            .find(|s| s.kind() == ffmpeg_next::codec::packet::side_data::Type::DisplayMatrix)
            .and_then(|s| {
                let bytes = s.data().get(..36)?;
                let mut matrix = [0i32; 9];
                for (word, data) in matrix.iter_mut().zip(bytes.chunks_exact(4)) {
                    *word = i32::from_ne_bytes(data.try_into().expect("four bytes"));
                }
                // SAFETY: FFmpeg expects nine aligned i32 matrix elements.
                Some(unsafe { -ffmpeg_next::ffi::av_display_rotation_get(matrix.as_ptr()) })
            })
            .unwrap_or(0.0);
        let flip = match (rotation.round() as i32).rem_euclid(360) {
            0 => "none",
            180 => "rotate-180",
            n => anyhow::bail!("unsupported input rotation {n}"),
        };
        let pipeline = Pipeline::new(&format!(
            "filesrc name=input ! qtdemux name=demux demux.video_0 ! {parser} ! nvv4l2decoder ! \
             nvvidconv flip-method={flip} ! video/x-raw,format=I420 ! appsink name=sink max-buffers=2 sync=false"
        ))?;
        pipeline
            .0
            .by_name("input")
            .context("missing filesrc")?
            .set_property("location", path.to_str().context("invalid UTF-8 path")?);
        let sink = pipeline.sink()?;
        pipeline.0.set_state(gst::State::Playing)?;
        Ok(Self { pipeline, sink })
    }

    fn pull(&self) -> Result<Option<gst::Sample>> {
        let sample = self.sink.try_pull_sample(gst::ClockTime::from_seconds(30));
        if sample.is_none() {
            self.pipeline.error()?;
            ensure!(
                self.sink.is_eos(),
                "Jetson decoder timed out waiting for a frame"
            );
        }
        Ok(sample)
    }
}

struct Camera {
    chapters: std::vec::IntoIter<PathBuf>,
    active: Chapter,
    info: VideoInfo,
    first: Option<gst::Sample>,
}

impl Camera {
    fn open(input: &crate::InputPath) -> Result<Self> {
        let mut chapters = input.all_paths().into_iter();
        let path = chapters.next().context("empty chapter list")?;
        let active = Chapter::open(&path).with_context(|| path.display().to_string())?;
        let first = active.pull()?.context("empty first video chapter")?;
        let info = VideoInfo::from_caps(first.caps().context("missing raw video caps")?)?;
        ensure!(
            info.width().is_multiple_of(2)
                && info.height().is_multiple_of(2)
                && info.fps() > gst::Fraction::new(0, 1),
            "expected even dimensions and positive frame rate"
        );
        Ok(Self {
            chapters,
            active,
            info,
            first: Some(first),
        })
    }

    fn sample(&mut self) -> Result<Option<gst::Sample>> {
        if let Some(first) = self.first.take() {
            return Ok(Some(first));
        }
        if let Some(sample) = self.active.pull()? {
            return Ok(Some(sample));
        }
        let Some(path) = self.chapters.next() else {
            return Ok(None);
        };
        self.active = Chapter::open(&path).with_context(|| path.display().to_string())?;
        let sample = self
            .active
            .pull()?
            .with_context(|| format!("empty chapter {}", path.display()))?;
        let info = VideoInfo::from_caps(sample.caps().context("missing chapter caps")?)?;
        ensure!(
            info == self.info,
            "video format changed in {}",
            path.display()
        );
        Ok(Some(sample))
    }

    fn pixels(&self, sample: &gst::Sample) -> Result<YuvData> {
        let frame = VideoFrameRef::from_buffer_ref_readable(
            sample.buffer().context("empty raw frame")?,
            &self.info,
        )?;
        let plane = |n: u32, w: u32, h: u32| -> Result<Vec<u8>> {
            let stride = usize::try_from(frame.plane_stride()[n as usize])?;
            let data = frame.plane_data(n)?;
            let w = w as usize;
            let h = h as usize;
            ensure!(
                stride >= w && data.len() >= stride * h,
                "invalid I420 plane layout"
            );
            if stride == w {
                return Ok(data[..w * h].to_vec());
            }
            let mut out = Vec::with_capacity(w * h);
            for row in data.chunks_exact(stride).take(h) {
                out.extend_from_slice(&row[..w]);
            }
            Ok(out)
        };
        let (w, h) = (frame.width(), frame.height());
        Ok(YuvData {
            y: plane(0, w, h)?,
            u: plane(1, w / 2, h / 2)?,
            v: plane(2, w / 2, h / 2)?,
        })
    }
}

pub(crate) struct StereoDecoder {
    left: Camera,
    right: Camera,
}

fn read_error(e: anyhow::Error) -> SourceError {
    SourceError::Read {
        reason: format!("Jetson decode: {e:#}"),
    }
}

impl StereoDecoder {
    pub(crate) fn open(
        left: &crate::InputPath,
        right: &crate::InputPath,
        offset: i64,
    ) -> Result<Self, SourceError> {
        let open = || -> Result<Self> {
            let mut left = Camera::open(left)?;
            let mut right = Camera::open(right)?;
            ensure!(
                left.info.width() == right.info.width()
                    && left.info.height() == right.info.height()
                    && left.info.fps() == right.info.fps(),
                "camera dimensions or frame rates differ"
            );
            let skip = if offset > 0 { &mut right } else { &mut left };
            for _ in 0..offset.unsigned_abs() {
                ensure!(
                    skip.sample()?.is_some(),
                    "sync offset exceeds camera duration"
                );
            }
            Ok(Self { left, right })
        };
        open().map_err(read_error)
    }

    pub(crate) fn info(&self) -> SourceInfo {
        let info = &self.left.info;
        let rate = info.fps();
        SourceInfo {
            width: info.width(),
            height: info.height(),
            fps: f64::from(rate.numer()) / f64::from(rate.denom()),
            fps_rational: Some((rate.numer(), rate.denom())),
            total_frames: None,
        }
    }

    pub(crate) fn full_range(&self) -> bool {
        self.left.info.colorimetry().range() == gstreamer_video::VideoColorRange::Range0_255
    }

    pub(crate) fn next_pair(&mut self) -> Result<Option<FramePair>, SourceError> {
        let Some(l) = self.left.sample().map_err(read_error)? else {
            return Ok(None);
        };
        let Some(r) = self.right.sample().map_err(read_error)? else {
            return Ok(None);
        };
        Ok(Some(FramePair {
            left: self.left.pixels(&l).map_err(read_error)?,
            right: self.right.pixels(&r).map_err(read_error)?,
        }))
    }

    pub(crate) fn skip_pairs(&mut self, count: u64) -> Result<u64, SourceError> {
        for n in 0..count {
            if self.left.sample().map_err(read_error)?.is_none()
                || self.right.sample().map_err(read_error)?.is_none()
            {
                return Ok(n);
            }
        }
        Ok(count)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ffmpeg::encoder::{EncoderConfig, VideoCodec};
    use reco_core::encoder::{OutputFrame, PixelFormat};

    #[test]
    #[ignore = "requires Jetson V4L2 hardware and NVIDIA GStreamer plugins"]
    fn hardware_stereo_chapter_roundtrip() -> Result<()> {
        crate::init();
        let tmp = tempfile::tempdir()?;
        let (w, h) = (320, 240);
        let mut chapters = Vec::new();
        for (index, codec) in [VideoCodec::H264, VideoCodec::Hevc].into_iter().enumerate() {
            let path = tmp.path().join(format!("chapter-{index}.mp4"));
            let config = EncoderConfig {
                codec,
                ..Default::default()
            };
            let (mut enc, _) = encoder(&path, w, h, (30000, 1001), &config)?;
            for i in 0..4 {
                let mut data = vec![128; (w * h * 3 / 2) as usize];
                data[..(w * h) as usize].fill(32 + (4 * index as u8 + i) * 24);
                enc.submit(OutputFrame {
                    data: &data,
                    width: w,
                    height: h,
                    format: PixelFormat::Nv12,
                    pts_us: i64::from(i) * 33367,
                })?;
            }
            enc.finish()?;
            chapters.push(path);
        }
        let input = crate::InputPath::Chained(chapters);
        let mut decoded = StereoDecoder::open(&input, &input, -1)?;
        assert_eq!(decoded.info().fps_rational, Some((30000, 1001)));
        let mut count = 0;
        while let Some(pair) = decoded.next_pair()? {
            // The left stream leads by one frame, including at the chapter change.
            assert!(pair.left.y[0] > pair.right.y[0]);
            count += 1;
        }
        assert_eq!(count, 7);
        Ok(())
    }
}
