//! Encode Reco's NV12 readback on Jetson and stream the compressed access
//! units directly to the MP4 muxer. Audio uses the normal stitch copy path.

use super::Pipeline;
use crate::ffmpeg::encoder::{AudioPassthrough, EncoderConfig, Quality, VideoCodec, VideoEncoder};
use anyhow::{Context, Result, anyhow, ensure};
use ff::Rescale;
use ffmpeg_next as ff;
use gst::prelude::*;
use gstreamer as gst;
use gstreamer_app::{AppSink, AppSrc};
use reco_core::encoder::{EncodeError, Encoder, OutputFrame, PixelFormat};
use std::path::{Path, PathBuf};

pub(crate) fn encoder(
    path: &Path,
    width: u32,
    height: u32,
    rate: (i32, i32),
    config: &EncoderConfig,
) -> Result<(Box<dyn Encoder>, String), EncodeError> {
    let (encoder, name) =
        JetsonEncoder::new(path, width, height, rate, config).map_err(|e| EncodeError::Init {
            reason: format!("{e:#}"),
        })?;
    Ok((Box::new(encoder), name.into()))
}

struct JetsonEncoder {
    pipeline: Pipeline,
    src: AppSrc,
    sink: AppSink,
    mux: Option<Mux>,
    path: PathBuf,
    config: EncoderConfig,
    width: u32,
    height: u32,
    frame_tb: ff::Rational,
    submitted: i64,
    written: i64,
}

impl JetsonEncoder {
    fn new(
        path: &Path,
        width: u32,
        height: u32,
        rate: (i32, i32),
        config: &EncoderConfig,
    ) -> Result<(Self, &'static str)> {
        ensure!(
            width > 0 && width.is_multiple_of(4) && height > 0 && height.is_multiple_of(2),
            "Jetson NV12 output requires width divisible by four and even height"
        );
        ensure!(rate.0 > 0 && rate.1 > 0, "invalid source frame rate");
        let (name, parser, caps) = match config.codec {
            VideoCodec::H264 => (
                "nvv4l2h264enc",
                "h264parse",
                "video/x-h264,stream-format=avc",
            ),
            VideoCodec::Hevc => (
                "nvv4l2h265enc",
                "h265parse",
                "video/x-h265,stream-format=hvc1",
            ),
            VideoCodec::Av1 => anyhow::bail!("unsupported Jetson output codec AV1"),
        };
        // Constant-QP mode on Orin requires rate control and the HW preset disabled.
        let quality = config.quality.unwrap_or(match config.quality_preset {
            Quality::Fast => 50,
            Quality::Balanced => 65,
            Quality::High => 80,
        });
        ensure!(quality <= 100, "quality must be in 0..=100");
        let qp = (40.0 - 0.28 * f64::from(quality)).round() as u32;
        let pipeline = Pipeline::new(&format!(
            "appsrc name=input block=true max-bytes=0 max-buffers=2 format=time ! nvvidconv ! \
             video/x-raw(memory:NVMM),format=NV12 ! {name} ratecontrol-enable=false preset-level=0 \
             quant-i-frames={qp} quant-p-frames={qp} num-B-Frames=0 ! {parser} ! \
             {caps},alignment=au ! appsink name=sink sync=false"
        ))?;
        let src: AppSrc = pipeline
            .0
            .by_name("input")
            .and_then(|e| e.downcast().ok())
            .context("missing appsrc")?;
        src.set_caps(Some(
            &gst::Caps::builder("video/x-raw")
                .field("format", "NV12")
                .field("width", width as i32)
                .field("height", height as i32)
                .field("framerate", gst::Fraction::new(rate.0, rate.1))
                .build(),
        ));
        let sink = pipeline.sink()?;
        pipeline.0.set_state(gst::State::Playing)?;
        log::info!(
            "Jetson encoder: {name}, {width}x{height} at {}/{}, QP {qp}",
            rate.0,
            rate.1
        );
        Ok((
            Self {
                pipeline,
                src,
                sink,
                mux: None,
                path: path.into(),
                config: config.clone(),
                width,
                height,
                frame_tb: ff::Rational(rate.1, rate.0),
                submitted: 0,
                written: 0,
            },
            name,
        ))
    }

    fn drain(&mut self, finishing: bool) -> Result<()> {
        // Backpressure is at appsrc. Drain appsink on this same encode thread
        // so bus errors and mux failures propagate through Encoder::finish.
        let wait = if finishing {
            gst::ClockTime::from_seconds(30)
        } else {
            gst::ClockTime::ZERO
        };
        while let Some(sample) = self.sink.try_pull_sample(wait) {
            if self.mux.is_none() {
                self.mux = Some(Mux::open(self, &sample)?);
            }
            let buffer = sample.buffer().context("empty encoded sample")?;
            let bytes = buffer.map_readable()?;
            ensure!(!bytes.is_empty(), "empty encoded access unit");
            let mut packet = ff::Packet::copy(bytes.as_slice());
            if !buffer.flags().contains(gst::BufferFlags::DELTA_UNIT) {
                packet.set_flags(ff::packet::Flags::KEY);
            }
            // One access unit per input frame in presentation order (no B frames).
            packet.set_pts(Some(self.written));
            packet.set_dts(Some(self.written));
            packet.set_duration(1);
            let mux = self.mux.as_mut().expect("opened above");
            packet.set_stream(0);
            packet.rescale_ts(self.frame_tb, mux.video_tb);
            packet.write_interleaved(&mut mux.output)?;
            self.written += 1;
            if let Some(audio) = mux.audio.as_mut() {
                audio.copy_for_video(&mut mux.output, self.written, self.frame_tb)?;
            }
        }
        self.pipeline.error()?;
        ensure!(
            !finishing || self.sink.is_eos(),
            "Jetson encoder timed out draining frames"
        );
        Ok(())
    }

    fn push(&mut self, frame: OutputFrame<'_>) -> Result<()> {
        ensure!(
            frame.format == PixelFormat::Nv12
                && frame.width == self.width
                && frame.height == self.height
                && frame.data.len() == self.width as usize * self.height as usize * 3 / 2,
            "invalid NV12 render output"
        );
        self.pipeline.error()?;
        let clock = |n: i64| {
            gst::ClockTime::from_nseconds(
                n.rescale(self.frame_tb, ff::Rational(1, 1_000_000_000)) as u64
            )
        };
        let mut buffer = gst::Buffer::from_mut_slice(frame.data.to_owned());
        let b = buffer.get_mut().expect("new buffer");
        let pts = clock(self.submitted);
        b.set_pts(pts);
        b.set_duration(clock(self.submitted + 1) - pts);
        self.src.push_buffer(buffer)?;
        self.submitted += 1;
        self.drain(false)
    }

    fn close(&mut self) -> Result<()> {
        self.src.end_of_stream()?;
        self.drain(true)?;
        ensure!(
            self.written == self.submitted,
            "hardware encoder produced {} of {} frames",
            self.written,
            self.submitted
        );
        let mut mux = self.mux.take().context("no video frames encoded")?;
        mux.output.write_trailer()?;
        Ok(())
    }
}

impl Encoder for JetsonEncoder {
    fn submit(&mut self, frame: OutputFrame<'_>) -> Result<(), EncodeError> {
        self.push(frame).map_err(|e| EncodeError::Frame {
            frame_index: Some(self.submitted as u64),
            reason: format!("{e:#}"),
        })
    }
    fn finish(&mut self) -> Result<(), EncodeError> {
        self.close().map_err(|e| EncodeError::Finalize {
            reason: format!("{e:#}"),
        })
    }
}

struct Mux {
    output: ff::format::context::Output,
    video_tb: ff::Rational,
    audio: Option<AudioPassthrough>,
}

impl Mux {
    fn open(enc: &JetsonEncoder, first: &gst::Sample) -> Result<Self> {
        let caps = first
            .caps()
            .and_then(|c| c.structure(0))
            .context("missing encoded caps")?;
        let extra: gst::Buffer = caps.get("codec_data")?;
        let map = extra.map_readable()?;
        let size = i32::try_from(map.len())?;
        ensure!(size > 0, "missing AVC/HEVC configuration record");
        let mut params = ff::codec::Parameters::new();
        // SAFETY: AVCodecParameters owns extradata allocated with av_mallocz,
        // including FFmpeg's required trailing zero padding. set_parameters copies it.
        unsafe {
            let p = &mut *params.as_mut_ptr();
            p.codec_type = ff::media::Type::Video.into();
            p.codec_id = match enc.config.codec {
                VideoCodec::H264 => ff::codec::Id::H264,
                VideoCodec::Hevc => ff::codec::Id::HEVC,
                VideoCodec::Av1 => anyhow::bail!("unsupported codec"),
            }
            .into();
            p.width = enc.width as i32;
            p.height = enc.height as i32;
            if enc.config.codec == VideoCodec::Hevc {
                p.codec_tag = u32::from_le_bytes(*b"hvc1");
            }
            p.extradata =
                ff::ffi::av_mallocz(map.len() + ff::ffi::AV_INPUT_BUFFER_PADDING_SIZE as usize)
                    .cast();
            if p.extradata.is_null() {
                return Err(anyhow!("allocating codec data"));
            }
            std::ptr::copy_nonoverlapping(map.as_ptr(), p.extradata, map.len());
            p.extradata_size = size;
        }
        let mut output = ff::format::output_as(&enc.path, "mp4")?;
        let mut stream = output.add_stream(ff::encoder::find(ff::codec::Id::None))?;
        stream.set_parameters(params);
        stream.set_time_base(enc.frame_tb);
        stream.set_rate(enc.frame_tb.invert());
        stream.set_avg_frame_rate(enc.frame_tb.invert());
        let audio = if let Some(paths) = &enc.config.audio_source {
            VideoEncoder::setup_audio_stream(&mut output, paths, enc.config.audio_start_time)?
        } else {
            None
        };
        output.write_header()?;
        let video_tb = output
            .stream(0)
            .context("missing MP4 video stream")?
            .time_base();
        Ok(Self {
            output,
            video_tb,
            audio,
        })
    }
}
