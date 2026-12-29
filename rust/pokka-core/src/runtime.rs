//! Unified native inference runtime selecting Metal, CUDA, WebGPU, or CPU.

use crate::align::AttentionCapture;
use crate::audio::filter_silence_stop;
use crate::config::VoicesRegistry;
use crate::mimi::MimiEncoder;
use crate::{GenParams, GenStats, PokkaModel, SilenceStopMonitor};
use std::collections::HashMap;
use std::path::{Path, PathBuf};
#[cfg(any(
    feature = "wgpu-gpu",
    all(
        any(target_os = "linux", target_os = "windows"),
        any(target_arch = "x86_64", target_arch = "aarch64")
    )
))]
use std::sync::Mutex;
use std::sync::OnceLock;

/// Unified native Pokka inference runtime with automatic backend selection,
/// in-RAM preset voice resolution, and lazy GPU-accelerated Mimi voice encoding.
pub struct Runtime {
    bundle: PathBuf,
    voices_registry: Option<VoicesRegistry>,
    preset_voices: HashMap<String, (usize, Vec<f32>)>,
    num_layers: usize,
    num_heads: usize,
    backend: Backend,
    encoder: OnceLock<Result<MimiEncoder, String>>,
}

enum Backend {
    Cpu(Box<PokkaModel>),
    #[cfg(all(feature = "wgpu-gpu", target_os = "macos", target_arch = "aarch64"))]
    Metal(Mutex<Box<crate::MetalEngine>>),
    #[cfg(all(
        any(target_os = "linux", target_os = "windows"),
        any(target_arch = "x86_64", target_arch = "aarch64")
    ))]
    Cuda(Mutex<Box<crate::CudaEngine>>),
    #[cfg(feature = "wgpu-gpu")]
    Wgpu {
        model: Box<PokkaModel>,
        engine: Mutex<Box<crate::WgpuEngine>>,
    },
}

impl Runtime {
    /// Load a bundle directory onto `backend` (`"auto"`, `"gpu"`, `"metal"`, `"cuda"`, `"wgpu"`, or `"cpu"`).
    pub fn new(dir: impl AsRef<Path>, q8_flow: bool, backend: &str) -> Result<Self, String> {
        let dir_ref = dir.as_ref();
        let bundle = dir_ref.canonicalize().unwrap_or_else(|_| dir_ref.to_path_buf());
        let mut model = Box::new(PokkaModel::from_dir(dir_ref, q8_flow)?);
        let voices_registry = model.voices_registry.take();
        let preset_voices = std::mem::take(&mut model.preset_voices);
        let num_layers = model.config.arch.num_layers;
        let num_heads = model.config.arch.num_heads;

        let selected = match backend {
            "cpu" => Backend::Cpu(model),
            #[cfg(all(feature = "wgpu-gpu", target_os = "macos", target_arch = "aarch64"))]
            "metal" => crate::MetalEngine::from_owned(model, 1024)
                .map(|e| Backend::Metal(Mutex::new(Box::new(e))))
                .map_err(|(_, e)| e)?,
            #[cfg(all(
                any(target_os = "linux", target_os = "windows"),
                any(target_arch = "x86_64", target_arch = "aarch64")
            ))]
            "cuda" => crate::CudaEngine::from_owned(model, 1024)
                .map(|e| Backend::Cuda(Mutex::new(Box::new(e))))
                .map_err(|(_, e)| e)?,
            #[cfg(feature = "wgpu-gpu")]
            "wgpu" => {
                let engine = crate::WgpuEngine::new_blocking(&model, 1024)?;
                Backend::Wgpu {
                    model,
                    engine: Mutex::new(Box::new(engine)),
                }
            }
            "gpu" => Self::select_gpu(model)?,
            "auto" => Self::select_auto(model),
            _ => return Err(format!("backend {backend} unavailable in this build")),
        };

        Ok(Self {
            bundle,
            voices_registry,
            preset_voices,
            num_layers,
            num_heads,
            backend: selected,
            encoder: OnceLock::new(),
        })
    }

    fn select_auto(model: Box<PokkaModel>) -> Backend {
        #[cfg(all(feature = "wgpu-gpu", target_os = "macos", target_arch = "aarch64"))]
        let model = match crate::MetalEngine::from_owned(model, 1024) {
            Ok(e) => return Backend::Metal(Mutex::new(Box::new(e))),
            Err((model, _)) => model,
        };
        #[cfg(all(
            any(target_os = "linux", target_os = "windows"),
            any(target_arch = "x86_64", target_arch = "aarch64")
        ))]
        let model = match crate::CudaEngine::from_owned(model, 1024) {
            Ok(e) => return Backend::Cuda(Mutex::new(Box::new(e))),
            Err((model, _)) => model,
        };
        #[cfg(feature = "wgpu-gpu")]
        if let Ok(e) = crate::WgpuEngine::hardware(&model, 1024) {
            return Backend::Wgpu {
                model,
                engine: Mutex::new(Box::new(e)),
            };
        }
        Backend::Cpu(model)
    }

    fn select_gpu(model: Box<PokkaModel>) -> Result<Backend, String> {
        #[cfg(all(feature = "wgpu-gpu", target_os = "macos", target_arch = "aarch64"))]
        let model = match crate::MetalEngine::from_owned(model, 1024) {
            Ok(e) => return Ok(Backend::Metal(Mutex::new(Box::new(e)))),
            Err((model, _)) => model,
        };
        #[cfg(all(
            any(target_os = "linux", target_os = "windows"),
            any(target_arch = "x86_64", target_arch = "aarch64")
        ))]
        let model = match crate::CudaEngine::from_owned(model, 1024) {
            Ok(e) => return Ok(Backend::Cuda(Mutex::new(Box::new(e)))),
            Err((model, _)) => model,
        };
        #[cfg(feature = "wgpu-gpu")]
        {
            let engine = crate::WgpuEngine::new_blocking(&model, 1024)?;
            Ok(Backend::Wgpu {
                model,
                engine: Mutex::new(Box::new(engine)),
            })
        }
        #[cfg(not(feature = "wgpu-gpu"))]
        {
            let _ = model;
            Err("No GPU backend available in this build".to_string())
        }
    }

    pub fn name(&self) -> &'static str {
        match self.backend {
            Backend::Cpu(_) => "cpu",
            #[cfg(all(feature = "wgpu-gpu", target_os = "macos", target_arch = "aarch64"))]
            Backend::Metal(_) => "metal",
            #[cfg(all(
                any(target_os = "linux", target_os = "windows"),
                any(target_arch = "x86_64", target_arch = "aarch64")
            ))]
            Backend::Cuda(_) => "cuda",
            #[cfg(feature = "wgpu-gpu")]
            Backend::Wgpu { .. } => "wgpu",
        }
    }

    pub fn device_name(&self) -> String {
        match &self.backend {
            Backend::Cpu(_) => "cpu".to_string(),
            #[cfg(all(feature = "wgpu-gpu", target_os = "macos", target_arch = "aarch64"))]
            Backend::Metal(gpu) => gpu
                .lock()
                .map(|g| g.device_name().to_string())
                .unwrap_or_else(|_| "metal".to_string()),
            #[cfg(all(
                any(target_os = "linux", target_os = "windows"),
                any(target_arch = "x86_64", target_arch = "aarch64")
            ))]
            Backend::Cuda(gpu) => gpu
                .lock()
                .map(|g| g.device_name().to_string())
                .unwrap_or_else(|_| "cuda".to_string()),
            #[cfg(feature = "wgpu-gpu")]
            Backend::Wgpu { engine, .. } => engine
                .lock()
                .map(|g| g.adapter_name.clone())
                .unwrap_or_else(|_| "wgpu".to_string()),
        }
    }

    pub fn num_layers(&self) -> usize {
        self.num_layers
    }

    pub fn num_heads(&self) -> usize {
        self.num_heads
    }

    pub fn alignment_shift_s(&self) -> f64 {
        crate::align::default_alignment_shift_s(self.num_layers, self.num_heads)
    }

    pub fn resolve_voice<'a>(
        &'a self,
        voice_or_lang: &str,
        variety: Option<&str>,
    ) -> Result<(usize, &'a [f32]), String> {
        crate::model::resolve_voice(
            self.voices_registry.as_ref(),
            &self.preset_voices,
            voice_or_lang,
            variety,
        )
    }

    pub fn list_voices(&self) -> Vec<String> {
        crate::model::list_voice_ids(self.voices_registry.as_ref(), &self.preset_voices)
    }

    pub fn voice_info_json(&self, voice_id: &str) -> Option<String> {
        crate::model::voice_info_json(self.voices_registry.as_ref(), voice_id)
    }

    /// Encode a 24 kHz mono reference waveform into `[T, 32]` Mimi voice latents (lazy-loaded).
    pub fn encode_voice(&self, samples: &[f32]) -> Result<Vec<f32>, String> {
        let encoder = self
            .encoder
            .get_or_init(|| {
                let encoder = MimiEncoder::from_file(self.bundle.join("model.safetensors"))?;
                #[cfg(all(feature = "wgpu-gpu", target_os = "macos", target_arch = "aarch64"))]
                if self.name() == "metal" {
                    return encoder.with_metal();
                }
                #[cfg(all(
                    any(target_os = "linux", target_os = "windows"),
                    any(target_arch = "x86_64", target_arch = "aarch64")
                ))]
                if self.name() == "cuda" {
                    return encoder.with_cuda();
                }
                Ok(encoder)
            })
            .as_ref()
            .map_err(Clone::clone)?;
        encoder.encode(samples)
    }

    pub fn stream(
        &self,
        ids: &[u32],
        voice: &[f32],
        params: &GenParams,
        emit: impl FnMut(&[f32]) -> bool,
    ) -> Result<GenStats, String> {
        self.stream_with_attn(ids, voice, params, None, None, emit)
    }

    pub fn stream_with_attn(
        &self,
        ids: &[u32],
        voice: &[f32],
        params: &GenParams,
        noise_override: Option<&[f32]>,
        attn_cap: Option<&mut AttentionCapture>,
        emit: impl FnMut(&[f32]) -> bool,
    ) -> Result<GenStats, String> {
        let frames = voice.len() / 32;
        match &self.backend {
            Backend::Cpu(model) => Ok(model.stream_until_with_attn(
                ids,
                voice,
                frames,
                params,
                noise_override,
                attn_cap,
                emit,
            )),
            #[cfg(all(feature = "wgpu-gpu", target_os = "macos", target_arch = "aarch64"))]
            Backend::Metal(gpu) => gpu
                .try_lock()
                .map_err(|_| "Metal stream already active")?
                .stream_until_with_attn(
                    ids,
                    voice,
                    frames,
                    params,
                    noise_override,
                    attn_cap,
                    emit,
                ),
            #[cfg(all(
                any(target_os = "linux", target_os = "windows"),
                any(target_arch = "x86_64", target_arch = "aarch64")
            ))]
            Backend::Cuda(gpu) => gpu
                .try_lock()
                .map_err(|_| "CUDA stream already active")?
                .stream_until_with_attn(
                    ids,
                    voice,
                    frames,
                    params,
                    noise_override,
                    attn_cap,
                    emit,
                ),
            #[cfg(feature = "wgpu-gpu")]
            Backend::Wgpu { model, engine } => engine
                .try_lock()
                .map_err(|_| "WebGPU stream already active")?
                .stream_until_with_attn(
                    model,
                    ids,
                    voice,
                    frames,
                    params,
                    noise_override,
                    attn_cap,
                    emit,
                ),
        }
    }

    pub fn synthesize(
        &self,
        ids: &[u32],
        voice: &[f32],
        params: &GenParams,
        max_silence_samples: Option<usize>,
    ) -> Result<(Vec<f32>, GenStats), String> {
        let (wav, stats, _) =
            self.synthesize_with_attn(ids, voice, params, max_silence_samples, false)?;
        Ok((wav, stats))
    }

    pub fn synthesize_with_attn(
        &self,
        ids: &[u32],
        voice: &[f32],
        params: &GenParams,
        max_silence_samples: Option<usize>,
        capture_attn: bool,
    ) -> Result<(Vec<f32>, GenStats, Option<AttentionCapture>), String> {
        let mut wave = Vec::new();
        let mut monitor = max_silence_samples.map(SilenceStopMonitor::new);
        let frames = voice.len() / 32;
        let mut cap = capture_attn.then(|| {
            AttentionCapture::for_arch(frames, ids.len(), self.num_layers, self.num_heads)
        });
        let stats = self.stream_with_attn(ids, voice, params, None, cap.as_mut(), |pcm| {
            let (keep, cont) = filter_silence_stop(&mut monitor, pcm);
            wave.extend_from_slice(keep);
            cont
        })?;
        Ok((wave, stats, cap))
    }
}
