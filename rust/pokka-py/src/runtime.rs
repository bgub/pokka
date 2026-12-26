use pokka_core::config::VoicesRegistry;
use pokka_core::{GenParams, GenStats, PokkaModel};
use std::collections::HashMap;
#[cfg(any(
    feature = "wgpu-gpu",
    all(
        any(target_os = "linux", target_os = "windows"),
        any(target_arch = "x86_64", target_arch = "aarch64")
    )
))]
use std::sync::Mutex;

pub struct Runtime {
    voices_registry: Option<VoicesRegistry>,
    preset_voices: HashMap<String, (usize, Vec<f32>)>,
    backend: Backend,
}
enum Backend {
    Cpu(Box<PokkaModel>),
    #[cfg(all(feature = "wgpu-gpu", target_os = "macos", target_arch = "aarch64"))]
    Metal(Mutex<Box<pokka_core::MetalEngine>>),
    #[cfg(all(
        any(target_os = "linux", target_os = "windows"),
        any(target_arch = "x86_64", target_arch = "aarch64")
    ))]
    Cuda(Mutex<Box<pokka_core::CudaEngine>>),
    #[cfg(feature = "wgpu-gpu")]
    Wgpu {
        model: Box<PokkaModel>,
        engine: Mutex<Box<pokka_core::WgpuEngine>>,
    },
}

impl Runtime {
    pub fn new(dir: &str, q8: bool, name: &str) -> Result<Self, String> {
        let mut model = Box::new(PokkaModel::from_dir(dir, q8)?);
        let voices_registry = model.voices_registry.take();
        let preset_voices = std::mem::take(&mut model.preset_voices);

        let backend = match name {
            "cpu" => Backend::Cpu(model),
            #[cfg(all(feature = "wgpu-gpu", target_os = "macos", target_arch = "aarch64"))]
            "metal" => pokka_core::MetalEngine::from_owned(model, 1024)
                .map(|e| Backend::Metal(Mutex::new(Box::new(e))))
                .map_err(|(_, e)| e)?,
            #[cfg(all(
                any(target_os = "linux", target_os = "windows"),
                any(target_arch = "x86_64", target_arch = "aarch64")
            ))]
            "cuda" => pokka_core::CudaEngine::from_owned(model, 1024)
                .map(|e| Backend::Cuda(Mutex::new(Box::new(e))))
                .map_err(|(_, e)| e)?,
            #[cfg(feature = "wgpu-gpu")]
            "wgpu" => {
                let engine = pokka_core::WgpuEngine::new_blocking(&model, 1024)?;
                Backend::Wgpu {
                    model,
                    engine: Mutex::new(Box::new(engine)),
                }
            }
            "auto" => Self::select_auto(model),
            _ => return Err(format!("backend {name} unavailable in this build")),
        };
        Ok(Self {
            voices_registry,
            preset_voices,
            backend,
        })
    }

    fn select_auto(model: Box<PokkaModel>) -> Backend {
        #[cfg(all(feature = "wgpu-gpu", target_os = "macos", target_arch = "aarch64"))]
        let model = match pokka_core::MetalEngine::from_owned(model, 1024) {
            Ok(e) => return Backend::Metal(Mutex::new(Box::new(e))),
            Err((model, _)) => model,
        };
        #[cfg(all(
            any(target_os = "linux", target_os = "windows"),
            any(target_arch = "x86_64", target_arch = "aarch64")
        ))]
        let model = match pokka_core::CudaEngine::from_owned(model, 1024) {
            Ok(e) => return Backend::Cuda(Mutex::new(Box::new(e))),
            Err((model, _)) => model,
        };
        #[cfg(feature = "wgpu-gpu")]
        if let Ok(e) = pokka_core::WgpuEngine::hardware(&model, 1024) {
            return Backend::Wgpu {
                model,
                engine: Mutex::new(Box::new(e)),
            };
        }
        Backend::Cpu(model)
    }

    pub fn resolve_voice<'a>(
        &'a self,
        voice_or_lang: &str,
        variety: Option<&str>,
    ) -> Result<(usize, &'a [f32]), String> {
        pokka_core::model::resolve_voice(
            self.voices_registry.as_ref(),
            &self.preset_voices,
            voice_or_lang,
            variety,
        )
    }

    pub fn list_voices(&self) -> Vec<String> {
        let mut keys: Vec<String> = self.preset_voices.keys().cloned().collect();
        keys.sort();
        keys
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
    pub fn stream(
        &self,
        ids: &[u32],
        voice: &[f32],
        params: &GenParams,
        emit: impl FnMut(&[f32]) -> bool,
    ) -> Result<GenStats, String> {
        let frames = voice.len() / 32;
        match &self.backend {
            Backend::Cpu(model) => Ok(model.stream_until(ids, voice, frames, params, None, emit)),
            #[cfg(all(feature = "wgpu-gpu", target_os = "macos", target_arch = "aarch64"))]
            Backend::Metal(gpu) => gpu
                .try_lock()
                .map_err(|_| "Metal stream already active")?
                .stream_until(ids, voice, frames, params, None, emit),
            #[cfg(all(
                any(target_os = "linux", target_os = "windows"),
                any(target_arch = "x86_64", target_arch = "aarch64")
            ))]
            Backend::Cuda(gpu) => gpu
                .try_lock()
                .map_err(|_| "CUDA stream already active")?
                .stream_until(ids, voice, frames, params, None, emit),
            #[cfg(feature = "wgpu-gpu")]
            Backend::Wgpu { model, engine } => engine
                .try_lock()
                .map_err(|_| "WebGPU stream already active")?
                .stream_until(model, ids, voice, frames, params, None, emit),
        }
    }
    pub fn synthesize(
        &self,
        ids: &[u32],
        voice: &[f32],
        params: &GenParams,
        max_silence_samples: Option<usize>,
    ) -> Result<(Vec<f32>, GenStats), String> {
        let mut wave = Vec::new();
        let mut monitor = max_silence_samples.map(pokka_core::SilenceStopMonitor::new);
        let stats = self.stream(ids, voice, params, |pcm| {
            if let Some(mon) = &mut monitor {
                if let Some(keep) = mon.check(pcm) {
                    wave.extend_from_slice(&pcm[..keep]);
                    return false;
                }
            }
            wave.extend_from_slice(pcm);
            true
        })?;
        Ok((wave, stats))
    }
}
