use numpy::PyArray1;
use pokka_core::align::{AttentionCapture, LiveWordStream, WordSpan};
use pokka_core::{filter_silence_stop, GenParams, GenStats, SilenceStopMonitor};
use pyo3::types::{PyDict, PyList};
use pyo3::{exceptions::PyRuntimeError, prelude::*};
use std::sync::{
    mpsc::{sync_channel, Receiver},
    Arc, Mutex,
};

enum Event {
    Audio(Vec<f32>),
    Done(Result<GenStats, String>),
}

#[pyclass]
pub struct AudioStream {
    receiver: Option<Mutex<Receiver<Event>>>,
    worker: Option<std::thread::JoinHandle<()>>,
    stats: Option<GenStats>,
    live_words: Option<LiveWordStream>,
}

impl AudioStream {
    pub fn start(
        model: Arc<pokka_core::Runtime>,
        tokens: Vec<u32>,
        voice: Vec<f32>,
        params: GenParams,
        max_silence_samples: Option<usize>,
        align: Option<(Vec<WordSpan>, usize)>,
    ) -> Self {
        // Bounded backpressure. Dropping the iterator disconnects the receiver,
        // waking the producer even if it is blocked in send().
        let (tx, rx) = sync_channel(1);
        let (mut cap, live_words) = match align {
            Some((spans, audio_offset)) => {
                let (c, lw) = AttentionCapture::for_live_words(
                    voice.len() / 32,
                    tokens.len(),
                    model.num_layers(),
                    model.num_heads(),
                    spans,
                    audio_offset,
                );
                (Some(c), Some(lw))
            }
            None => (None, None),
        };
        let worker_words = live_words.clone();
        let worker = std::thread::spawn(move || {
            let mut monitor = max_silence_samples.map(SilenceStopMonitor::new);
            let mut total_samples = 0usize;
            let stats = model.stream_with_attn(&tokens, &voice, &params, None, cap.as_mut(), |pcm| {
                let (keep, cont) = filter_silence_stop(&mut monitor, pcm);
                if !keep.is_empty() {
                    total_samples += keep.len();
                    if tx.send(Event::Audio(keep.to_vec())).is_err() {
                        return false;
                    }
                }
                cont
            });
            if let Some(lw) = worker_words {
                lw.finish(total_samples);
            }
            let _ = tx.send(Event::Done(stats));
        });
        Self {
            receiver: Some(Mutex::new(rx)),
            worker: Some(worker),
            stats: None,
            live_words,
        }
    }
}

#[pymethods]
impl AudioStream {
    fn __iter__(slf: PyRef<'_, Self>) -> PyRef<'_, Self> {
        slf
    }
    fn __next__<'py>(&mut self, py: Python<'py>) -> PyResult<Option<Bound<'py, PyArray1<f32>>>> {
        if self.stats.is_some() {
            return Ok(None);
        }
        let event = py
            .allow_threads(|| self.receiver.as_ref().unwrap().lock().unwrap().recv())
            .map_err(|_| PyRuntimeError::new_err("synthesis worker stopped unexpectedly"))?;
        match event {
            Event::Audio(samples) => Ok(Some(PyArray1::from_vec(py, samples))),
            Event::Done(stats) => {
                self.stats = Some(stats.map_err(PyRuntimeError::new_err)?);
                Ok(None)
            }
        }
    }

    /// Drain any word timestamps completed since the previous call (empty when alignment is off).
    fn take_words<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyList>> {
        let drained = self
            .live_words
            .as_ref()
            .map(LiveWordStream::drain)
            .unwrap_or_default();
        crate::processing::words_to_pylist(py, &drained)
    }

    #[getter]
    fn stats<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        super::stats_to_pydict(
            py,
            self.stats
                .as_ref()
                .ok_or_else(|| PyRuntimeError::new_err("stream is still active"))?,
        )
    }
}

// Disconnect before joining so the producer can't be blocked on backpressure.
// A subsequent stream may reuse the same GPU cache as soon as close returns.
impl Drop for AudioStream {
    fn drop(&mut self) {
        self.receiver.take();
        if let Some(worker) = self.worker.take() {
            let _ = worker.join();
        }
    }
}
