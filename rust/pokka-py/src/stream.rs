use numpy::PyArray1;
use pokka_core::{GenParams, GenStats, SilenceStopMonitor};
use pyo3::types::PyDict;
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
}

impl AudioStream {
    pub fn start(
        model: Arc<crate::runtime::Runtime>,
        tokens: Vec<u32>,
        voice: Vec<f32>,
        params: GenParams,
        max_silence_samples: Option<usize>,
    ) -> Self {
        // Bounded backpressure. Dropping the iterator disconnects the receiver,
        // waking the producer even if it is blocked in send().
        let (tx, rx) = sync_channel(1);
        let worker = std::thread::spawn(move || {
            let mut monitor = max_silence_samples.map(SilenceStopMonitor::new);
            let stats = model.stream(&tokens, &voice, &params, |pcm| {
                if let Some(mon) = &mut monitor {
                    if let Some(keep) = mon.check(pcm) {
                        if keep > 0 {
                            let _ = tx.send(Event::Audio(pcm[..keep].to_vec()));
                        }
                        return false;
                    }
                }
                tx.send(Event::Audio(pcm.to_vec())).is_ok()
            });
            let _ = tx.send(Event::Done(stats));
        });
        Self {
            receiver: Some(Mutex::new(rx)),
            worker: Some(worker),
            stats: None,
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
