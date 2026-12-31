//! What the GPU says of a frame, some frames later: how long its passes took, and other numbers that shaders leave behind.

use std::sync::{
    atomic::{AtomicU8, Ordering::Relaxed},
    Arc,
};

use crate::gpu::Gpu;

const FREE: u8 = 0;
const FILLED: u8 = 1;
const WAITING: u8 = 2;
const READY: u8 = 3;
const LOST: u8 = 4;

struct Slot<T> {
    buffer: wgpu::Buffer,
    state: Arc<AtomicU8>,
    tag: Option<T>,
}

/// Copies of a small GPU buffer on their way to the CPU, each with a tag of its frame. While all are under way, a frame goes unread.
pub struct Readback<T> {
    slots: Vec<Slot<T>>,
    size: u64,
}

impl<T> Readback<T> {
    pub fn new(gpu: &Gpu, label: &str, size: u64) -> Self {
        let slot = || Slot { buffer: gpu.empty_buffer(label, size, wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ), state: Arc::new(AtomicU8::new(FREE)), tag: None };
        Self { slots: (0..4).map(|_| slot()).collect(), size }
    }
    pub fn copy(&mut self, encoder: &mut wgpu::CommandEncoder, from: &wgpu::Buffer, tag: T) {
        if let Some(s) = self.slots.iter_mut().find(|s| s.state.load(Relaxed) == FREE) {
            encoder.copy_buffer_to_buffer(from, 0, &s.buffer, 0, self.size);
            s.state.store(FILLED, Relaxed);
            s.tag = Some(tag);
        }
    }
    /// After the frame's submission.
    pub fn send(&self) {
        for s in self.slots.iter().filter(|s| s.state.load(Relaxed) == FILLED) {
            s.state.store(WAITING, Relaxed);
            let state = s.state.clone();
            s.buffer.map_async(wgpu::MapMode::Read, .., move |r| state.store(if r.is_ok() { READY } else { LOST }, Relaxed));
        }
    }
    /// One that has arrived.
    pub fn take(&mut self) -> Option<(T, Vec<u8>)> {
        let s = self.slots.iter_mut().find(|s| s.state.load(Relaxed) >= READY)?;
        let arrived = s.state.load(Relaxed) == READY;
        s.state.store(FREE, Relaxed);
        let tag = s.tag.take()?;
        if !arrived {
            return None;
        }
        let bytes = s.buffer.slice(..).get_mapped_range().ok().map(|r| r.to_vec());
        s.buffer.unmap();
        Some((tag, bytes?))
    }
}

const MARKS: u32 = 48;

/// GPU time by pass, where the device can tell it. A mark is an empty compute pass that notes the time at which all before it has ended.
pub struct Times {
    #[allow(clippy::type_complexity)]
    marks: Option<(wgpu::QuerySet, wgpu::Buffer, Readback<(u32, Vec<String>)>)>,
    labels: Vec<String>,
    /// Each pass's time, smoothed over some frames [ms].
    pub passes: Vec<(String, f64)>,
    /// The whole frame's, smoothed [ms].
    pub frame: f64,
    /// The whole of each frame that has arrived since someone took them, of those drawn as frames are now.
    pub fresh: Vec<f64>,
    way: u32,
}

impl Times {
    pub fn new(gpu: &Gpu) -> Self {
        let size = MARKS as u64 * 8;
        let marks = gpu.device.features().contains(wgpu::Features::TIMESTAMP_QUERY).then(|| {
            (
                gpu.device.create_query_set(&wgpu::QuerySetDescriptor { label: Some("times"), ty: wgpu::QueryType::Timestamp, count: MARKS }),
                gpu.empty_buffer("times", size, wgpu::BufferUsages::QUERY_RESOLVE | wgpu::BufferUsages::COPY_SRC),
                Readback::new(gpu, "times read", size),
            )
        });
        Self { marks, labels: vec![], passes: vec![], frame: 0.0, fresh: vec![], way: 0 }
    }

    /// Whether the device tells.
    pub fn told(&self) -> bool {
        self.marks.is_some()
    }
    /// Frames are drawn in another way from here on: what still comes of those before does not count.
    pub fn begin_anew(&mut self) {
        self.way += 1;
        self.fresh.clear();
    }

    /// All since the last mark was `label`. The frame's first mark only starts the clock.
    pub fn mark(&mut self, encoder: &mut wgpu::CommandEncoder, label: &str) {
        let Some((set, ..)) = &self.marks else { return };
        let i = self.labels.len() as u32;
        if i < MARKS {
            encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some(label),
                timestamp_writes: Some(wgpu::ComputePassTimestampWrites { query_set: set, beginning_of_pass_write_index: None, end_of_pass_write_index: Some(i) }),
            });
            self.labels.push(label.to_string());
        }
    }
    pub fn end(&mut self, encoder: &mut wgpu::CommandEncoder) {
        let labels = std::mem::take(&mut self.labels);
        if let Some((set, buffer, back)) = &mut self.marks {
            encoder.resolve_query_set(set, 0..labels.len() as u32, buffer, 0);
            back.copy(encoder, buffer, (self.way, labels));
        }
    }
    /// After the submission: sends for this frame's times and takes in what has arrived of earlier ones.
    pub fn submitted(&mut self) {
        if let Some((.., back)) = &mut self.marks {
            back.send();
        }
        self.arrived();
    }
    pub fn arrived(&mut self) {
        let Some((.., back)) = &mut self.marks else { return };
        while let Some(((way, labels), bytes)) = back.take() {
            let at: Vec<u64> = bytes.as_chunks().0.iter().map(|&b| u64::from_le_bytes(b)).collect();
            let since = |a: u64, b: u64| b.saturating_sub(a) as f64 / 1e6;
            let mut passes: Vec<(String, f64)> = vec![];
            for (i, label) in labels.iter().enumerate().skip(1) {
                let ms = since(at[i - 1], at[i]);
                match passes.iter_mut().find(|p| p.0 == *label) {
                    Some(p) => p.1 += ms,
                    None => passes.push((label.clone(), ms)),
                }
            }
            let frame = since(at[0], at[labels.len().max(1) - 1]);
            let same = passes.len() == self.passes.len();
            let keep = if same { 0.9 } else { 0.0 };
            for (i, p) in passes.iter_mut().enumerate().filter(|_| same) {
                p.1 += keep * (self.passes[i].1 - p.1);
            }
            self.frame = frame + keep * (self.frame - frame);
            self.passes = passes;
            if way == self.way {
                self.fresh.push(frame);
            }
        }
    }
    pub fn text(&self) -> String {
        if self.marks.is_none() {
            return "this device does not tell GPU times".into();
        }
        let passes: Vec<_> = self.passes.iter().map(|(label, ms)| format!("{label} {ms:.2}")).collect();
        format!("GPU {:.2} ms: {}", self.frame, passes.join(", "))
    }
}
