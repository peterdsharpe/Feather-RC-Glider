//! How strong the graphics card is, before anything is made for it: browsers name it rarely, and a name says nothing of one that is held back on
//! battery, or shared.

use crate::{
    gpu::{bind, view, wgsl, Draw, Gpu, Into, Source, HDR},
    renderer::{begin, Level},
    times::Times,
};
use wgpu::BindingResource::{Sampler, TextureView};

pub const SHADERS: &[Source] = &[PROBE];
const PROBE: Source = wgsl!("probe.wgsl");
const SIDE: u32 = 1024;
/// Pictures in a round.
const TIMES: usize = 4;
/// At least so many rounds, and for so long [ms]: a card at rest takes a while to come to its full clock.
const ROUNDS: usize = 4;
const LONG: f64 = 250.0;
/// A round's time [ms] up to which things are made for the high level, and for the medium one. An RTX 4090 took 14 from rest, an Intel UHD 57: this
/// tells kinds of cards apart, and how large their memory is likely to be. What comes in time is found with the pictures themselves.
const HIGH: f64 = 20.0;
const MEDIUM: f64 = 35.0;

/// The level to make things for, and the time that says so [ms]. `clock`: the time now [ms].
pub async fn level(gpu: &Gpu, clock: &dyn Fn() -> f64) -> (Level, f64) {
    let layout = gpu.layout("probe", wgpu::ShaderStages::FRAGMENT, &[bind::TEXTURE, bind::SAMPLER]);
    let pipeline = gpu.draw(Draw { label: "probe", source: PROBE, layouts: &[&layout], into: Into::Target(HDR), ..Default::default() });
    let sides = [0, 1].map(|_| view(&gpu.target("probe", (SIDE, SIDE), HDR, wgpu::TextureUsages::RENDER_ATTACHMENT)));
    let sampler = gpu.device.create_sampler(&wgpu::SamplerDescriptor { mag_filter: wgpu::FilterMode::Linear, min_filter: wgpu::FilterMode::Linear, ..Default::default() });
    let groups = sides.each_ref().map(|side| gpu.group("probe", &layout, &[TextureView(side), Sampler(&sampler)]));
    let mut times = Times::new(gpu);
    gpu.breathe().await;
    let (start, mut rounds, mut before) = (clock(), 0, clock());
    let mut took = vec![];
    while rounds < ROUNDS || clock() - start < LONG {
        let mut encoder = gpu.device.create_command_encoder(&Default::default());
        times.mark(&mut encoder, "start");
        for i in 0..TIMES {
            let mut pass = begin(&mut encoder, "probe", &[(&sides[1 - i % 2], true)], None);
            pass.set_pipeline(&pipeline);
            pass.set_bind_group(0, &groups[i % 2], &[]);
            pass.draw(0..3, 0..1);
        }
        times.mark(&mut encoder, "probe");
        times.end(&mut encoder);
        gpu.queue.submit([encoder.finish()]);
        times.submitted();
        gpu.breathe().await;
        times.arrived();
        let now = clock();
        if times.told() { took.append(&mut times.fresh) } else { took.push(now - before) }
        before = now;
        rounds += 1;
    }
    let half = took.split_off(took.len() / 2); // By then at its clock
    let ms = half.iter().fold(f64::INFINITY, |a, &b| a.min(b));
    (if ms < HIGH { Level::High } else if ms < MEDIUM { Level::Medium } else { Level::Low }, ms)
}
