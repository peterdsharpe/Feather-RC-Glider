//! The simulator as the page has it: a canvas, the files, the sticks and the settings in; pictures and telemetry out.
#![cfg(target_arch = "wasm32")]

mod cameras;

use flight::{air, Air, Airplane, Controls, FlatGround, Ground, Launch, Telemetry, Weather};
use glam::DVec3;
use render::{gpu::Gpu, scene, Assets, Level, Quality, Renderer, Scene};
use wasm_bindgen::prelude::*;

use cameras::Cameras;

/// Steps of the flight in a second, at the least.
const RATE: f64 = 480.0;

#[wasm_bindgen]
pub struct Simulator {
    surface: wgpu::Surface<'static>,
    config: wgpu::SurfaceConfiguration,
    renderer: Renderer,
    airplane: Airplane,
    air: Box<dyn Air>,
    ground: Box<dyn Ground>,
    controls: Controls,
    launch: Launch,
    weather: Weather,
    cameras: Cameras,
    telemetry: Telemetry,
    time: f64,
    speed: f64,
    last: Option<f64>,
    stand: Option<[f64; 6]>,
    stood: bool,
}

fn error(e: impl std::fmt::Display) -> JsValue {
    JsValue::from_str(&e.to_string())
}

#[wasm_bindgen]
impl Simulator {
    /// `assets`: a Map of names to Uint8Arrays and, of pictures, ImageBitmaps. Rejects where the browser has no WebGPU.
    pub async fn create(canvas: web_sys::HtmlCanvasElement, assets: js_sys::Map, scale: f32) -> Result<Simulator, JsValue> {
        console_error_panic_hook::set_once();
        let mut files = Assets::default();
        assets.for_each(&mut |value, key| {
            let name = key.as_string().unwrap_or_default();
            match value.dyn_into::<web_sys::ImageBitmap>() {
                Ok(picture) => files.put_picture(&name, picture),
                Err(bytes) => files.put(&name, js_sys::Uint8Array::new(&bytes).to_vec()),
            }
        });
        let size = (canvas.width().max(8), canvas.height().max(8));
        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor { backends: wgpu::Backends::BROWSER_WEBGPU, ..wgpu::InstanceDescriptor::new_without_display_handle() });
        let surface = instance.create_surface(wgpu::SurfaceTarget::Canvas(canvas)).map_err(error)?;
        let adapter = instance
            .request_adapter(&wgpu::RequestAdapterOptions { power_preference: wgpu::PowerPreference::HighPerformance, compatible_surface: Some(&surface), ..Default::default() })
            .await
            .map_err(error)?;
        let optional = wgpu::Features::TIMESTAMP_QUERY | wgpu::Features::FLOAT32_FILTERABLE | wgpu::Features::SHADER_F16 | wgpu::Features::TEXTURE_COMPRESSION_BC;
        let (device, queue) = adapter
            .request_device(&wgpu::DeviceDescriptor {
                label: Some("feather"),
                required_features: adapter.features() & optional,
                required_limits: adapter.limits(),
                ..Default::default()
            })
            .await
            .map_err(error)?;
        device.on_uncaptured_error(std::sync::Arc::new(|e: wgpu::Error| web_sys::console::error_1(&format!("WebGPU: {e}").into())));
        let mut config = surface.get_default_config(&adapter, size.0, size.1).ok_or_else(|| error("this canvas cannot be drawn to"))?;
        config.format = config.format.remove_srgb_suffix();
        surface.configure(&device, &config);
        let gpu = Gpu { device, queue, screen: config.format };
        let renderer = Renderer::new(gpu, size, Quality { scale, ..Default::default() }, &mut files);
        let (air, ground) = (Box::new(air::StillAir { elevation: 1350.0 }), Box::new(FlatGround));
        let launch = Launch { height: 1.8, speed: 2.4, pitch: -0.05, heading: 1.0 };
        let airplane = Airplane::launched(launch, ground.as_ref(), air.as_ref(), 0.0);
        let telemetry = airplane.telemetry(air.as_ref(), ground.as_ref());
        Ok(Simulator {
            surface, config, renderer, airplane, air, ground, controls: Controls::default(), launch, weather: Weather::default(), cameras: Cameras::default(), telemetry, time: 0.0, speed: 1.0, last: None, stand: None, stood: false,
        })
    }

    /// Flies on to `now` [ms, as requestAnimationFrame gives it] and draws.
    pub fn frame(&mut self, now: f64) {
        let dt = self.last.map_or(0.0, |last| ((now - last) / 1000.0).clamp(0.0, 0.1));
        self.last = Some(now);
        self.advance(dt * self.speed);
        self.draw(dt);
    }

    /// Flies on by `seconds` without drawing.
    pub fn advance(&mut self, seconds: f64) {
        let n = (seconds * RATE).ceil().max(0.0) as usize;
        for _ in 0..n {
            self.airplane.step(seconds / n as f64, &self.controls, self.air.as_ref(), self.ground.as_ref());
        }
        self.time += seconds;
        self.telemetry = self.airplane.telemetry(self.air.as_ref(), self.ground.as_ref());
        self.telemetry.hour = self.weather.hour as f32;
    }

    /// Draws the moment as it is; `dt`: since the last picture [s].
    pub fn draw(&mut self, dt: f64) {
        use wgpu::CurrentSurfaceTexture::{Outdated, Suboptimal, Success};
        let texture = match self.surface.get_current_texture() {
            Success(t) | Suboptimal(t) => t,
            Outdated => return self.surface.configure(&self.renderer.gpu.device, &self.config),
            _ => return,
        };
        let pose = self.airplane.pose();
        let mut camera = self.cameras.at(&pose, self.ground.as_ref(), dt);
        if let Some([x, y, up, heading, pitch, fov]) = self.stand {
            let eye = DVec3::new(x, y, self.ground.height(x, y) + up);
            let ahead = DVec3::new(heading.sin() * pitch.cos(), heading.cos() * pitch.cos(), pitch.sin());
            camera = render::Camera { cut: std::mem::take(&mut self.stood), ..render::Camera::looking(eye, eye + ahead * 10.0, fov) };
        }
        let half = scene::WIND_SIDE / 2.0;
        let step = scene::WIND_SIDE / scene::WIND_MAP as f64;
        let corner = [camera.position.x, camera.position.y].map(|v| (v / step).round() * step - half);
        let n = scene::WIND_MAP as usize;
        let wind_map = (0..n * n)
            .map(|i| {
                let (x, y) = (corner[0] + (i % n) as f64 * step, corner[1] + (i / n) as f64 * step);
                let v = self.air.at(DVec3::new(x, y, self.ground.height(x, y) + 1.0), self.time).velocity;
                [v.x as f32, v.y as f32]
            })
            .collect();
        let wind = self.air.at(DVec3::new(0.0, 0.0, 10.0), self.time).velocity;
        let scene = Scene { time: self.time, dt, camera, weather: self.weather.clone(), airplane: pose, gust: 0.0, wind, wind_map, wind_corner: corner, thermals: vec![] };
        self.renderer.render(&scene, &texture.texture.create_view(&Default::default()));
        self.renderer.gpu.queue.present(texture);
    }

    /// "low", "medium", "high" or "ultra", and the side of the picture as rendered over the canvas's. With a `budget` over 0 [ms of GPU time a
    /// frame], that side is only the most, and follows the time that the frames take.
    pub fn set_quality(&mut self, level: &str, scale: f32, budget: f32) {
        self.renderer.set_quality(Quality { level: Level::named(level), scale, budget });
    }
    /// For a scene that stands still (`advance` not called): the frames are averaged, and after a second or so are as sharp and smooth as can be.
    pub fn set_still(&mut self, still: bool) {
        self.renderer.still = still;
    }
    /// What each pass of a frame takes on the GPU, as text. From the first call on, the layers' share is told apart.
    pub fn times(&mut self) -> String {
        self.renderer.times()
    }

    pub fn resize(&mut self, width: u32, height: u32, scale: f32) {
        (self.config.width, self.config.height) = (width.max(8), height.max(8));
        self.surface.configure(&self.renderer.gpu.device, &self.config);
        self.renderer.resize((self.config.width, self.config.height), scale);
    }

    /// The sticks: elevator (back positive) and rudder (right positive) from -1 to 1, throttle from 0 to 1.
    pub fn controls(&mut self, elevator: f64, rudder: f64, throttle: f64) {
        self.controls = Controls { elevator: elevator.clamp(-1.0, 1.0), rudder: rudder.clamp(-1.0, 1.0), throttle: throttle.clamp(0.0, 1.0) };
    }

    /// Back to the pilot's hand, and thrown.
    pub fn launch(&mut self) {
        self.airplane = Airplane::launched(self.launch, self.ground.as_ref(), self.air.as_ref(), self.time);
        self.cameras.cut();
    }

    /// 0: stands still; 1: as it is; more: faster.
    pub fn set_speed(&mut self, speed: f64) {
        self.speed = speed;
    }

    /// The weather as JSON, by the names of `flight::Weather`; those left out go to their defaults.
    pub fn set_weather(&mut self, json: &str) -> Result<(), JsValue> {
        self.weather = serde_json::from_str(json).map_err(error)?;
        Ok(())
    }
    pub fn weather(&self) -> String {
        serde_json::to_string(&self.weather).unwrap_or_default()
    }

    /// "pilot" (on the ground, eyes on the airplane), "chase", "onboard", or "orbit".
    pub fn set_view(&mut self, name: &str) {
        self.cameras.choose(name);
        self.stand = None;
    }
    /// Turns the view [rad], and zooms it (more than 1: closer).
    pub fn look(&mut self, right: f64, up: f64, zoom: f64) {
        self.cameras.look(right, up, zoom);
    }

    /// Looks from a place `up` over the ground [m], toward a heading and a pitch, with a vertical field of view [rad]: for pictures of the world.
    pub fn stand(&mut self, x: f64, y: f64, up: f64, heading: f64, pitch: f64, fov: f64) {
        self.stood = self.stand.is_none_or(|s| s != [x, y, up, heading, pitch, fov]);
        self.stand = Some([x, y, up, heading, pitch, fov]);
    }

    /// The telemetry's floats, by `telemetry_names`: a view of the module's memory, to be read at once.
    pub fn telemetry(&self) -> js_sys::Float32Array {
        // Safe: read by the page before it calls again
        unsafe { js_sys::Float32Array::view(bytemuck::cast_slice(std::slice::from_ref(&self.telemetry))) }
    }
    pub fn telemetry_names() -> String {
        Telemetry::NAMES.join(" ")
    }
}
