//! The simulator as the page has it: a canvas, the files, the sticks and the settings in; pictures and telemetry out.

use std::{
    collections::VecDeque,
    pin::Pin,
    sync::{
        atomic::{AtomicBool, AtomicUsize, Ordering::Relaxed},
        Arc, Mutex, PoisonError,
    },
};

use flight::{air::Atmosphere, airplane, Airplane, Controls, FlatGround, Ground, Launch, Telemetry, Weather};
use glam::DVec3;
use render::{gpu::Gpu, probe, scene, Assets, Level, Quality, Renderer, Scene, Tell};
use wasm_bindgen::prelude::*;

use crate::{
    assist::{Assist, Help},
    cameras::Cameras,
    forces::{Along, Forces, Surface},
    pace::Pace,
    shown::Shown,
};

/// Steps of the flight in a second, at the least.
const RATE: f64 = 480.0;
/// How often the flight is remembered, to go back to [Hz], and for how long [s].
const KEPT: f64 = 10.0;
const REWIND: f64 = 60.0;
/// Share of the start after which all is made, and only waits to be drawn once.
const MADE: f64 = 0.7;
/// How old a picture may be that the graphics card has not finished, for another to be drawn [ms]. (Firefox tells only ten times a second that one is.)
const BEHIND: f64 = 180.0;
/// The help looks at the flight once in so many steps.
const HELPED: usize = 8;

#[wasm_bindgen]
pub struct Simulator {
    surface: wgpu::Surface<'static>,
    config: wgpu::SurfaceConfiguration,
    renderer: Renderer,
    /// Which picture is drawn, by what the graphics card can do; none if it was said once and for all.
    pace: Option<Pace>,
    /// When each picture was drawn that the graphics card has not finished [ms], and how many it has since they were looked through.
    drawn: VecDeque<f64>,
    done: Arc<AtomicUsize>,
    /// The graphics card, or its driver, gave up.
    lost: Arc<AtomicBool>,
    /// The first thing that WebGPU refused: something of the picture is then missing.
    wrong: Arc<Mutex<Option<String>>>,
    /// What the graphics card took for the trial before the start [ms].
    trial: f64,
    airplane: Airplane,
    air: Atmosphere,
    ground: Box<dyn Ground>,
    controls: Controls,
    /// Those that the airplane gets, helped.
    flown: Controls,
    launch: Launch,
    weather: Weather,
    cameras: Cameras,
    assist: Assist,
    shown: Shown,
    forces: Forces,
    past: VecDeque<(f64, Airplane, Assist)>,
    telemetry: Telemetry,
    /// The south-west corner of the grass's last map of the wind, and whether the next picture gets a new one.
    mapped: ([f64; 2], bool),
    time: f64,
    speed: f64,
    last: Option<f64>,
    stand: Option<[f64; 6]>,
    stood: bool,
}

/// A moment of the start, for the browser's own tools and dev/pace.py.
fn mark(what: &str) {
    if let Some(p) = web_sys::window().and_then(|w| w.performance()) {
        let _ = p.mark(&format!("feather {what}"));
    }
}

/// Until all pipelines are made, where the page has them made side by side (sim/page/flight.js, `sideBySide`).
async fn pipelines() {
    if let Ok(made) = js_sys::Reflect::get(&js_sys::global(), &"featherPipelines".into()).and_then(|f| f.dyn_into::<js_sys::Function>()).and_then(|f| f.call0(&JsValue::NULL)) {
        let _ = wasm_bindgen_futures::JsFuture::from(js_sys::Promise::resolve(&made)).await;
    }
}

/// The time now [ms].
fn now() -> f64 {
    web_sys::window().and_then(|w| w.performance()).map_or(0.0, |p| p.now())
}

fn error(e: impl std::fmt::Display) -> JsValue {
    JsValue::from_str(&e.to_string())
}

#[wasm_bindgen]
impl Simulator {
    /// `assets`: a Map of names to promises of Uint8Arrays and, of pictures, ImageBitmaps, which may still be on their way; `most` and `own`: as for
    /// `hold_pace`, which goes on from the start; `small`: little memory for textures, as in a phone. The land's pictures stay as fine as the first level
    /// has them: that is found by a quick trial of the graphics card. `tell` is called with how much of the start is done, 0 to 1; what it
    /// promises is waited for, so that the browser has its turns, and what it throws ends the start. Rejects with that, with what a file's promise was rejected with, and where the browser has no WebGPU; the graphics card is then free again.
    pub async fn create(canvas: web_sys::HtmlCanvasElement, assets: js_sys::Map, most: f32, own: Option<String>, small: bool, tell: Option<js_sys::Function>) -> Result<Simulator, JsValue> {
        console_error_panic_hook::set_once();
        let tell = |share: f64| -> Pin<Box<dyn Future<Output = Result<(), String>>>> {
            let told = tell.as_ref().map_or(Ok(JsValue::UNDEFINED), |tell| tell.call1(&JsValue::NULL, &share.into()));
            Box::pin(async {
                let waited = wasm_bindgen_futures::JsFuture::from(js_sys::Promise::resolve(&told.unwrap_or_else(|e| js_sys::Promise::reject(&e).into()))).await;
                waited.map(|_| ()).map_err(|e| e.as_string().unwrap_or_else(|| "stopped".into()))
            })
        };
        let mut files = Assets::coming(assets);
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
        let lost = Arc::new(AtomicBool::new(false));
        let told = lost.clone();
        device.set_device_lost_callback(move |_, _| told.store(true, Relaxed));
        let wrong = Arc::new(Mutex::new(None));
        let told = wrong.clone();
        device.on_uncaptured_error(Arc::new(move |e: wgpu::Error| {
            let text = format!("WebGPU: {e}");
            web_sys::console::error_1(&text.as_str().into());
            told.lock().unwrap_or_else(PoisonError::into_inner).get_or_insert(text);
        }));
        let mut config = surface.get_default_config(&adapter, size.0, size.1).ok_or_else(|| error("this canvas cannot be drawn to"))?;
        config.format = config.format.remove_srgb_suffix();
        surface.configure(&device, &config);
        mark("graphics card");
        let card = device.clone();
        let made = Self::made(Gpu::new(device, queue, config.format), surface, config, size, &mut files, (most, own, small), (lost, wrong), &tell).await;
        made.map_err(|e| {
            card.destroy();
            error(e)
        })
    }
}

type Shared = (Arc<AtomicBool>, Arc<Mutex<Option<String>>>);

impl Simulator {
    /// All but the graphics card: first what needs no file.
    #[allow(clippy::too_many_arguments)]
    async fn made(gpu: Gpu, surface: wgpu::Surface<'static>, config: wgpu::SurfaceConfiguration, size: (u32, u32), files: &mut Assets, (most, own, small): (f32, Option<String>, bool), (lost, wrong): Shared, tell: Tell<'_>) -> Result<Self, String> {
        let own = own.filter(|own| !own.is_empty()).map(|own| Level::named(&own));
        let (level, trial) = match own {
            Some(level) => (level, 0.0),
            None if small => (Level::Low, 0.0),
            None => probe::level(&gpu, &now).await,
        };
        mark("trial");
        files.need(&["flight-tables.bin", "flow-tables.bin"]).await?;
        let tables = files.take("flight-tables.bin").ok_or("the airplane's tables are missing: flight-tables.pack")?;
        flight::airplane::load(&tables)?;
        if let Some(Err(e)) = files.take("flow-tables.bin").map(|tables| flight::airplane::load_flow(&tables)) {
            web_sys::console::warn_1(&e.into()); // Only the surface's colors need it
        }
        let scale = if level == Level::Low { 0.5 * most } else { most }; // The first pictures too take their time
        let told = |share| {
            mark(&format!("{:.0}%", share * 100.0));
            tell(share * MADE)
        };
        let renderer = Renderer::new(gpu, size, Quality { scale, level }, files, &told, airplane::ready).await?;
        mark("renderer");
        files.need(&["world.json", "air-wind.bin"]).await?;
        let ground: Box<dyn Ground> = files.ground.clone().map_or_else(|| Box::new(FlatGround) as _, |g| Box::new(g) as _);
        let weather = Weather::default();
        let air = Atmosphere::new(&|name| files.get(name).map(<[u8]>::to_vec), ground.as_ref(), &weather, 1);
        let launch = Launch { height: 1.8, speed: 2.4, pitch: -0.05, heading: 1.0, ..Default::default() };
        let airplane = Airplane::launched(launch, ground.as_ref(), &air, 0.0);
        let telemetry = airplane.telemetry(&air, ground.as_ref());
        let pace = Some(Pace::new(own, level, most as f64, renderer.tells()).from_size(scale as f64));
        let mut made = Simulator {
            surface, config, renderer, pace, drawn: VecDeque::new(), done: Arc::default(), lost, wrong, trial, airplane, air, ground, controls: Controls::default(), flown: Controls::default(), launch, weather, cameras: Cameras::default(), assist: Assist::new(Help::None, 2.4), shown: Shown::default(), forces: Forces::default(), past: VecDeque::new(), telemetry, mapped: ([0.0; 2], true), time: 0.0, speed: 1.0, last: None, stand: None, stood: false,
        };
        mark("air");
        pipelines().await;
        mark("pipelines");
        made.warm_up(&|share| tell(MADE + share * (1.0 - MADE))).await?;
        made.wrong().map_or(Ok(made), |text| Err(format!("picture: {text}")))
    }

    /// Draws some frames of every kind before anyone sees them: a pipeline is only then compiled to its end, and a texture only then brought to the
    /// graphics card, when something is first drawn with it. The last ones are as the flight begins, so that light and exposure have settled.
    async fn warm_up(&mut self, tell: Tell<'_>) -> Result<(), String> {
        const FRAMES: usize = 4; // The far shadows' turns come round in as many
        const TRIED: [usize; 2] = [8, 24]; // More where only the clock tells, and that to 100 ms
        let mut told = true;
        const AWAKE: f64 = 400.0; // [ms] A graphics card at rest takes a while to come to its full clock
        let hour = self.weather.hour;
        let kinds = [("onboard", 23.0), ("orbit", 12.0), ("pilot", hour)];
        self.shown.air = true;
        for (i, (view, hour)) in kinds.into_iter().enumerate() {
            self.weather.hour = hour;
            self.set_view(view);
            for _ in 0..FRAMES {
                self.draw(1.0 / 60.0);
            }
            tell((i + 1) as f64 / kinds.len() as f64).await?;
            self.renderer.gpu.done().await; // (Once a kind: Firefox says that all is done only ten times a second)
        }
        mark("frames");
        self.set_view("chase");
        // As the flight begins: what such a picture takes, and so the best that comes in time. Twice more, as the first guess is from another level or size
        let begun = now();
        for _ in 0..3 {
            let mut cost;
            loop {
                self.renderer.took();
                let start = now();
                let n = TRIED[!told as usize];
                for _ in 0..n {
                    self.draw(1.0 / 60.0);
                }
                self.renderer.gpu.done().await;
                let took: Vec<_> = self.renderer.took().into_iter().skip(2).filter(|&ms| ms > 0.0).collect(); // The first two pay for a change
                // By the clock, or by the card's own account if that is less: of pictures one upon another its times overlap, and a browser may tell
                // late that all is done
                cost = took.iter().sum::<f64>() / took.len().max(1) as f64;
                let whole = now() - start;
                cost = if took.is_empty() { (whole - 50.0).max(0.5 * whole) / n as f64 } else { cost.min(whole / n as f64) };
                if now() - begun > AWAKE && (told != took.is_empty() || now() - begun > 5.0 * AWAKE) {
                    break;
                }
                told = !took.is_empty();
            }
            mark(&format!("{cost:.1} ms a picture"));
            if !self.pace.as_mut().is_some_and(|pace| pace.choose(cost)) {
                break;
            }
            self.follow_pace();
        }
        (self.shown, self.cameras) = (Shown::default(), Cameras::default());
        Ok(())
    }

    fn wrong(&self) -> Option<String> {
        self.wrong.lock().unwrap_or_else(PoisonError::into_inner).clone()
    }
    fn follow_pace(&mut self) {
        if let Some(pace) = &self.pace {
            self.renderer.set_quality(Quality { level: pace.level(), scale: pace.scale() });
        }
    }

}

#[wasm_bindgen]
impl Simulator {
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
        let dt = seconds / n.max(1) as f64;
        for i in 0..n {
            if i % HELPED == 0 && self.assist.help != Help::None {
                self.sense();
            }
            if i % HELPED == 0 {
                self.flown = self.assist.fly(&self.controls, &self.telemetry, dt * HELPED.min(n - i) as f64);
            }
            self.airplane.step(dt, &self.flown, &self.air, self.ground.as_ref());
            self.time += dt;
            if self.past.back().is_none_or(|p| self.time - p.0 >= 1.0 / KEPT) {
                self.sense();
                self.past.push_back((self.time, self.airplane.clone(), self.assist));
                if self.past.len() > (KEPT * REWIND) as usize {
                    self.past.pop_front();
                }
                if self.telemetry.phase > 0.0 {
                    let t = &self.telemetry; // As a variometer says it: of the speed through the air, so that the wind does not count
                    self.shown.remember(self.airplane.pose().position, t.drag_loss_rate + t.thrust_gain_rate + t.air_climb);
                }
            }
        }
        self.sense();
    }

    fn sense(&mut self) {
        self.telemetry = self.airplane.telemetry(&self.air, self.ground.as_ref());
        self.telemetry.hour = self.weather.hour as f32;
        self.telemetry.gust_rms = self.air.gust_rms(self.airplane.pose().position) as f32;
    }

    /// Back in time by `seconds`, at most a minute; what is left to go back [s].
    pub fn rewind(&mut self, seconds: f64) -> f64 {
        let to = self.time - seconds;
        let mut gone = 0;
        while self.past.len() > 1 && self.past.back().is_some_and(|p| p.0 > to) {
            self.past.pop_back();
            gone += 1;
        }
        if let Some((time, airplane, assist)) = self.past.back() {
            (self.time, self.airplane, self.assist) = (*time, airplane.clone(), *assist);
        }
        self.shown.forget(gone);
        self.sense();
        self.past.len() as f64 / KEPT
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
        let t = &self.telemetry;
        let mut camera = self.cameras.at(&pose, DVec3::new(t.vx as f64, t.vy as f64, t.vz as f64), self.ground.as_ref(), dt);
        if let Some([x, y, up, heading, pitch, fov]) = self.stand {
            let eye = DVec3::new(x, y, self.ground.height(x, y) + up);
            let ahead = DVec3::new(heading.sin() * pitch.cos(), heading.cos() * pitch.cos(), pitch.sin());
            camera = render::Camera { cut: std::mem::take(&mut self.stood), ..render::Camera::looking(eye, eye + ahead * 10.0, fov) };
        }
        let mut lines = self.shown.lines(&pose, camera.position, &self.air, self.ground.as_ref(), self.time, dt * self.speed.min(1.0));
        let mut paint = None;
        if self.shown.forces && self.telemetry.phase > 0.0 {
            let dt = dt * self.speed.min(1.0);
            lines.extend(self.forces.lines(&self.airplane, self.telemetry.indicated_airspeed as f64, camera.position, dt));
            paint = self.forces.paint(&self.airplane, dt);
        }
        let half = scene::WIND_SIDE / 2.0;
        let step = scene::WIND_SIDE / scene::WIND_MAP as f64;
        // The grass gets its wind anew in every second picture, and stays where that was
        let (mut corner, due) = self.mapped;
        self.mapped.1 = !due;
        let mut wind_map = vec![];
        if due {
            corner = [camera.position.x, camera.position.y].map(|v| (v / step).round() * step - half);
            wind_map = self.air.wind_map(corner, step, scene::WIND_MAP as usize, self.time);
            self.mapped.0 = corner;
        }
        let meadow = DVec3::new(0.0, 0.0, self.ground.height(0.0, 0.0) + 10.0);
        let thermals = || self.air.thermals(self.time).iter().map(|t| render::Thermal { x: t.x, y: t.y, strength: t.strength, lean: t.lean, top: t.top, chance: t.chance }).collect();
        let scene = Scene { time: self.time, dt, camera, weather: self.weather.clone(), airplane: pose, pilot: self.cameras.pilot(self.ground.as_ref()), gust: self.air.gust_rms(meadow), wind: self.air.mean_wind(meadow), wind_map, wind_corner: corner, thermals: &thermals, lines, paint };
        self.renderer.render(&scene, &texture.texture.create_view(&Default::default()));
        self.renderer.gpu.queue.present(texture);
        self.drawn.push_back(now());
        let done = self.done.clone();
        self.renderer.gpu.queue.on_submitted_work_done(move || {
            done.fetch_add(1, Relaxed);
        });
    }

    /// The picture as it is said here, whatever it takes: "low", "medium", "high" or "ultra", and its side as rendered over the canvas's.
    pub fn set_quality(&mut self, level: &str, scale: f32) {
        self.pace = None;
        self.renderer.set_quality(Quality { level: Level::named(level), scale });
    }
    /// The best picture that this computer draws in time, from now on: of the visitor's `own` level, or else of any. `most`: of the picture's side
    /// as rendered over the canvas's.
    pub fn hold_pace(&mut self, own: Option<String>, most: f32) {
        let own = own.filter(|own| !own.is_empty()).map(|own| Level::named(&own));
        self.pace = Some(Pace::new(own, self.renderer.quality().level, most as f64, self.renderer.tells()));
        self.follow_pace();
    }
    /// At each refresh of the display, with its time [ms]: whether a picture is due.
    pub fn due(&mut self, now: f64) -> bool {
        let waiting = self.drawn.len() - self.drawn.len().min(self.done.swap(0, Relaxed));
        self.drawn.drain(..self.drawn.len() - waiting);
        // A browser may let the graphics card fall ever further behind (Firefox)
        self.drawn.front().is_none_or(|&then| now - then < BEHIND) && self.pace.as_mut().is_none_or(|pace| pace.due(now))
    }
    /// How long the processor was at a picture, the page's part included [ms]. Follows what the graphics card said of the last ones.
    pub fn worked(&mut self, ms: f64) {
        let took = self.renderer.took();
        let Some(pace) = &mut self.pace else { return };
        took.into_iter().for_each(|ms| pace.took(ms));
        pace.worked(ms);
        if pace.keep() {
            self.follow_pace();
        }
    }
    /// How it goes, as JSON: the level, the picture as rendered [px], pictures a second, and whether the graphics card is too slow for sixty of the
    /// plainest.
    pub fn pace(&self) -> String {
        let ((width, height), level) = (self.renderer.size(), format!("{:?}", self.renderer.quality().level).to_lowercase());
        let (rate, slow, thirty, changes) = self.pace.as_ref().map_or((0.0, false, false, 0), |pace| (pace.rate(), pace.slow(), pace.thirty(), pace.changes));
        serde_json::json!({ "level": level, "width": width, "height": height, "rate": rate, "slow": slow, "thirty": thirty, "changes": changes, "lost": self.lost.load(Relaxed), "wrong": self.wrong(), "trial": self.trial }).to_string()
    }
    /// For a scene that stands still (`advance` not called): the frames are averaged, and after a second or so are as sharp and smooth as can be.
    pub fn set_still(&mut self, still: bool) {
        self.renderer.still = still;
    }
    /// What each pass of a frame takes on the GPU, as text. From the first call on, the layers' share is told apart.
    pub fn times(&mut self) -> String {
        self.renderer.times()
    }

    /// The canvas's size, and `most` as for `hold_pace`.
    pub fn resize(&mut self, width: u32, height: u32, most: f32) {
        (self.config.width, self.config.height) = (width.max(8), height.max(8));
        self.surface.configure(&self.renderer.gpu.device, &self.config);
        let scale = self.pace.as_mut().map_or(most, |pace| {
            pace.limit(most as f64);
            pace.scale()
        });
        self.renderer.resize((self.config.width, self.config.height), scale);
    }

    /// The sticks: elevator (back positive) and rudder (right positive) from -1 to 1, throttle from 0 to 1.
    pub fn controls(&mut self, elevator: f64, rudder: f64, throttle: f64) {
        self.controls = Controls { elevator: elevator.clamp(-1.0, 1.0), rudder: rudder.clamp(-1.0, 1.0), throttle: throttle.clamp(0.0, 1.0) };
    }

    /// Thrown from the pilot's hand, or flying already: at `height` over the ground [m], `speed` through the air [m/s], pitch and heading [deg].
    pub fn launch(&mut self, height: f64, speed: f64, pitch: f64, heading: f64) {
        self.launch = Launch { height, speed, pitch: pitch.to_radians(), heading: heading.to_radians(), ..Default::default() };
        self.cameras.launched(heading.to_radians());
        self.hold(speed);
    }

    /// Another speed for the throw that is to come [m/s].
    pub fn hold(&mut self, speed: f64) {
        self.launch.speed = speed;
        // From a hand as it is thrown; high up, in the glide of that speed
        let gliding = if self.launch.height > 3.0 { airplane::trimmed_at(self.launch, 0.0, self.ground.as_ref(), &self.air, self.time) } else { None };
        self.airplane = gliding.unwrap_or_else(|| Airplane::launched(self.launch, self.ground.as_ref(), &self.air, self.time));
        self.assist = self.assist.anew();
        self.shown.forget(usize::MAX);
        self.forces.forget();
        self.past.clear();
        self.sense();
    }

    /// The air at the pilot's hand: the mean wind, to the east and to the north, and the gusts' rms [m/s].
    pub fn air_at_hand(&self) -> Vec<f32> {
        let hand = DVec3::new(0.0, 0.0, self.ground.height(0.0, 0.0) + 1.8);
        let wind = self.air.mean_wind(hand);
        [wind.x, wind.y, self.air.gust_rms(hand)].map(|v| v as f32).to_vec()
    }

    /// Waits, at most half an hour, for a thermal within reach of a glide from `height` over the ground [m]: gives where it is (heading [deg], distance
    /// [m]) and its climb [m/s], and lets the day go on to that time. Nothing, and no time gone, if none comes.
    pub fn wait_for_lift(&mut self, height: f64) -> Vec<f32> {
        let z = self.ground.height(0.0, 0.0) + height;
        let places: Vec<(f64, f64, DVec3)> = (0..32)
            .map(|k| {
                let (heading, far) = ((k % 16) as f64 * std::f64::consts::TAU / 16.0, 20.0 + 15.0 * (k / 16) as f64);
                (heading, far, DVec3::new(far * heading.sin(), far * heading.cos(), z - far / 10.0))
            })
            .collect();
        for wait in 0..180 {
            let time = self.time + wait as f64 * 10.0;
            // As it is reached, and still later: a moment for all places, since the air lists its thermals for each moment anew
            let [first, later] = [10.0, 60.0].map(|ahead| places.iter().map(|p| self.air.updraft_at(p.2, time + ahead)).collect::<Vec<f64>>());
            let climb = |k: usize| first[k].min(later[k]);
            let best = (0..places.len()).max_by(|&a, &b| climb(a).total_cmp(&climb(b))).unwrap_or(0);
            if climb(best) > 0.6 {
                self.time = time;
                return [places[best].0.to_degrees(), places[best].1, climb(best)].map(|v| v as f32).to_vec();
            }
        }
        vec![]
    }

    /// Where the air rises best within reach of the airplane now: x, y [m] and the climb [m/s], a far one counting less. Nothing if none does.
    /// Round `x`, `y`, where it was the last time, as long as it rises there: a thermal is followed, and not left for one a little better.
    pub fn lift_near(&self, x: Option<f64>, y: Option<f64>) -> Vec<f32> {
        let here = self.airplane.pose().position;
        let ring = |middle: DVec3, k: usize, far: f64| {
            let (s, c) = (k as f64 * std::f64::consts::TAU / 16.0).sin_cos();
            middle + DVec3::new(far * s, far * c, 0.0)
        };
        let climb = |mut p: DVec3| {
            p.z = here.z - (p - here).with_z(0.0).length() / 10.0;
            if p.z > self.ground.height(p.x, p.y) + 5.0 { (p, self.air.updraft_at(p, self.time)) } else { (p, 0.0) }
        };
        let best = |all: &mut dyn Iterator<Item = DVec3>| all.map(climb).max_by(|a, b| (a.1 - 0.004 * (a.0 - here).length()).total_cmp(&(b.1 - 0.004 * (b.0 - here).length())));
        let same = x.zip(y).and_then(|(x, y)| {
            let last = DVec3::new(x, y, here.z);
            best(&mut (0..33).map(|k| ring(last, k % 16, [0.0, 4.0, 8.0][k.div_ceil(16)]))).filter(|b| b.1 > 0.25)
        });
        let found = same.or_else(|| best(&mut (0..80).map(|k| ring(here, k % 16, [12.0, 28.0, 48.0, 72.0, 100.0][k / 16]))).filter(|b| b.1 > 0.4));
        found.map_or(vec![], |(p, climb)| [p.x, p.y, climb].map(|v| v as f32).to_vec())
    }

    /// How the sticks are helped: 0 not at all, 1 what shakes is damped, 2 a bank and a speed are held, `speed` with the stick let go [m/s]. `gyro`: the sensitivity of the board's
    /// stabilizer, which damps, 0 to 125.
    pub fn set_help(&mut self, level: u32, speed: f64, gyro: f64) {
        let help = [Help::None, Help::Damped, Help::Held][level.min(2) as usize];
        if help != self.assist.help {
            self.assist = Assist::new(help, speed);
        }
        (self.assist.speed, self.assist.gyro) = (speed, gyro);
    }

    /// What is drawn over the world: "air" (how it moves), "forces", "trail".
    pub fn show(&mut self, what: &str, on: bool) {
        match what {
            "air" => self.shown.air = on,
            "forces" => self.shown.forces = on,
            "trail" => self.shown.trail = on,
            _ => {}
        }
    }
    /// Of the forces' view: along the span "lift", "profile" or "induced" drag, and on the surface "pressure", "shear" or "stall"; anything else: none.
    pub fn set_forces(&mut self, along: &str, surface: &str) {
        self.forces.along = match along {
            "lift" => Along::Lift,
            "profile" => Along::Profile,
            "induced" => Along::Induced,
            _ => Along::None,
        };
        self.forces.surface = match surface {
            "pressure" => Surface::Pressure,
            "shear" => Surface::Shear,
            "stall" => Surface::Stall,
            _ => Surface::None,
        };
    }
    /// The forces' numbers and scales, as JSON, of the last picture that showed them: null before.
    pub fn forces(&self) -> String {
        self.forces.told()
    }

    /// Along the wing from the left tip (-1) to the right (1): the place, the angle of attack, and the one that stalls it [deg].
    pub fn span(&self) -> Vec<f32> {
        self.airplane.along_span().iter().flat_map(|s| [s[0], s[1].to_degrees(), s[2].to_degrees()].map(|v| v as f32)).collect()
    }

    /// What has broken, in order, each as the part and the load over what it bears: "left wing 1.12", by commas.
    pub fn damage(&self) -> String {
        self.airplane.damage().iter().map(|d| format!("{} {:.2}", d.part, d.load / d.limit)).collect::<Vec<_>>().join(", ")
    }

    /// Where the picture is seen and the sound heard from: place, velocity, and which way is right, world axes [m, m/s].
    pub fn listener(&self) -> Vec<f32> {
        let (p, v) = (self.cameras.position, self.cameras.velocity);
        let r = self.cameras.right;
        [p.x, p.y, p.z, v.x, v.y, v.z, r.x, r.y, r.z].map(|q| q as f32).to_vec()
    }

    /// A ring on the ground to land in, of a radius [m]; none with 0.
    pub fn mark(&mut self, x: f64, y: f64, radius: f64) {
        self.shown.ring = [x, y, radius];
    }

    /// Frees the graphics card at once, ahead of `free`.
    pub fn close(&self) {
        self.renderer.gpu.device.destroy();
    }

    /// The airplane's sticks as the help sets them: elevator, rudder, throttle.
    pub fn flown(&self) -> Vec<f32> {
        [self.flown.elevator, self.flown.rudder, self.flown.throttle].map(|q| q as f32).to_vec()
    }

    /// 0: stands still; 1: as it is; more: faster.
    pub fn set_speed(&mut self, speed: f64) {
        self.speed = speed;
    }

    /// The weather as JSON, by the names of `flight::Weather`; those left out go to their defaults.
    pub fn set_weather(&mut self, json: &str) -> Result<(), JsValue> {
        self.weather = serde_json::from_str(json).map_err(error)?;
        self.air.set_weather(&self.weather);
        Ok(())
    }
    /// The rows of a panel of the weather: name, label, unit, min, max, step, help. And days to choose from: name, weather, what it teaches.
    pub fn weather_fields(&self) -> String {
        serde_json::to_string(Weather::FIELDS).unwrap_or_default()
    }
    pub fn weather_presets(&self) -> String {
        serde_json::to_string(&Weather::presets()).unwrap_or_default()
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
        let step = |s: [f64; 6]| (s[0] - x).abs() + (s[1] - y).abs() + (s[2] - up).abs() + (s[3] - heading).abs() + (s[4] - pitch).abs();
        self.stood |= self.stand.is_none_or(|s| step(s) > 0.5); // By small steps the view moves, and does not jump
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
