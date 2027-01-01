//! The airplane as its CAD has it, where the flight puts it: close by as solid parts and clear film in the world's own passes; from afar, where a
//! wing is thinner than a pixel, as a small picture of its own with 36 samples or more to a pixel, laid over the world by what it covers.

use bytemuck::{Pod, Zeroable};
use flight::{airplane::WING_STATIONS, Pose};
use glam::{DMat3, DMat4, DQuat, DVec3, Mat4, Vec2, Vec3, Vec4, Vec4Swizzles};

use crate::{
    airplane_mesh::{Head, Mesh, RINGS, VERTEX},
    frame::{Frame, Globals, Layer, Layouts},
    gpu::{bind, view, wgsl, Draw, Gpu, Into, Source, DEPTH, HDR},
    scene::PAINT,
    Assets,
};

pub const SHADERS: &[Source] = &[OPAQUE, SHADOW, FILM, RIBBON, BLUR, FAR, OVER];
const OPAQUE: Source = wgsl!("common.wgsl", "airplane.wgsl", "airplane_material.wgsl", "airplane_paint.wgsl", "airplane_painted.wgsl", "airplane_opaque.wgsl");
const SHADOW: Source = wgsl!("common.wgsl", "shadow_view.wgsl", "airplane.wgsl", "airplane_shadow.wgsl");
const FILM: Source = wgsl!("common.wgsl", "world.wgsl", "atmosphere.wgsl", "shadows.wgsl", "shade.wgsl", "airplane.wgsl", "airplane_paint.wgsl", "airplane_film.wgsl");
const RIBBON: Source = wgsl!("common.wgsl", "world.wgsl", "atmosphere.wgsl", "shadows.wgsl", "shade.wgsl", "airplane.wgsl", "airplane_material.wgsl", "airplane_ribbon.wgsl");
const BLUR: Source = wgsl!("common.wgsl", "world.wgsl", "atmosphere.wgsl", "shadows.wgsl", "shade.wgsl", "airplane.wgsl", "airplane_blur.wgsl");
const FAR: Source = wgsl!("common.wgsl", "world.wgsl", "atmosphere.wgsl", "shadows.wgsl", "shade.wgsl", "airplane.wgsl", "airplane_material.wgsl", "airplane_paint.wgsl", "airplane_painted.wgsl", "airplane_far.wgsl");
const OVER: Source = wgsl!("common.wgsl", "airplane_far_window.wgsl", "airplane_over.wgsl");

/// Where the onboard camera sits, body axes from the center of gravity [m]: on the fin's mount, over the boom, the whole wing and its flex ahead.
pub const ONBOARD: DVec3 = DVec3::new(-0.42, 0.0, -0.11);

/// The far picture's sides [texels], one of which is drawn, since a graphics card clears and averages all of it; and up to how many pixels the airplane
/// has there: at the most, it has 3 x 3 texels of 4 samples to a pixel, and 4 x 4 where it is smaller.
const FAR_SIDES: [u32; 4] = [128, 256, 512, 1024];
const FAR_PIXELS: f64 = 340.0;
/// A sphere round the airplane: its center in geometry axes, its radius [m].
const CENTER: DVec3 = DVec3::new(0.2, 0.0, 0.05);
const RADIUS: f64 = 0.8;
/// How long the camera's shutter is open [s], and the turn in that time from which the propeller is a blur [rad].
const SHUTTER: f64 = 1.0 / 500.0;
const BLURRED: f64 = 0.15;

/// The wing's rear edge, 3 mm wide, is drawn as a ribbon from where it is so many pixels.
const EDGE: f64 = 0.003;
const RIBBON_UNDER: f64 = 2.5;
/// How much of the airplane is in a pixel, from where on the coarser mesh looks as the finer one does [m].
const COARSE: f64 = 0.0025;

const BONES: usize = 15;

/// As `Shape` in shaders/airplane.wgsl: where everything is, from geometry axes to rel.
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct Shape {
    bones: [Mat4; BONES],
    /// The wing's bend and twist at its stations, the bend's slope, and how far the tip's bend draws each inward.
    flex: [Vec4; WING_STATIONS],
    /// The boom's bend at the tail, up and to the right [m]; from which x on it bends, and over what length [m].
    boom: Vec4,
}

/// As `Moving` in shaders/airplane.wgsl.
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct Moving {
    now: Shape,
    before: Shape,
    spar: [Vec4; 2],
    /// Of the blur: where the propeller is as the shutter closes, and how far it has turned meanwhile [rad]; the stations with a kink.
    spin: Vec4,
    /// From rel to the clip space of the picture that is drawn into: the world's own, or the far one.
    clip: Mat4,
    blade: [[f32; 8]; RINGS],
    /// 1 with the forces' colors on the surface, and where its parts are for them (`Paint`).
    paint: Vec4,
    tail: Vec4,
    plan: [[f32; 4]; 17],
}

/// A pipeline for the world's own pass, and one for the far picture.
struct Two {
    near: wgpu::RenderPipeline,
    far: wgpu::RenderPipeline,
}

pub struct Airplane {
    head: Head,
    vertices: wgpu::Buffer,
    corners: wgpu::Buffer,
    moving: wgpu::Buffer,
    /// The forces' colors: where on their scale each place of the surface is, and the scale.
    painted: [wgpu::Texture; 2],
    group: wgpu::BindGroup,
    solid: Two,
    film: Two,
    ribbon: wgpu::RenderPipeline,
    blur: Two,
    shadow: wgpu::RenderPipeline,
    film_shadow: wgpu::RenderPipeline,
    over: wgpu::RenderPipeline,
    /// Of the far picture (`Window` in shaders/airplane_far_window.wgsl).
    window: wgpu::Buffer,
    pictures: [FarPicture; 4],
    before: Option<Shape>,
    show: Show,
}

/// Its samples, their mean and their depth; and the group of `over`.
struct FarPicture {
    views: [wgpu::TextureView; 3],
    group: wgpu::BindGroup,
}

/// What this frame shows.
struct Show {
    /// By the far picture, not by the near parts; or not at all, being outside the view.
    far: bool,
    none: bool,
    /// Which of the far pictures.
    picture: usize,
    /// Its shadow from the coarser mesh, close by too: at the low level.
    plain: bool,
    /// The coarser mesh: no pixel would show more.
    coarse: bool,
    /// The wing's rear edge is a ribbon.
    ribbons: bool,
    /// The propeller is a blur, not blades.
    blurred: bool,
    /// The right half of the film, the left one and the propeller's blur, from the farthest.
    order: [usize; 3],
}

/// From geometry axes (x aft, y right, z up, from the root's leading edge) to world axes.
pub fn to_world(pose: &Pose) -> DMat4 {
    let flip = DMat4::from_scale(DVec3::new(-1.0, 1.0, -1.0));
    DMat4::from_rotation_translation(pose.attitude, pose.position) * flip * DMat4::from_translation(-pose.cg)
}

fn place(v: [f32; 4]) -> DVec3 {
    DVec3::new(v[0] as f64, v[1] as f64, v[2] as f64)
}

/// A turn about an axis through a point.
fn about(point: DVec3, axis: DVec3, angle: f64) -> DMat4 {
    DMat4::from_translation(point) * DMat4::from_quat(DQuat::from_axis_angle(axis, angle)) * DMat4::from_translation(-point)
}

/// How each of the airplane's moving parts (`BONES` of sim/tables/model.py) lies in geometry axes.
fn bones(head: &Head, pose: &Pose) -> [DMat4; BONES] {
    let mut all = [DMat4::IDENTITY; BONES];
    // A broken boom hangs by its last fibers, to the side and down
    let hangs = if pose.broken_tail[2] { about(DVec3::new(head.hinge[0][3] as f64, 0.0, place(head.axis).z), DVec3::new(0.0, 0.5, 1.0).normalize(), 0.6) } else { DMat4::IDENTITY };
    // The tail goes along with the bent boom's end, which slopes by half as much again as the bend over the length, as a rod's that is loaded there
    let (end, length) = (DVec3::new(head.hinge[0][0] as f64, 0.0, place(head.axis).z), (head.hinge[0][0] - head.hinge[0][3]) as f64);
    let [up, right, twist] = pose.boom;
    let turned = DQuat::from_scaled_axis(DVec3::new(-twist, -1.5 * up / length, 1.5 * right / length));
    let aft = hangs * DMat4::from_translation(end + DVec3::new(0.0, right, up)) * DMat4::from_quat(turned) * DMat4::from_translation(-end);
    all[13] = hangs; // The shader bends it, and the rods along it
    for (k, side) in [(0, -1.0), (1, 1.0)] {
        let mirror = DVec3::new(1.0, side, 1.0);
        let (inner, outer) = (place(head.hinge[0]) * mirror, place(head.hinge[1]) * mirror);
        // Trailing edge down turns the right one about its hinge line outward, the left one about its own inward
        let turn = about(inner, (outer - inner).normalize() * side, pose.ruddervators[k]);
        let pin = place(head.horn) * mirror;
        let moved = turn.transform_point3(pin) - pin;
        // A broken panel lies over by its skin, at its root
        let fold = if pose.broken_tail[k] { about(inner * DVec3::new(1.0, 0.2, 0.0), DVec3::X, -1.1 * side) } else { DMat4::IDENTITY };
        all[11 + k] = aft * fold;
        all[2 + k] = aft * fold * turn;
        all[4 + k] = hangs * DMat4::from_translation(moved); // The rod's end, in the horn
        all[9 + k] = DMat4::from_translation(moved.with_y(0.0).with_z(0.0)); // The rest of it, in its guides
    }
    let axis = place(head.axis);
    let spin = about(axis, DVec3::NEG_X, pose.propeller_angle);
    let fold = about(place(head.pin), DVec3::Z, head.pin[3] as f64 * pose.blade_fold);
    let half = about(axis, DVec3::X, std::f64::consts::PI);
    // The motor's lean, as feather.geometry.motor_turn has it: down first, then right
    let ((sd, cd), (sr, cr)) = ((head.axis[3] as f64).sin_cos(), (head.horn[3] as f64).sin_cos());
    let stands = DVec3::new(head.hinge[1][3] as f64, 0.0, axis.z);
    let turn = DMat3::from_cols(DVec3::new(cr * cd, -sr * cd, sd), DVec3::new(sr, cr, 0.0), DVec3::new(-cr * sd, sr * sd, cd));
    let lean = DMat4::from_translation(stands) * DMat4::from_mat3(turn) * DMat4::from_translation(-stands);
    all[6] = lean * spin;
    all[7] = lean * spin * fold;
    all[8] = lean * spin * half * fold * half;
    all[14] = lean; // For the blur
    all
}

/// The wing's stations as the shader has them, from the flight's bend and twist, and at which of them each half has a kink. The spar keeps its
/// length, so what bends up is drawn inward. A half that is broken is straight up to there and beyond, and hangs by its film in between.
fn flex(head: &Head, pose: &Pose) -> ([Vec4; WING_STATIONS], [usize; 2]) {
    const MIDDLE: usize = WING_STATIONS / 2;
    let step = head.spar[0][3] / MIDDLE as f32;
    let rise = step * (head.spar[1][2] - head.spar[0][2]) / (head.spar[1][1] - head.spar[0][1]); // By the dihedral, from one station to the next
    let long = step.hypot(rise);
    let mut all = [Vec4::ZERO; WING_STATIONS];
    all[MIDDLE] = Vec4::new(pose.bend[MIDDLE], pose.twist[MIDDLE], 0.0, 0.0); // No slope: the halves meet at an angle there, not in a curve
    let mut kinks = [MIDDLE; 2];
    for (half, side) in [-1i32, 1].into_iter().enumerate() {
        let at = |k: usize| (MIDDLE as i32 + side * k as i32) as usize;
        let mut up: [f32; MIDDLE + 1] = std::array::from_fn(|k| pose.bend[at(k)]);
        let broken = ((pose.broken[half] * MIDDLE as f64).round() as usize).max(1);
        if broken < MIDDLE {
            let fold = ((up[MIDDLE] - up[broken]) / (step * (MIDDLE - broken) as f32)).clamp(-2.0, 2.0) + (rise / long).asin();
            for k in 1..=MIDDLE {
                up[k] = if k <= broken { 0.1 * up[k] } else { up[k - 1] + long * fold.sin() - rise };
            }
            kinks[half] = at(broken);
        }
        let mut drawn = 0.0;
        for k in 1..=MIDDLE {
            let risen = rise + up[k] - up[k - 1];
            drawn += (long * long - risen * risen).max(0.0).sqrt() - step;
            let slope = (up[(k + 1).min(MIDDLE)] - up[k - 1]) / (((k + 1).min(MIDDLE) - (k - 1)) as f32 * step);
            all[at(k)] = Vec4::new(up[k], pose.twist[at(k)], slope * side as f32, drawn * side as f32);
        }
    }
    (all, kinks)
}

impl Airplane {
    /// `None` without its file.
    pub fn new(gpu: &Gpu, layouts: &Layouts, assets: &mut Assets) -> Option<Self> {
        let bytes = assets.take("model-feather.bin")?;
        let mesh = Mesh::read(&bytes)?;
        let wood = match assets.take_picture("model-balsa.webp") {
            Some(picture) => gpu.picture("balsa", &picture, false),
            None => {
                let plain = gpu.target("balsa", (1, 1), wgpu::TextureFormat::Rgba8Unorm, wgpu::TextureUsages::COPY_DST);
                gpu.write(&plain, 0, 0, &[128, 0, 0, 255]);
                plain
            }
        };
        let both = wgpu::ShaderStages::VERTEX_FRAGMENT;
        let layout = gpu.layout("airplane", both, &[bind::UNIFORM, bind::READ, bind::TEXTURE, bind::TEXTURE, bind::TEXTURE]);
        let painted = [(PAINT, wgpu::TextureFormat::R8Unorm), ((256, 1), wgpu::TextureFormat::Rgba8UnormSrgb)].map(|(size, format)| gpu.target("forces on the airplane", size, format, wgpu::TextureUsages::COPY_DST));
        let moving = gpu.empty_buffer("airplane's shape", size_of::<Moving>() as u64, wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST);
        let parts = gpu.buffer("airplane's parts", mesh.parts, wgpu::BufferUsages::STORAGE);
        let group = gpu.group("airplane", &layout, &[moving.as_entire_binding(), parts.as_entire_binding(), wgpu::BindingResource::TextureView(&view(&wood)), wgpu::BindingResource::TextureView(&view(&painted[0])), wgpu::BindingResource::TextureView(&view(&painted[1]))]);
        let attributes = wgpu::vertex_attr_array![0 => Float32x3, 1 => Snorm16x2, 2 => Float32x2, 3 => Uint32];
        let vertex = [Some(wgpu::VertexBufferLayout { array_stride: VERTEX as u64, step_mode: wgpu::VertexStepMode::Vertex, attributes: &attributes })];
        let two = |label, near: (Source, Into), far: (Source, Into), buffers: &[Option<wgpu::VertexBufferLayout>]| {
            let make = |(source, into)| {
                let shared = if matches!(into, Into::Opaque) { &layouts.land } else { &layouts.world };
                gpu.draw(Draw { label, source, layouts: &[shared, &layout], buffers, into, ..Default::default() })
            };
            Two { near: make(near), far: make(far) }
        };
        let shadow = |label, fs| gpu.draw(Draw { label, source: SHADOW, layouts: &[&layouts.plain, &layouts.cascade, &layout], buffers: &vertex, fs, into: Into::Shadow, ..Default::default() });

        let picture = |side, label, format, samples| {
            view(&gpu.device.create_texture(&wgpu::TextureDescriptor {
                label: Some(label),
                size: wgpu::Extent3d { width: side, height: side, depth_or_array_layers: 1 },
                mip_level_count: 1,
                sample_count: samples,
                dimension: wgpu::TextureDimension::D2,
                format,
                usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
                view_formats: &[],
                texture_binding_view_dimension: None,
            }))
        };
        let over_layout = gpu.layout("airplane from afar", both, &[bind::UNIFORM, bind::TEXTURE, bind::DEPTH_SAMPLES]);
        let window = gpu.empty_buffer("airplane from afar", 64, wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST);
        let pictures = FAR_SIDES.map(|side| {
            let views = [picture(side, "airplane from afar, sampled", HDR, 4), picture(side, "airplane from afar", HDR, 1), picture(side, "airplane from afar, depth", DEPTH, 4)];
            let of = wgpu::BindingResource::TextureView;
            FarPicture { group: gpu.group("airplane from afar", &over_layout, &[window.as_entire_binding(), of(&views[1]), of(&views[2])]), views }
        });
        let over = gpu.draw(Draw { label: "airplane from afar", source: OVER, layouts: &[&layouts.world, &over_layout], into: Into::MovingGlass, ..Default::default() });
        Some(Self {
            head: mesh.head,
            vertices: gpu.buffer("airplane's vertices", mesh.vertices, wgpu::BufferUsages::VERTEX),
            corners: gpu.buffer("airplane's triangles", mesh.corners, wgpu::BufferUsages::INDEX),
            solid: two("airplane", (OPAQUE, Into::Opaque), (FAR, Into::Own { glass: false }), &vertex),
            film: two("airplane's film", (FILM, Into::MovingGlass), (FILM, Into::Own { glass: true }), &vertex),
            ribbon: gpu.draw(Draw { label: "wing's rear edge", source: RIBBON, vs: "ribbon", layouts: &[&layouts.world, &layout], buffers: &vertex, into: Into::MovingGlass, ..Default::default() }),
            blur: two("propeller's blur", (BLUR, Into::Glass), (BLUR, Into::Own { glass: true }), &[]),
            shadow: shadow("airplane's shadow", None),
            film_shadow: shadow("film's shadow", Some("fs")),
            over,
            window,
            pictures,
            moving,
            painted,
            group,
            before: None,
            show: Show { far: false, none: false, plain: false, coarse: false, ribbons: false, blurred: false, order: [0, 1, 2], picture: 0 },
        })
    }

    /// Of the far picture's square on the screen, its corner, its side [px] and texels to a pixel; `None` if the airplane is too near for it.
    fn window(globals: &Globals, center: Vec3) -> Option<[f32; 4]> {
        let p = globals.view_proj_plain * center.extend(1.0);
        let focal = globals.size.y as f64 / 2.0 / globals.lens.x as f64; // [px]
        let deep = p.w as f64;
        if deep < 2.0 * RADIUS {
            return None;
        }
        let side = 2.0 * focal * RADIUS / deep * (center.length() as f64 / deep) * 1.05 + 4.0;
        if side > FAR_PIXELS {
            return None;
        }
        let side = (side / 2.0).ceil() as f32 * 2.0;
        let texels = (FAR_SIDES[3] as f32 / side).floor().min(4.0);
        let corner = |ndc: f32, size: f32| ((0.5 + 0.5 * ndc) * size - side / 2.0).round();
        Some([corner(p.x / p.w, globals.size.x), corner(-p.y / p.w, globals.size.y), side, texels])
    }

    /// The corners of what the airplane can cover on the screen [px]: a box round spheres at its ends, two pixels wider.
    fn covered(&self, globals: &Globals, now: &Shape, pose: &Pose) -> Vec4 {
        let ([_, span, high, _], [tail, wide, up, _]) = (self.head.spar[1], self.head.hinge[1]);
        let mut all = Vec4::new(f32::MAX, f32::MAX, f32::MIN, f32::MIN);
        let ends = [
            (Vec3::new(0.13, -span, high + pose.bend[0]), 0.12),
            (Vec3::new(0.13, span, high + pose.bend[WING_STATIONS - 1]), 0.12),
            (Vec3::new(0.13, 0.0, 0.0), 0.12),
            (place(self.head.axis).as_vec3(), 0.09),
            (Vec3::new(tail, -wide, up), 0.07),
            (Vec3::new(tail, wide, up), 0.07),
            (Vec3::new(tail, 0.0, 0.0), 0.07),
        ];
        for (end, radius) in ends {
            let p = globals.view_proj_plain * now.bones[0] * end.extend(1.0);
            let at = (p.xy() / p.w * Vec2::new(0.5, -0.5) + 0.5) * globals.size.xy();
            let reach = radius * globals.size.y / 2.0 / globals.lens.x / p.w * 1.2 + 2.0;
            let (low, high) = ((at - reach).floor().min(all.xy()), (at + reach).ceil().max(all.zw()));
            all = Vec4::new(low.x, low.y, high.x, high.y);
        }
        all
    }

    /// The film's halves and the propeller's blur, from the farthest.
    fn clear(&self, pass: &mut wgpu::RenderPass, far: bool) {
        let [at, count] = self.head.ranges[far as usize][2];
        let choose = |two: &Two| if far { two.far.clone() } else { two.near.clone() };
        for item in self.show.order {
            if item < 2 {
                pass.set_pipeline(&choose(&self.film));
                let half = count / 2;
                pass.draw_indexed(at + half * item as u32..at + half * (item as u32 + 1), 0, 0..1);
            } else if self.show.blurred {
                pass.set_pipeline(&choose(&self.blur));
                pass.draw(0..(RINGS as u32 - 1) * 128 * 6, 0..1);
            }
        }
    }

    fn solids(&self, pass: &mut wgpu::RenderPass, far: bool) {
        let kinds = if self.show.blurred { 1 } else { 2 };
        for [at, count] in &self.head.ranges[far as usize][..kinds] {
            pass.draw_indexed(*at..at + count, 0, 0..1);
        }
    }

    fn bind(&self, pass: &mut wgpu::RenderPass, group: u32) {
        pass.set_bind_group(group, &self.group, &[]);
        pass.set_vertex_buffer(0, self.vertices.slice(..));
        pass.set_index_buffer(self.corners.slice(..), wgpu::IndexFormat::Uint32);
    }

    fn draw_far(&self, frame: &mut Frame, side: f32) {
        let [samples, mean, depth] = &self.pictures[self.show.picture].views;
        let color = wgpu::RenderPassColorAttachment {
            view: samples,
            depth_slice: None,
            resolve_target: Some(mean),
            ops: wgpu::Operations { load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT), store: wgpu::StoreOp::Discard },
        };
        let mut pass = frame.encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("airplane from afar"),
            color_attachments: &[Some(color)],
            depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                view: depth,
                depth_ops: Some(wgpu::Operations { load: wgpu::LoadOp::Clear(0.0), store: wgpu::StoreOp::Store }),
                stencil_ops: None,
            }),
            timestamp_writes: None,
            occlusion_query_set: None,
            multiview_mask: None,
        });
        pass.set_viewport(0.0, 0.0, side, side, 0.0, 1.0);
        pass.set_bind_group(0, frame.world, &[]);
        self.bind(&mut pass, 1);
        pass.set_pipeline(&self.solid.far);
        self.solids(&mut pass, true);
        self.clear(&mut pass, true);
    }
}

impl Layer for Airplane {
    fn name(&self) -> &'static str {
        "airplane"
    }

    fn prepare(&mut self, frame: &mut Frame) {
        let (pose, eye) = (&frame.scene.airplane, frame.scene.camera.position);
        let world = to_world(pose);
        let rel = DMat4::from_translation(-eye) * world;
        let (flex, kinks) = flex(&self.head, pose);
        let boom = Vec4::new(pose.boom[0] as f32, pose.boom[1] as f32, self.head.hinge[0][3], self.head.hinge[0][0] - self.head.hinge[0][3]);
        let now = Shape { bones: bones(&self.head, pose).map(|m| (rel * m).as_mat4()), flex, boom };
        // In place, not from this frame's eye: that has moved by `eye_moved`
        let mut before = self.before.replace(now).unwrap_or(now);
        let moved = Mat4::from_translation(-frame.globals.eye_moved.truncate());
        before.bones = before.bones.map(|m| moved * m);
        if (before.bones[0].w_axis - now.bones[0].w_axis).truncate().length() > 5.0 {
            before = now; // Launched anew
        }
        let turned = pose.propeller_speed * SHUTTER;
        self.show.blurred = turned.abs() > BLURRED;
        let near = |v: DVec3| rel.transform_point3(v).length();
        let of = [near(DVec3::new(0.13, 0.37, 0.08)), near(DVec3::new(0.13, -0.37, 0.08)), near(place(self.head.axis))];
        self.show.order.sort_by(|&a, &b| of[b].total_cmp(&of[a]));

        let window = Self::window(frame.globals, rel.transform_point3(CENTER).as_vec3());
        let mut clip = frame.globals.view_proj;
        self.show.far = window.is_some();
        self.show.plain = frame.quality.level == crate::Level::Low;
        self.show.none = false;
        if let Some([x, y, side, texels]) = window {
            let middle = CENTER.as_vec3().extend(1.0);
            let (w, h) = (frame.globals.size.x, frame.globals.size.y);
            self.show.none = x > w || y > h || x + side < 0.0 || y + side < 0.0;
            let crop = Mat4::from_translation(Vec3::new((w - 2.0 * x) / side - 1.0, 1.0 - (h - 2.0 * y) / side, 0.0)) * Mat4::from_scale(Vec3::new(w / side, h / side, 1.0));
            clip = crop * clip;
            self.show.picture = FAR_SIDES.iter().position(|s| *s as f32 >= side * texels).unwrap_or(3);
            let covered = self.covered(frame.globals, &now, pose);
            let covered = Vec4::new(covered.x.max(x), covered.y.max(y), covered.z.min(x + side), covered.w.min(y + side));
            frame.gpu.queue.write_buffer(&self.window, 0, bytemuck::cast_slice(&[Vec4::new(x, y, side, texels), covered, now.bones[0] * middle, before.bones[0] * middle]));
        }
        let pixel = 2.0 * frame.globals.lens.x as f64 / frame.globals.size.y as f64; // At a metre
        let edges = [-0.7, 0.0, 0.7].map(|y| near(DVec3::new(0.21, y, 0.19 * f64::abs(y))));
        let pixel = pixel * edges.into_iter().fold(f64::MAX, f64::min); // There
        self.show.ribbons = window.is_none() && self.head.ribbons > 0 && EDGE < RIBBON_UNDER * pixel;
        self.show.coarse = pixel > COARSE;
        let mut spar = self.head.spar.map(Vec4::from_array);
        spar[1].w = self.show.ribbons as u32 as f32;
        let spin = Vec4::new(pose.propeller_angle as f32, turned as f32, kinks[0] as f32, kinks[1] as f32);
        let (mut paint, mut tail, mut plan) = (Vec4::ZERO, Vec4::ZERO, [[0.0; 4]; 17]);
        if let Some(p) = &frame.scene.paint {
            frame.gpu.write(&self.painted[0], 0, 0, &p.texels);
            frame.gpu.write(&self.painted[1], 0, 0, bytemuck::cast_slice(&p.scale));
            (paint, tail, plan) = (Vec4::new(1.0, p.reach[0], p.reach[1], p.reach[2]), Vec4::from_array(p.tail), p.plan);
        }
        frame.gpu.queue.write_buffer(&self.moving, 0, bytemuck::bytes_of(&Moving { now, before, spar, spin, clip, blade: self.head.blade, paint, tail, plan }));
        if let Some([_, _, side, texels]) = window.filter(|_| !self.show.none) {
            self.draw_far(frame, side * texels);
        }
    }

    fn shadow(&self, pass: &mut wgpu::RenderPass, cascade: usize) {
        if cascade > 2 {
            return; // Its texels are wider than the airplane
        }
        let far = cascade > 0 || self.show.plain;
        self.bind(pass, 2);
        pass.set_pipeline(&self.shadow);
        self.solids(pass, far);
        let [at, count] = self.head.ranges[far as usize][2];
        pass.set_pipeline(&self.film_shadow);
        pass.draw_indexed(at..at + count, 0, 0..1);
    }

    fn opaque(&self, pass: &mut wgpu::RenderPass) {
        if !self.show.far {
            self.bind(pass, 1);
            pass.set_pipeline(&self.solid.near);
            self.solids(pass, self.show.coarse);
        }
    }

    fn glass(&self, pass: &mut wgpu::RenderPass) {
        if !self.show.far {
            self.bind(pass, 1);
            self.clear(pass, false);
            if self.show.ribbons {
                pass.set_pipeline(&self.ribbon);
                pass.draw_indexed(self.head.corners - self.head.ribbons..self.head.corners, 0, 0..1);
            }
        } else if !self.show.none {
            pass.set_pipeline(&self.over);
            pass.set_bind_group(1, &self.pictures[self.show.picture].group, &[]);
            pass.draw(0..6, 0..1);
        }
    }
}

/// Without its file there is no airplane to see, and all else goes on.
impl Layer for Option<Airplane> {
    fn name(&self) -> &'static str {
        "airplane"
    }
    fn prepare(&mut self, frame: &mut Frame) {
        if let Some(airplane) = self {
            airplane.prepare(frame);
        }
    }
    fn shadow(&self, pass: &mut wgpu::RenderPass, cascade: usize) {
        if let Some(airplane) = self {
            airplane.shadow(pass, cascade);
        }
    }
    fn opaque(&self, pass: &mut wgpu::RenderPass) {
        if let Some(airplane) = self {
            airplane.opaque(pass);
        }
    }
    fn glass(&self, pass: &mut wgpu::RenderPass) {
        if let Some(airplane) = self {
            airplane.glass(pass);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_bent_or_broken_wing_keeps_its_length() {
        let mut head: Head = Zeroable::zeroed();
        head.spar = [[0.06, 0.0, 0.01, 0.73], [0.16, 0.73, 0.14, 0.0]];
        let mut pose = Pose::still(DVec3::ZERO, DQuat::IDENTITY);
        pose.bend = std::array::from_fn(|i| 0.2 * (i as f32 / 16.0 - 1.0).powi(2));
        for (broken, expected) in [([1.0, 1.0], [16, 16]), ([1.0, 0.4], [16, 22]), ([0.0, 0.9], [15, 30])] {
            pose.broken = broken;
            let (flex, kinks) = flex(&head, &pose);
assert_eq!(kinks, expected);
            let place = |i: usize| {
                let y = (i as f32 / 16.0 - 1.0) * 0.73;
                Vec2::new(y + flex[i].w, y.abs() * 0.13 / 0.73 + flex[i].x)
            };
            for i in 0..WING_STATIONS - 1 {
                assert!((place(i + 1).distance(place(i)) - 0.73 / 16.0 * (1.0 + (0.13f32 / 0.73).powi(2)).sqrt()).abs() < 1e-5, "{broken:?} {i}");
            }
        }
    }
}
