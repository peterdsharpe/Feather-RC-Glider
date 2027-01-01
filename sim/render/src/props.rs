//! What stands on the ground but plants: houses, posts, walls, fences, cows, and the pilot with his things (sim/world/props.py), a group for each
//! square of the land. The pilot turns after the airplane, and the ribbon on its rod flies in the wind that blows there.

use glam::{DMat4, DVec3, Mat4, Vec3, Vec3Swizzles, Vec4, Vec4Swizzles};

use crate::{
    frame::{Frame, Layer, Layouts},
    gpu::{bind, wgsl, Draw, Gpu, Into, Source},
    renderer::Level,
    terrain::Materials,
    Assets,
};

pub const SHADERS: &[Source] = &[OPAQUE, SHADOW];
const OPAQUE: Source = wgsl!("common.wgsl", "world.wgsl", "materials.wgsl", "props.wgsl", "props_opaque.wgsl");
const SHADOW: Source = wgsl!("common.wgsl", "shadow_view.wgsl", "props.wgsl", "props_shadow.wgsl");

/// Where the pilot's head turns, and the tip of the ribbon's rod (sim/world/pilot.py and `camp` in props.py) [m].
const NECK: f64 = 1.559;
/// How near his head must be for its finer mesh [m]: at 12 the coarser one's edges are 2 pixels long.
const FINE: f32 = 12.0;
const ROD: DVec3 = DVec3::new(3.0, 5.0, 1.88);
/// Bytes of a vertex and of an instance's place: `Place` in shaders/props.wgsl, at the uniform's own steps.
const VERTEX: usize = 28;
const PLACE: u64 = 256;

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct Place {
    now: Mat4,
    before: Mat4,
    /// Of the ribbon, now and in the last frame: the wind, how far its waves have run, and the time.
    air: Vec4,
    air_before: Vec4,
}

/// A cow: which of the groups it is, where it stands, and the turn of its slow moves.
struct Cow {
    group: usize,
    place: DMat4,
    turn: f32,
    far: f32,
    seen: bool,
}

struct Group {
    /// 0: where it was made; 1 to 3: the pilot, his head, the ribbon; none: a cow, drawn once for each.
    place: Option<u32>,
    first: u32,
    /// Indices of things as large as each of `SIZES`, the first ones of the group's; the first number is of them all.
    counts: [u32; 9],
    low: Vec3,
    high: Vec3,
    seen: bool,
    /// Distance to the camera [m].
    far: f32,
    /// Whether it is the finer one of two.
    fine: bool,
    /// In which shadow cascades some of it falls.
    shades: [bool; 4],
}

/// Sizes of things by which a group's triangles are sorted (sim/world/shapes.py) [m], the first for all that are smaller still.
const SIZES: [f32; 9] = [0.0, 0.05, 0.1, 0.2, 0.4, 0.8, 1.6, 3.2, 6.4];

impl Group {
    /// What is at least of a size [m].
    fn draw(&self, pass: &mut wgpu::RenderPass, size: f32) {
        let k = SIZES.iter().rposition(|s| *s <= size).unwrap_or(0);
        if self.counts[k] > 0 {
            pass.draw_indexed(self.first..self.first + self.counts[k], 0, 0..1);
        }
    }
}

pub struct Props {
    opaque: wgpu::RenderPipeline,
    shadow: wgpu::RenderPipeline,
    vertices: wgpu::Buffer,
    indices: wgpu::Buffer,
    places: wgpu::Buffer,
    group: wgpu::BindGroup,
    materials: wgpu::BindGroup,
    groups: Vec<Group>,
    /// The groups by their distance.
    order: Vec<usize>,
    cows: Vec<Cow>,
    heading: f64,
    gaze: f64,
    air: Vec4,
    before: Option<[DMat4; 3]>,
    /// The ground's height at the rod [m].
    rod: f64,
    /// Size at 1 m of the smallest thing that is drawn, and in each shadow cascade [m].
    pixel: f32,
    texels: [f32; 4],
}

/// Vertices and indices as they are in the file, and what is drawn of them.
type Parts<'a> = (&'a [u8], &'a [u8], Vec<Group>, Vec<Cow>);

fn read(file: &[u8]) -> Option<Parts<'_>> {
    let number = |at: usize| Some(u32::from_le_bytes(file.get(at..at + 4)?.try_into().ok()?));
    let (vertices, indices, count) = (number(0)? as usize * VERTEX, number(4)? as usize * 4, number(8)?);
    let table = 12 + vertices + indices;
    let herd = table + 48 * count as usize;
    let sizes = herd + 4 + 24 * number(herd)? as usize;
    let mut groups = (0..count as usize)
        .map(|i| {
            let row = table + 48 * i;
            let float = |k: usize| number(row + 24 + 4 * k).map(f32::from_bits);
            let name = std::str::from_utf8(file.get(row..row + 16)?).ok()?.trim_end_matches('\0');
            Some(Group {
                place: if name.starts_with("cow") { None } else { Some(["", "pilot", "head", "ribbon"].iter().position(|n| *n == name.trim_end_matches(" far")).unwrap_or(0) as u32) },
                first: number(row + 16)?,
                counts: [number(row + 20)?; 9],
                low: Vec3::new(float(0)?, float(1)?, float(2)?),
                high: Vec3::new(float(3)?, float(4)?, float(5)?),
                seen: false,
                far: 0.0,
                fine: !name.ends_with(" far"),
                shades: [false; 4],
            })
        })
        .collect::<Option<Vec<_>>>()?;
    for (i, g) in groups.iter_mut().enumerate() {
        for k in 0..8 {
            g.counts[k + 1] = 3 * number(sizes + 32 * i + 4 * k)?;
        }
    }
    let first = groups.iter().position(|g| g.place.is_none());
    let cows = (0..number(herd)? as usize)
        .map(|i| {
            let [pose, x, y, z, heading, tilt] = [0, 1, 2, 3, 4, 5].map(|k| number(herd + 4 + 24 * i + 4 * k).map(|v| f32::from_bits(v) as f64));
            let place = DMat4::from_translation(DVec3::new(x?, y?, z?)) * DMat4::from_rotation_z(-heading?) * DMat4::from_rotation_x(tilt?);
            Some(Cow { group: first? + pose? as usize, place, turn: i as f32 * 1.7, far: 0.0, seen: false })
        })
        .collect::<Option<Vec<_>>>()?;
    Some((file.get(12..12 + vertices)?, file.get(12 + vertices..table)?, groups, cows))
}

impl Props {
    pub fn new(gpu: &Gpu, layouts: &Layouts, materials: &Materials, assets: &mut Assets) -> Self {
        let file = assets.take("world-props.bin").unwrap_or_default();
        let (vertices, indices, groups, cows) = read(&file).unwrap_or((&[0; VERTEX], &[0; 4], vec![], vec![]));
        let place = gpu.layout("place", wgpu::ShaderStages::VERTEX_FRAGMENT, &[bind::UNIFORM_AT]);
        let places = gpu.empty_buffer("places", (4 + cows.len() as u64) * PLACE, wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST);
        let size = std::num::NonZeroU64::new(size_of::<Place>() as u64);
        let group = gpu.group("place", &place, &[wgpu::BindingResource::Buffer(wgpu::BufferBinding { buffer: &places, offset: 0, size })]);
        let attributes = wgpu::vertex_attr_array![0 => Float32x3, 1 => Snorm8x4, 2 => Float32x2, 3 => Unorm8x4, 4 => Uint8x4];
        let mut attributes = attributes.to_vec();
        (attributes[2].offset, attributes[3].offset, attributes[4].offset) = (16, 24, 12);
        let buffer = Some(wgpu::VertexBufferLayout { array_stride: VERTEX as u64, step_mode: wgpu::VertexStepMode::Vertex, attributes: &attributes });
        let draw = |label, source, layouts: &[&wgpu::BindGroupLayout], fs, into| {
            gpu.draw(Draw { label, source, layouts, fs, buffers: std::slice::from_ref(&buffer), into, ..Default::default() })
        };
        Self {
            opaque: draw("props", OPAQUE, &[&layouts.land, &place, &materials.layout], Some("fs"), Into::Opaque),
            shadow: draw("props' shadow", SHADOW, &[&layouts.plain, &layouts.cascade, &place], None, Into::Shadow),
            vertices: gpu.buffer("props", vertices, wgpu::BufferUsages::VERTEX),
            indices: gpu.buffer("props' indices", indices, wgpu::BufferUsages::INDEX),
            places,
            group,
            materials: materials.group.clone(),
            order: (0..groups.len()).collect(),
            groups,
            cows,
            heading: 1.0,
            gaze: 0.0,
            air: Vec4::ZERO,
            before: None,
            pixel: 0.0,
            texels: [0.0; 4],
            rod: assets.ground.as_deref().map_or(0.0, |g| flight::Ground::height(g, ROD.x, ROD.y)),
        }
    }
}

/// The planes to the left, right, bottom and top of what a matrix shows.
pub(crate) fn sides_of(m: &Mat4) -> [Vec4; 4] {
    let rows = m.transpose();
    [rows.w_axis + rows.x_axis, rows.w_axis - rows.x_axis, rows.w_axis + rows.y_axis, rows.w_axis - rows.y_axis]
}

/// Whether some of a box may be between such planes.
pub(crate) fn within(sides: &[Vec4; 4], eye: Vec3, low: Vec3, high: Vec3) -> bool {
    !sides.iter().any(|p| p.dot((Vec3::select(p.xyz().cmpgt(Vec3::ZERO), high, low) - eye).extend(1.0)) < 0.0)
}

/// Goes toward an angle by at most a step [rad], the short way.
fn turn_to(from: f64, to: f64, most: f64) -> f64 {
    from + ((to - from + std::f64::consts::PI).rem_euclid(std::f64::consts::TAU) - std::f64::consts::PI).clamp(-most, most)
}

impl Layer for Props {
    fn name(&self) -> &'static str {
        "props"
    }
    fn prepare(&mut self, frame: &mut Frame) {
        let scene = frame.scene;
        let (feet, throws) = scene.pilot;
        let toward = scene.airplane.position - feet - DVec3::Z * NECK;
        let (azimuth, up) = (toward.x.atan2(toward.y), toward.z.atan2(toward.x.hypot(toward.y)));
        let faces = if toward.length() < 1.5 { throws } else { azimuth }; // In his hand it is beside him
        let pace = if scene.camera.cut { f64::MAX } else { scene.dt };
        // His eyes and head lead; the feet follow once the neck has turned far
        let apart = turn_to(0.0, faces - self.heading, f64::MAX);
        if apart.abs() > 0.5 || pace == f64::MAX {
            self.heading = turn_to(self.heading, faces, 1.2 * pace);
        }
        self.gaze = turn_to(self.gaze, turn_to(0.0, azimuth - self.heading, 1.1), (3.0 * pace).min(9.0));
        let body = DMat4::from_translation(feet) * DMat4::from_rotation_z(-self.heading);
        let head = body * DMat4::from_translation(DVec3::Z * NECK) * DMat4::from_rotation_z(-self.gaze) * DMat4::from_rotation_x((0.75 * up).clamp(-0.5, 0.75));
        let rod = DMat4::from_translation(ROD + DVec3::Z * self.rod);
        let now = [body, head, rod];
        let eye = scene.camera.position;
        let before = self.before.replace(now).filter(|_| !scene.camera.cut).unwrap_or(now);
        // The wind at the ribbon, from the map if it reaches there
        let at = (ROD.xy() - glam::DVec2::from_array(scene.wind_corner)) / (crate::scene::WIND_SIDE / crate::scene::WIND_MAP as f64);
        let side = crate::scene::WIND_MAP as f64 - 1.0;
        let wind = if at.x >= 0.0 && at.y >= 0.0 && at.x <= side && at.y <= side {
            let i = at.y as usize * crate::scene::WIND_MAP as usize + at.x as usize;
            scene.wind_map.get(i).map_or(scene.wind.xy() * 0.7, |w| glam::DVec2::new(w[0] as f64, w[1] as f64))
        } else {
            scene.wind.xy() * 0.7
        };
        // The ribbon follows the wind with the slowness of the air that it carries along: some 0.2 s, judged
        let slow = if scene.camera.cut { 1.0 } else { 1.0 - (-scene.dt / 0.2).exp() } as f32;
        let felt = self.air.xy().lerp(wind.as_vec2(), slow);
        let air_before = self.air;
        self.air = felt.extend(self.air.z + felt.length() * scene.dt as f32).extend(self.air.w + scene.dt as f32);
        if self.air.w > 1000.0 {
            (self.air.z, self.air.w) = (0.0, 0.0);
        }
        let rel = |m: DMat4| (DMat4::from_translation(-eye) * m).as_mat4();
        let still = rel(DMat4::IDENTITY);
        let mut all = vec![Place { now: still, before: still, air: self.air, air_before }];
        all.extend((0..3).map(|i| Place { now: rel(now[i]), before: rel(before[i]), air: self.air, air_before }));
        all.extend(self.cows.iter().map(|c| {
            let [air, air_before] = [self.air, air_before].map(|a| Vec4::new(c.turn, 0.0, 0.0, a.w));
            Place { now: rel(c.place), before: rel(c.place), air, air_before }
        }));
        let mut bytes = vec![0u8; all.len() * PLACE as usize];
        for (slot, place) in bytes.as_chunks_mut::<{ PLACE as usize }>().0.iter_mut().zip(&all) {
            slot[..size_of::<Place>()].copy_from_slice(bytemuck::bytes_of(place));
        }
        frame.gpu.queue.write_buffer(&self.places, 0, &bytes);

        let sides = sides_of(&frame.globals.view_proj_plain);
        let eye = eye.as_vec3();
        // In the picture, and how far
        let look = |low: Vec3, high: Vec3| (within(&sides, eye, low, high), (low - eye).max(eye - high).max(Vec3::ZERO).length());
        let cascades = frame.globals.cascades.map(|m| sides_of(&m));
        // What is thinner than about a pixel of the picture is left out, or than a texel of the shadow map; at the highest level, half a one
        let part = if frame.quality.level == Level::Ultra { 0.5 } else { 1.0 };
        self.pixel = part * 2.0 * frame.globals.lens.x / frame.globals.size.y;
        self.texels = (frame.globals.cascade_texel * part).to_array();
        let two = self.groups.iter().any(|g| !g.fine);
        for g in &mut self.groups {
            let own = g.place.unwrap_or(0) as usize;
            if own > 0 {
                let middle = [feet, feet, ROD][own - 1].as_vec3();
                (g.low, g.high) = (middle - Vec3::splat(2.5), middle + Vec3::splat(2.5));
            }
            (g.seen, g.far) = look(g.low, g.high);
            g.shades = cascades.map(|c| within(&c, eye, g.low, g.high));
            // From inside his head he is not to be seen
            if own == 2 {
                let fine = g.far < FINE || !two;
                (g.seen, g.shades) = if fine == g.fine { (g.seen, g.shades) } else { (false, [false; 4]) };
            }
            g.seen &= own != 1 && own != 2 || (eye - (feet + DVec3::Z * 1.7).as_vec3()).length() > 0.45;
        }
        // The near ones first, as they hide the others
        self.order.sort_by(|a, b| self.groups[*a].far.total_cmp(&self.groups[*b].far));
        for c in &mut self.cows {
            let middle = c.place.w_axis.truncate().as_vec3();
            (c.seen, c.far) = look(middle - Vec3::splat(1.8), middle + Vec3::splat(1.8));
        }
    }
    fn shadow(&self, pass: &mut wgpu::RenderPass, cascade: usize) {
        pass.set_pipeline(&self.shadow);
        pass.set_vertex_buffer(0, self.vertices.slice(..));
        pass.set_index_buffer(self.indices.slice(..), wgpu::IndexFormat::Uint32);
        let reach = crate::renderer::CASCADES[cascade] as f32 * 1.3 + 40.0;
        for g in self.groups.iter().filter(|g| g.far < reach && g.shades[cascade] && !(cascade == 3 && g.place.is_none_or(|p| p > 0))) {
            let Some(place) = g.place else { continue };
            pass.set_bind_group(2, &self.group, &[place * PLACE as u32]);
            g.draw(pass, self.texels[cascade]);
        }
        for (i, c) in self.cows.iter().enumerate().filter(|(_, c)| c.far < reach.min(600.0)) {
            let g = &self.groups[c.group.min(self.groups.len() - 1)];
            pass.set_bind_group(2, &self.group, &[(4 + i as u32) * PLACE as u32]);
            g.draw(pass, self.texels[cascade]);
        }
    }
    fn opaque(&self, pass: &mut wgpu::RenderPass) {
        pass.set_pipeline(&self.opaque);
        pass.set_bind_group(2, &self.materials, &[]);
        pass.set_vertex_buffer(0, self.vertices.slice(..));
        pass.set_index_buffer(self.indices.slice(..), wgpu::IndexFormat::Uint32);
        for g in self.order.iter().map(|i| &self.groups[*i]).filter(|g| g.seen) {
            let Some(place) = g.place else { continue };
            pass.set_bind_group(1, &self.group, &[place * PLACE as u32]);
            g.draw(pass, self.pixel * g.far);
        }
        for (i, c) in self.cows.iter().enumerate().filter(|(_, c)| c.seen) {
            let g = &self.groups[c.group.min(self.groups.len() - 1)];
            pass.set_bind_group(1, &self.group, &[(4 + i as u32) * PLACE as u32]);
            g.draw(pass, self.pixel * c.far);
        }
    }
}
