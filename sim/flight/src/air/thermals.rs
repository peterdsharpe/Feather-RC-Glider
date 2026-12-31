//! Thermals: columns of rising air that start where the sun heats the ground most, grow, drift, and die, each with the air it draws in along the
//! ground and the air that sinks round it. Their size, strength and number are Allen's (AIAA 2006-1510, from Lenschow and Stephens 1980).
//!
//! The flow of each comes from a stream function, so that it conserves mass exactly: what rises in the core has come in below, and comes down
//! again within the thermal's own ground.

use std::cell::RefCell;
use std::f64::consts::TAU;

use glam::{DVec2, DVec3, dvec2};

use super::day::{Day, cube_root};
use super::terrain::Terrain;
use super::turbulence::{chance, hash};

/// A thermal as a picture needs it.
#[derive(Clone, Copy, Debug)]
pub struct Thermal {
    /// Of its core at the ground, world axes [m]; the radius of what rises at half of the mixed layer's depth [m]; how strong it is of a mean one,
    /// by its place, its luck and its age [0 to about 1.5]; how far it leans downwind [m per m of height]; how high it reaches now [m over the ground].
    pub x: f64,
    pub y: f64,
    pub radius: f64,
    pub strength: f64,
    pub lean: [f64; 2],
    pub top: f64,
    /// A number of its own for its life [0 to 1): by it the picture chooses which carry a cloud.
    pub chance: f64,
}

/// Up to so many plumes at the ground merge to one thermal.
const ROOTS: usize = 3;
/// The share of the rising air that comes down close round the core; the rest sinks slowly over all of the thermal's ground.
const RING: f64 = 0.2;
/// Thermals are listed for so long [s] before the list is made anew.
const LISTED: f64 = 2.0;
/// Side of the squares by which they are found [m].
const BIN: f64 = 100.0;

#[derive(Clone, Copy, Debug)]
struct Plume {
    source: DVec2,
    born: f64,
    fed: f64,
    strength: f64,
    roots: usize,
    offsets: [DVec2; ROOTS],
    swirl: f64,
}

struct List {
    /// The time it was made for, of whole steps of `LISTED`.
    step: i64,
    plumes: Vec<Plume>,
    /// Square by square, which of them reach it: `members[starts[i]..starts[i + 1]]`.
    starts: Vec<u32>,
    members: Vec<u32>,
}

pub struct Thermals {
    seed: u64,
    /// Convective velocity [m/s] as the pilot scales it, the mixed layer's depth [m], and the time air takes to rise through it [s].
    pub w_star: f64,
    depth: f64,
    turnover: f64,
    /// Side of the ground that is each thermal's own [m], and half of the square in which there are thermals.
    spacing: f64,
    half: f64,
    /// By how much a mean source is hotter than the mean ground: the strengths are divided by it, so that they are 1 on average.
    luck: f64,
    drift: DVec2,
    lean: DVec2,
    /// Radius of each thermal's own ground, and how far from its middle a root can stand and still reach [m]; and to which height it leans [m].
    cell: f64,
    reach: f64,
    lean_top: f64,
    /// The rising air's profile over the radius.
    profile: Profile,
    list: RefCell<List>,
}

/// Allen's updraft over the radius, as a table: the share of the rising air within, and the updraft over the mean one.
struct Profile {
    inside: Vec<f64>,
    updraft: Vec<f64>,
}

const PROFILE_STEP: f64 = 1.0 / 128.0;

impl Profile {
    fn new(depth: f64) -> Self {
        // His shape constants for r1/r2 of 0.14 and 0.25, between which the thermals of a model's heights lie (at a tenth of the layer's depth)
        let r2 = 0.102 * 0.1f64.cbrt() * depth;
        let f = ((0.0011 * r2 + 0.14 - 0.14) / 0.11).clamp(0.0, 1.0);
        let k: [f64; 4] = std::array::from_fn(|i| {
            let (a, b) = ([1.5352, 2.5826, -0.0113, -0.1950][i], [1.5265, 3.6054, -0.0176, -0.1265][i]);
            a + f * (b - a)
        });
        let shape = |x: f64| (1.0 / (1.0 + (k[0] * x + k[2]).abs().powf(k[1])) + k[3] * x).max(0.0);
        let n = (1.6 / PROFILE_STEP) as usize;
        let mut inside = vec![0.0; n];
        for i in 1..n {
            let x = (i as f64 - 0.5) * PROFILE_STEP;
            inside[i] = inside[i - 1] + shape(x) * x * PROFILE_STEP;
        }
        let whole = inside[n - 1];
        Self { inside: inside.iter().map(|v| v / whole).collect(), updraft: (0..n).map(|i| shape(i as f64 * PROFILE_STEP) / (2.0 * whole)).collect() }
    }

    #[inline]
    fn at(&self, x: f64) -> (f64, f64) {
        let u = x / PROFILE_STEP;
        let i = u as usize;
        if i + 1 >= self.inside.len() {
            return (1.0, 0.0);
        }
        let f = u - i as f64;
        (self.inside[i] + f * (self.inside[i + 1] - self.inside[i]), self.updraft[i] + f * (self.updraft[i + 1] - self.updraft[i]))
    }
}

fn smooth(x: f64) -> f64 {
    let x = x.clamp(0.0, 1.0);
    x * x * (3.0 - 2.0 * x)
}

impl Thermals {
    pub fn new(seed: u64, scale: f64, day: &Day, terrain: &Terrain) -> Self {
        let (w_star, depth) = (day.w_star * scale, day.mixed_depth);
        // Lenschow and Stephens count 1.2 thermals along a way of one depth; so one has depth x radius / 0.6 of ground (Allen's equation 16), the radius
        // taken at three tenths of the depth; and each place rests for some of the time
        let radius = 0.102 * 0.3f64.cbrt() * (1.0 - 0.25 * 0.3) * depth;
        let spacing = (depth * radius / 0.6 * DUTY).sqrt().max(60.0);
        // They move with the air of the lower mixed layer, but the source holds them back; and what rises slowly at the ground lags behind
        let wind = terrain.mean_wind(0.0, 0.0, (0.1 * depth).clamp(10.0, 130.0), day);
        let wind = dvec2(wind.x, wind.y);
        let mut thermals = Self {
            seed: hash(seed),
            w_star,
            depth,
            turnover: depth / w_star.max(0.02),
            spacing,
            half: (20.0 * spacing).min(3000.0),
            luck: 1.0,
            drift: 0.6 * wind,
            lean: (0.4 * wind / w_star.max(0.1)).clamp_length_max(1.0),
            cell: 0.62 * spacing / DUTY.sqrt(),
            reach: 0.0,
            lean_top: 0.5 * depth,
            profile: Profile::new(depth),
            list: RefCell::new(List { step: i64::MIN, plumes: vec![], starts: vec![0; 2], members: vec![] }),
        };
        thermals.cell = thermals.cell.max(2.4 * thermals.radius(0.5 * depth));
        thermals.reach = thermals.cell + 1.4 * thermals.radius(ROOT_TOP * depth);
        if thermals.blow() {
            let n = (thermals.half / spacing) as i64;
            let sum: f64 = (0..400).map(|k| thermals.plume((k % 20 - 10) * n / 10, (k / 20 - 10) * n / 10, k, terrain).strength).sum();
            thermals.luck = (sum / 400.0).max(0.05);
        }
        thermals
    }

    fn blow(&self) -> bool {
        self.w_star > 0.05
    }

    /// About when the `life`th thermal of a place's own ground begins: they follow one another every PERIOD turnovers.
    fn due(&self, i: i64, j: i64, life: i64) -> f64 {
        self.turnover * PERIOD * (life as f64 + chance(self.seed, hash((i * 7919 + j) as u64)))
    }

    /// The `life`th thermal of a place's own ground: where it is hottest of six spots tried, and the stronger the hotter.
    fn plume(&self, i: i64, j: i64, life: i64, terrain: &Terrain) -> Plume {
        let seed = self.seed ^ hash((i as u64) << 40 ^ (j as u64 & 0xfffff) << 20 ^ (life as u64 & 0xfffff));
        let spot = |k: u64| (dvec2(i as f64, j as f64) + dvec2(chance(seed, 2 * k), chance(seed, 2 * k + 1))) * self.spacing;
        let (heat, source) = (0..6).map(|k| (terrain.heating(spot(k).x, spot(k).y), spot(k))).max_by(|a, b| a.0.total_cmp(&b.0)).unwrap_or_default();
        let roots = 1 + (chance(seed, 20) * ROOTS as f64) as usize;
        let reach = self.radius(ROOT_TOP * self.depth) * 1.1;
        let turn = chance(seed, 21) * TAU;
        Plume {
            source,
            born: self.due(i, j, life) + self.turnover * 0.4 * (chance(seed, 22) - 0.5),
            fed: self.turnover * (0.5 + 0.8 * chance(seed, 23)),
            strength: (0.6 + 0.8 * chance(seed, 24)) * (heat / 150.0).max(0.0).sqrt() / self.luck,
            roots,
            offsets: std::array::from_fn(|k| if roots == 1 { DVec2::ZERO } else { DVec2::from_angle(turn + k as f64 * TAU / roots as f64) * reach * (0.6 + 0.6 * chance(seed, 30 + k as u64)) }),
            swirl: 1.2 * (chance(seed, 25) - 0.5),
        }
    }

    /// Radius of what rises at a height, and the mean updraft in it (Allen's equations 11 and 12), without his least radius of 10 m.
    #[inline]
    fn radius(&self, h: f64) -> f64 {
        let x = (h / self.depth).clamp(1e-6, 1.0);
        0.102 * cube_root(x) * (1.0 - 0.25 * x) * self.depth
    }
    #[inline]
    fn mean_updraft(&self, h: f64) -> f64 {
        let x = (h / self.depth).max(1e-9);
        self.w_star * cube_root(x) * (1.0 - 1.1 * x).max(0.0)
    }

    /// How high air has come some time after it left the ground [m]: it rises faster the higher it is, as the updraft does.
    #[inline]
    fn reached(&self, age: f64) -> f64 {
        let x = 1.2 * age.max(0.0) / self.turnover;
        self.depth * x * x.sqrt()
    }

    /// How much of a plume there is at a height: the first air rises through it, and when the source is spent the last air follows.
    #[inline]
    fn there(&self, plume: &Plume, h: f64, t: f64) -> f64 {
        let (front, end) = (self.reached(t - plume.born), self.reached(t - plume.born - plume.fed));
        let before = if front > 0.0 { 1.0 - smooth((h / front - 0.6) / 0.6) } else { 0.0 };
        let after = if end > 0.0 { smooth((h / end - 0.6) / 0.6) } else { 1.0 };
        before * after
    }

    /// Makes the list for the time `t`, if it is not that already.
    pub fn list(&self, t: f64, terrain: &Terrain) {
        let step = (t / LISTED).floor() as i64;
        let mut list = self.list.borrow_mut();
        if list.step == step {
            return;
        }
        list.step = step;
        list.plumes.clear();
        let bins = (2.0 * REGION / BIN) as usize;
        if self.blow() {
            let n = (self.half / self.spacing) as i64;
            for j in -n..n {
                for i in -n..n {
                    let life = ((t - self.due(i, j, 0)) / (PERIOD * self.turnover)).floor() as i64;
                    for life in life - 1..=life + 1 {
                        // They begin up to 0.2 turnovers off that, and are gone 2.3 later at the most
                        let since = (t - self.due(i, j, life)) / self.turnover;
                        if !(-0.2 - LISTED / self.turnover..2.5).contains(&since) {
                            continue;
                        }
                        let plume = self.plume(i, j, life, terrain);
                        let age = t - plume.born;
                        if age > -LISTED && age < plume.fed + self.turnover && plume.strength > 0.03 {
                            list.plumes.push(plume);
                        }
                    }
                }
            }
        }
        let mut pairs: Vec<(u32, u32)> = vec![];
        for (k, plume) in list.plumes.iter().enumerate() {
            let near = self.center(plume, 0.0, t);
            let far = near + self.lean * self.lean_top;
            let reach = self.reach + self.drift.length() * LISTED;
            let square = |v: f64| (((v + REGION) / BIN).floor().max(0.0) as usize).min(bins - 1);
            for y in square(near.y.min(far.y) - reach)..=square(near.y.max(far.y) + reach) {
                for x in square(near.x.min(far.x) - reach)..=square(near.x.max(far.x) + reach) {
                    pairs.push(((y * bins + x) as u32, k as u32));
                }
            }
        }
        let mut starts = vec![0u32; bins * bins + 1];
        pairs.iter().for_each(|p| starts[p.0 as usize + 1] += 1);
        (0..bins * bins).for_each(|i| starts[i + 1] += starts[i]);
        let mut next = starts.clone();
        let mut members = vec![0; pairs.len()];
        for (bin, k) in pairs {
            members[next[bin as usize] as usize] = k;
            next[bin as usize] += 1;
        }
        (list.starts, list.members) = (starts, members);
    }

    #[inline]
    fn center(&self, plume: &Plume, h: f64, t: f64) -> DVec2 {
        plume.source + self.drift * (t - plume.born).max(0.0) + self.lean * h.min(self.lean_top)
    }

    /// The velocity that all thermals give the air at a place, `h` over the ground [m/s]. `list` was called for the time.
    pub fn velocity(&self, x: f64, y: f64, h: f64, t: f64, still: fn(f64) -> f64) -> DVec3 {
        let list = self.list.borrow();
        let bins = (2.0 * REGION / BIN) as usize;
        let (i, j) = ((x + REGION) / BIN, (y + REGION) / BIN);
        if list.plumes.is_empty() || i < 0.0 || j < 0.0 || i >= bins as f64 || j >= bins as f64 || h >= self.depth {
            return DVec3::ZERO;
        }
        let bin = j as usize * bins + i as usize;
        let members = &list.members[list.starts[bin] as usize..list.starts[bin + 1] as usize];
        if members.is_empty() {
            return DVec3::ZERO;
        }
        let h = h.max(0.02);
        let above = h * 1.001 + 0.001;
        let cell = self.cell;
        // What rises through a height [m^3/s over pi], here and a little above: the grass holds back the air that streams in below 10 m, `still`
        let (radius, radius_above) = (self.radius(h), self.radius(above));
        let flow = [(h, radius), (above, radius_above)].map(|(h, radius)| radius * radius * self.mean_updraft(h) * still(h));
        let merged = [h, above].map(|h| smooth(h / (ROOT_TOP * self.depth)));
        let low = (-h / (0.05 * self.depth)).exp();
        let mut sum = DVec3::ZERO;
        for k in members {
            let plume = &list.plumes[*k as usize];
            let middle = self.center(plume, h, t);
            let away = dvec2(x, y) - middle;
            if away.length_squared() > self.reach.powi(2) {
                continue;
            }
            let strength = plume.strength / plume.roots as f64;
            let flow = [flow[0] * strength * self.there(plume, h, t), flow[1] * strength * self.there(plume, above, t)];
            if flow[0] <= 0.0 && flow[1] <= 0.0 {
                continue;
            }
            let share = 1.0 / plume.roots as f64;
            for offset in &plume.offsets[..plume.roots] {
                let from = away - *offset * (1.0 - merged[0]);
                let r2 = from.length_squared();
                if r2 >= cell * cell {
                    continue;
                }
                let r = r2.sqrt().max(1e-3);
                let grown = |radius: f64, merged: f64| radius * (share + (1.0 - share) * merged).sqrt();
                let (size, size_above) = (grown(radius, merged[0]), grown(radius_above, merged[1]));
                let eta = r / size;
                let (inside, updraft) = self.profile.at(eta);
                // The ring: from 1 to 2.2 radii
                let s = ((eta - 1.0) / 1.2).clamp(0.0, 1.0);
                let (back, back_slope) = (s * s * (3.0 - 2.0 * s), 6.0 * s * (1.0 - s) / 1.2);
                // Over its own ground: twice the mean sink at the core, none at the edge
                let rest = 1.0 - r2 / (cell * cell);
                // Of the rising air, how much is left within r; and that per radius
                let left = inside - RING * back - (1.0 - RING) * (1.0 - rest * rest);
                let slope = 2.0 * updraft * eta - RING * back_slope;
                let up = flow[0] * (updraft / (size * size) - 0.5 * RING * back_slope / (eta * size * size) - 2.0 * (1.0 - RING) * rest / (cell * cell));
                let growth = (flow[1] - flow[0]) / (above - h);
                let widening = (size_above - size) / (size * (above - h));
                let out = -0.5 / r * (growth * left - flow[0] * widening * eta * slope);
                // A swirl round the core, near the ground
                let around = if low < 0.01 || eta > 4.0 { 0.0 } else { plume.swirl * 0.5 * self.w_star * eta * (0.5 - 0.5 * eta * eta).exp() * low * (flow[0] / (size * size * self.w_star)).min(1.0) };
                let axis = self.lean * (h < self.lean_top) as u8 as f64 - *offset * ((merged[1] - merged[0]) / (above - h));
                let flat = from / r * out + from.perp() / r * around + axis * up;
                sum += DVec3::new(flat.x, flat.y, up);
            }
        }
        sum
    }

    /// Those that are there now.
    pub fn now(&self, t: f64) -> Vec<Thermal> {
        let list = self.list.borrow();
        list.plumes
            .iter()
            .filter(|p| t > p.born)
            .map(|p| {
                let at = self.center(p, 0.0, t);
                let age = t - p.born;
                let life = smooth(4.0 * age / self.turnover) * (1.0 - smooth((age - p.fed) / self.turnover));
                Thermal { x: at.x, y: at.y, radius: self.radius(0.5 * self.depth), strength: p.strength * life, lean: self.lean.to_array(), top: self.reached(age).min(self.depth), chance: ((p.source.x + p.born) * 0.618034).rem_euclid(1.0) }
            })
            .collect()
    }
}

/// A place's thermals follow one another every so many turnovers; the share of that in which there is one (at a height that it passes in full: it is fed
/// for 0.9 turnovers on average).
const PERIOD: f64 = 1.5;
const DUTY: f64 = 0.9 / PERIOD;
/// The roots have merged at this share of the depth.
const ROOT_TOP: f64 = 0.12;
/// Half of the square that the list covers [m].
const REGION: f64 = 3500.0;

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{FlatGround, Weather};

    fn at(hour: f64, wind: f64) -> (Thermals, Terrain, Day) {
        let weather = Weather { hour, wind_speed: wind, cloud_cover: 0.0, ..Weather::default() };
        let day = Day::new(&weather, 1349.0);
        let mut terrain = Terrain::new(&FlatGround, None);
        terrain.change(&weather, &day);
        (Thermals::new(3, 1.0, &day, &terrain), terrain, day)
    }

    /// Of whole fields at many times: what rises comes down again, and the mean updraft in the thermals and their share of the area are Allen's.
    #[test]
    fn on_average_they_are_allens() {
        let (thermals, terrain, day) = at(11.0, 0.5);
        for h in [10.0, 50.0, 150.0] {
            let (mut mean, mut rising, mut area, mut n) = (0.0, 0.0, 0.0, 0.0);
            for step in 0..12 {
                let t = 5000.0 + step as f64 * 517.0;
                thermals.list(t, &terrain);
                for i in 0..120 * 120 {
                    let w = thermals.velocity((i % 120 - 60) as f64 * 25.0 + 3.0, (i / 120 - 60) as f64 * 25.0 + 7.0, h, t, |_| 1.0).z;
                    (mean, n) = (mean + w, n + 1.0);
                    if w > 0.1 * day.w_star * (h / day.mixed_depth).cbrt() {
                        (rising, area) = (rising + w, area + 1.0);
                    }
                }
            }
            let allen = thermals.mean_updraft(h);
            let share = std::f64::consts::PI * thermals.radius(h).powi(2) * 0.6 / (day.mixed_depth * thermals.radius(0.3 * day.mixed_depth));
            println!("{h:4} m: mean {:+.3} m/s, updraft {:.2} (Allen {allen:.2}), area {:.3} (Allen {share:.3})", mean / n, rising / area, area / n);
            assert!((mean / n).abs() < 0.03 * allen);
            assert!((rising / n / (allen * share) - 1.0).abs() < 0.25, "{} of {}", rising / n, allen * share);
        }
    }

    #[test]
    fn mass_is_conserved_at_every_place() {
        let (thermals, terrain, _) = at(12.0, 1.5);
        let (t, e) = (4000.0, 0.05);
        thermals.list(t, &terrain);
        let v = |x: f64, y: f64, z: f64| thermals.velocity(x, y, z, t, |_| 1.0);
        let (mut worst, mut fastest, mut at) = (0.0f64, 0.0f64, [0.0; 3]);
        for i in 0..4000 {
            let (x, y, z) = (chance(i, 1) * 1200.0 - 600.0, chance(i, 2) * 1200.0 - 600.0, 5.0 + 200.0 * chance(i, 3));
            let d = [(v(x + e, y, z) - v(x - e, y, z)).x, (v(x, y + e, z) - v(x, y - e, z)).y, (v(x, y, z + e) - v(x, y, z - e)).z].map(|d| d / (2.0 * e));
            if (d[0] + d[1] + d[2]).abs() > worst {
                (worst, at) = ((d[0] + d[1] + d[2]).abs(), [x, y, z]);
            }
            fastest = fastest.max(d[2].abs());
        }
        println!("at {at:?}: divergence at most {worst:.4} 1/s where w changes by {fastest:.4} 1/s");
        assert!(worst < 0.06 * fastest, "{worst} {fastest}");
    }
}
