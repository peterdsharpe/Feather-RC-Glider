//! The ground under the airplane, as the flight feels it: swisstopo's heights of the valley, what covers them, and what stands on them.

use glam::{dvec3, DVec3};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Surface {
    Grass,
    LongGrass,
    Gravel,
    Asphalt,
    Water,
    Forest,
    Rock,
    Roof,
}

pub trait Ground {
    /// Height [m] and upward unit normal at a place, world axes.
    fn height(&self, x: f64, y: f64) -> f64;
    fn normal(&self, x: f64, y: f64) -> DVec3 {
        let e = 0.5;
        dvec3(self.height(x - e, y) - self.height(x + e, y), self.height(x, y - e) - self.height(x, y + e), 2.0 * e).normalize()
    }
    fn surface(&self, x: f64, y: f64) -> Surface;
    /// What stands on it here [m above the ground]: a tree's crown or a roof that an airplane can hit; else 0.
    fn obstacle(&self, _x: f64, _y: f64) -> f64 {
        0.0
    }
}

impl<T: Ground + ?Sized> Ground for std::rc::Rc<T> {
    fn height(&self, x: f64, y: f64) -> f64 {
        self.as_ref().height(x, y)
    }
    fn surface(&self, x: f64, y: f64) -> Surface {
        self.as_ref().surface(x, y)
    }
    fn obstacle(&self, x: f64, y: f64) -> f64 {
        self.as_ref().obstacle(x, y)
    }
}

pub struct FlatGround;

impl Ground for FlatGround {
    fn height(&self, _x: f64, _y: f64) -> f64 {
        0.0
    }
    fn surface(&self, _x: f64, _y: f64) -> Surface {
        Surface::Grass
    }
}

/// Heights of a square about the origin: `cells` by `cells` of them, row by row from the south-west, each at the middle of its cell.
/// `sim/world/heights.py` writes them, the finest square first, each within the next.
pub struct Heights {
    pub cells: usize,
    /// Half a side of the square [m].
    pub half: f64,
    pub values: Vec<f32>,
}

pub const LAYERS: usize = 4;
/// Over this last share of its half side, a layer goes over into the next (as `height_of` in shaders/ground.wgsl).
pub const SEAM: f64 = 0.1;

impl Heights {
    /// A file `world-heights-<layer>.bin`; its head says how it is packed.
    pub fn read(file: &[u8]) -> Option<Self> {
        let number = |i: usize| file.get(i * 4..i * 4 + 4).and_then(|b| b.try_into().ok());
        let cells = u32::from_le_bytes(number(0)?) as usize;
        let [half, step, offset] = [1, 2, 3].map(|i| number(i).map(f32::from_le_bytes));
        let (half, step, offset) = (half?, step?, offset?);
        let packed = file.get(16..)?;
        if cells < 2 || packed.len() != 2 * cells * cells {
            return None;
        }
        let (low, high) = packed.split_at(cells * cells);
        let mut values = vec![0f32; cells * cells];
        let mut before = vec![0i32; cells + 1]; // The row to the south, and a 0 west of it
        for (y, row) in values.chunks_exact_mut(cells).enumerate() {
            let (mut west, mut southwest) = (0i32, 0i32);
            for (x, value) in row.iter_mut().enumerate() {
                let i = y * cells + x;
                let z = low[i] as u32 | (high[i] as u32) << 8;
                let south = before[x + 1];
                west = west + south - southwest + ((z >> 1) as i32 ^ -((z & 1) as i32));
                southwest = south;
                before[x + 1] = west;
                *value = west as f32 * step + offset;
            }
        }
        Some(Self { cells, half: half as f64, values })
    }

    /// Between the four heights around a place inside the square.
    fn at(&self, x: f64, y: f64) -> f64 {
        let scale = self.cells as f64 / (2.0 * self.half);
        let last = (self.cells - 1) as f64;
        let (u, v) = (((x + self.half) * scale - 0.5).clamp(0.0, last), ((y + self.half) * scale - 0.5).clamp(0.0, last));
        let (i, j) = ((u as usize).min(self.cells - 2), (v as usize).min(self.cells - 2));
        let (fx, fy) = (u - i as f64, v - j as f64);
        let k = j * self.cells + i;
        let h = |k: usize| self.values.get(k).copied().unwrap_or(0.0) as f64;
        (h(k) * (1.0 - fx) + h(k + 1) * fx) * (1.0 - fy) + (h(k + self.cells) * (1.0 - fx) + h(k + self.cells + 1) * fx) * fy
    }
}

/// The trees that an airplane can hit, by the square of `TREE_CELL` that they stand in (sim/world/trees.py has the file's form).
#[derive(Default)]
struct Trees {
    /// For each square, row by row, where its trees begin in `all`; and the end.
    first: Vec<u32>,
    /// East and north [m], height and crown radius [m].
    all: Vec<[f32; 4]>,
    /// A bit for each square metre, row by row: whether any crown is over it. Most places have none, and are answered by this alone.
    taken: Vec<u64>,
}

const TREE_CELL: f64 = 16.0;
const TREE_CELLS: usize = 256; // Along a side of the square about the origin: 2 km each way
const TREE_SIDE: usize = TREE_CELLS * TREE_CELL as usize; // [m]
const WIDEST_CROWN: f64 = 7.75;

impl Trees {
    fn read(file: &[u8]) -> Option<Self> {
        let side = f32::from_le_bytes(file.get(4..8)?.try_into().ok()?);
        let mut found: Vec<(usize, [f32; 4])> = file
            .get(16..)?
            .as_chunks::<8>()
            .0
            .iter()
            .filter_map(|r| {
                let place = |i: usize| u16::from_le_bytes([r[i], r[i + 1]]) as f32 / 65536.0 * side - side / 2.0;
                let (x, y) = (place(0), place(2));
                Some((Self::cell(x as f64, y as f64)?, [x, y, r[6] as f32 * 0.2, (r[7] & 31) as f32 * 0.25]))
            })
            .collect();
        found.sort_by_key(|t| t.0);
        let first = (0..=TREE_CELLS * TREE_CELLS).map(|c| found.partition_point(|t| t.0 < c) as u32).collect();
        let mut trees = Self { first, all: found.into_iter().map(|t| t.1).collect(), taken: vec![0; TREE_SIDE * TREE_SIDE / 64] };
        for t in &trees.all {
            let place = |v: f32| (v + TREE_SIDE as f32 / 2.0).clamp(0.0, TREE_SIDE as f32 - 1.0) as usize;
            for y in place(t[1] - t[3] - 1.0)..=place(t[1] + t[3]) {
                for x in place(t[0] - t[3] - 1.0)..=place(t[0] + t[3]) {
                    let bit = y * TREE_SIDE + x;
                    trees.taken[bit / 64] |= 1 << (bit % 64);
                }
            }
        }
        Some(trees)
    }
    fn cell(x: f64, y: f64) -> Option<usize> {
        let half = TREE_CELLS as f64 / 2.0;
        let (i, j) = ((x / TREE_CELL + half).floor(), (y / TREE_CELL + half).floor());
        let inside = 0.0..TREE_CELLS as f64;
        (inside.contains(&i) && inside.contains(&j)).then(|| j as usize * TREE_CELLS + i as usize)
    }
    /// Height of the crowns over a place [m]: a cone, blunt at its rim.
    fn at(&self, x: f64, y: f64) -> f64 {
        let side = TREE_SIDE as f64;
        let (i, j) = (x + side / 2.0, y + side / 2.0);
        if self.taken.is_empty() || !(0.0..side).contains(&i) || !(0.0..side).contains(&j) {
            return 0.0;
        }
        let bit = j as usize * TREE_SIDE + i as usize;
        if self.taken[bit / 64] >> (bit % 64) & 1 == 0 {
            return 0.0;
        }
        let mut top = 0.0f64;
        let mut seen = [usize::MAX; 4];
        for k in 0..4 {
            let r = WIDEST_CROWN;
            let Some(cell) = Self::cell(x + if k & 1 == 0 { -r } else { r }, y + if k & 2 == 0 { -r } else { r }) else { continue };
            if seen.contains(&cell) {
                continue;
            }
            seen[k] = cell;
            for t in &self.all[self.first[cell] as usize..self.first[cell + 1] as usize] {
                let away = (x - t[0] as f64).hypot(y - t[1] as f64) / (t[3] as f64).max(0.3);
                if away < 1.0 {
                    top = top.max(t[2] as f64 * (1.0 - 0.8 * away));
                }
            }
        }
        top
    }
}

/// The valley.
pub struct Terrain {
    layers: Vec<Heights>,
    /// Of each square metre within `COVER_HALF` of the origin, four bytes (sim/world/cover.py): what covers it, the distances to a paved road's edge and
    /// to a stream's, and the height of a roof [0.1 m]. May be empty.
    cover: Vec<u8>,
    trees: Trees,
}

const COVER_HALF: f64 = 1024.0;

impl Terrain {
    /// From the files that there are, by name; none if the finest heights are missing.
    pub fn read(file: &mut dyn FnMut(&str) -> Option<Vec<u8>>) -> Option<Self> {
        let layers: Vec<_> = (0..LAYERS).map_while(|k| Heights::read(&file(&format!("world-heights-{k}.bin"))?)).collect();
        let side = 2 * COVER_HALF as usize;
        let cover = file("world-cover.bin").filter(|c| c.len() == side * side * 4).unwrap_or_default();
        let trees = file("plants-trees.bin").and_then(|f| Trees::read(&f)).unwrap_or_default();
        (!layers.is_empty()).then_some(Self { layers, cover, trees })
    }
    pub fn cover(&self) -> &[u8] {
        &self.cover
    }
    fn cover_at(&self, x: f64, y: f64) -> Option<[u8; 4]> {
        let (i, j) = ((x + COVER_HALF).floor(), (y + COVER_HALF).floor());
        let side = 2.0 * COVER_HALF;
        if !(0.0..side).contains(&i) || !(0.0..side).contains(&j) {
            return None;
        }
        let k = 4 * (j * side + i) as usize;
        self.cover.get(k..k + 4)?.try_into().ok()
    }
    pub fn layers(&self) -> &[Heights] {
        &self.layers
    }
}

impl Ground for Terrain {
    fn height(&self, x: f64, y: f64) -> f64 {
        let far = x.abs().max(y.abs());
        let last = self.layers.len() - 1;
        let k = self.layers.iter().position(|l| far < l.half).unwrap_or(last);
        let l = &self.layers[k];
        let h = l.at(x, y);
        let over = (far / l.half - (1.0 - SEAM)) / SEAM;
        if over <= 0.0 || k == last { h } else { h + (self.layers[k + 1].at(x, y) - h) * over.min(1.0) }
    }
    fn surface(&self, x: f64, y: f64) -> Surface {
        match self.cover_at(x, y).map(|c| c[0]) {
            Some(1) => Surface::LongGrass,
            Some(2 | 3) => Surface::Gravel, // Bare earth is as hard
            Some(4 | 5) => Surface::Rock,
            Some(6) => Surface::Asphalt,
            Some(7) => Surface::Forest,
            Some(9) => Surface::Water,
            Some(10) => Surface::Roof,
            _ => Surface::Grass,
        }
    }
    fn obstacle(&self, x: f64, y: f64) -> f64 {
        self.cover_at(x, y).map_or(0.0, |c| c[3] as f64 * 0.1).max(self.trees.at(x, y))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// As heights.py packs them.
    fn packed(cells: usize, half: f32, step: f32, height: impl Fn(f64, f64) -> f64) -> Vec<u8> {
        let place = |i: usize| (i as f64 + 0.5) * 2.0 * half as f64 / cells as f64 - half as f64;
        let q = |x: isize, y: isize| if x < 0 || y < 0 { 0 } else { (height(place(x as usize), place(y as usize)) / step as f64).round() as i32 };
        let mut file = [(cells as u32).to_le_bytes(), half.to_le_bytes(), step.to_le_bytes(), 0f32.to_le_bytes()].concat();
        let z: Vec<u32> = (0..(cells * cells) as isize)
            .map(|i| {
                let (x, y) = (i % cells as isize, i / cells as isize);
                let r = q(x, y) - q(x - 1, y) - q(x, y - 1) + q(x - 1, y - 1);
                ((r << 1) ^ (r >> 31)) as u32
            })
            .collect();
        file.extend(z.iter().map(|z| *z as u8));
        file.extend(z.iter().map(|z| (*z >> 8) as u8));
        file
    }

    /// Against the survey's own heights: `check.txt` has lines of x, y and height, read from swissALTI3D's files apart from sim/world/heights.py.
    #[test]
    #[ignore = "needs the valley's files and check.txt; and a stopwatch"]
    fn the_valley_is_as_surveyed_and_quick() {
        let assets = format!("{}/../assets", env!("CARGO_MANIFEST_DIR"));
        let unzipped = |name: &str| std::process::Command::new("gunzip").args(["-c", &format!("{assets}/{name}.gz")]).output().ok().filter(|o| o.status.success()).map(|o| o.stdout);
        let ground = Terrain::read(&mut |name| unzipped(name)).expect("the valley's files");
        let check = std::fs::read_to_string(std::env::var("CHECK").expect("CHECK: the path of check.txt")).expect("check.txt");
        let points: Vec<Vec<f64>> = check.lines().map(|l| l.split(' ').filter_map(|v| v.parse().ok()).collect()).collect();
        let worst = points.iter().map(|p| (ground.height(p[0], p[1]) - p[2]).abs()).fold(0.0, f64::max);
        println!("{} places, at most {worst:.4} m off; {} trees within 2 km", points.len(), ground.trees.all.len());
        assert!(worst < 0.0051 + 0.005); // A step of a centimetre, and the origin's height to a centimetre
        let start = std::time::Instant::now();
        let (n, mut sum) = (2_000_000, 0.0);
        for i in 0..n {
            let a = i as f64 * 0.61803;
            sum += ground.height(300.0 * a.sin(), 300.0 * (a * 1.3).cos());
        }
        let height = start.elapsed().as_nanos() as f64 / n as f64;
        let start = std::time::Instant::now();
        for i in 0..n {
            let a = i as f64 * 0.61803;
            sum += ground.obstacle(300.0 * a.sin(), 300.0 * (a * 1.3).cos());
        }
        println!("height {height:.0} ns, obstacle {:.0} ns a call at scattered places ({sum:.0})", start.elapsed().as_nanos() as f64 / n as f64);
    }

    #[test]
    fn a_tree_stands_where_the_file_has_it() {
        let place = |v: f64| (((v + 6000.0) / 12000.0 * 65536.0).round() as u16).to_le_bytes();
        let mut file = [2u32.to_le_bytes(), 12000f32.to_le_bytes(), [0; 4], [0; 4]].concat();
        for (x, y) in [(100.0, -50.0), (-300.0, 700.0)] {
            file.extend([place(x), place(y), [0, 0], [100, 12]].concat()); // 20 m high, 3 m about
        }
        let trees = Trees::read(&file).expect("two trees");
        assert!(trees.at(100.0, -50.0) > 19.0 && trees.at(102.0, -50.0) > 5.0 && trees.at(104.0, -50.0) == 0.0 && trees.at(-300.0, 700.0) > 19.0);
        assert!(trees.at(9000.0, 0.0) == 0.0);
    }

    #[test]
    fn a_slope_comes_back_as_it_was_and_layers_join() {
        let slope = |x: f64, y: f64| 0.2 * x - 0.1 * y + 3.0;
        let files = [packed(64, 16.0, 0.01, slope), packed(64, 96.0, 0.05, |x, y| slope(x, y) + 2.0)];
        let ground = Terrain::read(&mut |name| files.get(name.strip_prefix("world-heights-")?.strip_suffix(".bin")?.parse::<usize>().ok()?).cloned()).expect("two layers");
        for (x, y) in [(0.0, 0.0), (3.3, -7.1), (-14.0, 2.0)] {
            assert!((ground.height(x, y) - slope(x, y)).abs() < 0.011, "{x} {y}");
        }
        assert!((ground.height(40.0, -20.0) - slope(40.0, -20.0) - 2.0).abs() < 0.051);
        assert!((ground.height(15.999, 0.0) - ground.height(16.001, 0.0)).abs() < 0.01); // No step at the seam
        let up = dvec3(-0.2, 0.1, 1.0).normalize();
        assert!((ground.normal(1.0, 1.0) - up).length() < 0.02);
        assert!(Heights::read(&files[0][..100]).is_none());
        assert_eq!((ground.surface(1.0, 1.0), ground.obstacle(1.0, 1.0)), (Surface::Grass, 0.0));
        let mut cover = vec![0u8; 2048 * 2048 * 4];
        cover[4 * (1034 * 2048 + 1025)..][..4].copy_from_slice(&[10, 200, 200, 43]);
        let ground = Terrain { layers: ground.layers, cover, trees: Trees::default() };
        assert_eq!((ground.surface(1.5, 10.5), ground.surface(1.5, 11.5)), (Surface::Roof, Surface::Grass));
        assert!((ground.obstacle(1.5, 10.5) - 4.3).abs() < 1e-9 && ground.obstacle(5000.0, 0.0) == 0.0);
    }
}
