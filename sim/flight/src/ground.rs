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

/// The valley.
pub struct Terrain {
    layers: Vec<Heights>,
}

impl Terrain {
    /// From the files that there are, by name; none if the finest heights are missing.
    pub fn read(file: &mut dyn FnMut(&str) -> Option<Vec<u8>>) -> Option<Self> {
        let layers: Vec<_> = (0..LAYERS).map_while(|k| Heights::read(&file(&format!("world-heights-{k}.bin"))?)).collect();
        (!layers.is_empty()).then_some(Self { layers })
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
    fn surface(&self, _x: f64, _y: f64) -> Surface {
        Surface::Grass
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
    }
}
