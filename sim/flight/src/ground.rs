//! The ground under the airplane, as the flight feels it.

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
    fn normal(&self, x: f64, y: f64) -> glam::DVec3 {
        let e = 0.5;
        glam::dvec3(self.height(x - e, y) - self.height(x + e, y), self.height(x, y - e) - self.height(x, y + e), 2.0 * e).normalize()
    }
    fn surface(&self, x: f64, y: f64) -> Surface;
    /// What stands on it here [m above the ground]: a tree's crown or a roof that an airplane can hit; else 0.
    fn obstacle(&self, _x: f64, _y: f64) -> f64 {
        0.0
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
