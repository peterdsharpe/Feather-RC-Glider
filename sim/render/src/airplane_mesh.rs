//! The airplane's mesh as sim/tables/model.py writes it.

use bytemuck::{Pod, Zeroable};

pub const RINGS: usize = 24;

/// The first bytes of model-feather.bin. Places are in geometry axes [m].
#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
pub struct Head {
    pub parts: u32,
    pub vertices: u32,
    pub corners: u32,
    /// The last of the triangles' corners: ribbons for the wing's rear edge (shaders/airplane_ribbon.wgsl).
    pub ribbons: u32,
    /// Where each list of triangles starts and how many corners it has: near and far, each the solid parts, the propeller's blades and the film.
    pub ranges: [[[u32; 2]; 3]; 2],
    /// The right wing's spar at the root (its fourth: the half span) and at the tip: what the wing twists about.
    pub spar: [[f32; 4]; 2],
    /// The right ruddervator's hinge line, inner end (its fourth: the x at which the boom breaks, if it does) and outer end (the x of the
    /// point on the boom's axis about which the motor leans); the pin in its horn (how far the motor leans to the right [rad]).
    pub hinge: [[f32; 4]; 2],
    pub horn: [f32; 4],
    /// A point of the propeller's axis, which is along x before the motor's lean (its fourth: that lean down [rad]); the pin of blade 1, which is along z, and the turn [rad] that folds the blade.
    pub axis: [f32; 4],
    pub pin: [f32; 4],
    /// Of blade 1, by radius: the radius, the angles of its edges [rad], and x at each; the axis's y and z are the last two.
    pub blade: [[f32; 8]; RINGS],
}

/// A mesh's bytes: its head, its parts (as in shaders/airplane.wgsl), its vertices and its triangles' corners.
pub struct Mesh<'a> {
    pub head: Head,
    pub parts: &'a [u8],
    pub vertices: &'a [u8],
    pub corners: &'a [u8],
}

pub const PART: usize = 32;
pub const VERTEX: usize = 28;

impl<'a> Mesh<'a> {
    /// `None` if the bytes are not such a mesh.
    pub fn read(bytes: &'a [u8]) -> Option<Self> {
        let (head, rest) = bytes.split_at_checked(size_of::<Head>())?;
        let head: Head = bytemuck::pod_read_unaligned(head);
        let (parts, rest) = rest.split_at_checked(head.parts as usize * PART)?;
        let (vertices, corners) = rest.split_at_checked(head.vertices as usize * VERTEX)?;
        (corners.len() == head.corners as usize * 4).then_some(Self { head, parts, vertices, corners })
    }
}
