//! What is in each of the simulator's files, by its name: as the Python that writes it says.

use crate::file::{packed, Column, Kind::{self, *}, Part};
use crate::heights::Tolerance;

/// How far off the land's heights may be, where it is flat and on slopes of more than `STEEP`, from the square where one lands to the far mountains [m].
const HEIGHTS: [(f32, f32); 4] = [(0.009, 0.014), (0.04, 0.09), (0.18, 0.38), (0.43, 0.93)];
const STEEP: f32 = 0.3;

/// Packs a file `<name>.bin`, and gives what will come back of it too. None if its bytes are not what its name says.
pub fn pack(name: &str, bytes: &[u8]) -> Option<(Vec<u8>, Vec<u8>)> {
    let word = |i: usize| bytes.get(4 * i..4 * i + 4).and_then(|b| b.try_into().ok()).map(|b| u32::from_le_bytes(b) as usize);
    // Of a mesh: its head's bytes, then how many vertices and triangles' corners
    let mesh = match name {
        "world-props" | "pilot" => Some((12, word(0)?, word(1)?)),
        "model-feather" => Some((bytes.len().checked_sub(28 * word(1)? + 4 * word(2)?)?, word(1)?, word(2)?)),
        _ => None,
    };
    let mut back = bytes.to_vec();
    if let Some((head, vertices, corners)) = mesh {
        by_first_use(back.get_mut(head..)?, if name == "pilot" { 32 } else { 28 }, vertices, corners)?;
    }
    let parts = parts(name, &back, mesh)?;
    Some((packed(&parts, &mut back), back))
}

/// Numbers a mesh's vertices anew, in the order in which its triangles come to them: nothing else depends on it, and most are then the next one.
fn by_first_use(mesh: &mut [u8], width: usize, vertices: usize, corners: usize) -> Option<()> {
    let (own, rest) = mesh.split_at_mut_checked(width * vertices)?;
    let (mut order, mut new) = (vec![], vec![u32::MAX; vertices]);
    for corner in rest.get_mut(..4 * corners)?.as_chunks_mut::<4>().0 {
        let old = u32::from_le_bytes(*corner) as usize;
        if *new.get(old)? == u32::MAX {
            new[old] = order.len() as u32;
            order.push(old);
        }
        *corner = new[old].to_le_bytes();
    }
    order.extend((0..vertices).filter(|old| new[*old] == u32::MAX));
    let moved: Vec<u8> = order.iter().flat_map(|old| &own[width * old..width * (old + 1)]).copied().collect();
    own.copy_from_slice(&moved);
    Some(())
}

fn parts(name: &str, bytes: &[u8], mesh: Option<(usize, usize, usize)>) -> Option<Vec<Part>> {
    let number = |i: usize| bytes.get(4 * i..4 * i + 4).and_then(|b| b.try_into().ok()).map(|b| u32::from_le_bytes(b) as usize);
    let table = |from: usize, width: usize, rows: usize, columns: &[(u8, u8, Kind)]| {
        let own = bytes.get(from..from + width * rows)?;
        Some(Part::Table(width, rows, columns.iter().map(|&(at, count, kind)| Column { at, count, kind, shift: 0 }.fitted(own, width)).collect()))
    };
    let (head, vertices, corners) = mesh.unwrap_or_default();
    let mesh = |width: usize, columns: &[(u8, u8, Kind)]| Some(vec![Part::Text(head), table(head, width, vertices, columns)?, Part::Corners(corners / 3)]);
    let mut parts = match name {
        "world-props" => mesh(28, &[(0, 3, F32), (12, 3, I8), (16, 2, F32), (15, 1, U8), (24, 4, U8)])?,
        "model-feather" => mesh(28, &[(0, 3, F32), (12, 2, I16), (16, 2, F32), (24, 1, U16), (26, 2, U8)])?,
        "pilot" => {
            let mut parts = mesh(32, &[(0, 3, I16), (8, 3, I8), (12, 2, U16), (6, 1, I16), (11, 1, I8), (16, 4, U8), (20, 4, U8), (24, 4, I16)])?;
            let cards = head + 32 * vertices + 4 * corners + 100; // Behind the table of kinds and his neck and eyes
            parts.extend([Part::Text(100), table(cards, 42, bytes.len().checked_sub(cards)? / 42, &[(0, 18, I16), (36, 6, U8)])?]);
            parts
        }
        "world-heights-0" | "world-heights-1" | "world-heights-2" | "world-heights-3" => {
            let [half, step] = [1, 2].map(|i| number(i).map_or(0.0, |v| f32::from_bits(v as u32)));
            let (cells, (flat, slope)) = (number(0)?, HEIGHTS[name.as_bytes()[14] as usize - 48]);
            let steps = |off: f32| (off / step - 0.5).max(0.0) as u16; // The step has taken half of one already
            vec![Part::Text(16), Part::Heights(cells, Tolerance { flat: steps(flat), slope: steps(slope), steep: (STEEP * 4.0 * half / cells as f32 / step) as u16 })]
        }
        "world-cover" => vec![Part::Cover((bytes.len() / 4).isqrt())],
        "world-stones" => vec![table(0, 16, bytes.len() / 16, &[(0, 2, F32), (8, 1, F32), (12, 1, F32)])?],
        "plants-trees" => vec![Part::Trees(number(0)?)],
        "air-wind" => {
            let float = |i: usize| number(i).map(|v| f32::from_bits(v as u32) as usize);
            let (side, levels, cases) = (float(0)?, float(4)?, float(5)?);
            vec![Part::Text(32 + 4 * levels), Part::Planes(side, 3 * levels * cases)]
        }
        "flight-tables" | "flow-tables" => {
            let head = 4 + number(0)?;
            let kind = if name == "flow-tables" { I8 } else { I16 };
            let size = if kind == I8 { 1 } else { 2 };
            vec![Part::Text(head), table(head, size, (bytes.len() - head) / size, &[(0, 1, kind)])?]
        }
        _ => vec![],
    };
    let rest = bytes.len().checked_sub(parts.iter().map(Part::bytes).sum())?;
    if rest > 0 {
        parts.push(Part::Text(rest));
    }
    Some(parts)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::unpack;

    /// Numbers by chance, the same each time.
    fn dice(seed: &mut u32) -> u32 {
        *seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
        *seed >> 12
    }
    fn same(name: &str, bytes: &[u8]) -> usize {
        let (packed, back) = pack(name, bytes).expect(name);
        assert!(unpack(&packed).is_some_and(|b| b == back), "{name} is not as it was foretold");
        if !name.starts_with("world-heights") {
            assert!(back == bytes, "{name} is not as it was");
        }
        // What is cut off or broken gives something or nothing, and no more harm
        let _ = unpack(&packed[..packed.len() / 2]);
        for (from, every) in [(40, 97), (25, 1000), (60, 7), (100, 1)] {
            let mut broken = packed.clone();
            (from..broken.len()).step_by(every).for_each(|i| broken[i] ^= 0x55);
            let _ = unpack(&broken);
        }
        packed.len()
    }

    #[test]
    fn each_file_comes_back_as_it_was() {
        let mut seed = 7;
        // Boxes: with places and turns of their own, a triangle list, and something behind
        let (mut vertices, mut corners) = (vec![], vec![]);
        for b in 0..200u32 {
            let middle = [0; 3].map(|_| dice(&mut seed) as f32 / 1024.0);
            for face in 0..6 {
                for k in 0..4 {
                    let side = |axis: u32| if axis == face / 2 { face % 2 } else { [k & 1, k >> 1][(axis + face) as usize % 2] } as f32;
                    (0..3).for_each(|a| vertices.extend((middle[a as usize] + side(a)).to_le_bytes()));
                    vertices.extend([face as u8 * 40, 3, 250, 9]);
                    vertices.extend([middle[0] + k as f32, middle[1]].iter().flat_map(|v| v.to_le_bytes()));
                    vertices.extend([b as u8, 1, 2, dice(&mut seed) as u8]);
                }
                corners.extend([0, 1, 2, 0, 2, 3].map(|c| 24 * b + 4 * face + c));
            }
        }
        let file = [[4800, corners.len() as u32, 1].iter().flat_map(|v: &u32| v.to_le_bytes()).collect(), vertices, corners.iter().flat_map(|c| c.to_le_bytes()).collect(), b"a table of groups".to_vec()].concat();
        assert!(same("world-props", &file) < file.len() / 8);
        // Any numbers at all, also where they are not whole
        let file: Vec<u8> = (0..4001).flat_map(|i| (f32::from_bits(dice(&mut seed).wrapping_mul(4099) ^ i)).to_le_bytes()).collect();
        same("world-stones", &file[..16000]);
        let file = [60u32.to_le_bytes().to_vec(), vec![b'x'; 60], (0..5000).map(|i| (i / 9) as u8).collect()].concat();
        same("flow-tables", &file);
        same("flight-tables", &file);
        same("unknown", &file);
        assert!(pack("world-props", &file).is_none());
        // Cover, and the wind
        let cover: Vec<u8> = (0..64 * 64).flat_map(|i| [(i / 700) as u8, (i % 64 * 4) as u8, 255, if i % 64 > 50 { dice(&mut seed) as u8 } else { 0 }]).collect();
        same("world-cover", &cover);
        let head = [20f32, 0.0, 0.0, 60.0, 2.0, 3.0, 1.0, 1.0, 15.0, 35.0];
        let wind = (0..3 * 2 * 3 * 400).map(|i| ((i % 20 * (i / 20 % 20)) as f32 * 0.7) as i16 + (dice(&mut seed) % 5) as i16 - 32000);
        same("air-wind", &head.iter().flat_map(|v| v.to_le_bytes()).chain(wind.flat_map(i16::to_le_bytes)).collect::<Vec<u8>>());
    }

    #[test]
    fn a_mesh_has_its_vertices_in_the_order_of_their_use() {
        let vertex = |k: u8| [k; 28];
        let corners = [3u32, 1, 2, 2, 1, 3];
        let file = [&[4, 6, 1].map(u32::to_le_bytes).concat()[..], &[0, 1, 2, 3].map(vertex).concat(), &corners.map(u32::to_le_bytes).concat()].concat();
        let back = unpack(&pack("world-props", &file).expect("a mesh").0).expect("a mesh");
        assert_eq!(back[12..12 + 4 * 28], [3, 1, 2, 0].map(vertex).concat());
        assert_eq!(back[12 + 4 * 28..], [0u32, 1, 2, 2, 1, 0].map(u32::to_le_bytes).concat());
    }

    #[test]
    fn heights_stay_within_their_tolerance_and_smooth_ones_smooth() {
        for (layer, step, off) in [(0, 0.0055f32, 2), (2, 0.05, 7)] {
            let (n, mut seed) = (192usize, 3);
            let height = |i: usize, noise: u32| {
                let (x, y) = ((i % n) as f64 / 30.0, (i / n) as f64 / 40.0);
                (20000.0 + 4000.0 * x.sin() * y.cos()) as u16 + if i % n > 100 { (noise % 200) as u16 } else { 0 }
            };
            let all: Vec<u16> = (0..n * n).map(|i| height(i, dice(&mut seed))).collect();
            let file = [vec![n as u8, 0, 0, 0], 50f32.to_le_bytes().to_vec(), step.to_le_bytes().to_vec(), vec![0; 4], all.iter().flat_map(|v| v.to_le_bytes()).collect()].concat();
            let name = format!("world-heights-{layer}");
            same(&name, &file);
            let back = unpack(&pack(&name, &file).expect("heights").0).expect("heights");
            let most = back[16..].as_chunks::<2>().0.iter().zip(&all).map(|(a, b)| u16::from_le_bytes(*a).abs_diff(*b)).max();
            assert!(most <= Some(off), "{most:?}");
        }
    }

    #[test]
    fn trees_come_back_the_nearest_first() {
        let mut seed = 5;
        let mut trees: Vec<[u32; 4]> = (0..3000).map(|_| [dice(&mut seed) % 24000, dice(&mut seed) % 24000, dice(&mut seed) % 256, dice(&mut seed) % 128]).collect();
        let away = |t: &[u32; 4]| t[..2].iter().map(|v| (2 * *v as i64 + 1 - 24000).pow(2)).sum::<i64>();
        trees.sort_by_key(|t| (away(t), t[1], t[0]));
        trees.dedup_by_key(|t| (t[0], t[1]));
        let place = |v: u32| (((v as f64 + 0.5) / 24000.0 * 65536.0) as u16).to_le_bytes();
        let file: Vec<u8> = (trees.len() as u32).to_le_bytes().into_iter().chain(12000f32.to_le_bytes()).chain(trees.iter().flat_map(|t| [place(t[0]), place(t[1]), [t[2] as u8, t[3] as u8]].concat())).collect();
        same("plants-trees", &file);
    }
}
