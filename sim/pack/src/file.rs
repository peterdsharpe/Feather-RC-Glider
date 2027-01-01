//! A packed file: how long it was, then its parts one after another, each as a head of numbers and its own stream.

use crate::coder::{Coder, Reader, Writer};
use crate::{corners::corners, cover::cover, heights::{heights, Tolerance}, planes::planes, rows::rows, text::text, trees::trees};

/// What a part of a file holds. The bytes are as in the file before it was packed, little endian.
#[derive(Clone, Debug, PartialEq)]
pub enum Part {
    /// Bytes of no order, how many.
    Text(usize),
    /// Rows of so many bytes, how many; and what is in them.
    Table(usize, usize, Vec<Column>),
    /// A mesh's triangles, how many, each three u32.
    Corners(usize),
    /// Rows of u16, so many a side; and how far off each may be.
    Heights(usize, Tolerance),
    /// Planes of i16, so many a side, and how many.
    Planes(usize, usize),
    /// Four bytes to a cell, so many cells a side: what covers it, and three distances.
    Cover(usize),
    /// A head of 8 bytes, how many trees and the side of their square, then u16 x and y, u8 height and crown of each, as sim/world/trees.py has them.
    Trees(usize),
}

/// Numbers of one kind side by side in a row: where they begin, how many they are, and how many bits to leave out (`shift`), as all have them 0.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Column {
    pub at: u8,
    pub count: u8,
    pub kind: Kind,
    pub shift: i8,
}
#[derive(Clone, Copy, Debug, PartialEq)]
#[repr(u8)]
pub enum Kind {
    U8,
    I8,
    U16,
    I16,
    U32,
    /// Times 2^-`shift` a whole number; or, with a `shift` of `BITS`, any.
    F32,
}
pub const BITS: i8 = 127;

impl Column {
    fn read(&self, b: &[u8]) -> i32 {
        let v = match self.kind {
            Kind::U8 => b[0] as i32,
            Kind::I8 => b[0] as i8 as i32,
            Kind::U16 => u16::from_le_bytes([b[0], b[1]]) as i32,
            Kind::I16 => i16::from_le_bytes([b[0], b[1]]) as i32,
            Kind::U32 => i32::from_le_bytes([b[0], b[1], b[2], b[3]]),
            Kind::F32 if self.shift == BITS => return i32::from_le_bytes([b[0], b[1], b[2], b[3]]),
            Kind::F32 => return (f32::from_le_bytes([b[0], b[1], b[2], b[3]]) * (self.shift as f32).exp2()) as i32,
        };
        v >> self.shift
    }
    #[inline(always)]
    fn write(&self, v: i32, b: &mut [u8]) {
        match self.kind {
            Kind::U8 | Kind::I8 => b[0] = (v << self.shift) as u8,
            Kind::U16 | Kind::I16 => b[..2].copy_from_slice(&((v << self.shift) as u16).to_le_bytes()),
            Kind::F32 if self.shift != BITS => b[..4].copy_from_slice(&(v as f32 * f32::from_bits(((127 - self.shift as i32) as u32) << 23)).to_le_bytes()),
            _ => b[..4].copy_from_slice(&(if self.kind == Kind::F32 { v } else { v << self.shift }).to_le_bytes()),
        }
    }
    pub fn size(&self) -> usize {
        [1, 1, 2, 2, 4, 4][self.kind as usize]
    }
    /// As the numbers of a table of `rows` of so many bytes allow it: whole ones after the largest shift, real ones by the least that makes them whole.
    pub fn fitted(mut self, table: &[u8], width: usize) -> Self {
        let size = self.size();
        let all = || table.chunks_exact(width).flat_map(|row| row[self.at as usize..][..size * self.count as usize].chunks_exact(size));
        if self.kind == Kind::F32 {
            let whole = |k: &i8| all().all(|b| { let v = f32::from_le_bytes([b[0], b[1], b[2], b[3]]) * (*k as f32).exp2(); v.fract() == 0.0 && v.abs() < 1e9 && !(v == 0.0 && v.is_sign_negative()) });
            self.shift = (0..24).find(whole).unwrap_or(BITS);
        } else {
            self.shift = 0;
            self.shift = all().fold(0, |sum, b| sum | self.read(b)).trailing_zeros().min(8 * size as u32 - 1) as i8;
        }
        self
    }
}

impl Part {
    pub fn bytes(&self) -> usize {
        match self {
            Part::Text(n) => *n,
            Part::Table(width, count, _) => width * count,
            Part::Corners(n) => 12 * n,
            Part::Heights(n, _) => 2 * n * n,
            Part::Planes(n, count) => 2 * n * n * count,
            Part::Cover(n) => 4 * n * n,
            Part::Trees(n) => 8 + 6 * n,
        }
    }

    fn head(&self) -> Vec<u32> {
        let (kind, rest) = match self {
            Part::Text(n) => (0, vec![*n]),
            Part::Table(width, count, columns) => {
                let columns = columns.iter().map(|c| u32::from_le_bytes([c.at, c.count, c.kind as u8, c.shift as u8]) as usize);
                (1, [*width, *count, columns.len()].into_iter().chain(columns).collect())
            }
            Part::Corners(n) => (2, vec![*n]),
            Part::Heights(n, t) => (3, vec![*n, t.flat as usize, t.slope as usize, t.steep as usize]),
            Part::Planes(n, count) => (4, vec![*n, *count]),
            Part::Cover(n) => (5, vec![*n]),
            Part::Trees(n) => (6, vec![*n]),
        };
        [kind].into_iter().chain(rest.into_iter().map(|v| v as u32)).collect()
    }

    fn of(next: &mut impl FnMut() -> Option<u32>) -> Option<Self> {
        let kind = next()?;
        let mut number = || next().map(|v| v as usize);
        Some(match kind {
            0 => Part::Text(number()?),
            1 => {
                let (width, count) = (number()?, number()?);
                let columns = (0..number()?.min(64)).map(|_| {
                    let [at, count, kind, shift] = (number()? as u32).to_le_bytes();
                    let kind = *[Kind::U8, Kind::I8, Kind::U16, Kind::I16, Kind::U32, Kind::F32].get(kind as usize)?;
                    let column = Column { at, count, kind, shift: shift as i8 };
                    (count > 0 && at as usize + column.size() * count as usize <= width && (kind == Kind::F32 || (0..32).contains(&column.shift))).then_some(column)
                });
                Part::Table(width, count, columns.collect::<Option<_>>()?)
            }
            2 => Part::Corners(number()?),
            3 => Part::Heights(number()?, Tolerance { flat: number()? as u16, slope: number()? as u16, steep: number()? as u16 }),
            4 => Part::Planes(number()?, number()?),
            5 => Part::Cover(number()?),
            6 => Part::Trees(number()?),
            _ => return None,
        })
    }

    /// The part's own bytes, which the reader fills.
    fn code<C: Coder>(&self, c: &mut C, bytes: &mut [u8]) {
        match self {
            Part::Text(_) => text(c, bytes),
            Part::Table(width, _, columns) => {
                let mut first = None;
                for column in columns {
                    let size = column.size();
                    let cells = |row: usize| row * width + column.at as usize;
                    let count = bytes.len() / width;
                    let mut v = vec![0; count * column.count as usize];
                    if C::WRITES {
                        (0..v.len()).for_each(|i| v[i] = column.read(&bytes[cells(i / column.count as usize) + i % column.count as usize * size..]));
                    }
                    let told = rows(c, column.count as usize, &mut v, first.as_ref());
                    for (i, row) in v.chunks_exact(column.count as usize).enumerate() {
                        let out = &mut bytes[cells(i)..][..size * row.len()];
                        out.chunks_exact_mut(size).zip(row).for_each(|(b, v)| column.write(*v, b));
                    }
                    first.get_or_insert(told);
                }
            }
            Part::Corners(_) => each(bytes, |b| u32::from_le_bytes(b), |v| v.to_le_bytes(), |v| corners(c, v)),
            Part::Heights(n, tolerance) => each(bytes, |b| u16::from_le_bytes(b), |v| v.to_le_bytes(), |v| heights(c, *n, *tolerance, v)),
            Part::Planes(n, _) => each(bytes, |b| i16::from_le_bytes(b) as i32, |v| (v as i16).to_le_bytes(), |v| planes(c, *n, v)),
            Part::Cover(n) => {
                for k in 0..4 {
                    let mut plane: Vec<u8> = bytes.iter().skip(k).step_by(4).copied().collect();
                    cover(c, *n, k == 0, &mut plane);
                    bytes.iter_mut().skip(k).step_by(4).zip(&plane).for_each(|(b, p)| *b = *p);
                }
            }
            Part::Trees(n) => trees(c, *n, bytes),
        }
    }
}

/// Bytes as numbers, changed, and as bytes again.
fn each<const N: usize, T>(bytes: &mut [u8], read: impl Fn([u8; N]) -> T, write: impl Fn(T) -> [u8; N], change: impl FnOnce(&mut [T])) {
    let mut v: Vec<T> = bytes.as_chunks::<N>().0.iter().map(|b| read(*b)).collect();
    change(&mut v);
    bytes.as_chunks_mut::<N>().0.iter_mut().zip(v).for_each(|(b, v)| *b = write(v));
}

/// A file of such parts. `bytes` are then as the reader will have them.
pub fn packed(parts: &[Part], bytes: &mut [u8]) -> Vec<u8> {
    assert_eq!(parts.iter().map(Part::bytes).sum::<usize>(), bytes.len(), "the parts are not the file");
    let mut out = (bytes.len() as u32).to_le_bytes().to_vec();
    let mut rest = bytes;
    for part in parts {
        let (own, after) = rest.split_at_mut(part.bytes());
        let mut writer = Writer::default();
        part.code(&mut writer, own);
        let stream = writer.finish();
        out.extend(part.head().into_iter().chain([stream.len() as u32]).flat_map(u32::to_le_bytes));
        out.extend(stream);
        rest = after;
    }
    out
}

/// The file again; none if it is not such a one.
pub fn unpack(file: &[u8]) -> Option<Vec<u8>> {
    let mut left = file;
    let whole = number(&mut left)? as usize;
    let mut out = vec![0; (whole < 1 << 30).then_some(whole)?];
    let mut rest = &mut out[..];
    while !left.is_empty() {
        let part = Part::of(&mut || number(&mut left))?;
        let (stream, after) = { let size = number(&mut left)? as usize; left.split_at_checked(size)? };
        let (own, next) = rest.split_at_mut_checked(part.bytes())?;
        part.code(&mut Reader::new(stream), own);
        (left, rest) = (after, next);
    }
    rest.is_empty().then_some(out)
}

fn number(from: &mut &[u8]) -> Option<u32> {
    let (first, rest) = from.split_first_chunk()?;
    *from = rest;
    Some(u32::from_le_bytes(*first))
}
