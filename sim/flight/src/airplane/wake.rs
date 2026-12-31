//! The wing's wake as the tail meets it: the vortices that the wing left where it was, carried along by the air and by their own downwash.
//!
//! Each row is a line across the wake that the wing left at one moment, with the circulation of the ring behind it. So the downwash reaches the tail when
//! the air has carried it there, and in the place where the tail then is, at any sideslip, pitch or turn.

use glam::DVec3;
use std::collections::VecDeque;

use super::shape::WING;
use super::vortex::{Seen, between, ray};

/// Across the wake: every second strip's edge.
pub const RINGS: usize = WING / 2;
const NODES: usize = RINGS + 1;
/// Between rows [m]: near the wing, and further back, where only every `COARSE`th stays; and how far back they go before the last runs on straight.
pub const APART: f64 = 0.08;
pub const FINE: usize = 9;
pub const COARSE: usize = 4;
pub const REACH: f64 = 3.0;
/// Of the vortices' cores [m]: the thickness of the wing's two boundary layers where they leave it (judged).
const CORE: f64 = 0.012;

#[derive(Clone, Debug)]
pub struct Row {
    pub nodes: [DVec3; NODES],
    /// Of the ring from here to the next row back.
    pub circulation: [f64; RINGS],
    /// Its own sinking near the wing, where the downwash is half of what it becomes [m/s], world axes.
    pub sink: [DVec3; NODES],
    /// How far the airplane has flown since [m].
    pub age: f64,
    id: u32,
}

#[derive(Clone, Debug, Default)]
pub struct Wake {
    pub rows: VecDeque<Row>,
    count: u32,
}

/// The line that the wing leaves now: world axes.
pub struct Front {
    pub nodes: [DVec3; NODES],
    pub circulation: [f64; RINGS],
    pub sink: [DVec3; NODES],
}

/// How much of its sinking the ground below leaves to a wake: half at a tenth of the span, as Wieselsberger's image takes of the downwash, none on it.
pub fn slowed(p: DVec3, floor: Option<(DVec3, DVec3)>) -> f64 {
    floor.map_or(1.0, |(on, normal)| {
        let height = (p - on).dot(normal).max(0.0);
        height / (height + 0.15)
    })
}

impl Wake {
    /// Lets `dt` pass, in which the airplane flew `flown` [m] through the air and the air moved at `wind`; and leaves a row, if it is time.
    pub fn advance(&mut self, front: &Front, wind: DVec3, flown: f64, dt: f64, floor: Option<(DVec3, DVec3)>) {
        for row in &mut self.rows {
            row.age += flown;
            // The downwash doubles from the wing to far behind it, over about an eighth of the span as an elliptic load's
            let grown = 1.0 + row.age / (row.age * row.age + 0.04).sqrt();
            for (p, sink) in row.nodes.iter_mut().zip(&row.sink) {
                *p += (wind + *sink * (grown * slowed(*p, floor))) * dt;
            }
        }
        if self.rows.front().is_none_or(|r| r.age >= APART) {
            self.leave(front, 0.0);
        }
        self.thin();
    }

    pub fn leave(&mut self, front: &Front, age: f64) {
        self.count += 1;
        self.rows.push_front(Row { nodes: front.nodes, circulation: front.circulation, sink: front.sink, age, id: self.count });
    }

    fn thin(&mut self) {
        if self.rows.len() > FINE && !(self.rows[FINE].id as usize).is_multiple_of(COARSE) {
            self.rows.remove(FINE);
        }
        while self.rows.back().is_some_and(|r| r.age > REACH) {
            self.rows.pop_back();
        }
    }

    /// The flow at `p`: the wing's bound vortices, now at `front`, and all that it left behind.
    pub fn at(&self, p: DVec3, front: &Front) -> DVec3 {
        let core2 = CORE * CORE;
        let see = |nodes: &[DVec3; NODES]| nodes.map(|n| Seen::new(p - n));
        let mut v = DVec3::ZERO;
        let mut nodes = see(&front.nodes);
        let (mut circulation, mut before) = (front.circulation, [0.0; RINGS]);
        for row in self.rows.iter().map(Some).chain([None]) {
            for i in 0..RINGS {
                v += between(nodes[i], nodes[i + 1], core2) * (circulation[i] - before[i]);
            }
            let leg = |i: usize| if i > 0 { circulation[i - 1] } else { 0.0 } - if i < RINGS { circulation[i] } else { 0.0 };
            if let Some(row) = row {
                let next = see(&row.nodes);
                for i in 0..NODES {
                    v += between(nodes[i], next[i], core2) * leg(i);
                }
                nodes = next;
                (before, circulation) = (circulation, row.circulation);
            } else {
                // On, the way that the last two rows lie
                let of = |back: usize| self.rows.iter().rev().nth(back).map_or(&front.nodes, |r| &r.nodes);
                let (last, from) = (of(0), of(1));
                for i in 0..NODES {
                    v += ray(p, last[i], (last[i] - from[i]).try_normalize().unwrap_or(-DVec3::X), core2) * leg(i);
                }
            }
        }
        v
    }
}
