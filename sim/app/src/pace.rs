//! Which picture this computer can draw in time: a level, a size, and sixty or thirty a second, by how long the last ones took.
//!
//! The levels make a ladder. The size follows the graphics card's time within a rung; at its end the rung changes. Down at once, up only after
//! the time has had room for a while, and for longer each time that this was a mistake: so it settles.

use render::Level;

/// Between two pictures [ms], where the display allows: each at least about so long, so that a quick display gets an even part of its own pace.
const SIXTY: f64 = 1000.0 / 60.0;
const THIRTY: f64 = 1000.0 / 30.0;
/// From the lowest: the level, whether at thirty a second only, the least size, and the size at which it is worth going up to.
const LADDER: [Rung; 4] = [
    Rung { level: Level::Low, thirty: true, least: 0.45, enter: 0.0 },
    Rung { level: Level::Low, thirty: false, least: 0.45, enter: 0.55 },
    Rung { level: Level::Medium, thirty: false, least: 0.6, enter: 0.75 },
    Rung { level: Level::High, thirty: false, least: 0.6, enter: 0.75 },
];
/// What a picture costs at each level, of the same size, over the low one's: measured on both graphics cards of a laptop.
const COST: [f64; 4] = [1.0, 1.4, 1.9, 3.0];
/// Share of a picture's cost at full size that does not go with its size: shadows, sky, and what is done for each pixel of the canvas.
const FIXED: f64 = 0.35;
/// Of the time between two pictures, how much the graphics card may take: the browser needs it too, and pictures differ.
const ROOM: f64 = 0.8;
/// How long there must be room before it goes up [ms], at first and at most.
const PATIENCE: (f64, f64) = (2000.0, 60000.0);

#[derive(Clone, Copy)]
struct Rung {
    level: Level,
    thirty: bool,
    least: f64,
    enter: f64,
}

pub struct Pace {
    ladder: Vec<Rung>,
    at: usize,
    /// Side of the picture as rendered over the canvas's, and the most of it.
    scale: f64,
    most: f64,
    told: bool,
    /// Since the last change: the graphics card's times, and those from one picture to the next [ms].
    times: Vec<f64>,
    gaps: Vec<f64>,
    /// What the processor does for a picture, smoothed [ms], and whether that is too much for sixty a second.
    work: f64,
    busy: bool,
    room: f64,
    now: f64,
    last: Option<f64>,
    changed: f64,
    raised: f64,
    patience: f64,
    pub changes: u32,
}

impl Pace {
    /// `own`: the level that the visitor asked for; without, all of them are open, from `first`. `told`: the graphics card tells its times.
    pub fn new(own: Option<Level>, first: Level, most: f64, told: bool) -> Self {
        let ladder = match own {
            Some(level) => [true, false].map(|thirty| Rung { level, thirty, ..*LADDER.iter().rfind(|r| r.level <= level).unwrap_or(&LADDER[0]) }).to_vec(),
            None => LADDER.to_vec(),
        };
        let at = ladder.iter().rposition(|r| r.level <= first).unwrap_or(ladder.len() - 1);
        Self { ladder, at, scale: most, most, told, times: vec![], gaps: vec![], work: 0.0, busy: false, room: ROOM, now: 0.0, last: None, changed: 0.0, raised: f64::NEG_INFINITY, patience: PATIENCE.0, changes: 0 }
    }

    pub fn level(&self) -> Level {
        self.ladder[self.at].level
    }
    pub fn scale(&self) -> f32 {
        self.scale as f32
    }
    /// The canvas has another size.
    pub fn limit(&mut self, most: f64) {
        self.scale = (self.scale * most / self.most).min(most);
        self.most = most;
        self.begin_anew();
    }

    /// At each refresh of the display [ms]: whether to draw now.
    pub fn due(&mut self, now: f64) -> bool {
        self.now = now;
        let gap = self.last.map_or(0.0, |last| now - last);
        if self.last.is_some() && gap < 0.63 * self.wait(self.at) {
            return false;
        }
        if gap > 300.0 {
            self.begin_anew(); // It was away
        } else if gap > 0.0 {
            self.gaps.push(gap);
        }
        self.last = Some(now);
        true
    }
    /// The graphics card took so long for a picture as it is drawn now [ms].
    pub fn took(&mut self, ms: f64) {
        self.times.push(ms);
    }
    /// The processor took so long for one [ms].
    pub fn worked(&mut self, ms: f64) {
        self.work += (ms.min(100.0) - self.work) * 0.05;
        self.busy = self.work > SIXTY * if self.busy { 0.6 } else { ROOM };
    }

    fn wait(&self, at: usize) -> f64 {
        if self.ladder[at].thirty || self.busy { THIRTY } else { SIXTY }
    }
    fn begin_anew(&mut self) {
        self.times.clear();
        self.gaps.clear();
        self.changed = self.now;
    }

    /// Share of the last pictures that came late.
    fn late(&self) -> f64 {
        let last = &self.gaps[self.gaps.len().saturating_sub(30)..];
        last.iter().filter(|&&g| g > 1.4 * self.wait(self.at)).count() as f64 / last.len().max(1) as f64
    }
    /// The graphics card's time for a picture [ms], once there are enough of them to say: the mean of the last twelve but for the longest. Where it
    /// does not tell, the pace has to do: late, it is what passes between two pictures; in time, there may be some room.
    fn cost(&self) -> Option<f64> {
        let budget = self.room * self.wait(self.at);
        if self.told {
            let mut last = self.times.get(2..)?.iter().rev().take(12).copied().collect::<Vec<_>>(); // The first two pay for the change
            last.sort_by(f64::total_cmp);
            last.pop();
            let mean = last.iter().sum::<f64>() / last.len().max(1) as f64;
            return (last.len() >= 5 || last.len() >= 2 && mean > 1.5 * budget).then_some(mean);
        }
        if self.gaps.len() < 8 {
            return None;
        }
        if self.late() < 0.25 {
            return Some(0.6 * budget);
        }
        let mean = self.gaps.iter().rev().take(12).sum::<f64>() / self.gaps.len().min(12) as f64;
        Some(if self.work > 0.7 * mean { 0.8 * budget } else { mean.clamp(1.1 * budget, 1.6 * budget) }) // The processor's fault is not the picture's
    }

    /// The size at which a picture that costs `cost` now would take `share` of the time that another rung has. May be over the most, or 0.
    fn fits(&self, cost: f64, at: usize, share: f64) -> f64 {
        let ratio = COST[self.ladder[at].level as usize] / COST[self.level() as usize];
        let pixels = (share * self.wait(at) / (cost * ratio) - FIXED) / (1.0 - FIXED);
        self.scale * pixels.max(0.0).sqrt()
    }
    fn go(&mut self, at: usize, scale: f64) -> bool {
        let scale = scale.clamp(self.ladder[at].least * self.most, self.most);
        let other = at != self.at || (scale / self.scale - 1.0).abs() > 0.01;
        if other {
            (self.at, self.scale) = (at, scale);
            self.changes += 1;
            self.begin_anew();
        }
        other
    }
    /// The highest rung from `lowest` on that is worth its cost, and the size there.
    fn best(&self, cost: f64, lowest: usize) -> (usize, f64) {
        let share = 0.88 * self.room;
        (lowest..self.ladder.len()).rev().map(|at| (at, self.fits(cost, at, share))).find(|&(at, scale)| at == lowest || scale >= self.ladder[at].enter * self.most).unwrap_or((lowest, self.scale))
    }

    /// Before the first picture is shown: the best for what a picture costs [ms]. Whether that is another than now.
    pub fn choose(&mut self, cost: f64) -> bool {
        let (at, scale) = self.best(cost, 0);
        self.go(at, scale)
    }

    /// Once a picture: whether the level or the size are others from here on.
    pub fn keep(&mut self) -> bool {
        let Some(cost) = self.cost() else { return false };
        let (now, late) = (self.now, self.late());
        // In time by the card's own account, and late all the same: the browser needs more of it
        if self.told && self.gaps.len() >= 30 {
            if late > 0.2 && cost > 0.5 * self.wait(self.at) && self.work < 0.7 * self.wait(self.at) {
                self.room = (0.88 * self.room).max(0.5);
                self.gaps.clear();
            } else if late == 0.0 && self.gaps.len() > 1200 {
                self.room = (1.05 * self.room).min(ROOM);
                self.gaps.clear();
            }
        }
        if cost > self.room * self.wait(self.at) {
            let fits = |at| self.fits(cost, at, 0.92 * self.room);
            let at = (0..=self.at).rev().find(|&at| fits(at) >= self.ladder[at].least * self.most).unwrap_or(0);
            let scale = fits(at);
            if now - self.raised < 5000.0 {
                self.patience = (2.0 * self.patience).min(PATIENCE.1);
            }
            return self.go(at, scale);
        }
        if now - self.changed < self.patience * if self.told { 1.0 } else { 2.0 } || late > 0.1 {
            return false;
        }
        let (at, scale) = self.best(cost, self.at);
        if at == self.at && scale.min(self.most) < 1.1 * self.scale && (scale < self.most || self.scale > 0.97 * self.most) {
            return false;
        }
        self.raised = now;
        self.go(at, scale)
    }

    /// Pictures a second, of the last second or so.
    pub fn rate(&self) -> f64 {
        let last = &self.gaps[self.gaps.len().saturating_sub(60)..];
        1000.0 * last.len() as f64 / last.iter().sum::<f64>().max(1.0)
    }
    pub fn thirty(&self) -> bool {
        self.wait(self.at) > SIXTY
    }
    /// Even the plainest picture is too much for the graphics card to come sixty times a second: for some seconds now.
    pub fn slow(&self) -> bool {
        self.at == 0 && !self.busy && self.now - self.changed > 3000.0 && self.rate() < 40.0
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A made-up computer: the card's time for a picture of the low level at full size, the processor's, the display's period, all in ms.
    struct Computer {
        card: f64,
        processor: f64,
        display: f64,
        tells: bool,
    }

    struct Flown {
        /// Moment, level, size, and the time since the last picture, of each.
        shown: Vec<(f64, Level, f64, f64)>,
        changes: usize,
    }

    impl Flown {
        /// The pictures from a moment on [s]: how many a second, and the longest gap.
        fn after(&self, seconds: f64) -> (f64, f64) {
            let gaps: Vec<f64> = self.shown.iter().filter(|s| s.0 > 1000.0 * seconds).map(|s| s.3).collect();
            (1000.0 * gaps.len() as f64 / gaps.iter().sum::<f64>(), gaps.iter().fold(0.0, |a, &b| a.max(b)))
        }
    }

    /// Flies for `seconds` on a computer that `at` gives for each moment [s]; a picture is shown at a refresh, once the card is done with the one before.
    fn fly(pace: &mut Pace, seconds: f64, at: impl Fn(f64) -> Computer) -> Flown {
        let mut flown = Flown { shown: vec![], changes: 0 };
        let start = pace.now + 1.0;
        let (mut free, mut last, mut told, mut drawn) = (0.0f64, pace.now, vec![], 0);
        let display = at(0.0).display;
        for refresh in 0..(1000.0 * seconds / display) as u32 {
            let since = refresh as f64 * display;
            let (now, c) = (start + since, at(since / 1000.0));
            // The browser asks for no picture while the processor is at the last one, or more than one waits for the card
            if now < last + c.processor || free > now + 1.5 * display || !pace.due(now) {
                continue;
            }
            flown.shown.push((since, pace.level(), pace.scale, now - last));
            last = now;
            drawn += 1;
            let wobble = 0.94 + 0.04 * (drawn % 4) as f64; // The far shadows come round by turns
            let cost = c.card * wobble * COST[pace.level() as usize] * (0.35 + 0.65 * pace.scale * pace.scale);
            free = free.max(now) + cost;
            pace.worked(c.processor);
            told.push((free, cost, flown.changes));
            told.retain(|&(done, cost, then)| {
                if done <= now && then == flown.changes && c.tells {
                    pace.took(cost);
                }
                done > now
            });
            flown.changes += pace.keep() as usize;
        }
        flown
    }

    fn of(card: f64) -> Computer {
        Computer { card, processor: 3.0, display: SIXTY, tells: true }
    }

    #[test]
    fn a_quick_card_goes_to_the_best_and_stays() {
        let mut pace = Pace::new(None, Level::Low, 1.0, true);
        let flown = fly(&mut pace, 20.0, |_| of(4.0));
        assert!(pace.level() == Level::High && pace.scale > 0.95 && flown.changes < 4, "{} {}", pace.scale, flown.changes);
        assert!(flown.after(0.5).1 < 17.0);
    }

    #[test]
    fn a_slow_card_is_even_within_a_second() {
        for card in [35.0, 50.0] {
            let mut pace = Pace::new(None, Level::High, 1.0, true);
            let flown = fly(&mut pace, 60.0, |_| of(card));
            let (rate, longest) = flown.after(1.5);
            assert!(rate > 29.0 && longest < 51.0 && pace.level() == Level::Low && flown.changes < 8, "{card}: {rate} {longest} {} {}", pace.scale, flown.changes);
            assert!(pace.slow());
        }
    }

    #[test]
    fn a_card_held_back_for_a_while() {
        let mut pace = Pace::new(None, Level::High, 1.0, true);
        let flown = fly(&mut pace, 60.0, |t| of(if (15.0..35.0).contains(&t) { 26.0 } else { 6.0 }));
        assert!(pace.level() == Level::High && pace.scale > 0.75, "{}", pace.scale);
        let held: Vec<_> = flown.shown.iter().filter(|s| (16000.0..35000.0).contains(&s.0)).collect();
        assert!(held.iter().all(|s| s.1 == Level::Low), "down within a second");
        assert!(held.iter().filter(|s| s.3 > 1.4 * SIXTY).count() < held.len() / 20 || held.iter().all(|s| s.3 < 51.0));
        assert!(flown.shown.iter().filter(|s| s.0 > 42000.0).all(|s| s.1 == Level::High), "and back within some seconds");
        assert!(flown.changes < 14, "{}", flown.changes);
    }

    #[test]
    fn a_card_that_tells_nothing() {
        for (card, rate) in [(4.0, 59.0), (45.0, 29.0)] {
            let mut pace = Pace::new(None, Level::Medium, 1.0, false);
            let flown = fly(&mut pace, 90.0, |_| Computer { tells: false, ..of(card) });
            let (got, _) = flown.after(3.0);
            assert!(got > 0.95 * rate, "{card}: {got}, {} {}", pace.scale, flown.changes);
            assert!(flown.changes < 14, "{card}: {}", flown.changes);
            assert!(card > 40.0 || pace.level() == Level::High);
        }
    }

    #[test]
    fn a_slow_processor_costs_pictures_and_not_their_size() {
        for tells in [true, false] {
            let mut pace = Pace::new(None, Level::High, 1.0, tells);
            let flown = fly(&mut pace, 30.0, |_| Computer { processor: 20.0, tells, ..of(5.0) });
            assert!(pace.level() == Level::High && pace.scale > 0.85, "{tells}: {:?} {}", pace.level(), pace.scale);
            let (rate, longest) = flown.after(5.0);
            assert!((29.0..31.0).contains(&rate) && longest < 34.0, "{tells}: {rate} {longest}");
        }
    }

    #[test]
    fn the_visitor_s_own_level_stays_and_a_quick_display_gets_an_even_part() {
        let mut pace = Pace::new(Some(Level::High), Level::High, 1.0, true);
        let flown = fly(&mut pace, 20.0, |_| of(20.0));
        assert!(flown.shown.iter().all(|s| s.1 == Level::High) && flown.after(2.0).0 > 29.0);
        for (display, rate) in [(1000.0 / 144.0, 72.0), (1000.0 / 120.0, 60.0), (1000.0 / 240.0, 80.0)] {
            let mut pace = Pace::new(None, Level::High, 1.0, true);
            let got = fly(&mut pace, 10.0, |_| Computer { display, ..of(3.0) }).after(2.0);
            assert!((got.0 - rate).abs() < 2.0 && got.1 < 1500.0 / rate, "{display}: {got:?}");
        }
    }
}
