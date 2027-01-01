//! Which picture this computer can draw in time: a level, a size, and sixty or thirty a second, by how long the last ones took.
//!
//! The levels make a ladder; within a rung the size changes, and at its end the rung. Down when the pictures come late, by how long the graphics
//! card takes for them. Its time alone is no reason: a card with little to do lowers its clock until it takes just as long as it may. For the same
//! reason it goes up not only where there is room, but tries it now and then; and waits longer each time that this was a mistake: so it settles.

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
/// What a picture costs at each level, of the same size, over the low one's: measured on an Intel UHD and an RTX 4090 (ultra guessed).
const COST: [f64; 4] = [1.0, 2.2, 2.4, 4.0];
/// Share of a picture's cost at full size that does not go with its size: shadows, sky, and what is done for each pixel of the canvas.
const FIXED: f64 = 0.2;
/// Of the time between two pictures, how much the graphics card may take: the browser needs it too, and pictures differ.
const ROOM: f64 = 0.8;
/// How long after a change it may go up [ms], at first and at most: a visitor sees each change.
const PATIENCE: (f64, f64) = (10000.0, 300000.0);
/// For so long after the start it looks for its place, and is less patient [ms].
const START: f64 = 2500.0;
const EAGER: f64 = 800.0;
/// The most that it goes up by at once, on a rung.
const STEP: f64 = 1.25;
/// Where there seems to be no room, after how many times the patience it tries all the same, and by how much larger a picture.
const TRY: (f64, f64) = (1.5, 1.15);
/// Share of the time lost to late pictures at which it goes down at once: over so many of the last, but at least so many ms of them.
const AT_ONCE: (f64, usize, f64) = (0.3, 60, 600.0);
/// And the one that it bears for no longer than so many pictures. Another program may have the card for half a second: that is neither.
const BORNE: (f64, usize) = (0.12, 180);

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
    now: f64,
    first: Option<f64>,
    last: Option<f64>,
    changed: f64,
    /// When it went up last, and from where.
    raised: f64,
    before: (usize, f64),
    /// Where there is room, and for a try where there seems to be none; and which of them the last was.
    patience: [f64; 2],
    tried: usize,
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
        Self { ladder, at, scale: most, most, told, times: vec![], gaps: vec![], work: 0.0, busy: false, now: 0.0, first: None, last: None, changed: 0.0, raised: f64::NEG_INFINITY, before: (0, 0.0), patience: [PATIENCE.0, TRY.0 * PATIENCE.0], tried: 0, changes: 0 }
    }

    /// The picture is drawn at this size for now, and tried from there.
    pub fn from_size(mut self, scale: f64) -> Self {
        self.scale = scale;
        self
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
        if gap > 1500.0 {
            self.begin_anew(); // It was away
        } else if gap > 0.0 {
            self.gaps.push(gap);
        }
        self.last = Some(now);
        true
    }
    /// The graphics card took so long for a picture as it is drawn now [ms]. Firefox at times says 0, and so nothing.
    pub fn took(&mut self, ms: f64) {
        self.told = ms > 0.0;
        self.times.push(ms);
    }
    /// The processor took so long for one [ms].
    pub fn worked(&mut self, ms: f64) {
        self.work += (ms.min(40.0) - self.work) * 0.2; // (One hitch is not enough)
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

    /// Share of the time of the last `n` pictures that was lost by those that came late. (Of the time, not of their number: Firefox says so seldom
    /// that pictures are done that a slow card's come in bursts with long gaps.) The longest is left out: one is a hitch, of another program or the browser.
    fn late(&self, n: usize) -> f64 {
        let (last, wait) = (&self.gaps[self.gaps.len().saturating_sub(n)..], self.wait(self.at));
        let hitch = last.iter().fold(0.0f64, |a, &g| a.max(g));
        let lost = |g: f64| if g > 1.4 * wait { g - wait } else { 0.0 };
        (last.iter().map(|&g| lost(g)).sum::<f64>() - lost(hitch)) / (last.iter().sum::<f64>() - hitch).max(1.0)
    }
    /// The graphics card's time for a picture [ms], once there are enough of them to say: the middle one of the last `n`, as
    /// another program may have had the card in the middle of a pass. Where it does not tell, the pace has to do: late, it is what passes between two
    /// pictures; in time, there may be some room.
    fn cost(&self, n: usize) -> Option<f64> {
        if self.told {
            let mut last = self.times.get(2..)?.iter().rev().take(n).copied().collect::<Vec<_>>(); // The first two pay for the change
            last.sort_by(f64::total_cmp);
            return (last.len() >= 4).then(|| last[last.len() / 2]);
        }
        let wait = self.wait(self.at);
        let mean = self.gaps.iter().rev().take(60).sum::<f64>() / self.gaps.len().clamp(1, 60) as f64;
        Some(if self.late(60) > BORNE.0 { mean.min(1.6 * wait) } else { ROOM * wait })
    }

    /// The size at which a picture that costs `cost` now would take `share` of the time that another rung has. May be over the most, or 0.
    fn fits(&self, cost: f64, at: usize, share: f64) -> f64 {
        let cost_of = |level: Level| COST[level as usize];
        let full = cost / (FIXED + (1.0 - FIXED) * self.scale * self.scale) * cost_of(self.ladder[at].level) / cost_of(self.level());
        ((share * self.wait(at) / full - FIXED) / (1.0 - FIXED)).max(0.0).sqrt()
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
        let share = 0.8 * ROOM;
        (lowest..self.ladder.len()).rev().map(|at| (at, self.fits(cost, at, share))).find(|&(at, scale)| at == lowest || scale >= self.ladder[at].enter * self.most).unwrap_or((lowest, self.scale))
    }

    /// Before the first picture is shown: the best for what a picture costs [ms]. Whether that is another than now.
    pub fn choose(&mut self, cost: f64) -> bool {
        let (at, scale) = self.best(cost, 1); // Not thirty a second before sixty have been seen to fail
        self.go(at, scale)
    }

    /// Once a picture: whether the level or the size are others from here on.
    pub fn keep(&mut self) -> bool {
        let Some(cost) = self.cost(12) else { return false };
        let (now, wait) = (self.now, self.wait(self.at));
        let (since, long) = (now - self.changed, self.gaps.iter().sum::<f64>());
        let start = now - *self.first.get_or_insert(now) < START;
        let risen = now - self.raised < 5000.0;
        let late = self.gaps.len() >= 6
            && (long > AT_ONCE.2 && self.late(AT_ONCE.1) > AT_ONCE.0
                || self.gaps.len() >= BORNE.1 * 2 / 3 && self.late(BORNE.1) > BORNE.0
                || self.told && self.gaps.len() >= 2 * AT_ONCE.1 && self.late(AT_ONCE.1) > 0.05 && self.cost(45) > Some(wait));
        if late {
            let cost = self.cost(6).unwrap_or(cost); // As it is now
            if cost < 0.5 * wait || self.work > 0.7 * wait.max(cost) {
                return false; // Not the picture's fault: the processor's, or another program's
            }
            if risen {
                self.patience[self.tried] = (3.0 * self.patience[self.tried]).min(PATIENCE.1);
                self.raised = f64::NEG_INFINITY;
                return self.go(self.before.0, self.before.1);
            }
            let fits = |at: usize| self.fits(cost, at, ROOM.min(0.85 * cost / wait));
            // To thirty a second only from the bottom of sixty: another program's work may look like a card far too slow
            let bottom = self.at == 0 || self.at == 1 && self.scale <= 1.05 * self.ladder[1].least * self.most;
            let lowest = !bottom as usize;
            let at = (lowest..=self.at).rev().find(|&at| fits(at) >= self.ladder[at].least * self.most).unwrap_or(lowest);
            return self.go(at, fits(at));
        }
        let patience = if start { [EAGER; 2] } else { self.patience };
        if since < patience[0].min(patience[1]) || self.late(AT_ONCE.1) > 0.02 {
            return false;
        }
        let worth = |(at, scale): (usize, f64)| at > self.at || scale.min(self.most) > 1.1 * self.scale || scale >= self.most && self.scale < 0.97 * self.most;
        let sure = self.best(cost, self.at);
        let kind = !worth(sure) as usize;
        if since < patience[kind] || kind == 1 && start && self.told {
            return false;
        }
        let better = if kind == 0 {
            sure
        } else if self.scale < 0.97 * self.most && !self.ladder[self.at].thirty {
            (self.at, TRY.1 * self.scale)
        } else {
            let next = self.at + 1;
            let Some(rung) = self.ladder.get(next) else { return false };
            (next, rung.least * self.most)
        };
        let (at, scale) = better;
        self.tried = kind;
        (self.raised, self.before) = (now, (self.at, self.scale));
        self.go(at, if at == self.at && cost > 0.45 * wait { scale.min(STEP * self.scale) } else { scale })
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
        self.at == 0 && !self.busy && self.gaps.len() > 60 && self.rate() < 40.0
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
        /// With little to do, the card's clock goes down until a picture takes so long.
        lazy: f64,
        /// The browser says ten times a second what is done, and only holds back once a picture is older than 180 ms.
        coarse: bool,
    }

    struct Flown {
        /// Moment, level, size, and the time since the last picture, of each.
        shown: Vec<(f64, Level, f64, f64)>,
        changes: usize,
        slow: bool,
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
        let mut flown = Flown { shown: vec![], changes: 0, slow: false };
        let start = pace.now + 1.0;
        let (mut free, mut last, mut told, mut drawn) = (0.0f64, pace.now, vec![], 0);
        let mut waiting = vec![];
        let display = at(0.0).display;
        for refresh in 0..(1000.0 * seconds / display) as u32 {
            let since = refresh as f64 * display;
            let (now, c) = (start + since, at(since / 1000.0));
            // The browser asks for no picture while the processor is at the last one, or more than one waits for the card
            waiting.retain(|&(_, done): &(f64, f64)| done > (now / 100.0).floor() * 100.0);
            let full = if c.coarse { waiting.first().is_some_and(|w| now - w.0 > 180.0) } else { free > now + 1.5 * display };
            if now < last + c.processor || full || !pace.due(now) {
                continue;
            }
            flown.shown.push((since, pace.level(), pace.scale, now - last));
            last = now;
            drawn += 1;
            let wobble = 0.94 + 0.04 * (drawn % 4) as f64; // The far shadows come round by turns
            let cost = c.card * wobble * COST[pace.level() as usize] * (0.35 + 0.65 * pace.scale * pace.scale);
            let cost = cost.max(c.lazy * wobble);
            free = free.max(now) + cost;
            waiting.push((now, free));
            pace.worked(c.processor);
            told.push((free, cost, flown.changes));
            told.retain(|&(done, cost, then)| {
                if done <= now && then == flown.changes && c.tells {
                    pace.took(cost);
                }
                done > now
            });
            flown.slow |= pace.slow();
            flown.changes += pace.keep() as usize;
        }
        flown
    }

    /// After the first two seconds no change within ten of another, but back from a try that failed.
    fn calm(flown: &Flown) -> bool {
        let at: Vec<f64> = flown.shown.windows(2).filter(|w| w[1].0 > 2500.0 && (w[0].1, w[0].2) != (w[1].1, w[1].2) && w[1].2 > w[0].2).map(|w| w[1].0).collect();
        at.windows(2).all(|w| w[1] - w[0] > 9500.0)
    }

    fn of(card: f64) -> Computer {
        Computer { card, processor: 3.0, display: SIXTY, tells: true, lazy: 0.0, coarse: false }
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
            assert!(flown.slow == (card > 40.0));
        }
    }

    #[test]
    fn a_card_held_back_for_a_while() {
        let mut pace = Pace::new(None, Level::High, 1.0, true);
        let flown = fly(&mut pace, 60.0, |t| of(if (15.0..35.0).contains(&t) { 26.0 } else { 6.0 }));
        assert!(pace.level() == Level::High && pace.scale > 0.75, "{:?}", flown.shown.windows(2).filter(|w| (w[0].1, w[0].2) != (w[1].1, w[1].2)).map(|w| (w[1].0, w[1].1, w[1].2)).collect::<Vec<_>>());
        let held: Vec<_> = flown.shown.iter().filter(|s| (16500.0..35000.0).contains(&s.0)).collect();
        assert!(held.iter().all(|s| s.1 == Level::Low), "down in little more than a second");
        assert!(held.iter().filter(|s| s.3 > 1.4 * SIXTY).count() < held.len() / 20 || held.iter().all(|s| s.3 < 51.0));
        assert!(flown.shown.iter().filter(|s| s.0 > 55000.0).all(|s| s.1 == Level::High), "and back in a while");
        assert!(flown.changes < 14, "{}", flown.changes);
    }

    /// Another program has the card for half a second, once every ten: no reason for a plainer picture.
    #[test]
    fn a_hitch_changes_nothing() {
        let mut pace = Pace::new(None, Level::High, 1.0, true);
        let flown = fly(&mut pace, 60.0, |t| of(if t % 10.0 > 9.0 && t % 10.0 < 9.018 { 480.0 } else { 6.0 }));
        assert!(flown.after(5.0).1 > 450.0 && flown.shown.iter().all(|s| s.1 == Level::High && s.2 > 0.99), "{} changes", flown.changes);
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
    fn a_card_that_lowers_its_clock() {
        let mut pace = Pace::new(None, Level::High, 1.0, true);
        let flown = fly(&mut pace, 60.0, |_| Computer { lazy: 14.0, ..of(4.0) });
        assert!(pace.level() == Level::High && pace.scale > 0.95 && flown.changes == 0, "{} {}", pace.scale, flown.changes);
        let mut pace = Pace::new(None, Level::Low, 0.8, true);
        fly(&mut pace, 180.0, |_| Computer { lazy: 14.0, ..of(4.0) });
        assert!(pace.level() == Level::High, "{:?} {}", pace.level(), pace.scale);
    }

    /// As the Intel UHD was seen to be: it holds 0.7 of the size, or a little more; its clock goes down with less to do; another program takes it
    /// for 0.4 s now and then; and before the start it seemed twice as slow.
    #[test]
    fn graphics_in_a_processor_do_not_swing() {
        for tells in [true, false] {
            let mut pace = Pace::new(None, Level::Low, 1.0, tells);
            pace.choose(50.0);
            let flown = fly(&mut pace, 120.0, |t| Computer { tells, lazy: if t % 11.0 < 0.4 { 30.0 } else { 13.6 }, ..of(22.0) });
            assert!(calm(&flown) && flown.changes < 12, "{tells}: {} {:?}", flown.changes, flown.shown.windows(2).filter(|w| w[0].2 != w[1].2).map(|w| (w[1].0, w[1].2)).collect::<Vec<_>>());
            assert!(flown.after(20.0).0 > 57.0, "{tells}: {:?} {}", flown.after(20.0), pace.scale);
        }
    }

    #[test]
    fn firefox_with_a_slow_card() {
        for card in [16.0, 50.0] {
            let mut pace = Pace::new(None, Level::High, 1.0, false);
            let flown = fly(&mut pace, 60.0, |_| Computer { tells: false, coarse: true, ..of(card) });
            let ((rate, _), wanted) = (flown.after(4.0), if card < 20.0 { 57.0 } else { 27.0 });
            assert!(rate > wanted && pace.level() < Level::High && flown.changes < 14, "{card}: {rate} {:?} {} {}", pace.level(), pace.scale, flown.changes);
        }
    }

    #[test]
    fn a_card_shared_at_the_start_comes_back_to_high() {
        let mut pace = Pace::new(None, Level::Low, 1.0, true);
        let flown = fly(&mut pace, 120.0, |t| if t < 12.0 { of(22.0) } else { Computer { lazy: 5.7, ..of(4.0) } });
        let high = flown.shown.iter().find(|s| s.0 > 12000.0 && s.1 == Level::High).map(|s| s.0 / 1000.0);
        assert!(high.is_some_and(|at| at < 60.0) && pace.level() == Level::High, "{high:?}");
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
