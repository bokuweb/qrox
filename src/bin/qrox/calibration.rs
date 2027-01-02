//! First-proposal calibration for a single generation. Never uses future labels.
#[derive(Default)]
pub(super) struct Calibration {
    errors: [f32; 8],
    next: usize,
}

impl Calibration {
    pub fn observe(&mut self, score: f32, matched: bool) {
        self.errors[self.next] = score - f32::from(matched);
        self.next = (self.next + 1) % self.errors.len();
    }

    // Four neutral observations and zero initial errors damp short streaks.
    // Keep exact zero/one thresholds pinned (disabled or hard gates).
    pub fn adjust<const N: usize>(&self, thresholds: [f32; N]) -> [f32; N] {
        let delta = self.errors.iter().sum::<f32>() / 12.;
        thresholds.map(|p| {
            if p == 0. || p == 1. {
                p
            } else {
                (p + delta).clamp(0.0001, 0.9999)
            }
        })
    }
}

#[test]
fn misses_raise_floors_and_expire_after_eight_verified_attempts() {
    let mut c = Calibration::default();
    let gates = [0., 0.7, 0.8, 1.];
    assert_eq!(c.adjust(gates), gates);
    c.observe(0.6, false);
    let raised = c.adjust(gates);
    assert_eq!(raised[0], 0.);
    assert_eq!(raised[3], 1.);
    assert!((raised[1] - 0.75).abs() < 1e-6);
    for _ in 0..8 {
        c.observe(0.7, true);
    }
    assert!((c.adjust(gates)[1] - 0.5).abs() < 1e-6);
}

// Compare one scalar correction with a two-column verification that
// commits 1+p tokens in expectation. Short medians limit cold-start noise.
#[derive(Default)]
pub(super) struct PairPrice {
    samples: [[u64; 5]; 2],
    count: [usize; 2],
}

impl PairPrice {
    pub fn record(&mut self, pair: bool, time: std::time::Duration) {
        let i = usize::from(pair);
        let ns = time.as_nanos().min(u64::MAX as u128) as u64;
        if ns > 0 {
            self.samples[i][self.count[i] % 5] = ns;
            self.count[i] += 1;
        }
    }

    pub fn floor(&self) -> f32 {
        if self.count.iter().any(|&n| n < 3) {
            return 0.;
        }
        let [scalar, pair] = std::array::from_fn(|i| {
            let mut times = self.samples[i];
            let n = self.count[i].min(5);
            times[..n].sort_unstable();
            times[n / 2] as f64
        });
        (pair / scalar - 1.).clamp(0., 1.) as f32
    }
}

#[test]
fn pair_price_ignores_cold_outlier_and_expires_slow_pairs() {
    use std::time::Duration;
    let mut window = PairPrice::default();
    for ms in [500, 10, 10] {
        window.record(false, Duration::from_millis(ms));
    }
    for ms in [300, 18] {
        window.record(true, Duration::from_millis(ms));
    }
    assert_eq!(window.floor(), 0.);
    window.record(true, Duration::from_millis(18));
    assert_eq!(window.floor(), 0.8);
    for _ in 0..3 {
        window.record(true, Duration::from_millis(9));
    }
    assert_eq!(window.floor(), 0.);
}
