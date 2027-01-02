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
