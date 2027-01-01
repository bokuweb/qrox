//! Sequence-local, one-shot confidence floor for the next learned draft.
#[derive(Default)]
pub(super) struct Rejection {
    pending: bool,
}

impl Rejection {
    pub fn verified(&mut self, proposed: usize, accepted: usize) {
        self.pending = accepted < proposed;
    }

    // Consume even when the next proposal ends in a scalar bypass.
    pub fn take_floor(&mut self, pct: u8) -> f32 {
        if std::mem::take(&mut self.pending) {
            f32::from(pct) / 100.
        } else {
            0.
        }
    }
}

#[test]
fn partial_match_arms_only_one_draft() {
    let mut state = Rejection::default();
    assert_eq!(state.take_floor(50), 0.);
    state.verified(3, 2);
    assert_eq!(state.take_floor(50), 0.5);
    assert_eq!(state.take_floor(50), 0.);
    state.verified(2, 2);
    assert_eq!(state.take_floor(50), 0.);
    state.verified(1, 0);
    assert_eq!(state.take_floor(0), 0.);
}
