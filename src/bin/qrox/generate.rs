//! CPU greedy decoder. Weights are retained while caches are private to each sequence.
mod budget;
use budget::{mtp_rest, next_mtp_depth, LearnedPause};
mod dflash;
mod fields;
mod mtp;
#[cfg(test)]
mod reads;
mod rejection;
mod calibration;
use super::*;
use crate::{gguf::Ngrams, ple, qsa};
use std::{fs::File, io::BufReader, time::Duration};

#[cfg(unix)]
fn usage() -> io::Result<libc::rusage> {
    let mut r = std::mem::MaybeUninit::uninit();
    // SAFETY: getrusage initializes the entire output on success.
    unsafe {
        if libc::getrusage(libc::RUSAGE_SELF, r.as_mut_ptr()) != 0 {
            return Err(io::Error::last_os_error());
        }
        Ok(r.assume_init())
    }
}
#[cfg(unix)]
fn report_usage(phase: &str, a: &libc::rusage, b: &libc::rusage, wall: Duration) {
    let seconds = |t: libc::timeval| t.tv_sec as f64 + t.tv_usec as f64 * 1e-6;
    let cpu = seconds(b.ru_utime) - seconds(a.ru_utime) + seconds(b.ru_stime) - seconds(a.ru_stime);
    let cores = cpu / wall.as_secs_f64().max(1e-9);
    let peak = b.ru_maxrss as f64
        / if cfg!(target_os = "macos") {
            1048576.
        } else {
            1024.
        };
    println!(
        "usage={phase} minor={} major={} cpu_ms={:.2} cores={cores:.2} process_peak_mib={peak:.1}",
        b.ru_minflt - a.ru_minflt,
        b.ru_majflt - a.ru_majflt,
        cpu * 1000.
    );
}

thread_local! {
    static SKIPPED_INPUTS: std::cell::Cell<usize> = const {std::cell::Cell::new(0)};
    static BORROW_PAIR: std::cell::Cell<bool> = const {std::cell::Cell::new(false)};
    static BORROW_CALLS: std::cell::Cell<usize> = const {std::cell::Cell::new(0)};
}
// The decoder drives layers serially on its pool thread. Process-wide
// counters include the Rayon workers that complete each synchronous FFN.
#[cfg(unix)]
thread_local! {
    static FFN_FAULTS: std::cell::Cell<Option<(i64,i64,usize)>> = const {std::cell::Cell::new(None)};
}
#[cfg(unix)]
pub(super) struct FaultSample(Option<libc::rusage>);
#[cfg(unix)]
impl FaultSample {
    pub(super) fn begin() -> Self {
        Self(FFN_FAULTS.get().and_then(|_| usage().ok()))
    }
}
#[cfg(unix)]
impl Drop for FaultSample {
    fn drop(&mut self) {
        if let Some(a) = &self.0 {
            if let (Some((minor, major, n)), Ok(b)) = (FFN_FAULTS.get(), usage()) {
                FFN_FAULTS.set(Some((
                    minor + (b.ru_minflt - a.ru_minflt) as i64,
                    major + (b.ru_majflt - a.ru_majflt) as i64,
                    n + 1,
                )));
            }
        }
    }
}
#[cfg(unix)]
fn report_faults(phase: &str) {
    if let Some((minor, major, n)) = FFN_FAULTS.get() {
        println!("ffn_usage={phase} calls={n} minor={minor} major={major}");
        FFN_FAULTS.set(Some((0, 0, 0)));
    }
}

// Compare wall time per committed token, including verification and cache repair.
#[derive(Default)]
struct DraftRate {
    loss_pause: bool,
    bank_savings: bool,
    saved_ns: f64,
    spent_ns: f64,
    covered_windows: usize,
    early: bool,
    early_pauses: usize,
    first_sample: Option<(usize, f64, f64)>,
    plain_ns: f64,
    verify_ns: f64,
    tokens: usize,
    batches: usize,
    backoff: usize,
    pauses: usize,
}

impl DraftRate {
    fn plain(&mut self, lanes: usize, elapsed: Duration) {
        let ns = elapsed.as_nanos() as f64 / lanes as f64;
        self.plain_ns = if self.plain_ns == 0.0 {
            ns
        } else {
            (self.plain_ns * 7.0 + ns) / 8.0
        };
    }

    // A bypass still ran the MTP drafter, so charge the whole step to
    // speculation. Only unassisted tokens can establish a plain baseline.
    fn scalar(&mut self, lanes: usize, elapsed: Duration, bypass: bool) -> usize {
        if bypass {
            debug_assert_eq!(lanes, 1);
            self.verify([1], elapsed)
        } else {
            self.plain(lanes, elapsed);
            0
        }
    }

    fn verify<const N: usize>(&mut self, keep: [usize; N], elapsed: Duration) -> usize {
        // Compare useful tokens, including corrections. The shortest row
        // sets the cursor advance, but other rows can commit more tokens.
        let committed = keep.into_iter().sum::<usize>();
        if self.early && self.first_sample.is_none() {
            self.first_sample = Some((
                committed,
                self.plain_ns * committed as f64,
                elapsed.as_nanos() as f64,
            ));
        }
        self.verify_ns += elapsed.as_nanos() as f64;
        self.tokens += committed;
        self.batches += 1;
        // Do not let a timing spike veto a successful draft. Only cut
        // short a losing window with at most two commits per lane and
        // at least one full plain step of excess work.
        let early = (self.early || (self.loss_pause && self.batches == 2))
            && self.batches < 3
            && self.plain_ns > 0.
            && committed <= 2 * N
            && self.verify_ns >= self.saved_ns + self.plain_ns * (self.tokens + N) as f64;
        if !early && self.batches < 3 {
            return 0;
        }
        let loss = self.verify_ns - self.plain_ns * self.tokens as f64;
        let slow = self.plain_ns > 0.0 && loss > self.saved_ns;
        let uncovered = loss - self.saved_ns;
        if self.bank_savings {
            // At most one three-step window of plain work can pay for
            // later misses. A sustained slowdown must still trigger a pause.
            self.spent_ns += loss.max(0.).min(self.saved_ns);
            self.covered_windows += usize::from(loss > 0. && !slow && self.plain_ns > 0.);
            self.saved_ns = (self.saved_ns - loss).clamp(0., 3. * self.plain_ns * N as f64);
        }
        self.batches = 0;
        self.tokens = 0;
        self.verify_ns = 0.0;
        if slow {
            self.pauses += 1;
            self.early_pauses += usize::from(early);
            self.backoff = (2 * self.backoff).clamp(if early { 24 } else { 12 }, 96);
            if self.loss_pause {
                // Price a losing window in scalar steps. Spread its uncovered
                // cost over 20 times that work before probing again (5% target).
                // Keep the existing ceiling so a later easy span gets a retry.
                let rest = (20. * uncovered / (self.plain_ns * N as f64)).ceil() as usize;
                self.backoff = self.backoff.max(rest.min(96));
            }
            self.backoff
        } else {
            self.backoff = 0;
            0
        }
    }
}

enum Block {
    Gdn(Linear<gdn::Layer>),
    Qsa(Linear<qsa::Layer>),
}
#[derive(Clone, Copy)]
struct Execution {
    replay_prefill: Option<usize>,
    replay_range: (usize, usize),
    replay_layers: (usize, usize),
    grouped: bool,
    wide: bool,
    prefill120: bool,
    prefill480: bool,
    prefill240: bool,
    prefill_tail: bool,
    pool_tails: bool,
    pool_attn: bool,
    pool_partial: bool,
    ffn36: bool,
    six12: bool,
    six12_resume: bool,
    six12_prompt: bool,
    six12_retry: bool,
    six12_retry_wide: bool,
    six12_retry_sync: bool,
    six12_retry_span: bool,
    six12_retry_period: bool,
    verify72: bool,
    verify_probe: Option<bool>,
    plan_tail: bool,
    qsa_parallel: bool,
    qsa_rows: bool,
    causal_rows: bool,
    batch_heads: bool,
    skip_index: bool,
    share_keys: bool,
    four_keys: bool,
    index_four: bool,
    share_values: bool,
    gdn_fused: bool,
    gdn_memo: bool,
    pipeline: bool,
    pipeline32: bool,
    pipeline6: bool,
    lazy_recovery: bool,
    after_first: bool,
    temporal: bool,
    temporal6: bool,
    stripe: bool,
    lookup: bool,
    draft36: bool,
    draft72: bool,
    resume72: bool,
    adaptive: bool,
    draft_overlap: bool,
    retry: bool,
    rate_guard: bool,
    mtp_loss_pause: bool,
    early_rate: bool,
    mtp_savings: bool,
    margin_guard: bool,
    skip_weak_first: bool,
    adaptive_pause: bool,
    trim_draft: bool,
    trim_inputs: bool,
    dflash_cap2: bool,
    dflash_cap3: bool,
    dflash_prefix3: bool,
    dflash_adaptive_width: bool,
    dflash_route_width: bool,
    dflash_conservative: bool,
    dflash_score_prefix: bool,
    dflash_suffix: bool,
    trim_head: bool,
    trim_head_mix: bool,
    reject_head: bool,
    probe_head: bool,
    pair_head: u16,
    trim_columns: bool,
    verify_live: usize,
    live_gdn: bool,
    live_qsa: bool,
    bridge: bool,
    pack_fc: bool,
    live_context: bool,
    draft_history: usize,
    learned: bool,
    // Tokens drafted per verification by the MTP layer. Zero disables it.
    mtp: usize,
    mtp_reject_pct: u8,
    mtp_confidence: mtp::Confidence,
    mtp_tail_pause: bool,
    mtp_bias: bool,
    mtp_joint_ffn: bool,
    mtp_draft_run: bool,
    mtp_run_cap: bool,
    mtp_run_probe: bool,
    adaptive_mtp: bool,
    mtp_chain_gate: bool,
    mtp_chain_fast: bool,
    mtp_probe_guard: bool,
    mtp_chain_probe: bool,
    mtp_backoff: bool,
    mtp_flex: bool,
    mtp_pair_price: bool,
    mtp_calibrate: bool,
    mtp_first_window: bool,
    mtp_pair_bands: bool,
    mtp_weak_history: bool,
    mtp_novel_floor: bool,
    mtp_cold_pause: bool,
    mtp_cold_copy: bool,
    mtp_weak_window: bool,
    mtp_single_window: bool,
    mtp_low_window: bool,
    mtp_cost_guard: bool,
    mtp_expert_guard: bool,
    mtp_end: bool,
    mtp_history_tail: bool,
    mtp_copy_min: usize,
    mtp_copy_wide: bool,
    mtp_copy_history: bool,
    mtp_plan_first: bool,
    mtp_plan_panel: bool,
    mtp_defer_plan: bool,
    mtp_short_key: bool,
    mtp_record: bool,
    cold_guard: bool,
    draft_tail: bool,
    short_tail: bool,
    skew: bool,
    group_four: bool,
    finished: [bool; 6],
    catchup: bool,
    resync: bool,
    span: bool,
    lookup_first: bool,
    template: bool,
    template_only: bool,
    example: bool,
    online_example: bool,
    predict_wrapper: bool,
    first_copy: bool,
    short_suffix: bool,
    records: bool,
    fields: bool,
    columns: bool,
    reuse: bool,
    direct: bool,
    parallel_mix: bool,
    parallel_ple: bool,
    live_ple: bool,
    ple_cache: bool,
    prefix: bool,
    branches: Option<bool>,
    tiled_head: bool,
    verify36: Verification,
    prune: bool,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
enum Verification {
    #[default]
    Separate,
    Joint,
    Stream,
}
struct Model {
    drafter: Option<dflash::Weights>,
    mtp: Option<mtp::Weights>,
    pieces: fields::Pieces,
    layers: Vec<Block>,
    ple: ple::Layer,
    cfg: Ngrams,
    idx: Index,
    tab: Index,
    head: Mix,
    out: Matrix,
    coarse: Option<crate::coarse::Head>,
    mtp_coarse: Option<crate::coarse::Proposal>,
    #[cfg(all(
        target_arch = "x86_64",
        target_feature = "avx512vnni",
        target_feature = "avx512vl",
        target_feature = "f16c",
        target_feature = "fma"
    ))]
    pair_lanes: bool,
    #[cfg(all(
        target_arch = "x86_64",
        target_feature = "avx512vnni",
        target_feature = "avx512vl",
        target_feature = "f16c",
        target_feature = "fma"
    ))]
    head_lanes: Option<Vec<qrox::q8::Lanes<64>>>,
    #[cfg(all(
        target_arch = "x86_64",
        target_feature = "avx512vnni",
        target_feature = "avx512vl",
        target_feature = "f16c",
        target_feature = "fma"
    ))]
    head16: Option<(Vec<qrox::q8::Head16>, bool)>,
}
const Q6_OPTIONS: [&str; 7] = [
    "QROX_Q6_FOLD",
    "QROX_Q6_FUSED",
    "QROX_Q6_PACKED",
    "QROX_Q6_CENTERED",
    "QROX_Q6_BLOCKS4",
    "QROX_Q6_LANES16",
    "QROX_EXPERT8",
];

// Keep explicit comparisons independent of the host tuning.
fn q6_default(amd_vnni: bool, configured: impl Fn(&str) -> bool) -> &'static str {
    if amd_vnni && !Q6_OPTIONS.into_iter().any(configured) {
        "1"
    } else {
        "0"
    }
}

#[test]
fn automatic_q6_respects_overrides() {
    assert_eq!(q6_default(false, |_| false), "0");
    assert_eq!(q6_default(true, |_| false), "1");
    for option in Q6_OPTIONS {
        assert_eq!(q6_default(true, |name| name == option), "0");
    }
}

// Only select the four-block reduction for short, fixed MTP on the
// measured worker count. Explicit projection comparisons take precedence.
fn auto_single45(
    workers: usize,
    amd_q6_mtp: bool,
    drafts: &[usize],
    configured: impl Fn(&str) -> bool,
) -> bool {
    workers == 4
        && amd_q6_mtp
        && matches!(drafts, [1 | 2])
        && !["QROX_SINGLE45", "QROX_FIXED_Q4", "QROX_FIXED_Q5", "QROX_Q45_PLANES"]
            .into_iter()
            .any(configured)
}

#[test]
fn single45_preserves_explicit_projections_and_unmeasured_widths() {
    for width in [1, 2] {
        assert!(auto_single45(4, true, &[width], |_| false));
    }
    for drafts in [&[0][..], &[3], &[5], &[1, 2]] {
        assert!(!auto_single45(4, true, drafts, |_| false));
    }
    assert!(!auto_single45(32, true, &[1], |_| false));
    assert!(!auto_single45(4, false, &[1], |_| false));
    for key in ["QROX_SINGLE45", "QROX_FIXED_Q4", "QROX_FIXED_Q5", "QROX_Q45_PLANES"] {
        assert!(!auto_single45(4, true, &[1], |name| name == key));
    }
}

// Only choose the measured four-worker layout for a fixed one-token draft.
// An explicit split option keeps the old opt-in semantics for the entire group.
const SPLIT_OPTIONS: [&str; 16] = [
    "QROX_MTP_SPLIT",
    "QROX_MTP_FULL_SPLIT",
    "QROX_MTP_GROUP_SPLIT",
    "QROX_MTP_STACK_PAIR",
    "QROX_MTP_DIRECT_GROUP",
    "QROX_MTP_STAGE_DOWN",
    "QROX_MTP_SPLIT_TAIL",
    "QROX_MTP_LOCAL_PAIR",
    "QROX_MTP_QUEUE_LOCAL",
    "QROX_MTP_Q6_TWO",
    "QROX_MTP_TUNED_PAIR",
    "QROX_MTP_SCALE_PAIR",
    "QROX_MTP_EARLY_PAIR",
    "QROX_MTP_ALIGN_PAIR",
    "QROX_MTP_PF16_PAIR",
    "QROX_MTP_AHEAD_PAIR",
];

fn auto_split(threads: usize, eligible: bool, configured: impl Fn(&str) -> bool) -> bool {
    threads == 4 && eligible && !SPLIT_OPTIONS.into_iter().any(configured)
}

#[test]
fn split_preserves_explicit_layout_and_other_thread_counts() {
    assert!(auto_split(4, true, |_| false));
    assert!(!auto_split(4, false, |_| false));
    for t in [1, 2, 8, 32] {
        assert!(!auto_split(t, true, |_| false));
    }
    for key in SPLIT_OPTIONS {
        assert!(!auto_split(4, true, |name| key == name));
    }
}

const LIVE_OPTIONS: [&str; 4] = [
    "QROX_LIVE_GDN",
    "QROX_LIVE_QSA",
    "QROX_LIVE_MIX",
    "QROX_LIVE_COLUMNS",
];

// Apple Silicon profiles cover a fixed cap of one or two Q6 proposals and four workers.
fn mac_live_pair(threads: &[usize], drafts: &[usize], q6: bool) -> bool {
    q6 && matches!(drafts, [1] | [2])
        && !threads.is_empty()
        && threads.iter().all(|&t| t == 4)
}

#[test]
fn mac_live_pair_requires_the_measured_configuration() {
    assert!(mac_live_pair(&[4, 4], &[1], true));
    assert!(!mac_live_pair(&[4, 8], &[1], true));
    assert!(mac_live_pair(&[4], &[2], true));
    assert!(!mac_live_pair(&[4], &[3], true));
    assert!(!mac_live_pair(&[4], &[1, 2], true));
    assert!(!mac_live_pair(&[4], &[2], false));
    assert!(!mac_live_pair(&[4], &[1], false));
    assert!(!mac_live_pair(&[4], &[0, 1], true));
}

// Variable-depth verification can use the same short-prefix kernels as
// fixed pairs. Keep this experiment separate from the fixed-depth defaults.
fn live_run_default(
    drafts: &[usize],
    adaptive: &[bool],
    bits: usize,
    configured: impl Fn(&str) -> bool,
) -> bool {
    // Dispatch uses each verified tile's actual width. Changing the
    // confidence policy or cap across rounds does not change that contract.
    !drafts.is_empty()
        && drafts.iter().all(|d| (2..=5).contains(d))
        && adaptive == [false]
        && bits == 2
        && !LIVE_OPTIONS
            .into_iter()
            .chain([
                "QROX_LIVE_ROUTER",
                "QROX_LIVE_PLE",
                "QROX_GDN_PREFIX",
                "QROX_BORROW_PAIR",
                "QROX_FUSE_GATE2",
                "QROX_MTP_TRIM_INPUTS",
                "QROX_TRIM_SUFFIX",
            ])
            .any(configured)
}

#[test]
fn live_run_respects_explicit_overrides() {
    assert!(live_run_default(&[5], &[false], 2, |_| false));
    assert!(live_run_default(&[2, 2, 5, 5, 5], &[false], 2, |_| false));
    assert!(!live_run_default(&[], &[false], 2, |_| false));
    assert!(!live_run_default(&[5, 0], &[false], 2, |_| false));
    assert!(!live_run_default(&[6], &[false], 2, |_| false));
    for key in [
        "QROX_LIVE_MIX",
        "QROX_LIVE_PLE",
        "QROX_MTP_TRIM_INPUTS",
        "QROX_TRIM_SUFFIX",
    ] {
        assert!(!live_run_default(&[5], &[false], 2, |k| k == key));
    }
    assert!(!live_run_default(&[5, 1], &[false], 2, |_| false));
    assert!(!live_run_default(&[5], &[true], 2, |_| false));
    assert!(!live_run_default(&[5], &[false], 1, |_| false));
}

// An explicit switch keeps all other switches at their historical defaults.
fn live_default(
    profiled_cpu: bool,
    drafts: &[usize],
    adaptive: &[bool],
    bits: usize,
    configured: impl Fn(&str) -> bool,
) -> &'static str {
    if profiled_cpu
        && matches!(drafts, [1] | [2])
        && adaptive == [false]
        && bits == 2
        && !LIVE_OPTIONS.into_iter().any(configured)
    {
        "1"
    } else {
        "0"
    }
}

// Selecting a projection width explicitly disables the shared live defaults.
// Keep the requested two-position HC kernel reachable in that case, while
// preserving an explicit LIVE_MIX setting (including multi-round A/B runs).
fn mix_for_round(live: bool, explicit: bool, pair_down: bool, short_projection: bool) -> bool {
    live || (!explicit && pair_down && short_projection)
}

#[test]
fn panel_pair_respects_explicit_mix_override() {
    assert!(mix_for_round(false, false, true, true));
    assert!(!mix_for_round(false, true, true, true));
    assert!(!mix_for_round(false, false, false, true));
    assert!(!mix_for_round(false, false, true, false));
    assert!(mix_for_round(true, true, false, false));
}

fn live_pair_default(live: &'static str, configured: impl Fn(&str) -> bool) -> &'static str {
    if configured("QROX_LIVE_ROUTER") || configured("QROX_LIVE_PLE") {
        "0"
    } else {
        live
    }
}

// A tuned two-position Q8 kernel must keep its own dispatch by default.
fn gate2_default(pair: &str, tails: &[(String, [usize; 4])]) -> &'static str {
    if pair == "1" && tails.iter().all(|(_, rows)| rows[0] == 0) {
        "1"
    } else {
        "0"
    }
}

fn prefix_default(
    auto_gate: &'static str,
    gate: &[bool],
    borrow: &[bool],
    lookup: &[bool],
) -> &'static str {
    if gate == [true] && borrow == [true] && lookup == [false] {
        auto_gate
    } else {
        "0"
    }
}

#[test]
fn automatic_prefix_only_for_profiled_pair() {
    let on = &[true];
    let off = &[false];
    assert_eq!(prefix_default("1", on, on, off), "1");
    assert_eq!(prefix_default("0", on, on, off), "0");
    assert_eq!(prefix_default("1", off, on, off), "0");
    assert_eq!(prefix_default("1", on, off, off), "0");
    assert_eq!(prefix_default("1", on, on, on), "0");
    assert_eq!(prefix_default("1", on, on, &[false, true]), "0");
}

#[test]
fn automatic_gate2_respects_tail_overrides() {
    let mut tails = vec![("0".to_owned(), [0; 4])];
    assert_eq!(gate2_default("1", &tails), "1");
    assert_eq!(gate2_default("0", &tails), "0");
    tails.push(("ymm".to_owned(), [5, 0, 0, 0]));
    assert_eq!(gate2_default("1", &tails), "0");
}

#[test]
fn automatic_live_only_for_profiled_mtp() {
    assert_eq!(live_pair_default("1", |_| false), "1");
    assert_eq!(live_pair_default("0", |_| false), "0");
    for key in ["QROX_LIVE_ROUTER", "QROX_LIVE_PLE"] {
        assert_eq!(live_pair_default("1", |k| k == key), "0");
    }
    for depth in [1, 2] {
        assert_eq!(live_default(true, &[depth], &[false], 2, |_| false), "1");
        for key in LIVE_OPTIONS {
            assert_eq!(live_default(true, &[depth], &[false], 2, |k| k == key), "0");
        }
    }
    for (amd, draft, adaptive, bits) in [
        (false, 1, false, 2),
        (false, 2, false, 2),
        (true, 2, true, 2),
        (true, 2, false, 4),
        (true, 4, false, 2),
        (true, 5, false, 2),
        (true, 0, false, 2),
        (true, 3, false, 2),
        (true, 1, true, 2),
        (true, 1, false, 4),
        (true, 1, false, 0),
    ] {
        assert_eq!(
            live_default(amd, &[draft], &[adaptive], bits, |_| false),
            "0"
        );
    }
    assert_eq!(live_default(true, &[1, 2], &[false], 2, |_| false), "0");
    assert_eq!(live_default(true, &[1, 3], &[false], 2, |_| false), "0");
}

// Half-open residual output ranges. The final layer is always evaluated.
fn replay_layers(spec: &str, rounds: usize) -> io::Result<Vec<(usize, usize)>> {
    let ranges = spec.split(',').map(|range| {
        match range {
            "none" => Ok((0, 0)),
            "all" => Ok((0, 39)),
            _ => {
                let (lo, hi) = range.split_once(':').ok_or_else(invalid)?;
                let lo = lo.parse::<usize>().map_err(|_| invalid())?;
                let hi = hi.parse::<usize>().map_err(|_| invalid())?;
                if lo >= hi || hi > 39 {
                    return Err(invalid());
                }
                Ok((lo, hi))
            }
        }
    }).collect::<io::Result<Vec<_>>>()?;
    if ranges.len() != rounds {
        return Err(invalid());
    }
    Ok(ranges)
}

#[test]
fn replay_layer_bounds() {
    assert_eq!(replay_layers("none,3:5,all", 3).unwrap(), [(0, 0), (3, 5), (0, 39)]);
    for bad in ["", "0:40", "3:3", "7:2", "all,none", "0"] {
        assert!(replay_layers(bad, 1).is_err());
    }
}

fn invalid() -> io::Error {
    io::ErrorKind::InvalidInput.into()
}
fn tokens(ids: &str, n: usize) -> io::Result<Vec<Vec<u64>>> {
    let rows = ids
        .lines()
        .map(|s| {
            s.split_whitespace()
                .map(|v| v.parse::<u64>().map_err(|_| invalid()))
                .collect::<io::Result<Vec<_>>>()
        })
        .collect::<io::Result<Vec<_>>>()?;
    if rows.len() != n
        || rows
            .iter()
            .any(|r| r.is_empty() || r.iter().any(|&v| v >= 248320))
    {
        return Err(invalid());
    }
    Ok(rows)
}
pub fn run(
    r: &mut BufReader<File>,
    table: &mut BufReader<File>,
    ids: &str,
    six: bool,
) -> io::Result<()> {
    let ids = tokens(ids, if six { 6 } else { 1 })?;
    let count = std::env::var("QROX_PREDICT")
        .unwrap_or_else(|_| "8".into())
        .parse::<usize>()
        .map_err(|_| invalid())?;
    let replay_prefill = std::env::var_os("QROX_REPLAY_PREFILL")
        .map(|v| {
            let n = v.to_str().ok_or_else(invalid)?.parse::<usize>().map_err(|_| invalid())?;
            if six || count != 1 || n == 0 || n > ids[0].len() || ids[0].len() > 120
                || std::env::var_os("QROX_REFERENCE").is_none()
            {
                return Err(invalid());
            }
            Ok(n)
        })
        .transpose()?;
    let replay_range = match std::env::var("QROX_REPLAY_INJECT").as_deref() {
        Err(std::env::VarError::NotPresent) | Ok("all") => (0, usize::MAX),
        Ok(mode) if std::env::var_os("QROX_ISOLATE_LAYERS").is_some() => {
            let split = replay_prefill.ok_or_else(invalid)?;
            match mode {
                "prompt" => (0, split),
                "decode" => (split, usize::MAX),
                _ => return Err(invalid()),
            }
        }
        _ => return Err(invalid()),
    };
    if std::env::var_os("QROX_ISOLATE_LAYERS").is_some() {
        if six || count != 1 || std::env::var_os("QROX_REFERENCE").is_none() {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "layer isolation requires one sequence, QROX_PREDICT=1 and QROX_REFERENCE",
            ));
        }
        eprintln!("diagnostic replay with reference layer inputs, not a generation benchmark");
    }
    if count == 0
        || ids
            .iter()
            .any(|row| count.saturating_add(row.len()) > 32768)
    {
        return Err(invalid());
    }
    let flags = |name: &str, default: &str| {
        std::env::var(name)
            .unwrap_or_else(|_| default.into())
            .split(',')
            .map(|s| match s {
                "0" => Ok(false),
                "1" => Ok(true),
                _ => Err(invalid()),
            })
            .collect::<io::Result<Vec<_>>>()
    };
    #[derive(Clone, Copy, Debug)]
    enum Packing {
        Off,
        All,
        Head,
        Auto,
        Zmm,
        Shapes,
        Large,
        Gdn,
        Expanded,
    }
    const NATIVE_VNNI: bool = cfg!(all(
        target_arch = "x86_64",
        target_feature = "avx512vnni",
        target_feature = "avx512vl",
        target_feature = "f16c",
        target_feature = "fma"
    ));
    #[cfg(unix)]
    let prefetch_flags = flags("QROX_PREFETCH_EXPERTS", "0")?;
    #[cfg(unix)]
    let random_flags = flags("QROX_RANDOM_MAP", "0")?;
    let apple_dot = cfg!(all(
        target_os = "macos",
        target_arch = "aarch64",
        target_feature = "dotprod"
    ));
    let verify_rows = std::env::var("QROX_VERIFY_ROWS")
        .unwrap_or_else(|_| "64".into())
        .split(',')
        .map(|s| match s.parse::<usize>() {
            Ok(n @ (48 | 64 | 96)) => Ok(n),
            _ => Err(invalid()),
        })
        .collect::<io::Result<Vec<_>>>()?;
    let guided_flags = flags("QROX_Q8_GUIDED", "0")?;
    let q8_tasks = std::env::var("QROX_Q8_TASKS")
        .unwrap_or_else(|_| "2".into())
        .split(',')
        .map(|s| match s.parse::<usize>() {
            Ok(n @ (1 | 2 | 4 | 8 | 16)) => Ok(n),
            _ => Err(invalid()),
        })
        .collect::<io::Result<Vec<_>>>()?;
    let reuse_conv = flags("QROX_GDN_REUSE_CONV", "0")?;
    let reuse_pair = flags("QROX_GDN_REUSE_PAIR", "0")?;
    let join_ba_flags = flags("QROX_GDN_JOIN_BA", "0")?;
    let borrow_z_flags = flags("QROX_GDN_BORROW_Z", "0")?;
    let gdn_pair = flags("QROX_GDN_INPUT_PAIR", "0")?;
    let pair_profile = std::env::var("QROX_PROFILE_GDN_PAIR").as_deref() == Ok("1");
    let pair_rows = std::env::var("QROX_GDN_PAIR_ROWS")
        .or_else(|err| match err {
            std::env::VarError::NotPresent => Ok("0".to_owned()),
            _ => Err(invalid()),
        })?
        .split(',')
        .map(|v| match v {
            "0" => Ok(0),
            "1" | "2" | "4" | "8" | "11" | "12" | "14" | "32" | "52" | "64" | "65" | "66" | "71" | "72" | "74" | "81" | "82" | "84"
            | "91" | "256" | "512" | "513" | "514" | "521" | "522" | "524" | "534" | "544" | "564"
                if NATIVE_VNNI =>
            {
                v.parse().map_err(|_| invalid())
            }
            _ => Err(invalid()),
        })
        .collect::<io::Result<Vec<_>>>()?;
    let tail_rows = std::env::var("QROX_Q8_TAIL_ROWS")
        .unwrap_or_else(|_| "0".into())
        .split(',')
        .map(|s| {
            crate::parallel::tail_policy(s, NATIVE_VNNI)
                .map(|policy| (s.to_owned(), policy))
                .ok_or_else(invalid)
        })
        .collect::<io::Result<Vec<_>>>()?;
    let single_rows = std::env::var("QROX_SINGLE_Q8")
        .unwrap_or_else(|_| {
            if apple_dot {
                "2"
            } else if NATIVE_VNNI {
                "auto"
            } else {
                "4"
            }
            .into()
        })
        .split(',')
        .map(|s| match s.parse::<usize>() {
            Ok(r @ (2 | 4 | 8 | 12 | 16)) => Ok(r),
            _ if NATIVE_VNNI && s == "auto" => Ok(0),
            _ => Err(invalid()),
        })
        .collect::<io::Result<Vec<_>>>()?;
    let packing = std::env::var("QROX_PACK_Q8")
        .unwrap_or_else(|_| if NATIVE_VNNI { "auto" } else { "0" }.into())
        .split(',')
        .map(|s| match s {
            "0" => Ok(Packing::Off),
            "1" => Ok(Packing::All),
            "head" => Ok(Packing::Head),
            "auto" if NATIVE_VNNI => Ok(Packing::Auto),
            "expanded"
                if NATIVE_VNNI
                    || cfg!(all(target_arch = "aarch64", target_feature = "dotprod")) =>
            {
                Ok(Packing::Expanded)
            }
            "gdn" if NATIVE_VNNI => Ok(Packing::Gdn),
            "large" if NATIVE_VNNI => Ok(Packing::Large),
            "shapes" if NATIVE_VNNI => Ok(Packing::Shapes),
            "zmm" if NATIVE_VNNI => Ok(Packing::Zmm),
            _ => Err(invalid()),
        })
        .collect::<io::Result<Vec<_>>>()?;
    let serial_six = flags("QROX_SERIAL_SIX", "0")?;
    let prune_flags = flags("QROX_PRUNE_LAST", "1")?;
    let [even] = flags("QROX_Q8_EVEN", "0")?
        .try_into()
        .map_err(|_| invalid())?;
    let [q8_direct] = flags("QROX_Q8_DIRECT", "0")?
        .try_into()
        .map_err(|_| invalid())?;
    if q8_direct && !even {
        return Err(invalid());
    }
    let rms4 = flags("QROX_HC_RMS4", "0")?;
    let hc_sigmoid = flags("QROX_HC_SIGMOID", "0")?;
    let simd_silu = flags("QROX_SIMD_SILU", "0")?;
    let q8_bias = flags("QROX_Q8_BIAS", "0")?;
    if q8_bias.contains(&true) && (even || !NATIVE_VNNI) {
        return Err(invalid());
    }
    let simd_quant = flags(
        "QROX_SIMD_QUANT",
        if NATIVE_VNNI || cfg!(target_arch = "aarch64") {
            "1"
        } else {
            "0"
        },
    )?;
    let verify36 = std::env::var("QROX_VERIFY36")
        .unwrap_or_else(|_| "0".into())
        .split(',')
        .map(|s| match s {
            "0" => Ok(Verification::Separate),
            "1" => Ok(Verification::Joint),
            "stream" if NATIVE_VNNI => Ok(Verification::Stream),
            _ => Err(invalid()),
        })
        .collect::<io::Result<Vec<_>>>()?;
    let tiled_heads = flags("QROX_TILED_HEAD", "1")?;
    let stripes = flags("QROX_HEAD16", "0")?;
    let head_panels = flags("QROX_HEAD_PANEL6", "0")?;
    let [head_lanes] = flags("QROX_HEAD_LANES", "0")?
        .try_into()
        .map_err(|_| invalid())?;
    if head_lanes && (stripes.contains(&false) || head_panels.contains(&true) || tiled_heads.contains(&false)) {
        return Err(io::Error::new(io::ErrorKind::InvalidInput,
            "QROX_HEAD_LANES requires QROX_HEAD16=1, tiled head and no multi-column panels"));
    }
    let coarse_heads = std::env::var("QROX_HEAD_COARSE")
        .unwrap_or_else(|_| "0".into())
        .split(',')
        .map(|s| match s {
            "0" => Ok(None),
            "1" => Ok(Some(crate::coarse::Bound::Proven)),
            "5" => Ok(Some(crate::coarse::Bound::Five)),
            "6" => Ok(Some(crate::coarse::Bound::Six)),
            "likely" => Ok(Some(crate::coarse::Bound::Likely)),
            _ => Err(invalid()),
        })
        .collect::<io::Result<Vec<_>>>()?;
    if !NATIVE_VNNI && head_panels.contains(&true) {
        return Err(invalid());
    }
    let streams = flags("QROX_MIX_STREAMS", "0")?;
    let hc_panels = flags("QROX_HC_PANEL6", "0")?;
    if hc_panels.contains(&true) && !NATIVE_VNNI {
        return Err(invalid());
    }
    let hc_short_flags = flags("QROX_HC_SHORT_PANEL", "0")?;
    let pair_down_flags = flags("QROX_HC_PAIR_DOWN", "0")?;
    let hc_stripes = flags("QROX_HC16", "0")?;
    if hc_stripes.contains(&true) && !NATIVE_VNNI {
        return Err(invalid());
    }
    let qsa_panels = flags("QROX_QSA_PANEL6", "0")?;
    if qsa_panels.contains(&true) && !NATIVE_VNNI {
        return Err(invalid());
    }

    let shared_panels = flags("QROX_SHARED_PANEL6", "0")?;
    if shared_panels.contains(&true) && !NATIVE_VNNI {
        return Err(invalid());
    }

    let gdn_stripes = flags("QROX_GDN16", "0")?;
    let gdn_outputs = flags("QROX_GDN_OUT16", "0")?;
    let panel_pair_rows = match std::env::var("QROX_GDN_PANEL2_ROWS").as_deref() {
        Ok("0") => 0,
        Ok("16") | Err(std::env::VarError::NotPresent) => 16,
        Ok("8") => 8,
        _ => return Err(invalid()),
    };
    let panel_pair_lanes = panel_pair_rows == 16 && flags("QROX_GDN_PANEL2_LANES", "0")? == [true];
    let short_panels = flags("QROX_GDN_SHORT_PANEL", "0")?;
    let panels6 = flags("QROX_GDN_PANEL6", "0")?;
    if (stripes.contains(&true) && (!NATIVE_VNNI || six))
        || ((panels6.contains(&true) || gdn_stripes.contains(&true) || gdn_outputs.contains(&true))
            && !NATIVE_VNNI)
    {
        return Err(invalid());
    }
    let plan_tail = flags("QROX_PLAN_TAIL", "0")?;
    let verify_probe = std::env::var("QROX_VERIFY_PROBE")
        .unwrap_or_else(|_| "0".into())
        .split(',')
        .map(|s| match s {
            "0" => Ok(None),
            "1" => Ok(Some(false)),
            "compact" => Ok(Some(true)),
            _ => Err(invalid()),
        })
        .collect::<io::Result<Vec<_>>>()?;
    let verify72 = flags("QROX_VERIFY72", "0")?;
    let six12_retry_sync = flags("QROX_SIX12_RETRY_SYNC", "0")?;
    let six12_retry_span = flags("QROX_SIX12_RETRY_SPAN", "0")?;
    let six12_retry_period = flags("QROX_SIX12_RETRY_PERIOD", "0")?;
    let six12_retry_wide = flags("QROX_SIX12_RETRY_WIDE", "0")?;
    let six12_retry = flags("QROX_SIX12_RETRY", "0")?;
    let six12_prompt = flags("QROX_SIX12_PROMPT", "0")?;
    let six12_resume = flags("QROX_SIX12_RESUME", "0")?;
    let six12 = flags("QROX_SIX12", "0")?;
    let ffn36 = flags("QROX_FFN36", "0")?;
    let prefill480 = flags("QROX_PREFILL480", "0")?;
    let prefill240 = flags("QROX_PREFILL240", "0")?;
    let prefill_tail = flags("QROX_PREFILL_TAIL", "0")?;
    let pool_partial = flags("QROX_POOL_PARTIAL", "0")?;
    let pool_attn = flags("QROX_POOL_ATTN", "0")?;
    let pool_tails = flags("QROX_POOL_TAILS", "0")?;
    let prefill120 = flags("QROX_PREFILL120", "0")?;
    let wide = flags("QROX_FFN30", "0")?;
    let options = flags("QROX_GROUPED", "1")?;
    let stripe_flags = flags("QROX_GDN_STRIPE", "0")?;
    let temporal6_flags = flags("QROX_GDN_TEMPORAL6", "0")?;
    let temporal_flags = flags("QROX_GDN_TEMPORAL", "0")?;
    let zmm4_flags = flags("QROX_GDN_ZMM4", "0")?;
    let align6_flags = flags("QROX_GDN_ALIGN6", "0")?;
    if (align6_flags.contains(&true) || zmm4_flags.contains(&true)) && !NATIVE_VNNI {
        return Err(invalid());
    }
    let recover_flags = flags("QROX_GDN_RECOVER_PAIR", if NATIVE_VNNI { "1" } else { "0" })?;
    let fixed_two_flags = flags("QROX_GDN_FIXED_TWO", "0")?;
    let keep_flags = flags("QROX_GDN_KEEP6", "0")?;
    let prefetch6_flags = flags("QROX_GDN_PREFETCH6", "0")?;
    if (recover_flags.contains(&true)
        || fixed_two_flags.contains(&true)
        || prefetch6_flags.contains(&true)
        || keep_flags.contains(&true))
        && !cfg!(all(target_arch = "x86_64", target_feature = "avx512f"))
    {
        return Err(invalid());
    }
    let window6s = flags("QROX_GDN_WINDOW6", "0")?;
    let quads = flags("QROX_GDN_QUAD", "0")?;
    let pairs = flags("QROX_GDN_PAIR", "0")?;
    let registers = flags("QROX_GDN_REG", "0")?;
    if registers.contains(&true) && !cfg!(all(target_arch = "x86_64", target_feature = "avx512f")) {
        return Err(invalid());
    }
    let after_first_flags = flags("QROX_GDN_AFTER_FIRST", "0")?;
    let lazy_flags = flags("QROX_GDN_LAZY_RECOVERY", "0")?;
    let memo_flags = flags("QROX_GDN_MEMO", "0")?;
    let pipeline6_flags = flags("QROX_GDN_PIPELINE6", "0")?;
    let pipelines32 = flags("QROX_GDN_PIPELINE32", "0")?;
    let pipelines = flags("QROX_GDN_PIPELINE", "0")?;
    let fusion = flags("QROX_GDN_FUSED", "1")?;
    let heads = flags("QROX_QSA_PARALLEL", "1")?;
    let skip_index = flags("QROX_SKIP_INDEX", "1")?;
    let causal_flags = flags("QROX_QSA_CAUSAL", "0")?;
    let batch_flags = flags("QROX_QSA_BATCH_HEADS", "0")?;
    let row_flags = flags("QROX_QSA_ROWS", "0")?;
    let value_flags = flags("QROX_QSA_VALUES", "0")?;
    let qkv_flags = flags("QROX_QSA_QKV", "0")?;
    let index_flags = flags("QROX_QSA_INDEX_FOUR", "0")?;
    let four_key_flags = flags("QROX_QSA_FOUR_KEYS", "0")?;
    let key_flags = flags("QROX_QSA_KEYS", "0")?;
    let branch_flags = flags("QROX_PREFIX_GROUPS", "0")?;
    let prefix_flags = flags("QROX_PREFIX", "1")?;
    let pairs8 = flags("QROX_SINGLE_PAIRS", "0")?;
    let grouped_scales = flags("QROX_SINGLE_GROUP_SCALES", "0")?;
    let one_pack = std::env::var("QROX_PACK_SINGLE")
        .unwrap_or_else(|_| "0".into())
        .split(',')
        .map(|v| match v {
            "0" => Ok(Some(false)),
            "1" => Ok(Some(true)),
            "auto" if NATIVE_VNNI => Ok(None),
            _ => Err(invalid()),
        })
        .collect::<io::Result<Vec<_>>>()?;
    let gates6 = flags("QROX_FUSE_GATE6", "0")?;
    let gates = flags("QROX_FUSE_GATE", "0")?;
    let down_sums = flags("QROX_DOWN_SUM", "0")?;
    let sums = flags("QROX_TILE_SUM", "0")?;
    let shared_columns = flags("QROX_SHARED_COLUMNS", "0")?;
    let router_groups = flags("QROX_ROUTER_GROUPS", "0")?;
    let prompt_par = flags("QROX_PROMPT_PAR", "0")?;
    let shared_tails = flags("QROX_SHARED_TAIL", "0")?;
    let shared_flags = flags("QROX_SHARED_ROWS", "0")?;
    let split_flags = flags("QROX_EXPERT_SPLIT", "0")?;
    let packed_offsets = flags("QROX_Q6_PACKED", "0")?;
    let centered = std::env::var("QROX_Q6_CENTERED")
        .unwrap_or_else(|_| "0".into())
        .split(',')
        .map(|v| match v {
            "0" => Ok(0),
            "1" => Ok(6),
            "small" => Ok(2),
            _ => Err(invalid()),
        })
        .collect::<io::Result<Vec<_>>>()?;
    // Preserve explicit sharing and wide-kernel experiments on VNNI hosts.
    let automatic_share = |alternative: &str| {
        if qrox::q6::HAS_LANES16 && std::env::var_os(alternative).is_none() {
            "1"
        } else {
            "0"
        }
    };
    let planes = flags("QROX_IQ4_PLANES", automatic_share("QROX_SHARE_IQ4"))?;
    let share_iq4 = flags("QROX_SHARE_IQ4", "0")?;
    let quarters = std::env::var("QROX_GROUP_QUARTERS")
        .unwrap_or_else(|_| "0".into())
        .split(',')
        .map(|v| match v {
            "0" => Ok(0),
            "1" => Ok(2),
            "large" => Ok(4),
            _ => Err(invalid()),
        })
        .collect::<io::Result<Vec<_>>>()?;
    let halves = flags("QROX_GROUP_HALVES", "0")?;
    let join_flags = flags("QROX_EXPERT_JOIN", "0")?;
    let borrow_flags = flags("QROX_BORROW_INPUTS", "0")?;
    let scratch_flags = flags("QROX_REUSE_GROUPS", "0")?;
    let reuse_flags = flags("QROX_REUSE_OUTPUTS", "0")?;
    let share_q45 = flags("QROX_SHARE_Q45", automatic_share("QROX_WIDE_Q45"))?;
    let fold_flags = flags("QROX_Q45_FOLD", "1")?;
    let shared_planes45_flags = flags("QROX_Q45_SHARED_PLANES", "0")?;
    let planes45_flags = flags("QROX_Q45_PLANES", "0")?;
    let single45_flags = flags("QROX_SINGLE45", "0")?;
    let q45_two_flags = flags("QROX_Q45_TWO", "0")?;
    let column_flags = flags("QROX_Q45_COLUMNS", "0")?;
    let q6_lanes32 = flags("QROX_Q6_LANES32", "0")?;
    let q45_lanes32 = flags("QROX_Q45_LANES32", "0")?;
    let q45_lanes16 = flags("QROX_Q45_LANES16", "0")?;
    let iq4_lanes32 = flags("QROX_IQ4_LANES32", "0")?;
    let iq4_lanes16 = flags("QROX_IQ4_LANES16", "0")?;
    let panel_min = std::env::var("QROX_PANEL_MIN")
        .unwrap_or_else(|_| "16".into())
        .split(',')
        .map(|v| {
            v.parse::<usize>()
                .ok()
                .filter(|n| (9..=16).contains(n))
                .ok_or_else(invalid)
        })
        .collect::<io::Result<Vec<_>>>()?;
    let lanes16 = flags("QROX_Q6_LANES16", "0")?;
    let panel_flags = flags("QROX_EXPERT_PANELS", "0")?;
    let iq8_flags = flags("QROX_IQ4_8", "0")?;
    let expert8 = flags("QROX_EXPERT8", "0")?;
    let six_splits = flags("QROX_SIX_SPLIT", "0")?;
    use crate::moe::SixPipe;
    let six_pipes = std::env::var("QROX_SIX_PIPE")
        .unwrap_or_else(|_| "0".into())
        .split(',')
        .map(|mode| match mode {
            "0" => Ok(SixPipe::Off),
            "local" => Ok(SixPipe::Local),
            "halves" => Ok(SixPipe::Halves),
            "tail" => Ok(SixPipe::Tail),
            _ => Err(invalid()),
        })
        .collect::<io::Result<Vec<_>>>()?;
    let six_finish = std::env::var("QROX_SIX_FINISH")
        .unwrap_or_else(|_| "0".into())
        .split(',')
        .map(|mode| match mode {
            "0" => Ok(0),
            "half" => Ok(2),
            "full" => Ok(1),
            _ => Err(invalid()),
        })
        .collect::<io::Result<Vec<_>>>()?;
    let six_balances = flags("QROX_SIX_BALANCE", "0")?;
    let six_queues = flags("QROX_SIX_QUEUE", "0")?;
    let lpt_modes = std::env::var("QROX_EXPERT_LPT")
        .unwrap_or_else(|_| "0".into())
        .split(',')
        .map(|s| match s {
            "0" => Ok(0usize),
            "1" => Ok(1),
            "local" => Ok(2),
            _ => Err(invalid()),
        })
        .collect::<io::Result<Vec<_>>>()?;
    let queues = flags("QROX_EXPERT_QUEUE", "0")?;
    let spreads = flags("QROX_EXPERT_SPREAD", "0")?;
    let hot_rows = std::env::var("QROX_HOT_ROWS")
        .unwrap_or_else(|_| "0".into())
        .split(',')
        .map(|v| match v.parse::<usize>() {
            Ok(n @ (0 | 7..=240)) => Ok(n),
            _ => Err(invalid()),
        })
        .collect::<io::Result<Vec<_>>>()?;
    let balances = flags("QROX_EXPERT_BALANCE", "0")?;
    let chunks = flags("QROX_EXPERT_CHUNKS", "0")?;
    let wide_q45_flags = flags("QROX_WIDE_Q45", "0")?;
    // Both fixed widths won on two AMD VNNI hosts. Keep other CPUs opt-in.
    #[cfg(all(
        target_arch = "x86_64",
        target_feature = "avx512vnni",
        target_feature = "avx512bw",
        target_feature = "avx2"
    ))]
    let fixed_default = {
        let id = core::arch::x86_64::__cpuid(0);
        if [
            id.ebx.to_le_bytes(),
            id.edx.to_le_bytes(),
            id.ecx.to_le_bytes(),
        ]
        .concat()
            == b"AuthenticAMD"
        {
            "1"
        } else {
            "0"
        }
    };
    #[cfg(not(all(
        target_arch = "x86_64",
        target_feature = "avx512vnni",
        target_feature = "avx512bw",
        target_feature = "avx2"
    )))]
    let fixed_default = "0";
    let iq4_blocks4_flags = flags("QROX_IQ4_BLOCKS4", "0")?;
    let iq4_pack_flags = flags("QROX_IQ4_PACK", "0")?;
    let iq4_fold_flags = flags("QROX_IQ4_FOLD", fixed_default)?;
    let q6_default = q6_default(fixed_default == "1", |name| {
        std::env::var_os(name).is_some()
    });
    let blocks4_flags = flags("QROX_Q6_BLOCKS4", if six { "0" } else { q6_default })?;
    // Disabling the paired reduction alone retains the previous fused kernel.
    let row6_flags = flags("QROX_Q6_ROW_GATE", "0")?;
    let triple_flags = flags("QROX_Q6_TRIPLE", "0")?;
    let tuned_flags = flags("QROX_MTP_TUNED_PAIR", "0")?;
    let scale_flags = flags("QROX_MTP_SCALE_PAIR", "0")?;
    let early_flags = flags("QROX_MTP_EARLY_PAIR", "0")?;
    let align_flags = flags("QROX_MTP_ALIGN_PAIR", "0")?;
    let pf16_flags = flags("QROX_MTP_PF16_PAIR", "0")?;
    let ahead_flags = flags("QROX_MTP_AHEAD_PAIR", "0")?;
    let gate_gfni_flags = flags("QROX_Q6_GFNI_GATE", "0")?;
    let packed_group_flags = flags("QROX_Q6_GFNI_GROUP", "0")?;
    let seed_gate_flags = flags("QROX_Q6_GFNI_SEED", "0")?;
    let packed_pf4_flags = flags("QROX_Q6_GFNI_PF4", "0")?;
    let packed_gfni_flags = flags("QROX_Q6_GFNI_PACKED", "0")?;
    let gfni6_flags = flags("QROX_Q6_GFNI_DOWN", "0")?;
    let shuffle6_flags = flags("QROX_Q6_SHUFFLE_DOWN", "0")?;
    let sparse6_flags = flags("QROX_Q6_SPARSE_DOWN", "0")?;
    let stream6_flags = flags("QROX_Q6_STREAM", "0")?;
    let reload_flags = flags("QROX_Q6_RELOAD_DOWN", "0")?;
    let two_flags = flags("QROX_Q6_TWO", if six { q6_default } else { "0" })?;
    let q6_fold_flags = flags("QROX_Q6_FOLD", q6_default)?;
    let fused_offsets = flags("QROX_Q6_FUSED", q6_default)?;
    let fixed4 = flags("QROX_FIXED_Q4", fixed_default)?;
    let fixed5 = flags("QROX_FIXED_Q5", fixed_default)?;
    let compact = flags("QROX_ROUTER_BF16", "0")?;
    let router_pairs = flags("QROX_ROUTER_PAIR", "0")?;
    let router_tiles = flags("QROX_ROUTER_TILE", "0")?;
    let router_flags = flags("QROX_ROUTER_ROWS", "0")?;
    let cache_flags = flags("QROX_PLE_CACHE", "0")?;
    let ple_flags = flags("QROX_PLE_PARALLEL", "1")?;
    let mix = flags("QROX_MIX_PARALLEL", "1")?;
    // Verification can write the first recurrent update
    // directly into the spare buffer, including for multi-tile drafts.
    let direct = flags(
        "QROX_LOOKUP_DIRECT",
        if NATIVE_VNNI || (apple_dot && !six) {
            "1"
        } else {
            "0"
        },
    )?;
    let reuse = flags("QROX_LOOKUP_REUSE", "1")?;
    let columns = flags("QROX_COLUMNS", "0")?;
    let suffix_flags = flags("QROX_SHORT_SUFFIX", "0")?;
    let first_flags = flags("QROX_FIRST_COPY", "0")?;
    let wrapper_flags = flags("QROX_EXAMPLE_WRAPPER", "0")?;
    let online_examples = flags("QROX_EXAMPLE_ONLINE", "0")?;
    let examples = flags("QROX_EXAMPLE", "0")?;
    let records = flags("QROX_RECORDS", "0")?;
    let only = flags("QROX_TEMPLATE_ONLY", "0")?;
    let template = flags("QROX_TEMPLATE", "0")?;
    let fields = flags("QROX_FIELDS", "0")?;
    // A raw 2..4-column scan beat even packed six on EPYC. Preserve
    // explicit probe selection and allow disabling this for paired trials.
    let no_probe = verify_probe.iter().all(Option::is_none);
    let short_head_default = NATIVE_VNNI && no_probe;
    // Early rejection needs a live-column scan even on CPUs where the
    // ordinary verifier defaults to six columns. Respect explicit overrides.
    let auto_head_columns = no_probe && std::env::var_os("QROX_DRAFT_HEAD_COLUMNS").is_none();
    let trim_columns = flags(
        "QROX_DRAFT_HEAD_COLUMNS",
        if short_head_default { "1" } else { "0" },
    )?;
    let probe_head = flags("QROX_MTP_PROBE_HEAD", "0")?;
    let flash_probe = flags("QROX_DFLASH_PROBE_HEAD", "0")?;
    let profile_reject = flags("QROX_PROFILE_REJECT", "0")?;
    let compact_reject = flags("QROX_MTP_COMPACT_REJECT", "0")?;
    if compact_reject.contains(&true) && !NATIVE_VNNI {
        return Err(invalid());
    }
    let reject_head = flags("QROX_MTP_REJECT_HEAD", "0")?;
    let flash_reject = flags("QROX_DFLASH_REJECT_HEAD", "0")?;
    let pair_head = match std::env::var("QROX_MTP_PAIR_HEAD").as_deref() {
        Err(std::env::VarError::NotPresent) | Ok("0") => 0,
        Ok("256") if NATIVE_VNNI => 256,
        Ok("512") if NATIVE_VNNI => 512,
        _ => return Err(invalid()),
    };
    let unroll_heads = flags("QROX_MTP_UNROLL_HEAD", "0")?;
    let pair_lanes = flags("QROX_HEAD_LANES_PAIR", "0")?;
    if pair_lanes.contains(&true) && (!head_lanes || pair_head != 0 || unroll_heads.contains(&true)
        || reject_head.contains(&true) || flash_reject.contains(&true))
    {
        return Err(io::Error::new(io::ErrorKind::InvalidInput,
            "QROX_HEAD_LANES_PAIR requires lane weights and no other pair or reject head"));
    }
    if unroll_heads.contains(&true) && (!NATIVE_VNNI || pair_head != 0) {
        return Err(invalid());
    }
    if (pair_head != 0 || unroll_heads.contains(&true))
        && (reject_head.contains(&true) || flash_reject.contains(&true)
            || head_panels.contains(&true)
            || coarse_heads.iter().any(Option::is_some))
    {
        return Err(invalid());
    }
    let trim_head_mix = flags("QROX_MTP_HEAD_MIX", "0")?;
    let trim_head = flags("QROX_DRAFT_HEAD2", "0")?;
    let trim_draft = flags("QROX_DRAFT_TRIM", "0")?;
    let dflash_cap2 = flags("QROX_DFLASH_CAP2", "0")?;
    let dflash_prefix3 = flags("QROX_DFLASH_PREFIX3", "0")?;
    let dflash_suffix = flags("QROX_DFLASH_SUFFIX", "0")?;
    let route_widths = flags("QROX_DFLASH_ROUTE_WIDTH", "0")?;
    let score_prefix = flags("QROX_DFLASH_SCORE_PREFIX", "0")?;
    let dflash_conservative = flags("QROX_DFLASH_CONSERVATIVE", "0")?;
    let dflash_adaptive_width = flags("QROX_DFLASH_ADAPTIVE_WIDTH", "0")?;
    let dflash_cap3 = flags("QROX_DFLASH_CAP3", "0")?;
    let adaptive_pause = flags("QROX_DRAFT_PAUSE", "0")?;
    let skip_weak_first = flags("QROX_DFLASH_SKIP_FIRST", "0")?;
    let margin_guard = flags("QROX_DRAFT_MARGIN", "0")?;
    let draft_history = std::env::var("QROX_DFLASH_HISTORY")
        .unwrap_or_else(|_| "2047".into())
        .split(',')
        .map(|v| match v.parse::<usize>() {
            Ok(n @ 1..=2047) => Ok(n),
            _ => Err(invalid()),
        })
        .collect::<io::Result<Vec<_>>>()?;
    let live_context = flags("QROX_DFLASH_LIVE_CONTEXT", "0")?;
    let pack_fc = flags("QROX_DFLASH_FC", "0")?;
    let bridge = flags("QROX_DRAFT_BRIDGE", "0")?;
    let mtp_savings = flags("QROX_MTP_SAVINGS", "0")?;
    let early_rate = flags("QROX_DRAFT_EARLY", "0")?;
    let loss_pause = flags("QROX_MTP_LOSS_PAUSE", "0")?;
    let rate_guard = flags("QROX_DRAFT_RATE", "0")?;
    let overlap = flags("QROX_DRAFT_OVERLAP", "0")?;
    let adaptive = flags("QROX_DRAFT_ADAPTIVE", "0")?;
    let retry = flags("QROX_DRAFT_RETRY", "0")?;
    let resume72 = flags("QROX_DRAFT72_RESUME", "0")?;
    let draft72 = flags("QROX_DRAFT72", "0")?;
    let draft36 = flags("QROX_DRAFT36", "0")?;
    let path = std::env::var_os("QROX_DFLASH");
    let span = flags("QROX_LOOKUP_SPAN", "0")?;
    let resync = flags("QROX_LOOKUP_RESYNC", "0")?;
    let catchup = flags("QROX_LOOKUP_CATCHUP", "0")?;
    let group_four = flags("QROX_LOOKUP_GROUP4", "0")?;
    let skew = flags("QROX_LOOKUP_SKEW", "0")?;
    let short_tail = flags("QROX_LOOKUP_SHORT", "0")?;
    let lookup_tail = flags("QROX_LOOKUP_TAIL", "0")?;
    let draft_tail = flags("QROX_DFLASH_TAIL", "0")?;
    let cold_guard = flags("QROX_DFLASH_BACKOFF", "1")?;
    let learned = flags("QROX_DFLASH_ENABLE", if path.is_some() { "1" } else { "0" })?;
    if learned.contains(&true) && (six || path.is_none()) {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "DFlash2 requires --generate and QROX_DFLASH pointing at model.safetensors",
        ));
    }
    let drafter = if learned.contains(&true) {
        Some(dflash::Weights::load(path.unwrap())?)
    } else {
        None
    };
    let mtp_path = std::env::var_os("QROX_MTP");
    let mtp_draft = std::env::var("QROX_MTP_DRAFT")
        .unwrap_or_else(|_| if mtp_path.is_some() { "3" } else { "0" }.into())
        .split(',')
        .map(|v| match v.parse::<usize>() {
            Ok(n @ 0..=5) => Ok(n),
            _ => Err(invalid()),
        })
        .collect::<io::Result<Vec<_>>>()?;
    let percentages = |key: &str| {
        std::env::var(key)
            .unwrap_or_else(|_| "0".into())
            .split(',')
            .map(|v| match v.parse::<u8>() {
                Ok(n @ 0..=100) => Ok(n),
                _ => Err(invalid()),
            })
            .collect::<io::Result<Vec<_>>>()
    };
    let prefix_pct = percentages("QROX_MTP_PREFIX_PCT")?;
    let keep_pct = if std::env::var_os("QROX_MTP_KEEP_PCT").is_some() {
        percentages("QROX_MTP_KEEP_PCT")?
    } else {
        prefix_pct.clone()
    };
    let deep_keep_pct = percentages("QROX_MTP_DEEP_KEEP_PCT")?;
    let reject_pct = percentages("QROX_MTP_REJECT_PCT")?;
    let second_pct = percentages("QROX_MTP_SECOND_PCT")?;
    let first_pct = percentages("QROX_MTP_FIRST_PCT")?;
    let mtp_joint_ffn = flags("QROX_MTP_JOINT_FFN", "0")?;
    let mtp_bias = flags("QROX_MTP_BIAS", "0")?;
    let mtp_tail_pause = flags("QROX_MTP_TAIL_PAUSE", "0")?;
    let run_cap = flags("QROX_MTP_RUN_CAP", "0")?;
    let mtp_draft_run = flags("QROX_MTP_DRAFT_RUN", "0")?;
    let mtp_end = flags("QROX_MTP_END", "0")?;
    let defer_plan = flags("QROX_MTP_DEFER_PLAN", "0")?;
    let plan_panel = flags("QROX_MTP_PLAN_PANEL", "0")?;
    let plan_first = flags("QROX_MTP_PLAN_FIRST", "0")?;
    let copy_history = flags("QROX_MTP_COPY_HISTORY", "0")?;
    let copy_wide = flags("QROX_MTP_COPY_WIDE", "0")?;
    let copy_min = percentages("QROX_MTP_COPY_MIN")?;
    let history_tail = flags("QROX_MTP_HISTORY_TAIL", "0")?;
    let mtp_records = flags("QROX_MTP_RECORD", "0")?;
    let short_key = flags("QROX_MTP_SHORT_KEY", "0")?;
    let mtp_cost_guard = flags("QROX_MTP_COST_GUARD", "0")?;
    let low_windows = flags("QROX_MTP_LOW_WINDOW", "0")?;
    let single_windows = flags("QROX_MTP_SINGLE_WINDOW", "0")?;
    let weak_windows = flags("QROX_MTP_WEAK_WINDOW", "0")?;
    let cold_pauses = flags("QROX_MTP_COLD_PAUSE", "0")?;
    let cold_copies = flags("QROX_MTP_COLD_COPY", "0")?;
    let novel_floor = flags("QROX_MTP_NOVEL_FLOOR", "0")?;
    let weak_history = flags("QROX_MTP_WEAK_HISTORY", "0")?;
    let pair_bands = flags("QROX_MTP_PAIR_BANDS", "0")?;
    let pair_price = flags("QROX_MTP_PAIR_PRICE", "0")?;
    let calibrate = flags("QROX_MTP_CALIBRATE", "0")?;
    let flex = flags("QROX_MTP_FLEX", "0")?;
    let first_windows = flags("QROX_MTP_FIRST_WINDOW", "0")?;
    let probe_keep = percentages("QROX_MTP_PROBE_KEEP_PCT")?;
    let probe_pct = percentages("QROX_MTP_PROBE_PCT")?;
    let probe_guard = flags("QROX_MTP_PROBE_GUARD", "0")?;
    let chain_probe = flags("QROX_MTP_CHAIN_PROBE", "0")?;
    let chain_fast = flags("QROX_MTP_CHAIN_FAST", "0")?;
    let chain_gate = flags("QROX_MTP_CHAIN_GATE", "0")?;
    let mtp_backoff = flags("QROX_MTP_BACKOFF", "0")?;
    let adaptive_mtp = flags("QROX_MTP_ADAPTIVE", "0")?;
    let mtp_coarse = match std::env::var("QROX_MTP_COARSE").as_deref() {
        Err(std::env::VarError::NotPresent) | Ok("0") => 0,
        Ok("1") => 4,
        Ok("2") => 2,
        _ => return Err(invalid()),
    };
    let tree_topk = flags("QROX_MTP_TREE_TOPK", "0")?;
    let joint_scan = flags("QROX_MTP_JOINT_SCAN", "0")?;
    let compact_tail = flags("QROX_MTP_COMPACT_TAIL", "0")?;
    let auto_kana_rows = flags("QROX_MTP_AUTO_JAPANESE", "0")?;
    let kana_rows = flags("QROX_MTP_JAPANESE", "0")?;
    let cluster_rows = flags("QROX_MTP_CLUSTER", "0")?;
    let recent_rows = flags("QROX_MTP_RECENT_ROWS", "0")?;
    let adaptive_rows = flags("QROX_MTP_ADAPT_ROWS", "0")?;
    let coarse_rows = std::env::var("QROX_MTP_COARSE_ROWS")
        .unwrap_or_else(|_| mtp::V.to_string())
        .split(',')
        .map(|v| v.parse::<usize>().map_err(|_| invalid()))
        .collect::<io::Result<Vec<_>>>()?;
    let use_mtp = mtp_draft.iter().any(|&n| n > 0);
    if use_mtp && (six || mtp_path.is_none() || learned.contains(&true)) {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "MTP requires --generate and QROX_MTP pointing at a GGUF with blk.40, without DFlash2",
        ));
    }
    use crate::shared::SharedRows;
    use crate::moe::LiveJoin;
    let live_joins = match (use_mtp, std::env::var("QROX_MTP_JOIN")) {
        (false, _) | (_, Err(std::env::VarError::NotPresent)) => vec![LiveJoin::Routed],
        (_, Ok(value)) => value.split(',').map(|mode| match mode {
            "routed" => Ok(LiveJoin::Routed),
            "router_first" => Ok(LiveJoin::RouterFirst),
            "shared" => Ok(LiveJoin::Shared),
            "serial" => Ok(LiveJoin::Serial),
            _ => Err(invalid()),
        }).collect::<Result<Vec<_>, _>>()?,
        _ => return Err(invalid()),
    };
    let live_shared = match (use_mtp, std::env::var("QROX_MTP_SHARED_ROWS").as_deref()) {
        (false, _) | (_, Err(std::env::VarError::NotPresent)) | (_, Ok("0")) => SharedRows::Off,
        (_, Ok("1")) => SharedRows::Parallel,
        (_, Ok("2")) => SharedRows::Local,
        _ => return Err(invalid()),
    };
    // A trimmed DFlash tile uses the same grouped_live expert dispatcher.
    // Share its controls only when explicitly requested, so inherited MTP
    // settings cannot affect ordinary DFlash runs.
    let split_controls = use_mtp
        || (!six && learned.contains(&true) && trim_draft.contains(&true)
            && flags("QROX_DFLASH_MTP_EXPERTS", "0")? == [true]);
    let live_split = split_controls && flags("QROX_MTP_SPLIT", "0")? == [true];
    let group_split = match (split_controls, std::env::var("QROX_MTP_GROUP_SPLIT").as_deref()) {
        (false, _) | (_, Err(std::env::VarError::NotPresent)) | (_, Ok("0")) => 0,
        (_, Ok("2")) if live_split => 2,
        (_, Ok("4")) if live_split => 4,
        _ => return Err(invalid()),
    };
    let full_flags = flags("QROX_MTP_FULL_SPLIT", "0")?;
    if full_flags.contains(&true) && !(use_mtp && live_split) {
        return Err(invalid());
    }
    let direct_flags = flags("QROX_MTP_DIRECT_GROUP", "0")?;
    let busy_flags = flags("QROX_MTP_BUSY_SPLIT", "0")?;
    let flat_two_flags = flags("QROX_MTP_FLAT_TWO", "0")?;
    let down8_flags = flags("QROX_MTP_DOWN8", "0")?;
    let split_tail = live_split && flags("QROX_MTP_SPLIT_TAIL", "0")? == [true];
    let stack_pairs = flags("QROX_MTP_STACK_PAIR", "0")?;
    // Options requiring stack storage must be safe on every round.
    let stack_pair = group_split == 4 && stack_pairs.iter().all(|&v| v);
    let stage_down = flags("QROX_MTP_STAGE_DOWN", "0")? == [true];
    let queue_limits = std::env::var("QROX_MTP_QUEUE_LOCAL")
        .unwrap_or_else(|_| "0".into())
        .split(',')
        .map(|v| match v {
            "0" => Ok(0),
            "1" if live_split && !split_tail => Ok(1),
            "2" if stack_pair && !split_tail => Ok(2),
            _ => Err(invalid()),
        })
        .collect::<io::Result<Vec<_>>>()?;
    let local_pair = stack_pair && split_tail && flags("QROX_MTP_LOCAL_PAIR", "0")? == [true];
    let pair_two = match (use_mtp, std::env::var("QROX_MTP_Q6_TWO").as_deref()) {
        (false, _) | (_, Err(std::env::VarError::NotPresent)) | (_, Ok("off")) => [false; 2],
        (_, Ok("gate")) if stack_pair => [true, false],
        (_, Ok("down")) if stack_pair => [false, true],
        (_, Ok("both")) if stack_pair => [true; 2],
        _ => return Err(invalid()),
    };
    if stage_down && (!stack_pair || pair_two[1]) {
        return Err(invalid());
    }
    let expert_guards = flags("QROX_MTP_EXPERT_GUARD", "0")?;
    let live_profile = split_controls && flags("QROX_PROFILE_MTP_EXPERTS", "0")? == [true];
    let mtp = if use_mtp {
        Some(mtp::Weights::load(mtp_path.unwrap())?)
    } else {
        None
    };
    let lookup = flags("QROX_LOOKUP", "0")?;
    let threads = std::env::var("QROX_THREADS")
        .unwrap_or_else(|_| "1".into())
        .split(',')
        .map(|s| {
            s.parse::<usize>()
                .ok()
                .filter(|x| (1..=256).contains(x))
                .ok_or_else(invalid)
        })
        .collect::<io::Result<Vec<_>>>()?;
    let layer_ranges = match std::env::var("QROX_REPLAY_LAYERS") {
        Err(std::env::VarError::NotPresent) => None,
        Ok(spec) if std::env::var_os("QROX_ISOLATE_LAYERS").is_some() => {
            Some(replay_layers(&spec, threads.len())?)
        }
        _ => return Err(invalid()),
    };
    let start = Instant::now();
    let mut idx = Index::scan(r)?;
    let mac_pair = cfg!(all(target_os = "macos", target_arch = "aarch64"))
        && mac_live_pair(&threads, &mtp_draft, idx.q6_embedding());
    let live_run = flags("QROX_MTP_LIVE_RUN", "0")? == [true]
        && idx.q6_embedding()
        && mtp_backoff == [false]
        && live_run_default(&mtp_draft, &adaptive_mtp, mtp_coarse, |k| {
            std::env::var_os(k).is_some()
        });
    let live = if live_run {
        println!("mtp_live_run=true");
        "1"
    } else {
        live_default(
            (NATIVE_VNNI && fixed_default == "1" || mac_pair) && mtp_backoff == [false],
            &mtp_draft,
            &adaptive_mtp,
            mtp_coarse,
            |k| std::env::var_os(k).is_some(),
        )
    };
    let explicit_mix = std::env::var_os("QROX_LIVE_MIX").is_some();
    let [live_gdn, live_qsa, live_mix, live_columns] = LIVE_OPTIONS.map(|k| flags(k, live));
    let (live_gdn, live_qsa, live_mix, live_columns) =
        (live_gdn?, live_qsa?, live_mix?, live_columns?);
    // Keep the original four defaults independent of the newer pair's overrides.
    let pair = live_pair_default(live, |k| std::env::var_os(k).is_some());
    // PLE already consumes only 2/3 live rows on the automatic Q6
    // schedule. Avoid touching unrelated n-grams for dummy token padding.
    let input_default = if pair == "1" && idx.q6_embedding()
        && std::env::var_os("QROX_TRIM_SUFFIX").is_none()
    {
        "1"
    } else {
        "0"
    };
    let input_flags = flags("QROX_MTP_TRIM_INPUTS", input_default)?;
    let flash_inputs = flags("QROX_DFLASH_TRIM_INPUTS", "0")?;
    let compact_flags = flags("QROX_MTP_COMPACT_PAIR", "0")?;
    let residual_flags = flags("QROX_MTP_TRIM_RESIDUAL", if live_run { "1" } else { "0" })?;
    let trim_suffix = use_mtp && flags("QROX_TRIM_SUFFIX", "0")? == [true];
    let auto_gate = gate2_default(pair, &tail_rows);
    let dual_gate = flags("QROX_DUAL_GATE", "0")? == [true];
    let rms_lanes = flags("QROX_MIX_RMS_LANES", "0")?;
    let reuse_mix = flags("QROX_REUSE_MIX", "0")?;
    let share_token = flags("QROX_MTP_SHARE_TOKEN", "0")?;
    let direct_gates = flags("QROX_DIRECT_GATE2", "0")?;
    let gates2 = flags("QROX_FUSE_GATE2", auto_gate)?;
    let gates34 = flags("QROX_FUSE_GATE34", "0")?;
    let borrow_pairs = flags(
        "QROX_BORROW_PAIR",
        if gates2.iter().all(|&enabled| enabled) {
            auto_gate
        } else {
            "0"
        },
    )?;
    let direct_add = flags("QROX_MTP_DIRECT_ADD", "0")?;
    let router_tile = flags("QROX_LIVE_ROUTER_TILE", "0")?;
    let live_router = flags("QROX_LIVE_ROUTER", pair)?;
    let live_ple = flags("QROX_LIVE_PLE", pair)?;
    let prefix_unroll = flags("QROX_PREFIX_UNROLL", "0")? == [true];
    let prefix_scales = flags("QROX_PREFIX_SCALES", "0")? == [true];
    let fixed_scales = flags("QROX_PREFIX_FIXED_SCALES", "0")? == [true];
    if prefix_unroll && (prefix_scales || !NATIVE_VNNI) || fixed_scales && !prefix_scales {
        return Err(invalid());
    }
    let pack_long = flags("QROX_PACK_LONG", "0")?;
    let pack_prefix = flags("QROX_PACK_PREFIX", "0")?;
    let mix_pair_scales = flags("QROX_MIX_PAIR_SCALES", "0")?;
    let gdn_prefix = flags(
        "QROX_GDN_PREFIX",
        prefix_default(auto_gate, &gates2, &borrow_pairs, &lookup),
    )?;
    // SAFETY: the model file must remain immutable for the lifetime of this command.
    idx.expert_map = Some(std::sync::Arc::new(unsafe {
        memmap2::Mmap::map(r.get_ref())?
    }));
    let [map_q8] = flags("QROX_MMAP_Q8", "0")?
        .try_into()
        .map_err(|_| invalid())?;
    idx.map_q8 = map_q8;
    let cfg = Ngrams::load(r)?;
    let pieces = if fields.contains(&true) {
        fields::pieces(
            &crate::gguf::vocabulary(r, idx.expert_map.as_deref().unwrap())?,
            &ids,
        )
    } else {
        Default::default()
    };
    let tab = Index::scan(table)?;
    let mut layers = Vec::new();
    for i in 0..40 {
        layers.push(if i % 4 == 3 {
            Block::Qsa(Linear::load(r, &idx, i)?)
        } else {
            Block::Gdn(Linear::load(r, &idx, i)?)
        });
    }
    let ple = ple::Layer::load(&idx, r)?;
    let (head, out) = load_head(&idx, r)?;
    let mut model = Model {
        drafter,
        mtp,
        pieces,
        layers,
        ple,
        cfg,
        idx,
        tab,
        head,
        out,
        coarse: None,
        mtp_coarse: None,
        #[cfg(all(
            target_arch = "x86_64",
            target_feature = "avx512vnni",
            target_feature = "avx512vl",
            target_feature = "f16c",
            target_feature = "fma"
        ))]
        pair_lanes: false,
        #[cfg(all(
            target_arch = "x86_64",
            target_feature = "avx512vnni",
            target_feature = "avx512vl",
            target_feature = "f16c",
            target_feature = "fma"
        ))]
        head_lanes: None,
        #[cfg(all(
            target_arch = "x86_64",
            target_feature = "avx512vnni",
            target_feature = "avx512vl",
            target_feature = "f16c",
            target_feature = "fma"
        ))]
        head16: None,
    };
    println!("load_ms={:.2}", start.elapsed().as_secs_f64() * 1e3);
    #[cfg(all(
        target_arch = "x86_64",
        target_feature = "avx512vnni",
        target_feature = "avx512vl",
        target_feature = "f16c",
        target_feature = "fma"
    ))]
    let (mut prefer_zmm, mut preferred_rows, mut preferred_shapes) = (None, [None; 2], None);
    let mut cached_coarse = None;
    #[cfg(all(
        target_arch = "x86_64",
        target_feature = "avx512vnni",
        target_feature = "avx512vl",
        target_feature = "f16c",
        target_feature = "fma"
    ))]
    let mut cached_head = None;
    let mut references = std::collections::BTreeMap::new();
    let pair_tune_flags = flags("QROX_MTP_PAIR_TUNE", "0")?;
    if pair_tune_flags.contains(&true) && (!use_mtp || six || !model.idx.q6_embedding()
        || SPLIT_OPTIONS.into_iter().any(|k| std::env::var_os(k).is_some())) {
        return Err(invalid());
    }
    let fixed_q6_mtp = adaptive_mtp == [false]
        && mtp_backoff == [false]
        && mtp_coarse == 2
        && model.idx.q6_embedding();
    let amd_q6_mtp = NATIVE_VNNI && fixed_default == "1" && fixed_q6_mtp && !six;
    let split_eligible = (cfg!(all(target_os = "macos", target_arch = "aarch64"))
        || (NATIVE_VNNI && fixed_default == "1"))
        && mtp_draft == [1]
        && fixed_q6_mtp;
    #[cfg(all(
        target_arch = "x86_64",
        target_feature = "avx512vnni",
        target_feature = "avx512vl",
        target_feature = "f16c",
        target_feature = "fma"
    ))]
    let rounds = threads.len();
    for (round, t) in threads.into_iter().enumerate() {
        let live_join = live_joins[round % live_joins.len()];
        let pair_tune = pair_tune_flags[round % pair_tune_flags.len()];
        let split = !pair_tune && auto_split(t, split_eligible, |k| std::env::var_os(k).is_some());
        let trim_residual = trim_suffix || (use_mtp && residual_flags[round % residual_flags.len()]);
        let compact_pair = trim_residual && compact_flags[round % compact_flags.len()];
        let trim_inputs = trim_suffix || (use_mtp && input_flags[round % input_flags.len()]);
        let live_split = live_split || split;
        // Only the four-worker AMD one-draft layout was profiled.
        // auto_split excludes every explicit pair layout, including opt-outs.
        let stack_pair = (split && amd_q6_mtp && use_mtp)
            || (group_split == 4 && stack_pairs[round % stack_pairs.len()]);
        let queue_local = queue_limits[round % queue_limits.len()];
        let flat_two = live_split && flat_two_flags[round % flat_two_flags.len()];
        let down8 = live_split && down8_flags[round % down8_flags.len()];
        let direct_group = group_split == 4 && !stage_down && direct_flags[round % direct_flags.len()];
        let busy_split = live_split && !down8 && busy_flags[round % busy_flags.len()];
        println!("mtp_busy_split={busy_split}");
        let group_split = if split { 4 } else { group_split };
        #[cfg(unix)]
        if std::env::var_os("QROX_RANDOM_MAP").is_some() {
            let random = random_flags[round % random_flags.len()];
            model.idx.expert_map.as_ref().unwrap().advise(if random {
                memmap2::Advice::Random
            } else {
                memmap2::Advice::Normal
            })?;
            println!("random_map={random}");
        }
        #[cfg(unix)]
        let prefetch = prefetch_flags[round % prefetch_flags.len()];
        #[cfg(unix)]
        println!("prefetch_experts={prefetch}");
        let grouped = options[round % options.len()];
        let fused = fusion[round % fusion.len()];
        let fixed_two = fixed_two_flags[round % fixed_two_flags.len()];
        let prefetch6 = prefetch6_flags[round % prefetch6_flags.len()];
        let zmm4 = zmm4_flags[round % zmm4_flags.len()];
        let align6 = align6_flags[round % align6_flags.len()];
        println!("gdn_zmm4={zmm4} gdn_align6={align6}");
        let keep = prefetch6 || keep_flags[round % keep_flags.len()];
        let recover_pair = recover_flags[round % recover_flags.len()];
        println!("gdn_keep6={keep} gdn_prefetch6={prefetch6} gdn_recover_pair={recover_pair}");
        let stripe = keep || stripe_flags[round % stripe_flags.len()];
        println!("gdn_stripe={stripe}");
        let temporal = stripe || temporal_flags[round % temporal_flags.len()];
        println!("gdn_temporal={temporal}");
        let pipeline6 = pipeline6_flags[round % pipeline6_flags.len()];
        let lazy_recovery = six && lazy_flags[round % lazy_flags.len()];
        println!("gdn_pipeline6={pipeline6} gdn_lazy_recovery={lazy_recovery}");
        let pipeline32 = pipelines32[round % pipelines32.len()];
        let pipeline = pipeline32 || pipelines[round % pipelines.len()];
        println!("gdn_pipeline={pipeline} gdn_pipeline32={pipeline32}");
        let temporal6 = fused && !pipeline6 && temporal6_flags[round % temporal6_flags.len()];
        println!("gdn_fused={fused} gdn_temporal6={temporal6}");
        let parallel = heads[round % heads.len()];
        let causal_rows = causal_flags[round % causal_flags.len()];
        println!("qsa_causal={causal_rows}");
        let batch_heads = batch_flags[round % batch_flags.len()];
        println!("qsa_batch_heads={batch_heads}");
        let qsa_rows = batch_heads || row_flags[round % row_flags.len()];
        println!("qsa_rows={qsa_rows}");
        let share_keys = key_flags[round % key_flags.len()];
        let index_four = index_flags[round % index_flags.len()];
        println!("qsa_index_four={index_four}");
        let four_keys = four_key_flags[round % four_key_flags.len()];
        println!("qsa_four_keys={four_keys}");
        let share_values = value_flags[round % value_flags.len()];
        let fused_qkv = qkv_flags[round % qkv_flags.len()];
        println!("qsa_qkv={fused_qkv}");
        println!("qsa_keys={share_keys} qsa_values={share_values}");
        println!("qsa_parallel={parallel}");
        if six {
            println!("grouped={grouped}");
        } else {
            println!("prefill6={grouped}");
        }
        let pack_single = one_pack[round % one_pack.len()];

        let hc16 = hc_stripes[round % hc_stripes.len()];
        let pair_down = pair_down_flags[round % pair_down_flags.len()];
        if pair_down && !hc16 {
            return Err(invalid());
        }
        let mix_streams = hc16 || streams[round % streams.len()];
        println!("hc16={hc16} mix_streams={mix_streams}");
        let gate = hc16 || gates[round % gates.len()];
        let hc_panel = hc_panels[round % hc_panels.len()];
        let borrow_pair = borrow_pairs[round % borrow_pairs.len()];
        let lanes = rms_lanes[round % rms_lanes.len()];
        println!("mix_rms_lanes={lanes}");
        let recycle_mix = reuse_mix[round % reuse_mix.len()];
        if let Some(w) = model.mtp.as_mut() {
            w.share_token = share_token[round % share_token.len()];
            println!("mtp_share_token={}", w.share_token);
        }
        let direct_gate = direct_gates[round % direct_gates.len()];
        let gate2 = gates2[round % gates2.len()];
        let gate34 = gates34[round % gates34.len()];
        let hc_short = hc_short_flags[round % hc_short_flags.len()];
        if hc_short && !(hc16 && hc_panel) {
            return Err(invalid());
        }
        let gate6 = hc_panel || gates6[round % gates6.len()];
        println!("fuse_gate6={gate6} hc_panel6={hc_panel}");
        println!("fuse_gate={gate}");
        let sum = sums[round % sums.len()];
        println!("tile_sum={sum}");
        let prompt_parallel = prompt_par[round % prompt_par.len()];
        let shared_tail = shared_tails[round % shared_tails.len()];
        let mix_prefix = mix_for_round(
            live_mix[round % live_mix.len()],
            explicit_mix,
            (pair_down || hc_short) && hc_panel,
            live_gdn[round % live_gdn.len()] || live_qsa[round % live_qsa.len()],
        );
        let tiled = router_tile[round % router_tile.len()];
        if router_tile.contains(&true) {
            println!("live_router_tile={tiled}");
        }
        println!(
            "live_mix={mix_prefix} live_router={}",
            live_router[round % live_router.len()]
        );
        let live_cols = live_columns[round % live_columns.len()];
        let add_columns = direct_add[round % direct_add.len()] && live_cols;
        println!("mtp_direct_add={add_columns}");
        let batch_columns = shared_columns[round % shared_columns.len()];
        println!("prompt_parallel={prompt_parallel} shared_tail={shared_tail} shared_columns={batch_columns} live_columns={live_cols}");
        let shared_rows = shared_flags[round % shared_flags.len()];
        println!("shared_rows={shared_rows}");
        let down_sum = down_sums[round % down_sums.len()];
        println!("down_sum={down_sum}");
        let split = split_flags[round % split_flags.len()];
        println!("expert_split={split}");
        let wide_q45 = wide_q45_flags[round % wide_q45_flags.len()];
        let six_split = six_splits[round % six_splits.len()];
        let six_pipe = six_pipes[round % six_pipes.len()];
        let six_queue = six_pipe == SixPipe::Off && six_queues[round % six_queues.len()];
        let finish = if six_queue || six_pipe != SixPipe::Off {
            0
        } else {
            six_finish[round % six_finish.len()]
        };
        let six_balance =
            six_pipe == SixPipe::Off && (finish != 0 || six_balances[round % six_balances.len()]);
        let lpt = lpt_modes[round % lpt_modes.len()];
        let queue = queues[round % queues.len()];
        let spread_groups = spreads[round % spreads.len()];
        println!("expert_spread={spread_groups} expert_queue={queue} expert_lpt={lpt} six_queue={six_queue} six_balance={six_balance} finish_divisor={finish} six_pipe={six_pipe:?}");
        let chunk_groups = chunks[round % chunks.len()];
        println!("wide_q45={wide_q45} expert_chunks={chunk_groups}");
        let pair = router_pairs[round % router_pairs.len()];
        let rows = router_flags[round % router_flags.len()];
        let tile = router_tiles[round % router_tiles.len()];
        let mut compact_layers = 0usize;
        for layer in &mut model.layers {
            let ffn = match layer {
                Block::Gdn(m) => &mut m.ffn,
                Block::Qsa(m) => {
                    m.attn.set_fused_qkv(fused_qkv);
                    &mut m.ffn
                }
            };
            compact_layers += usize::from(ffn.compact_router(compact[round % compact.len()]));
            ffn.paired_router = pair;
            ffn.parallel_router = rows;
            ffn.tiled_router = tile;
            ffn.split_experts = split;
            ffn.wide_q45 = wide_q45;
            ffn.chunk_groups = chunk_groups;
            ffn.spread_groups = spread_groups;
            #[cfg(unix)]
            {
                ffn.prefetch = prefetch;
            }
        }
        println!("router_rows={rows} router_tile={tile} router_bf16_layers={compact_layers} router_pair={pair}");
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(t)
            .stack_size(8 << 20)
            .build()
            .map_err(io::Error::other)?;
        let score_rows = verify_rows[round % verify_rows.len()];
        let (ref label, tail) = tail_rows[round % tail_rows.len()];
        let join_ba = join_ba_flags[round % join_ba_flags.len()];
        let borrow_z = borrow_z_flags[round % borrow_z_flags.len()];
        let input_pair = gdn_pair[round % gdn_pair.len()];
        println!("gdn_input_pair={input_pair}");
        let pair_rows = pair_rows[round % pair_rows.len()];
        let packed_prefix = pack_prefix[round % pack_prefix.len()];
        let packed_long = pack_long[round % pack_long.len()];
        if packed_long
            && (!(NATIVE_VNNI || cfg!(all(target_arch = "aarch64", target_feature = "dotprod")))
                || tail[2..] != [0, 0]
                || short_panels[round % short_panels.len()])
        {
            return Err(invalid());
        }
        let mix_scales = mix_pair_scales[round % mix_pair_scales.len()];
        if packed_prefix
            && (!(NATIVE_VNNI || cfg!(all(target_arch = "aarch64", target_feature = "dotprod")))
                || pair_rows != 0
                || tail[..2] != [0, 0])
        {
            return Err(invalid());
        }
        println!("pack_prefix={packed_prefix}");
        println!("mix_pair_scales={mix_scales}");
        println!("prefix_unroll={}", packed_prefix && prefix_unroll);
        println!("prefix_scales={}", packed_prefix && prefix_scales);
        if fixed_scales && packed_prefix {
            println!("prefix_fixed_scales=true");
        }
        let prefix = packed_prefix || packed_long || pair_rows != 0 || gdn_prefix[round % gdn_prefix.len()];
        if pair_rows != 0 && tail[0] != 0 {
            return Err(invalid());
        }
        println!("q8_tail_rows={label} gdn_prefix={prefix}");
        let tasks = q8_tasks[round % q8_tasks.len()];
        println!("q8_tasks={tasks}");
        let guided = guided_flags[round % guided_flags.len()];
        println!("q8_guided={guided}");
        let single = single_rows[round % single_rows.len()];
        let packed = packing[round % packing.len()];
        let expand = matches!(packed, Packing::Expanded);
        println!("expand_q8={expand}");
        let min_rows = match packed {
            Packing::Off => usize::MAX,
            Packing::Expanded
            | Packing::All
            | Packing::Auto
            | Packing::Gdn
            | Packing::Large
            | Packing::Shapes
            | Packing::Zmm => 0,
            Packing::Head => model.out.rows,
        };
        #[cfg(all(
            target_arch = "x86_64",
            target_feature = "avx512vnni",
            target_feature = "avx512vl",
            target_feature = "f16c",
            target_feature = "fma"
        ))]
        let (single, pack_single) = {
            use crate::parallel::vnni;
            let zmm = match packed {
                Packing::Zmm => true,
                Packing::Auto | Packing::Gdn | Packing::Large | Packing::Shapes => {
                    *prefer_zmm.get_or_insert_with(|| vnni::prefer_zmm(&model.out.blocks))
                }
                _ => false,
            };
            let shapes = matches!(packed, Packing::Shapes).then(|| {
                *preferred_shapes.get_or_insert_with(|| vnni::probe_shapes(&model.out.blocks, zmm))
            });
            let large = if matches!(packed, Packing::Gdn | Packing::Large) {
                if model.out.blocks.len() != 248320 * 64 {
                    return Err(invalid());
                }
                pool.install(|| {
                    vnni::tune_large(&model.out.blocks, zmm, matches!(packed, Packing::Large))
                })
            } else {
                [None; 3]
            };
            pool.broadcast(|_| {
                vnni::LARGE.set(large);
                vnni::SHAPES.set(shapes);
                vnni::ZMM.set(zmm);
            });
            println!("q8_zmm={zmm}");
            if single == 0 {
                let compare = pack_single.is_none();
                let (rows, pack) = *preferred_rows[usize::from(compare)]
                    .get_or_insert_with(|| vnni::probe_rows(&model.out.blocks, compare));
                (rows, pack_single.or(Some(pack)))
            } else {
                (single, pack_single)
            }
        };
        let pairs8 = pairs8[round % pairs8.len()]
            && cfg!(all(
                target_arch = "x86_64",
                target_feature = "avx512vnni",
                target_feature = "avx512vl",
                target_feature = "f16c",
                target_feature = "fma"
            ));
        let group_scales = pairs8 && grouped_scales[round % grouped_scales.len()];
        println!("single_pairs={pairs8}");
        println!("single_group_scales={group_scales}");
        let pack_single = pack_single.ok_or_else(invalid)?;
        println!("pack_single={pack_single}");
        let window6 = window6s[round % window6s.len()];
        println!("gdn_window6={window6}");
        let quad = quads[round % quads.len()];
        let pair = pairs[round % pairs.len()];
        let reg = registers[round % registers.len()];
        let fixed = (fixed4[round % fixed4.len()], fixed5[round % fixed5.len()]);
        println!("fixed_q4={} fixed_q5={}", fixed.0, fixed.1);
        println!("gdn_pair={pair} gdn_reg={reg} gdn_quad={quad}");
        let q6_blocks4 = blocks4_flags[round % blocks4_flags.len()] && qrox::q6::HAS_CENTERED;
        let tuned_triple = cfg!(target_feature = "gfni") && qrox::q6::HAS_CENTERED
            && triple_flags[round % triple_flags.len()];
        let tuned_pair = pair_two == [true; 2] && tuned_flags[round % tuned_flags.len()];
        let scale_pair = tuned_pair && cfg!(all(target_arch = "x86_64", target_feature = "avx512vnni", target_feature = "f16c"))
            && scale_flags[round % scale_flags.len()];
        let pf16_pair = tuned_pair && cfg!(all(target_arch = "x86_64", target_feature = "avx512vnni"))
            && pf16_flags[round % pf16_flags.len()];
        let ahead_pair = tuned_pair && cfg!(all(target_arch = "x86_64", target_feature = "avx512vnni"))
            && ahead_flags[round % ahead_flags.len()];
        let early_pair = tuned_pair && cfg!(all(target_arch = "x86_64", target_feature = "avx512vnni", target_feature = "gfni"))
            && early_flags[round % early_flags.len()];
        let align_pair = tuned_pair && cfg!(all(target_arch = "x86_64", target_feature = "avx512vnni", target_feature = "gfni"))
            && align_flags[round % align_flags.len()];
        if (pf16_pair && scale_pair) || [ahead_pair, scale_pair, align_pair, early_pair].into_iter().filter(|&on| on).count() > 1 {
            return Err(invalid());
        }
        let packed_gfni = cfg!(target_feature = "gfni") && !six && q6_blocks4
            && packed_gfni_flags[round % packed_gfni_flags.len()];
        let packed_gate = packed_gfni || (cfg!(target_feature = "gfni") && !six && q6_blocks4
            && gate_gfni_flags[round % gate_gfni_flags.len()]);
        let packed_group = packed_gate && cfg!(target_feature = "f16c")
            && packed_group_flags[round % packed_group_flags.len()];
        let packed_pf4 = packed_gate && packed_pf4_flags[round % packed_pf4_flags.len()];
        let seed_gate = packed_gate && seed_gate_flags[round % seed_gate_flags.len()];
        if (packed_group && packed_pf4) || (seed_gate && (packed_group || packed_pf4)) {
            return Err(invalid());
        }
        let q6_gfni_down = !packed_gfni && cfg!(target_feature = "gfni") && !six && q6_blocks4
            && gfni6_flags[round % gfni6_flags.len()];
        let q6_shuffle_down = !packed_gfni && !q6_gfni_down && !six && q6_blocks4 && shuffle6_flags[round % shuffle6_flags.len()];
        let q6_sparse_down =
            !packed_gfni && !q6_gfni_down && !q6_shuffle_down && !six && q6_blocks4 && sparse6_flags[round % sparse6_flags.len()];
        let q6_stream = !packed_gfni && !six && q6_blocks4 && stream6_flags[round % stream6_flags.len()];
        let q6_row_gate = !packed_gate && !six && q6_blocks4 && !q6_stream && row6_flags[round % row6_flags.len()];
        let q6_two = two_flags[round % two_flags.len()] && qrox::q6::HAS_CENTERED;
        let q6_reload_down = q6_two && reload_flags[round % reload_flags.len()];
        let q6_fused =
            (q6_two || fused_offsets[round % fused_offsets.len()]) && qrox::q6::HAS_CENTERED;
        let q6_fold = q6_two || (q6_fused && q6_fold_flags[round % q6_fold_flags.len()]);
        let q6_packed =
            !q6_fused && packed_offsets[round % packed_offsets.len()] && qrox::q6::HAS_CENTERED;
        let q6_centered = if qrox::q6::HAS_CENTERED {
            match centered[round % centered.len()] {
                0 if q6_packed || q6_fused => 6,
                n => n,
            }
        } else {
            0
        };
        println!("q6_centered_max={q6_centered} q6_packed={q6_packed} q6_fused={q6_fused} q6_fold={q6_fold} q6_blocks4={q6_blocks4} q6_stream={q6_stream} q6_sparse_down={q6_sparse_down} q6_shuffle_down={q6_shuffle_down} q6_row_gate={q6_row_gate} q6_two={q6_two} q6_reload_down={q6_reload_down}");
        let iq4_planes = planes[round % planes.len()] && qrox::iq4::HAS_PLANES;
        let iq4_blocks4 = iq4_planes && iq4_blocks4_flags[round % iq4_blocks4_flags.len()];
        let iq4_fold = iq4_planes && iq4_fold_flags[round % iq4_fold_flags.len()];
        let iq4_pack = iq4_fold && iq4_pack_flags[round % iq4_pack_flags.len()];
        println!("iq4_pack={iq4_pack} iq4_planes={iq4_planes} iq4_fold={iq4_fold} iq4_blocks4={iq4_blocks4}");
        let iq4 = iq4_planes || share_iq4[round % share_iq4.len()];
        println!("share_iq4={iq4}");
        let dual6 = q6_lanes32[round % q6_lanes32.len()] && qrox::q6::HAS_LANES16 && !chunk_groups;
        let lanes =
            dual6 || lanes16[round % lanes16.len()] && qrox::q6::HAS_LANES16 && !chunk_groups;
        let dual = q45_lanes32[round % q45_lanes32.len()] && qrox::q6::HAS_LANES16 && !chunk_groups;
        let q45_lanes = dual
            || q45_lanes16[round % q45_lanes16.len()] && qrox::q6::HAS_LANES16 && !chunk_groups;
        let dual_iq4 =
            iq4_lanes32[round % iq4_lanes32.len()] && qrox::q6::HAS_LANES16 && !chunk_groups;
        let iq4_lanes = dual_iq4
            || iq4_lanes16[round % iq4_lanes16.len()] && qrox::q6::HAS_LANES16 && !chunk_groups;
        let panel_min = panel_min[round % panel_min.len()];
        println!("q6_lanes16={lanes} q45_lanes16={q45_lanes} q45_lanes32={dual} iq4_lanes16={iq4_lanes} iq4_lanes32={dual_iq4} panel_min={panel_min} q6_lanes32={dual6}");
        let panels = panel_flags[round % panel_flags.len()] && !chunk_groups;
        let iq8 = iq4 && !chunk_groups && iq8_flags[round % iq8_flags.len()];
        let eight = expert8[round % expert8.len()] && !chunk_groups;
        let hot = hot_rows[round % hot_rows.len()];
        if hot != 0 {
            println!("hot_rows={hot}");
        }
        let balance = balances[round % balances.len()] && !chunk_groups;
        println!("expert8={eight} expert_balance={balance} expert_panels={panels} iq4_8={iq8}");
        let share = eight || share_q45[round % share_q45.len()];
        let fold = share && qrox::q6::HAS_LANES16 && fold_flags[round % fold_flags.len()];
        let q45_columns = fold && column_flags[round % column_flags.len()];
        let q45_two = fold && !q45_columns && q45_two_flags[round % q45_two_flags.len()];
        let single45 = qrox::q6::HAS_LANES16
            && (single45_flags[round % single45_flags.len()]
                || auto_single45(t, amd_q6_mtp, &mtp_draft, |key| std::env::var_os(key).is_some()));
        println!("single45={single45}");
        let shared_planes45 = fold
            && !q45_columns
            && !q45_two
            && shared_planes45_flags[round % shared_planes45_flags.len()];
        println!("q45_shared_planes={shared_planes45}");
        let planes45 = qrox::q6::HAS_LANES16 && planes45_flags[round % planes45_flags.len()];
        println!("q45_planes={planes45}");
        println!("q45_two={q45_two}");
        println!("q45_fold={fold}");
        println!("q45_columns={q45_columns}");
        let group_quarters = quarters[round % quarters.len()];
        let group_halves = halves[round % halves.len()];
        println!("group_halves={group_halves} quarter_min={group_quarters}");
        let join_projections = join_flags[round % join_flags.len()];
        println!("expert_join={join_projections}");
        let borrow_inputs = borrow_flags[round % borrow_flags.len()];
        let reuse_groups = scratch_flags[round % scratch_flags.len()];
        let reuse_outputs = reuse_flags[round % reuse_flags.len()];
        let prompt_buffer = reuse_outputs.then(crate::moe::PromptBuffer::default);
        println!("share_q45={share} reuse_outputs={reuse_outputs} reuse_groups={reuse_groups} borrow_inputs={borrow_inputs}");
        let simd = simd_quant[round % simd_quant.len()];
        let bias = q8_bias[round % q8_bias.len()];
        if bias && !simd {
            return Err(invalid());
        }
        println!("q8_bias={bias}");
        let sigmoid = crate::silu::AVAILABLE && hc_sigmoid[round % hc_sigmoid.len()];
        println!("hc_sigmoid={sigmoid}");
        let silu = crate::silu::AVAILABLE && simd_silu[round % simd_silu.len()];
        let hc_rms4 = rms4[round % rms4.len()];
        println!("hc_rms4={hc_rms4}");
        println!("simd_silu={silu}");
        println!("simd_quant={simd} q8_even={even}");
        println!("q8_direct={q8_direct}");
        let mtp_expert_guard = expert_guards[round % expert_guards.len()];
        let dflash_route_width = route_widths[round % route_widths.len()];
        if dflash_route_width && (!split_controls || !learned[round % learned.len()] || mtp_draft[round % mtp_draft.len()] != 0) {
            return Err(invalid());
        }
        let live_profile = live_profile || mtp_expert_guard || dflash_route_width;
        let full_split = full_flags[round % full_flags.len()];
        let tuner = pair_tune.then(|| std::sync::Arc::new(crate::moe::pair_tune::Tuner::default()));
        let full_gate = full_split.then(|| std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false)));
        let traffic = live_profile.then(|| std::sync::Arc::new(crate::moe::ExpertTraffic::default()));
        pool.broadcast(|_| {
            crate::moe::pair_tune::TUNER.with_borrow_mut(|slot| *slot = tuner.clone());
            crate::moe::FULL_SPLIT.with_borrow_mut(|f| *f = full_gate.clone());
            crate::moe::LIVE_TRAFFIC.with_borrow_mut(|t| *t = traffic.clone());
            crate::moe::PANEL_MIN.set(panel_min);
            crate::moe::LANES16.set(lanes);
            crate::moe::Q45_FOLD.set(fold);
            crate::moe::Q45_PLANES.set(planes45);
            crate::moe::Q45_SHARED_PLANES.set(shared_planes45);
            crate::moe::Q45_BLOCKS4.set(usize::from(single45));
            crate::moe::Q45_TWO.set(if q45_two {
                crate::moe::PAIRED_WIDTHS
            } else {
                0
            });
            crate::moe::Q45_COLUMNS.set(q45_columns);
            crate::moe::Q45_LANES32.set(dual);
            crate::moe::Q6_LANES32.set(dual6);
            crate::moe::Q45_LANES16.set(q45_lanes);
            crate::moe::IQ4_LANES16.set(iq4_lanes);
            crate::moe::IQ4_LANES32.set(dual_iq4);
            crate::moe::ROW_CACHE.set(panels);
            crate::moe::ROUTER_GROUPS.set(router_groups[round % router_groups.len()]);
            crate::moe::PROMPT_PAR.set(prompt_parallel);
            crate::moe::SHARED_TAIL.set(shared_tail);
            crate::linear::LIVE_MIX.set(mix_prefix);
            crate::moe::LIVE_COLUMNS.set(live_cols);
            crate::moe::LIVE_ROUTER_TILE.set(tiled);
            crate::moe::LIVE_ROUTER.set(live_router[round % live_router.len()]);
            crate::moe::SHARED_COLUMNS.set(batch_columns);
            crate::moe::SIX_SPLIT.set(six_split);
            crate::moe::SIX_PIPE.set(six_pipe);
            crate::moe::SIX_BALANCE.set(six_balance);
            crate::moe::SIX_FINISH.set(finish);
            crate::moe::SIX_QUEUE.set(six_queue);
            crate::moe::EXPERT_LPT.set(lpt);
            crate::moe::EXPERT_QUEUE.set(queue);
            crate::moe::EXPERT8.set(eight);
            crate::moe::IQ4_8.set(iq8);
            crate::moe::BALANCE_EXPERTS.set(balance);
            crate::moe::HOT_ROWS.set(hot);
            crate::moe::GROUP_QUARTERS.set(group_quarters);
            crate::moe::GROUP_HALVES.set(group_halves);
            crate::moe::JOIN_PROJECTIONS.set(join_projections);
            crate::moe::BORROW_INPUTS.set(borrow_inputs);
            crate::moe::REUSE_GROUPS.set(reuse_groups);
            crate::moe::REUSE_OUTPUTS.set(reuse_outputs);
            crate::moe::PROMPT_BUFFER.set(prompt_buffer.clone());
            crate::moe::SHARE_Q45.set(share);
            crate::moe::Q6_BLOCKS4.set(q6_blocks4);
            crate::moe::Q6_ROW_GATE.set(q6_row_gate);
            crate::moe::Q6_PACKED_GROUP.set(packed_group);
            crate::moe::Q6_SEED_GATE.set(seed_gate);
            crate::moe::Q6_PACKED_PF4.set(packed_pf4);
            crate::moe::Q6_GFNI_PACKED.set([packed_gate, packed_gfni]);
            crate::moe::Q6_PACKED_CALLS.set([0; 2]);
            crate::moe::Q6_GFNI_DOWN.set(q6_gfni_down);
            crate::moe::TUNED_TRIPLE.set(tuned_triple);
            crate::moe::TRIPLE_CALLS.set(0);
            crate::moe::TUNED_PAIR.set(tuned_pair);
            crate::moe::SCALE_PAIR.set(scale_pair);
            crate::moe::EARLY_PAIR.set(early_pair);
            crate::moe::ALIGN_PAIR.set(align_pair);
            crate::moe::PF16_PAIR.set(pf16_pair);
            crate::moe::AHEAD_PAIR.set(ahead_pair);
            crate::moe::TUNED_CALLS.set(0);
            crate::moe::EARLY_CALLS.set(0);
            crate::moe::ALIGN_CALLS.set(0);
            crate::moe::PF16_CALLS.set(0);
            crate::moe::AHEAD_CALLS.set(0);
            crate::moe::Q6_GFNI_CALLS.set(0);
            crate::moe::Q6_SHUFFLE_DOWN.set(q6_shuffle_down);
            crate::moe::Q6_SPARSE_DOWN.set(q6_sparse_down);
            crate::moe::Q6_STREAM
                .set([q6_stream, q6_stream && !q6_gfni_down && !q6_sparse_down && !q6_shuffle_down]);
            crate::moe::Q6_SEEDS.set([0, usize::from(q6_reload_down)]);
            crate::moe::Q6_TWO.set(if q6_two { crate::moe::PAIRED_WIDTHS } else { 0 });
            crate::moe::Q6_FOLD.set(q6_fold);
            crate::moe::Q6_FUSED.set(q6_fused);
            crate::moe::Q6_PACKED.set(q6_packed);
            crate::moe::Q6_CENTERED.set(q6_centered);
            crate::moe::IQ4_PLANES.set(iq4_planes);
            crate::moe::IQ4_FOLD.set(iq4_fold);
            crate::moe::IQ4_PACK.set(iq4_pack);
            crate::moe::IQ4_BLOCKS4.set(iq4_blocks4);
            crate::moe::SHARE_IQ4.set(iq4);
            crate::linear::MIX_STREAMS.set(mix_streams);
            crate::linear::FUSE_GATE.set(gate);
            crate::linear::TRIM_SUFFIX.set(trim_suffix);
            crate::linear::TRIM_RESIDUAL.set(trim_residual);
            crate::linear::COMPACT_PAIR.set(compact_pair);
            crate::linear::PAIR_BLOCKS.set(0);
            crate::linear::SKIPPED_RESIDUALS.set(0);
            crate::moe::LIVE_DIRECT_ADD.set(add_columns);
            crate::moe::LIVE_JOIN.set(live_join);
            crate::moe::LIVE_SHARED_ROWS.set(live_shared);
            crate::moe::LIVE_SPLIT.set(live_split);
            crate::moe::LIVE_BUSY_SPLIT.set(busy_split);
            crate::moe::LIVE_FLAT_TWO.set(flat_two);
            crate::moe::LIVE_DOWN8.set(down8);
            crate::moe::LIVE_GROUP_SPLIT.set(if pair_tune { 4 } else { group_split });
            crate::moe::LIVE_SPLIT_TAIL.set(split_tail);
            crate::moe::LIVE_QUEUE_LOCAL.set(queue_local);
            crate::moe::LIVE_STACK_PAIR.set(pair_tune || stack_pair);
            crate::moe::DIRECT_ROWS.set(0);
            crate::moe::LIVE_DIRECT_GROUP.set(direct_group);
            crate::moe::LIVE_STAGE_DOWN.set(stage_down);
            crate::moe::LIVE_LOCAL_PAIR.set(local_pair);
            crate::moe::LIVE_Q6_TWO.set(pair_two);
            crate::moe::LIVE_EXPERT_PROFILE.set(live_profile.then(Default::default));
            SKIPPED_INPUTS.set(0);
            BORROW_PAIR.set(borrow_pair);
            BORROW_CALLS.set(0);
            crate::linear::MIX_RMS_LANES.set(lanes);
            crate::linear::REUSE_MIX.set(recycle_mix);
            crate::linear::HC_SHORT.set(hc_short);
            crate::linear::HC_SHORT_HITS.set([0; 3]);
            crate::linear::HC_PAIR_DOWN.set(pair_down);
            crate::linear::HC_PAIR_HITS.set(0);
            crate::linear::MIX_HITS.set(0);
            crate::linear::DUAL_GATE.set(dual_gate);
            crate::linear::DUAL_GATE_CALLS.set(0);
            crate::linear::DIRECT_GATE2.set(direct_gate);
            crate::linear::FUSE_GATE2.set(gate2);
            crate::linear::GATE2_CALLS.set(0);
            crate::linear::FUSE_GATE34.set(gate34);
            crate::linear::GATE34_CALLS.set(0);
            crate::linear::FUSE_GATE6.set(gate6);
            crate::moe::DOWN_SUM.set(down_sum);
            crate::moe::TILE_SUM.set(sum);
            crate::shared::SHARED_ROWS.set(shared_rows);
            crate::linear::HC_RMS4.set(hc_rms4);
            crate::silu::HC.set(sigmoid);
            crate::silu::SIMD.set(silu);
            crate::shared::SIMD_QUANT.set(simd);
            crate::shared::Q8_BIAS.set(bias);
            crate::shared::Q8_EVEN.set(even);
            crate::shared::Q8_DIRECT.set(q8_direct);
            crate::moe::FIXED_K.set([fixed.0, fixed.1]);
            gdn::RECOVER_PAIR.set(recover_pair);
            gdn::FIXED_TWO.set(fixed_two);
            gdn::KEEP_SIX.set(keep);
            gdn::PREFETCH_SIX.set(prefetch6);
            gdn::WINDOW6.set(window6);
            gdn::INPUT_PAIR.set(input_pair);
            gdn::BORROW_Z.set(borrow_z);
            gdn::BORROW_Z_CALLS.set(0);
            gdn::REUSE_CONV.set(reuse_conv[round % reuse_conv.len()]);
            gdn::CONV_REUSES.set(0);
            gdn::REUSE_PAIR.set(reuse_pair[round % reuse_pair.len()]);
            gdn::QUAD_ROWS.set(quad);
            gdn::PAIR_ROWS.set(pair);
            gdn::REG_ROWS.set(reg);
            crate::parallel::SINGLE_PAIRS.set(pairs8);
            crate::parallel::GROUP_SCALES.set(group_scales);
            crate::parallel::PROFILE_REJECT.set(profile_reject[round % profile_reject.len()]);
            crate::parallel::COMPACT_REJECT.set(compact_reject[round % compact_reject.len()]);
            crate::parallel::PACK_SINGLE.set(pack_single);
            crate::parallel::SINGLE_ROWS.set(single);
            crate::parallel::VERIFY_ROWS.set(score_rows);
            crate::parallel::Q8_TASKS.set(tasks);
            crate::parallel::Q8_GUIDED.set(guided);
            crate::parallel::TAIL_ROWS.set(tail);
            crate::parallel::PREFIX_UNROLL.set(prefix_unroll);
            crate::parallel::PREFIX_FIXED_SCALES.set(fixed_scales);
            crate::parallel::PREFIX_SCALES.set(prefix_scales);
            crate::parallel::PACK_PREFIX.set(packed_prefix);
            crate::parallel::PACK_LONG.set(packed_long);
            crate::parallel::PACK_LONG_CALLS.set([0; 2]);
            crate::parallel::MIX_PAIR_SCALES.set(mix_scales);
            crate::parallel::GDN_PREFIX.set(prefix);
            crate::parallel::GDN_PAIR_ROWS.set(pair_rows);
            gdn::JOIN_BA.set(join_ba);
            gdn::BA_JOINS.set(0);
            gdn::SHORT_CALLS.set([0; 3]);
            gdn::DIRECT_CALLS.set(0);
            gdn::SHIFT_CALLS.set(0);
            gdn::PAIR_REUSES.set(0);
            gdn::PAIR_PROFILE.set(pair_profile.then(Default::default));
            crate::parallel::GDN_ZMM4.set(zmm4);
            crate::parallel::GDN_ALIGN6.set(align6);
            crate::parallel::EXPAND_Q8.set(expand);
            crate::parallel::PACK_MIN_ROWS.set(min_rows)
        });
        println!("single_q8={single}");
        println!("pack_q8={packed:?}");
        let mtp_plan_panel = plan_panel[round % plan_panel.len()];
        if mtp_plan_panel && (six || mtp_draft[round % mtp_draft.len()] == 0) {
            return Err(invalid());
        }
        let adaptive = mtp_plan_panel || (!six && adaptive[round % adaptive.len()]);
        let draft36 = adaptive || (!six && draft36[round % draft36.len()]);
        let mtp = mtp_draft[round % mtp_draft.len()];
        let reject_head = reject_head[round % reject_head.len()];
        println!("mtp_compact_reject={}", compact_reject[round % compact_reject.len()]);
        println!("mtp_draft={mtp}");
        let mtp_history_tail = history_tail[round % history_tail.len()];
        let mtp_short_key = short_key[round % short_key.len()];
        println!("mtp_history_tail={mtp_history_tail} mtp_short_key={mtp_short_key}");
        // Both learned drafters share the scheduling around a proposal.
        let learned = mtp > 0 || learned[round % learned.len()];
        let trim_flash = mtp == 0 && learned && trim_draft[round % trim_draft.len()]
            && flash_inputs[round % flash_inputs.len()];
        let trim_inputs = if mtp > 0 { trim_inputs } else { trim_flash };
        let reject_head = reject_head || (learned && mtp == 0 && flash_reject[round % flash_reject.len()]);
        let predict_wrapper = wrapper_flags[round % wrapper_flags.len()];
        let first_copy = first_flags[round % first_flags.len()];
        let online_example =
            first_copy || predict_wrapper || online_examples[round % online_examples.len()];
        let short_suffix = suffix_flags[round % suffix_flags.len()] && !only[round % only.len()];
        let lookup_first = short_suffix
            || online_example
            || lookup[round % lookup.len()]
            || fields[round % fields.len()]
            || template[round % template.len()]
            || columns[round % columns.len()]
            || examples[round % examples.len()]
            || records[round % records.len()]
            || only[round % only.len()];
        let backoff = mtp_backoff[round % mtp_backoff.len()];
        let cost_guard = mtp_cost_guard[round % mtp_cost_guard.len()];
        let mtp_chain_gate = chain_gate[round % chain_gate.len()];
        let mtp_chain_fast = chain_fast[round % chain_fast.len()];
        let mtp_chain_probe = chain_probe[round % chain_probe.len()];
        let mtp_probe_guard = probe_guard[round % probe_guard.len()];
        if mtp_probe_guard {
            if !mtp_chain_probe { return Err(invalid()); }
            println!("mtp_probe_guard=true");
        }
        if mtp_chain_probe {
            if !mtp_chain_gate || mtp_chain_fast { return Err(invalid()); }
            println!("mtp_chain_probe=true");
        }
        if mtp_chain_fast {
            if !mtp_chain_gate { return Err(invalid()); }
            println!("mtp_chain_fast=true");
        }
        let mtp_run_cap = run_cap[round % run_cap.len()];
        if mtp_run_cap {
            if mtp < 3 || mtp_chain_gate || backoff || adaptive_mtp[round % adaptive_mtp.len()] || mtp_expert_guard {
                return Err(invalid());
            }
            println!("mtp_run_cap=true");
        }
        if mtp_chain_gate {
            if mtp < 2 || backoff || adaptive_mtp[round % adaptive_mtp.len()] || mtp_expert_guard {
                return Err(invalid());
            }
            println!("mtp_chain_gate=true");
        }
        if cost_guard && !backoff {
            return Err(invalid());
        }
        if backoff && (mtp < 2 || adaptive_mtp[round % adaptive_mtp.len()]) {
            return Err(invalid());
        }
        let mtp_copy_min = usize::from(copy_min[round % copy_min.len()]);
        let mtp_copy_wide = copy_wide[round % copy_wide.len()];
        let copy_limit = if mtp_copy_wide { 5 } else { mtp };
        let mtp_plan_first = plan_first[round % plan_first.len()];
        if mtp_expert_guard && (!grouped || t < 2 || mtp < 2 || backoff || adaptive_mtp[round % adaptive_mtp.len()]
            || mtp_copy_min > 0 || mtp_copy_wide)
        {
            return Err(invalid());
        }
        let mtp_defer_plan = defer_plan[round % defer_plan.len()];
        if (mtp_defer_plan && !mtp_plan_first) || (mtp_plan_first && !mtp_copy_wide)
            || (mtp_copy_wide && (mtp_copy_min == 0 || !matches!(mtp, 1 | 2)))
            || (mtp_copy_min > 0 && (mtp_copy_min >= copy_limit || backoff || adaptive_mtp[round % adaptive_mtp.len()]))
        {
            return Err(invalid());
        }
        let mtp_prefix_pct = prefix_pct[round % prefix_pct.len()];
        let mtp_keep_pct = keep_pct[round % keep_pct.len()];
        let mtp_low_window = low_windows[round % low_windows.len()];
        let mtp_single_window = single_windows[round % single_windows.len()];
        let mtp_weak_window = weak_windows[round % weak_windows.len()];
        let mtp_pair_price = pair_price[round % pair_price.len()];
        let mtp_calibrate = calibrate[round % calibrate.len()];
        let mtp_flex = flex[round % flex.len()];
        let mtp_first_window = first_windows[round % first_windows.len()];
        let mtp_reject_pct = reject_pct[round % reject_pct.len()];
        let mtp_first_pct = first_pct[round % first_pct.len()];
        let mtp_deep_keep_pct = deep_keep_pct[round % deep_keep_pct.len()];
        let mut mtp_confidence = mtp::Confidence::new(
            mtp_first_pct,
            mtp_keep_pct,
            mtp_prefix_pct,
            mtp_deep_keep_pct,
        )?;
        let extra = probe_keep[round % probe_keep.len()];
        if extra != 0 {
            if !mtp_chain_probe { return Err(invalid()); }
            mtp_confidence.set_probe_keep(extra);
            println!("mtp_probe_keep_pct={extra}");
        }
        let floor = probe_pct[round % probe_pct.len()];
        if floor != 0 {
            if !mtp_chain_probe && !mtp_run_cap { return Err(invalid()); }
            mtp_confidence.set_probe_floor(floor);
            println!("mtp_probe_pct={floor}");
        }
        mtp_confidence.second_pct = second_pct[round % second_pct.len()];
        if compact_tail[round % compact_tail.len()] {
            if !auto_kana_rows[round % auto_kana_rows.len()] || mtp != 5
                || (mtp_prefix_pct, mtp_keep_pct, mtp_deep_keep_pct) != (95, 80, 0)
                || mtp_confidence.second_pct != 0 {
                return Err(invalid());
            }
            mtp_confidence.compact_tail = true;
        }
        if mtp_confidence.second_pct > 0 {
            if mtp_confidence.second_pct >= mtp_prefix_pct || mtp_keep_pct == 0 {
                return Err(invalid());
            }
            println!("mtp_second_pct={}", mtp_confidence.second_pct);
        }
        let mtp_cold_pause = cold_pauses[round % cold_pauses.len()];
        let mtp_cold_copy = cold_copies[round % cold_copies.len()];
        let mtp_novel_floor = novel_floor[round % novel_floor.len()];
        if mtp_novel_floor && (mtp_prefix_pct == 0 || mtp_first_pct >= 50
            || coarse_rows[round % coarse_rows.len()] == mtp::V
            || recent_rows[round % recent_rows.len()]
            || cluster_rows[round % cluster_rows.len()] || adaptive_rows[round % adaptive_rows.len()]
            || kana_rows[round % kana_rows.len()] || auto_kana_rows[round % auto_kana_rows.len()]) {
            return Err(invalid());
        }
        let mtp_weak_history = weak_history[round % weak_history.len()];
        let mtp_pair_bands = pair_bands[round % pair_bands.len()] || mtp_weak_history;
        let windows = [mtp_pair_price, mtp_calibrate, mtp_flex, mtp_pair_bands, mtp_first_window, mtp_weak_window, mtp_single_window, mtp_low_window]
            .into_iter().filter(|&on| on).count();
        if (mtp_confidence.compact_tail && windows > 0)
            || (mtp_weak_history && (pair_bands[round % pair_bands.len()] || mtp_keep_pct <= mtp_first_pct))
            || (mtp_cold_pause && !mtp_pair_bands)
            || (mtp_cold_copy && (!mtp_cold_pause || mtp != 5 || mtp_copy_min != 0 || mtp_expert_guard))
            || (mtp_pair_price && (mtp_first_pct == 0 || mtp_first_pct >= mtp_prefix_pct))
            || (windows > 0 && mtp_prefix_pct == 0)
            || (mtp_flex && (mtp_prefix_pct, mtp_keep_pct, mtp_deep_keep_pct) != (95, 80, 0))
            || windows > 1
            || (mtp_deep_keep_pct > 0 && mtp < 3)
            || (mtp_prefix_pct > 0 && mtp < 2)
            || ((mtp_prefix_pct > 0 || mtp_first_pct > 0 || mtp_reject_pct > 0)
                && (mtp == 0
                    || mtp_coarse != 2
                    || head_panels[round % head_panels.len()]
                    || !model.mtp.as_ref().is_some_and(|w| w.full_vocab())))
        {
            return Err(invalid());
        }
        println!("mtp_copy_wide={mtp_copy_wide}");
        println!("mtp_prefix_pct={mtp_prefix_pct}");
        if mtp_confidence.compact_tail { println!("mtp_compact_tail=true"); }
        if mtp_draft_run[round % mtp_draft_run.len()] {
            println!("mtp_draft_run=true");
        }
        println!("mtp_deep_keep_pct={mtp_deep_keep_pct}");
        println!("mtp_keep_pct={mtp_keep_pct}");
        println!("mtp_reject_pct={mtp_reject_pct}");
        println!("mtp_first_pct={mtp_first_pct}");
        println!("mtp_low_window={mtp_low_window}");
        println!("mtp_single_window={mtp_single_window}");
        println!("mtp_weak_window={mtp_weak_window}");
        println!("mtp_cold_pause={mtp_cold_pause}");
        println!("mtp_cold_copy={mtp_cold_copy}");
        println!("mtp_pair_bands={mtp_pair_bands}");
        println!("mtp_novel_floor={mtp_novel_floor}");
        println!("mtp_weak_history={mtp_weak_history}");
        if mtp_pair_price { println!("mtp_pair_price=true"); }
        if mtp_calibrate { println!("mtp_calibrate=true"); }
        if mtp_flex { println!("mtp_flex=true"); }
        println!("mtp_first_window={mtp_first_window}");
        let replay_layers = layer_ranges.as_ref().map_or((0, usize::MAX), |ranges| {
            let (lo, hi) = ranges[round];
            println!("replay_layers={lo}:{hi}");
            (lo, hi)
        });
        let execution = Execution {
            replay_layers,
            replay_prefill,
            replay_range,
            mtp_reject_pct,
            mtp_confidence,
            mtp_joint_ffn: mtp_joint_ffn[round % mtp_joint_ffn.len()],
            mtp_bias: mtp_bias[round % mtp_bias.len()],
            mtp_tail_pause: mtp_tail_pause[round % mtp_tail_pause.len()],
            mtp_run_cap,
            mtp_run_probe: mtp_run_cap && floor != 0,
            mtp_draft_run: mtp_draft_run[round % mtp_draft_run.len()],
            mtp_chain_gate,
            mtp_chain_fast,
            mtp_probe_guard,
            mtp_chain_probe,
            mtp_backoff: backoff,
            mtp_flex,
            mtp_pair_price,
            mtp_calibrate,
            mtp_first_window,
            mtp_pair_bands,
            mtp_weak_history,
            mtp_novel_floor,
            mtp_cold_pause,
            mtp_cold_copy,
            mtp_single_window,
            mtp_low_window,
            mtp_weak_window,
            mtp_cost_guard: cost_guard,
            mtp_expert_guard,
            prune: prune_flags[round % prune_flags.len()],
            verify36: verify36[round % verify36.len()],
            tiled_head: tiled_heads[round % tiled_heads.len()],
            grouped,
            plan_tail: six && plan_tail[round % plan_tail.len()],
            verify72: verify72[round % verify72.len()],
            verify_probe: if six {
                None
            } else {
                verify_probe[round % verify_probe.len()]
            },
            six12_retry_sync: six && six12_retry_sync[round % six12_retry_sync.len()],
            six12_retry_span: six && six12_retry_span[round % six12_retry_span.len()],
            six12_retry_period: six && six12_retry_period[round % six12_retry_period.len()],
            six12_retry_wide: six && six12_retry_wide[round % six12_retry_wide.len()],
            six12_retry: six && six12_retry[round % six12_retry.len()],
            six12_prompt: six && six12_prompt[round % six12_prompt.len()],
            six12_resume: six && six12_resume[round % six12_resume.len()],
            six12: six && six12[round % six12.len()],
            ffn36: ffn36[round % ffn36.len()],
            wide: wide[round % wide.len()],
            prefill480: prefill480[round % prefill480.len()],
            prefill240: prefill240[round % prefill240.len()],
            prefill_tail: prefill_tail[round % prefill_tail.len()],
            pool_attn: pool_attn[round % pool_attn.len()],
            pool_partial: pool_partial[round % pool_partial.len()],
            pool_tails: six && grouped && pool_tails[round % pool_tails.len()],
            prefill120: prefill120[round % prefill120.len()],
            qsa_parallel: parallel,
            qsa_rows,
            causal_rows,
            batch_heads,
            skip_index: skip_index[round % skip_index.len()],
            share_keys,
            four_keys,
            index_four,
            share_values,
            gdn_fused: fused,
            gdn_memo: memo_flags[round % memo_flags.len()],
            pipeline,
            pipeline32,
            pipeline6,
            lazy_recovery,
            after_first: six && !temporal6 && after_first_flags[round % after_first_flags.len()],
            temporal,
            temporal6,
            stripe,
            prefix: prefix_flags[round % prefix_flags.len()],
            branches: std::env::var_os("QROX_PREFIX_GROUPS")
                .map(|_| branch_flags[round % branch_flags.len()]),
            ple_cache: cache_flags[round % cache_flags.len()],
            live_ple: live_ple[round % live_ple.len()],
            parallel_ple: ple_flags[round % ple_flags.len()],
            parallel_mix: mix[round % mix.len()],
            direct: direct[round % direct.len()],
            reuse: grouped && reuse[round % reuse.len()],
            fields: fields[round % fields.len()],
            draft36,
            resume72: resume72[round % resume72.len()],
            draft72: adaptive
                && grouped
                && reuse[round % reuse.len()]
                && draft72[round % draft72.len()],
            adaptive,
            draft_overlap: adaptive && overlap[round % overlap.len()],
            retry: adaptive && grouped && reuse[round % reuse.len()] && retry[round % retry.len()],
            trim_columns: (trim_columns[round % trim_columns.len()]
                || (auto_head_columns && learned && reject_head)
                // On Apple Silicon, avoid scoring padded MTP logits even
                // when rejection is off. Keep non-MTP schedules unchanged.
                || (auto_head_columns && cfg!(all(target_arch = "aarch64", target_os = "macos")) && mtp > 0))
                && !head_panels[round % head_panels.len()],
            pair_head: if unroll_heads[round % unroll_heads.len()] {
                crate::parallel::UNROLLED_HEAD
            } else {
                pair_head
            },
            reject_head,
            probe_head: reject_head && if mtp == 0 {
                flash_probe[round % flash_probe.len()]
            } else {
                probe_head[round % probe_head.len()]
            },
            trim_head_mix: trim_head_mix[round % trim_head_mix.len()],
            trim_head: trim_head[round % trim_head.len()],
            trim_inputs,
            trim_draft: trim_draft[round % trim_draft.len()],
            dflash_cap2: mtp == 0 && learned && dflash_cap2[round % dflash_cap2.len()],
            dflash_prefix3: mtp == 0 && learned && dflash_prefix3[round % dflash_prefix3.len()],
            dflash_suffix: mtp == 0 && learned && dflash_suffix[round % dflash_suffix.len()],
            dflash_route_width,
            dflash_score_prefix: mtp == 0 && learned && score_prefix[round % score_prefix.len()],
            dflash_conservative: mtp == 0 && learned && dflash_conservative[round % dflash_conservative.len()],
            dflash_adaptive_width: mtp == 0 && learned && dflash_adaptive_width[round % dflash_adaptive_width.len()],
            dflash_cap3: mtp == 0 && learned && dflash_cap3[round % dflash_cap3.len()],
            verify_live: 6,
            live_gdn: live_gdn[round % live_gdn.len()],
            live_qsa: live_qsa[round % live_qsa.len()],
            skip_weak_first: learned && mtp == 0 && skip_weak_first[round % skip_weak_first.len()],
            margin_guard: margin_guard[round % margin_guard.len()]
                || adaptive_pause[round % adaptive_pause.len()],
            adaptive_pause: adaptive_pause[round % adaptive_pause.len()],
            draft_history: draft_history[round % draft_history.len()],
            live_context: learned && live_context[round % live_context.len()],
            pack_fc: learned && pack_fc[round % pack_fc.len()],
            bridge: learned && mtp == 0 && adaptive && bridge[round % bridge.len()],
            mtp_savings: mtp > 0 && mtp_savings[round % mtp_savings.len()],
            early_rate: early_rate[round % early_rate.len()],
            mtp_loss_pause: mtp > 0 && loss_pause[round % loss_pause.len()],
            rate_guard: count >= 32 && rate_guard[round % rate_guard.len()],
            learned,
            mtp,
            mtp_end: mtp_end[round % mtp_end.len()],
            mtp_history_tail,
            mtp_copy_min,
            mtp_copy_wide,
            mtp_plan_first,
            mtp_plan_panel,
            mtp_defer_plan,
            mtp_copy_history: copy_history[round % copy_history.len()],
            mtp_short_key,
            mtp_record: mtp_records[round % mtp_records.len()],
            adaptive_mtp: adaptive_mtp[round % adaptive_mtp.len()],
            span: span[round % span.len()],
            resync: resync[round % resync.len()],
            catchup: six && catchup[round % catchup.len()],
            finished: [false; 6],
            group_four: six && group_four[round % group_four.len()],
            skew: six && skew[round % skew.len()],
            short_tail: (six || (adaptive && !learned)) && short_tail[round % short_tail.len()],
            draft_tail: if learned {
                draft_tail[round % draft_tail.len()]
            } else {
                lookup_tail[round % lookup_tail.len()]
            },
            cold_guard: cold_guard[round % cold_guard.len()],
            lookup_first,
            lookup: learned || draft36 || lookup_first,
            columns: columns[round % columns.len()],
            online_example,
            predict_wrapper,
            first_copy,
            short_suffix,
            example: online_example || examples[round % examples.len()],
            records: records[round % records.len()],
            template: template[round % template.len()] || only[round % only.len()],
            template_only: only[round % only.len()],
        };
        println!(
            "example={} records={} columns={}",
            execution.example, execution.records, execution.columns
        );
        if execution.verify36 == Verification::Stream
            && (!execution.lookup
                || !execution.tiled_head
                || (!six && (!draft36 || (learned && !lookup_first)))
                || (six && serial_six[round % serial_six.len()]))
        {
            return Err(invalid());
        }
        println!(
            "verify36={} stream36={} verify_rows={score_rows} verify72={}",
            execution.verify36 != Verification::Separate,
            execution.verify36 == Verification::Stream,
            execution.verify72
        );
        println!(
            "ffn36={} template_only={}",
            execution.ffn36, execution.template_only
        );
        println!("draft_adaptive={}", execution.adaptive);
        println!("draft_bridge={}", execution.bridge);
        println!("draft_retry={}", execution.retry);
        println!("ffn30={}", execution.wide);
        println!("prefill480={}", execution.prefill480);
        println!("prefill240={}", execution.prefill240);
        println!("prefill_tail={}", execution.prefill_tail);
        println!("prefill120={}", execution.prefill120);
        println!("prune_last={}", execution.prune);
        println!("tiled_head={}", execution.tiled_head);
        println!(
            "ple_parallel={} live_ple={}",
            execution.parallel_ple, execution.live_ple
        );
        println!("mix_parallel={}", execution.parallel_mix);
        let serial = six && serial_six[round % serial_six.len()];
        let head_panel = head_panels[round % head_panels.len()];
        let stripe = head_panel || stripes[round % stripes.len()];
        if stripe && !execution.tiled_head {
            return Err(invalid());
        }
        // The proposal head must never replace the target head. A limited
        // vocabulary already uses a smaller scan, so skip packing in that case.
        if mtp_coarse != 0
            && !head_panel
            && mtp > 0
            && model.mtp_coarse.is_none()
            && model.mtp.as_ref().is_some_and(|w| w.full_vocab())
            && !model.out.blocks.is_empty()
        {
            let start = Instant::now();
            let head = pool
                .install(|| crate::coarse::Proposal::pack(&model.out.blocks, mtp_coarse == 2))
                .ok_or_else(invalid)?;
            println!(
                "mtp_coarse_pack_ms={:.2} mtp_coarse_bytes={} mtp_coarse_bits={mtp_coarse}",
                start.elapsed().as_secs_f64() * 1e3,
                head.bytes()
            );
            model.mtp_coarse = Some(head);
        }
        if mtp > 0 {
            let auto_kana = auto_kana_rows[round % auto_kana_rows.len()];
            let kana = auto_kana || kana_rows[round % kana_rows.len()];
            let cluster = cluster_rows[round % cluster_rows.len()];
            let recent = recent_rows[round % recent_rows.len()];
            let adaptive = adaptive_rows[round % adaptive_rows.len()];
            let rows = coarse_rows[round % coarse_rows.len()];
            if let Some(crate::coarse::Proposal::Two(head)) = model.mtp_coarse.as_mut() {
                if (cluster || kana) && (adaptive || rows == mtp::V) || (cluster && auto_kana) {
                    return Err(invalid());
                }
                if recent && (adaptive || kana || cluster || rows == mtp::V) {
                    return Err(invalid());
                }
                head.set_rows(rows, adaptive)?;
                if recent {
                    let mapped = model.idx.expert_map.as_deref().ok_or_else(invalid)?;
                    head.recent_window(&crate::gguf::vocabulary(r, mapped)?);
                }
                println!("mtp_recent_rows={recent}");
                if kana {
                    let vocab = crate::gguf::vocabulary(r, model.idx.expert_map.as_deref().unwrap())?;
                    let count = pool.install(|| head.add_japanese(&model.out.blocks, &vocab))?;
                    head.auto_japanese = auto_kana;
                    println!("mtp_auto_japanese={auto_kana}");
                    println!("mtp_japanese_rows={count} mtp_total_bytes={}", head.bytes());
                }
                head.cluster = cluster;
                head.joint_scan = joint_scan[round % joint_scan.len()];
                head.tree_topk = tree_topk[round % tree_topk.len()];
                println!("mtp_tree_topk={}", head.tree_topk);
                println!("mtp_joint_scan={}", head.joint_scan);
                println!("mtp_cluster={cluster}");
                println!("mtp_coarse_prefix_rows={rows}");
            } else if recent || kana || cluster || adaptive || rows != mtp::V {
                return Err(invalid());
            }
        }
        let coarse = coarse_heads[round % coarse_heads.len()];
        if coarse.is_some() && (stripe || !execution.tiled_head) {
            return Err(invalid());
        }
        println!("head_coarse={coarse:?}");
        cached_coarse = model.coarse.take().or(cached_coarse);
        if let Some(bound) = coarse {
            let start = Instant::now();
            let layout = |mode| match mode {
                crate::coarse::Bound::Five => 5,
                crate::coarse::Bound::Six => 6,
                _ => 4,
            };
            let reusable = cached_coarse
                .take()
                .filter(|h| layout(h.bound) == layout(bound));
            let mut head = match reusable {
                Some(head) => head,
                None => {
                    let head = pool
                        .install(|| crate::coarse::Head::pack(&model.out.blocks, bound))
                        .ok_or_else(invalid)?;
                    println!(
                        "head_coarse_pack_ms={:.2} head_coarse_bytes={}",
                        start.elapsed().as_secs_f64() * 1e3,
                        head.bytes()
                    );
                    head
                }
            };
            head.bound = bound;
            model.coarse = Some(head);
        }
        let qsa_panel = qsa_panels[round % qsa_panels.len()];
        println!("qsa_panel6={qsa_panel}");
        let shared_panel = shared_panels[round % shared_panels.len()];
        println!("shared_panel6={shared_panel}");

        let panel6 = panels6[round % panels6.len()];
        let short_panel = short_panels[round % short_panels.len()];
        if short_panel && !panel6 {
            return Err(invalid());
        }
        if panel6 {
            println!("gdn_short_panel={short_panel}");
            println!("gdn_panel2_lanes={panel_pair_lanes}");
            println!("gdn_panel2_rows={panel_pair_rows}");
        }
        let gdn16 = panel6 || gdn_stripes[round % gdn_stripes.len()];
        let out16 = gdn_outputs[round % gdn_outputs.len()];
        if pair_rows == 564 && (gdn16 || out16 || packed_prefix) {
            return Err(invalid());
        }
        if six && !panel6 && (gdn16 || out16) {
            return Err(invalid());
        }
        println!("head16={stripe} head_panel6={head_panel} gdn16={gdn16} gdn_out16={out16} gdn_panel6={panel6}");
        #[cfg(all(
            target_arch = "x86_64",
            target_feature = "avx512vnni",
            target_feature = "avx512vl",
            target_feature = "f16c",
            target_feature = "fma"
        ))]
        {
            let start = Instant::now();
            let (hc_bytes, released) = pool.install(|| {
                let mut released = 0;
                let mut bytes = model.head.pack16(hc16, hc16 && hc_panel);
                if round + 1 == rounds {
                    released += model.head.release_raw();
                }
                for layer in &mut model.layers {
                    let (a, f) = match layer {
                        Block::Gdn(m) => (&mut m.attn_mix, &mut m.ffn_mix),
                        Block::Qsa(m) => (&mut m.attn_mix, &mut m.ffn_mix),
                    };
                    bytes += a.pack16(hc16, hc_panel) + f.pack16(hc16, hc_panel);
                    if round + 1 == rounds {
                        released += a.release_raw() + f.release_raw();
                    }
                }
                (bytes, released)
            });
            if released > 0 {
                println!("hc16_released_bytes={released}");
            }
            if hc_bytes > 0 {
                println!(
                    "hc16_pack_ms={:.2} hc16_bytes={hc_bytes}",
                    start.elapsed().as_secs_f64() * 1e3
                );
            }
            let start = Instant::now();
            if pair_rows == 564 {
                let bytes: usize = pool.install(|| model.layers.iter_mut().map(|layer| match layer {
                    Block::Gdn(m) => m.attn.prepare_shifted(),
                    Block::Qsa(_) => 0,
                }).sum());
                println!("gdn_shift_bytes={bytes} gdn_shift_setup_ms={:.3}", start.elapsed().as_secs_f64() * 1e3);
            }
            let (bytes, released) = pool.install(|| {
                let mut bytes = 0;
                let mut released = 0;
                for layer in &mut model.layers {
                    if let Block::Gdn(m) = layer {
                        m.attn.set_pair_rows(panel_pair_rows, panel_pair_lanes, short_panel);
                        bytes += m.attn.configure_projections(gdn16, out16, panel6);
                        if round + 1 == rounds {
                            released += m.attn.release_raw_projections();
                        }
                    }
                }
                (bytes, released)
            });
            if released > 0 {
                println!("gdn16_released_bytes={released}");
            }
            if bytes > 0 {
                println!(
                    "gdn16_pack_ms={:.2} gdn16_bytes={bytes}",
                    start.elapsed().as_secs_f64() * 1e3
                );
            }
            let start = Instant::now();
            let (bytes, released) = pool.install(|| {
                let mut total = (0, 0);
                for layer in &mut model.layers {
                    if let Block::Qsa(m) = layer {
                        let (packed, freed) =
                            m.attn.configure_panels(qsa_panel, round + 1 == rounds);
                        total.0 += packed;
                        total.1 += freed;
                    }
                }
                total
            });
            if bytes > 0 || released > 0 {
                println!("qsa_panel_pack_ms={:.2} qsa_panel_bytes={bytes} qsa_panel_released_bytes={released}",start.elapsed().as_secs_f64()*1e3);
            }

            let start = Instant::now();
            let (bytes, released) = pool.install(|| {
                let mut total = (0, 0);
                for layer in &mut model.layers {
                    let ffn = match layer {
                        Block::Gdn(m) => &mut m.ffn,
                        Block::Qsa(m) => &mut m.ffn,
                    };
                    let (packed, freed) = ffn
                        .shared
                        .configure_panels(shared_panel, round + 1 == rounds);
                    total.0 += packed;
                    total.1 += freed;
                }
                total
            });
            if bytes > 0 || released > 0 {
                println!("shared_panel_pack_ms={:.2} shared_panel_bytes={bytes} shared_panel_released_bytes={released}",start.elapsed().as_secs_f64()*1e3);
            }

            if head_lanes {
                model.pair_lanes = pair_lanes[round % pair_lanes.len()];
                println!("head_lanes_pair={}", model.pair_lanes);
                if model.head_lanes.is_none() {
                    use rayon::prelude::*;
                    if model.out.width != 2048 || model.out.blocks.len() != 248320 * 64 {
                        return Err(invalid());
                    }
                    let start = Instant::now();
                    let panels = pool.install(|| {
                        model.out.blocks.par_chunks_exact(16 * 64)
                            .map(|rows| qrox::q8::Lanes::transpose(&qrox::q8::Head16::pack(rows)))
                            .collect::<Vec<_>>()
                    });
                    println!("head_lanes_pack_ms={:.2} head_lanes_bytes={}",
                        start.elapsed().as_secs_f64() * 1e3,
                        std::mem::size_of_val(panels.as_slice()));
                    model.head_lanes = Some(panels);
                }
            } else if stripe && model.head16.is_none() {
                if model.out.width != 2048 || model.out.blocks.len() != 248320 * 64 {
                    return Err(invalid());
                }
                let weights = cached_head.take().unwrap_or_else(|| {
                    use rayon::prelude::*;
                    let start = Instant::now();
                    let panels = pool.install(|| {
                        model
                            .out
                            .blocks
                            .par_chunks_exact(16 * 64)
                            .map(qrox::q8::Head16::pack)
                            .collect::<Vec<_>>()
                    });
                    println!(
                        "head16_pack_ms={:.2} head16_bytes={}",
                        start.elapsed().as_secs_f64() * 1e3,
                        std::mem::size_of_val(panels.as_slice())
                    );
                    panels
                });
                model.head16 = Some((weights, head_panel));
            } else if !stripe {
                cached_head = model.head16.take().map(|(weights, _)| weights);
            } else if let Some((_, enabled)) = &mut model.head16 {
                *enabled = head_panel;
            }
            // Later benchmark rounds may tune on the original weights.
            // Only the multi-column panels can also rank DFlash candidates.
            if (head_panel || (stripe && !six && !execution.lookup && !learned))
                && round + 1 == rounds
            {
                // A prior benchmark round may have packed a draft head.
                // It cannot rescore candidates once raw Q8 rows are gone.
                model.mtp_coarse = None;
                let raw = std::mem::take(&mut model.out.blocks);
                println!("head_released_bytes={}", std::mem::size_of_val(&raw[..]));
            }
        }
        let started = Instant::now();
        let outputs = pool.install(|| {
            if serial {
                let mut outputs = Vec::with_capacity(6);
                for row in &ids {
                    outputs.extend(model.decode::<1>(
                        r,
                        table,
                        std::slice::from_ref(row),
                        count,
                        execution,
                    )?);
                }
                Ok(outputs)
            } else if six {
                model.decode::<6>(r, table, &ids, count, execution)
            } else {
                model.decode::<1>(r, table, &ids, count, execution)
            }
        })?;
        if packed_long {
            let mut counts = [0usize; 2];
            for local in pool.broadcast(|_| crate::parallel::PACK_LONG_CALLS.take()) {
                counts[0] += local[0];
                counts[1] += local[1];
            }
            println!("pack_long_4={} pack_long_5={}", counts[0], counts[1]);
        }
        if pair_profile {
            // Nested Rayon work may run on any worker. Read counters after
            // decode so collection is outside the timed region.
            let mut totals = [(0usize, Duration::ZERO); 5];
            let mut direct = 0;
            let mut reuses = 0;
            let mut joins = 0;
            let mut borrowed = 0;
            let mut tuned_calls = 0;
            let mut early_calls = 0;
            let mut align_calls = 0;
            let mut pf16_calls = 0;
            let mut ahead_calls = 0;
            let mut triple_calls = 0;
            let mut packed_calls = [0usize; 2];
            if short_panel {
                let mut counts = [0usize; 3];
                for local in pool.broadcast(|_| gdn::SHORT_CALLS.take()) {
                    for (n, k) in counts.iter_mut().zip(local) {
                        *n += k;
                    }
                }
                for (i, n) in counts.into_iter().enumerate() {
                    println!("gdn_short_width={} input_calls={n}", i + 3);
                }
            }
            let mut gfni_calls = 0;
            for (counts, hits, recycled, joined, z, gfni, tuned, early, align, pf16, ahead, triples, packed) in pool.broadcast(|_| {
                (
                    gdn::PAIR_PROFILE.take().unwrap_or_default(),
                    gdn::DIRECT_CALLS.take(),
                    gdn::PAIR_REUSES.take(),
                    gdn::BA_JOINS.take(),
                    gdn::BORROW_Z_CALLS.take(),
                    crate::moe::Q6_GFNI_CALLS.take(),
                    crate::moe::TUNED_CALLS.take(),
                    crate::moe::EARLY_CALLS.take(),
                    crate::moe::ALIGN_CALLS.take(),
                    crate::moe::PF16_CALLS.take(),
                    crate::moe::AHEAD_CALLS.take(),
                    crate::moe::TRIPLE_CALLS.take(),
                    crate::moe::Q6_PACKED_CALLS.take(),
                )
            }) {
                direct += hits;
                reuses += recycled;
                joins += joined;
                borrowed += z;
                tuned_calls += tuned;
                early_calls += early;
                align_calls += align;
                pf16_calls += pf16;
                ahead_calls += ahead;
                triple_calls += triples;
                for (sum, n) in packed_calls.iter_mut().zip(packed) {
                    *sum += n;
                }
                gfni_calls += gfni;
                for (total, (calls, elapsed)) in totals.iter_mut().zip(counts) {
                    total.0 += calls;
                    total.1 += elapsed;
                }
            }
            println!("gdn_join_ba={join_ba} joined={joins}");
            println!("q6_tuned_triple={tuned_triple} calls={triple_calls}");
            println!("q6_tuned_pair={tuned_pair} calls={tuned_calls}");
            println!("q6_scale_pair={scale_pair}");
            println!("q6_early_pair={early_pair} calls={early_calls}");
            println!("q6_align_pair={align_pair} calls={align_calls}");
            println!("q6_pf16_pair={pf16_pair} calls={pf16_calls}");
            println!("q6_ahead_pair={ahead_pair} calls={ahead_calls}");
            println!("q6_gfni_gate={packed_gate}");
            println!("q6_gfni_group={packed_group}");
            println!("q6_gfni_seed={seed_gate}");
            println!("q6_gfni_pf4={packed_pf4}");
            println!("q6_gfni_packed={packed_gfni} gate_up={} down={}", packed_calls[0], packed_calls[1]);
            println!("q6_gfni_down={q6_gfni_down} calls={gfni_calls}");
            println!("gdn_borrow_z={borrow_z} calls={borrowed}");
            println!("gdn_pair_reuses={reuses}");
            let rows: usize = pool.broadcast(|_| gdn::CONV_REUSES.take()).into_iter().sum();
            println!("gdn_reuse_conv={} rows={rows}", reuse_conv[round % reuse_conv.len()]);
            let [(ni, ti), (no, to), (ns, ts), (nc, tc), (n3, t3)] = totals;
            println!("gdn_conv3_calls={n3} conv3_ms={:.3}", t3.as_secs_f64() * 1e3);
            println!(
                "gdn_conv_calls={nc} conv_ms={:.3}",
                tc.as_secs_f64() * 1e3
            );
            println!("gdn_fixed_two={fixed_two} state_calls={ns} state_ms={:.3}", ts.as_secs_f64() * 1e3);
            if pair_rows == 564 {
                let shifted: usize = pool.broadcast(|_| gdn::SHIFT_CALLS.take()).iter().sum();
                println!("gdn_shift_calls={shifted}");
            }
            println!(
                "gdn_pair_rows={pair_rows} input_calls={ni} output_calls={no} direct_calls={direct} input_ms={:.3} output_ms={:.3}",
                ti.as_secs_f64() * 1e3, to.as_secs_f64() * 1e3
            );
        }
        if let Some(tuner) = tuner {
            tuner.report();
        }
        if live_profile {
            let mut total = crate::moe::LiveExpertProfile::default();
            for stats in pool
                .broadcast(|_| crate::moe::LIVE_EXPERT_PROFILE.take())
                .into_iter()
                .flatten()
            {
                total.calls += stats.calls;
                total.routes += stats.routes;
                total.groups += stats.groups;
                total.singletons += stats.singletons;
                total.flat_calls += stats.flat_calls;
                for (count, n) in total.local_groups.iter_mut().zip(stats.local_groups) {
                    *count += n;
                }
                for (out, w) in total.widths.iter_mut().zip(stats.widths) {
                    out.calls += w.calls;
                    out.unique += w.unique;
                    out.separate += w.separate;
                    out.q5_pair_extra += w.q5_pair_extra;
                    out.setup += w.setup;
                    out.dispatch += w.dispatch;
                    out.reduce += w.reduce;
                }
                for (dst, src) in total.pair_bytes.iter_mut().zip(stats.pair_bytes) {
                    dst[0] += src[0];
                    dst[1] += src[1];
                }
                total.shared_calls += stats.shared_calls;
                total.shared += stats.shared;
                total.router_time += stats.router_time;
                total.join_wall += stats.join_wall;
                total.shared_tail += stats.shared_tail;
                total.routed_tail += stats.routed_tail;
                total.shared_last += stats.shared_last;
                total.dispatch += stats.dispatch;
            }
            println!("mtp_shared_rows={live_shared:?} calls={} shared_ms={:.2}",
                total.shared_calls, total.shared.as_secs_f64()*1e3);
            println!(
                "mtp_join={live_join:?} calls={} wall_ms={:.2} shared_last={} shared_tail_ms={:.2} routed_tail_ms={:.2}",
                total.shared_calls,
                total.join_wall.as_secs_f64() * 1e3,
                total.shared_last,
                total.shared_tail.as_secs_f64() * 1e3,
                total.routed_tail.as_secs_f64() * 1e3
            );
            println!("mtp_router_ms={:.2}", total.router_time.as_secs_f64() * 1e3);
            println!("mtp_flat_two={flat_two} calls={}", total.flat_calls);
            println!("mtp_down8={down8}");
            for (i, w) in total.widths.iter().enumerate().filter(|(_, w)| w.calls > 0) {
                println!("mtp_expert_width={} calls={} unique_bytes={} separate_bytes={} dispatch_ms={:.2}",
                    i + 2, w.calls, w.unique, w.separate, w.dispatch.as_secs_f64() * 1e3);
                assert!(w.unique + w.q5_pair_extra <= w.separate);
                println!("mtp_q5_width={} pair_extra_bytes={}", i + 2, w.q5_pair_extra);
                println!("mtp_expert_phases={} setup_ms={:.3} reduce_ms={:.3}",
                    i + 2, w.setup.as_secs_f64() * 1e3, w.reduce.as_secs_f64() * 1e3);
            }
            let w = total.widths[0];
            if w.calls > 0 {
                let mut unique = 0;
                let mut separate = 0;
                for (kind, [one, both]) in ["q6_gate_up", "q6_down", "other"].into_iter().zip(total.pair_bytes) {
                    unique += one + both;
                    separate += one + 2 * both;
                    println!("mtp_pair_projection={kind} single_bytes={one} paired_bytes={both}");
                }
                assert_eq!((unique, separate), (w.unique, w.separate));
            }
            println!("mtp_stack_pair={stack_pair}");
            println!("mtp_direct_group={direct_group}");
            if direct_group {
                let rows: usize = pool.broadcast(|_| crate::moe::DIRECT_ROWS.take()).iter().sum();
                println!("mtp_direct_rows={rows} avoided_copy_bytes={}", rows * 2048 * 4);
            }
            println!("mtp_stage_down={stage_down}");
            println!("mtp_local_pair={local_pair}");
            println!("mtp_q6_two_gate={} down={}", pair_two[0], pair_two[1]);
            let [singles, pairs] = total.local_groups;
            println!("mtp_queue_local={queue_local} local_singles={singles} local_pairs={pairs}");
            println!("mtp_full_split={full_split}");
            println!("mtp_group_split={group_split} multi_groups={}", total.groups - total.singletons);
            println!("mtp_expert_split={live_split} calls={} routes={} groups={} singletons={} dispatch_ms={:.2}",
                total.calls, total.routes, total.groups, total.singletons, total.dispatch.as_secs_f64()*1e3);
        }
        if compact_pair {
            let blocks: usize = pool.broadcast(|_| crate::linear::PAIR_BLOCKS.get()).into_iter().sum();
            println!("mtp_compact_blocks={blocks}");
        }
        if trim_residual {
            let skipped: usize = pool.broadcast(|_| crate::linear::SKIPPED_RESIDUALS.get()).into_iter().sum();
            println!("mtp_skipped_residuals={skipped}");
        }
        if trim_inputs {
            let skipped: usize = pool.broadcast(|_| SKIPPED_INPUTS.get()).into_iter().sum();
            if trim_flash {
                println!("dflash_skipped_inputs={skipped}");
            } else {
                println!("mtp_skipped_inputs={skipped}");
            }
        }
        if borrow_pair {
            let calls: usize = pool.broadcast(|_| BORROW_CALLS.get()).into_iter().sum();
            println!("borrow_pair_calls={calls}");
        }
        if hc_short {
            let counts = pool.broadcast(|_| crate::linear::HC_SHORT_HITS.get());
            for i in 0..3 {
                let hits: usize = counts.iter().map(|v| v[i]).sum();
                println!("hc_short_width={} calls={hits}", i + 3);
            }
        }
        if pair_down {
            let hits: usize = pool.broadcast(|_| crate::linear::HC_PAIR_HITS.get()).into_iter().sum();
            println!("hc_pair_down_calls={hits}");
        }
        if recycle_mix {
            let hits: usize = pool.broadcast(|_| crate::linear::MIX_HITS.get()).into_iter().sum();
            println!("mix_reuse_hits={hits}");
        }
        if gate2 {
            let calls: usize = pool
                .broadcast(|_| crate::linear::GATE2_CALLS.get())
                .into_iter()
                .sum();
            println!("fuse_gate2_calls={calls} direct={direct_gate}");
            if dual_gate {
                let dual: usize = pool
                    .broadcast(|_| crate::linear::DUAL_GATE_CALLS.get())
                    .into_iter()
                    .sum();
                println!("dual_gate_calls={dual}");
            }
        }
        if gate34 {
            let calls: usize = pool
                .broadcast(|_| crate::linear::GATE34_CALLS.get())
                .into_iter()
                .sum();
            println!("fuse_gate34_calls={calls}");
        }
        if let Some(head) = &model.mtp_coarse {
            let [columns, rescored, full_scans] = head.take_stats();
            println!(
                "mtp_coarse_columns={columns} rescored_rows={rescored} full_scans={full_scans}"
            );
        }
        if let Some(head) = &model.coarse {
            let [columns, rescored, full_scans] = head.take_stats();
            let [passes, packed, full] = head.take_passes();
            println!("head_coarse_passes={passes} packed_passes={packed} full_passes={full}");
            println!(
                "head_coarse_columns={columns} rescored_rows={rescored} full_scans={full_scans}"
            );
        }
        if six {
            println!(
                "serial_six={serial} prompt_tokens={} wall_ms={:.2}",
                ids.iter().map(Vec::len).sum::<usize>(),
                started.elapsed().as_secs_f64() * 1000.
            );
        }
        // Only compare rounds that receive the same reference residuals.
        if let Some(old) = references.get(&replay_layers) {
            assert_eq!(old, &outputs, "greedy outputs changed across runs")
        } else {
            references.insert(replay_layers, outputs);
        }
    }
    Ok(())
}
type Position<const N: usize> = ([Residual; N], [[f32; 2048]; N]);
// The final QSA layer has no consumers for unscored residuals.
// Keep its index pools, rotary keys and values for subsequent positions.
fn cache_only<const N: usize>(
    layer: &Linear<qsa::Layer>,
    cache: &mut [qsa::Cache; N],
    tile: &[Position<N>],
    stages: &mut [Duration; 3],
    schedule: Schedule,
) {
    let mut six = |x: &[Residual; 6]| {
        let start = Instant::now();
        let a = if matches!(schedule, Schedule::Grouped { parallel_mix: true })
            && crate::parallel::active()
        {
            layer.attn_mix.mix6_parallel(x)
        } else {
            layer.attn_mix.mix(x)
        };
        stages[0] += start.elapsed();
        let start = Instant::now();
        layer.attn.cache_only(cache, &a.map(|b| b.input));
        stages[1] += start.elapsed();
    };
    if N == 6 {
        for (x, _) in tile {
            six(x.as_slice().try_into().unwrap())
        }
        return;
    }
    let (groups, tail) = tile.as_chunks::<6>();
    for group in groups {
        six(&std::array::from_fn(|i| group[i].0[0]))
    }
    for (x, _) in tail {
        let start = Instant::now();
        let a = layer.attn_mix.mix(x);
        stages[0] += start.elapsed();
        let start = Instant::now();
        layer.attn.cache_only(cache, &a.map(|b| b.input));
        stages[1] += start.elapsed();
    }
}
// Preserve fixed verification widths. Only wide prompt tiles can merge
// their remainder, and six or fewer positions already have a direct path.
fn ffn_width(limit: usize, remaining: usize, merge: bool) -> Option<usize> {
    assert!(matches!(
        limit,
        12 | 18 | 24 | 30 | 36 | 72 | 120 | 240 | 480
    ));
    if remaining >= limit {
        Some(limit)
    } else if limit < 120 {
        None
    } else if merge {
        (remaining > 6).then_some(remaining)
    } else if remaining >= 240 {
        Some(240)
    } else if remaining >= 120 {
        Some(120)
    } else {
        (remaining >= 30).then_some(30)
    }
}

#[test]
fn prompt_tail_widths_preserve_verification_and_sequence_boundaries() {
    for remaining in 0..=480 {
        for limit in [12, 18, 24, 30, 36, 72] {
            assert_eq!(
                ffn_width(limit, remaining, true),
                (remaining >= limit).then_some(limit)
            );
        }
        for limit in [120, 240, 480] {
            let merged = ffn_width(limit, remaining, true);
            assert_eq!(merged, (remaining > 6).then_some(remaining.min(limit)));
            if remaining % 6 == 0 {
                assert_eq!(merged.unwrap_or(0) % 6, 0);
            }
        }
    }
    assert_eq!(ffn_width(480, 476, false), Some(240));
    assert_eq!(ffn_width(480, 476, true), Some(476));
    assert_eq!(ffn_width(240, 236, false), Some(120));
    assert_eq!(ffn_width(240, 116, false), Some(30));
    assert_eq!(ffn_width(120, 26, false), None);
}

fn tile_block<A: Attention, const N: usize>(
    m: &Linear<A>,
    cache: &mut [A::Cache; N],
    tile: &mut [Position<N>],
    stages: &mut [Duration; 3],
    schedule: Schedule,
    columns: usize,
    prefill_tail: bool,
    partial: bool,
    temporal6: bool,
    mut tap: Tap<'_>,
) {
    // Attention stays causal. Once all inputs to this layer's FFN are
    // available, experts may be shared across successive six-column calls.
    let mut tile = tile;
    if columns > 0 && matches!(schedule, Schedule::Grouped { .. }) && crate::parallel::active() {
        while let Some(columns) = ffn_width(columns, tile.len() * N, prefill_tail) {
            let width = columns / N;
            let (batch, rest) = tile.split_at_mut(width);
            tile = rest;
            let mut branches = Vec::with_capacity(columns);
            let mut pending = &mut batch[..];
            if N == 6 && temporal6 && tap.is_none() {
                // Reuse a lane's recurrent matrix for six consecutive steps.
                // Restore time-major order before routing experts across lanes.
                while pending.len() >= 6 {
                    let (six, tail) = pending.split_at_mut(6);
                    pending = tail;
                    let base = branches.len();
                    for lane in 0..6 {
                        let rows: &mut [Position<N>; 6] = (&mut *six).try_into().unwrap();
                        let mut res = rows.each_mut().map(|row| &mut row.0[lane]);
                        branches.extend(m.prepare6(
                            std::slice::from_mut(&mut cache[lane]),
                            &mut res,
                            stages,
                            schedule,
                            &mut None,
                        ));
                    }
                    for i in 1..6 {
                        for j in 0..i {
                            branches.swap(base + i * 6 + j, base + j * 6 + i);
                        }
                    }
                }
            }
            let mut groups = pending.chunks_exact_mut(6 / N);
            for positions in &mut groups {
                if N == 6 {
                    branches.extend(m.prepare6(
                        cache,
                        positions[0].0.as_mut_slice().try_into().unwrap(),
                        stages,
                        schedule,
                        &mut tap,
                    ));
                } else {
                    let mut res = std::array::from_fn(|i| positions[i].0[0]);
                    branches.extend(m.prepare6(cache, &mut res, stages, schedule, &mut tap));
                    for ((x, _), r) in positions.iter_mut().zip(res) {
                        x[0] = r;
                    }
                }
            }
            let rem = groups.into_remainder();
            if partial && rem.len() >= 3 {
                prepare_partial(
                    m,
                    cache,
                    &[0; 6][..rem.len()],
                    rem.iter_mut().map(|r| &mut r.0[0]),
                    stages,
                    &mut tap,
                    &mut branches,
                );
            } else {
                for (res, _) in rem {
                    debug_assert_eq!(N, 1);
                    branches.push(m.prepare_one(&mut cache[0], &mut res[0], stages, &mut tap));
                }
            }
            let start = Instant::now();
            #[cfg(unix)]
            let _sample = FaultSample::begin();
            let outputs = if columns == 480 {
                m.ffn
                    .grouped_many::<480, 3840>(std::array::from_fn(|i| &branches[i].input))
            } else if columns == 240 {
                m.ffn
                    .grouped_many::<240, 1920>(std::array::from_fn(|i| &branches[i].input))
            } else if columns == 120 {
                m.ffn
                    .grouped_many::<120, 960>(std::array::from_fn(|i| &branches[i].input))
            } else if columns == 12 {
                m.ffn
                    .grouped_many::<12, 96>(std::array::from_fn(|i| &branches[i].input))
            } else if columns == 18 {
                m.ffn
                    .grouped_many::<18, 144>(std::array::from_fn(|i| &branches[i].input))
            } else if columns == 24 {
                m.ffn
                    .grouped_many::<24, 192>(std::array::from_fn(|i| &branches[i].input))
            } else if columns == 72 {
                m.ffn
                    .grouped_many::<72, 576>(std::array::from_fn(|i| &branches[i].input))
            } else if columns == 36 {
                m.ffn
                    .grouped_many::<36, 288>(std::array::from_fn(|i| &branches[i].input))
            } else if columns == 30 {
                m.ffn
                    .grouped_many::<30, 240>(std::array::from_fn(|i| &branches[i].input))
            } else {
                m.ffn
                    .grouped_tail(&branches.iter().map(|b| &b.input).collect::<Vec<_>>())
            };
            for (i, res) in batch.iter_mut().flat_map(|(x, _)| x).enumerate() {
                branches[i].combine(res, &outputs[i]);
            }
            stages[2] += start.elapsed();
        }
    }
    let tail = if N == 1 && matches!(schedule, Schedule::Grouped { .. } | Schedule::Tail { .. }) {
        let (groups, tail) = tile.as_chunks_mut::<6>();
        for group in groups {
            if match schedule {
                Schedule::Tail {
                    projection_width: 2,
                    ..
                } => BORROW_PAIR.get(),
                Schedule::Tail {
                    projection_width: 3..=5,
                    ..
                } => crate::linear::TRIM_SUFFIX.get()
                    || (BORROW_PAIR.get() && crate::linear::TRIM_RESIDUAL.get()),
                _ => false,
            } {
                // Each time step owns a disjoint residual. Keep the tile in place
                // across attention and FFN, including the inactive suffix.
                let mut rows = group.each_mut().map(|(x, _)| &mut x[0]);
                m.step6_timed(cache, &mut rows, stages, schedule, &mut tap);
                BORROW_CALLS.set(BORROW_CALLS.get() + 1);
                continue;
            }
            let mut res = std::array::from_fn(|i| group[i].0[0]);
            m.step6_timed::<Residual>(cache, &mut res, stages, schedule, &mut tap);
            for ((x, _), r) in group.iter_mut().zip(res) {
                x[0] = r;
            }
        }
        tail
    } else {
        tile
    };
    if partial
        && N == 1
        && (3..=5).contains(&tail.len())
        && matches!(schedule, Schedule::Grouped { .. })
        && crate::parallel::active()
    {
        let mut branches = Vec::with_capacity(tail.len());
        prepare_partial(
            m,
            cache,
            &[0; 6][..tail.len()],
            tail.iter_mut().map(|r| &mut r.0[0]),
            stages,
            &mut tap,
            &mut branches,
        );
        let now = Instant::now();
        #[cfg(unix)]
        let _sample = FaultSample::begin();
        let outputs = m
            .ffn
            .grouped_tail(&branches.iter().map(|b| &b.input).collect::<Vec<_>>());
        for ((b, row), out) in branches.iter().zip(tail).zip(&outputs) {
            b.combine(&mut row.0[0], out);
        }
        stages[2] += now.elapsed();
        return;
    }
    for (x, _) in tail {
        block(m, cache, x, stages, schedule, &mut tap);
    }
}
fn block<A: Attention, const N: usize>(
    m: &Linear<A>,
    cache: &mut [A::Cache; N],
    x: &mut [Residual; N],
    stages: &mut [Duration; 3],
    schedule: Schedule,
    tap: &mut Tap<'_>,
) {
    if N == 1 {
        m.step_timed(&mut cache[0], &mut x[0], stages, tap)
    } else {
        m.step6_timed::<Residual>(
            cache,
            x.as_mut_slice().try_into().unwrap(),
            stages,
            schedule,
            tap,
        )
    }
}
// Include the 48 prompt positions that can serve as worked examples.
// Reverse insertion keeps the oldest eight exact hits, even on collisions.
struct PromptIndex {
    offset: usize,
    heads: Vec<u16>,
    next: Vec<u16>,
}

impl PromptIndex {
    const NONE: u16 = u16::MAX;

    fn new(prompt: &[u64]) -> Self {
        let offset = prompt.len().saturating_sub(8192 + 48);
        let source = &prompt[offset..];
        let mut index = Self {
            offset,
            heads: vec![Self::NONE; source.len().next_power_of_two().clamp(16, 4096)],
            next: vec![Self::NONE; source.len()],
        };
        for (i, w) in source.windows(4).enumerate().rev() {
            let bucket = index.bucket(w);
            index.next[i] = index.heads[bucket];
            index.heads[bucket] = i as u16;
        }
        index
    }

    fn bucket(&self, w: &[u64]) -> usize {
        let key = w[0] ^ w[1].rotate_left(13) ^ w[2].rotate_left(27) ^ w[3].rotate_left(41);
        (key.wrapping_mul(0x9e3779b97f4a7c15) >> 48) as usize & (self.heads.len() - 1)
    }
}

fn source_hits<'a>(
    index: Option<&'a PromptIndex>,
    source: &'a [u64],
    end: usize,
    needle: &'a [u64],
) -> impl Iterator<Item = usize> + 'a {
    let start = end - source.len();
    let mut pos = index.map_or(0, |idx| idx.heads[idx.bucket(needle)]);
    let mut scan = 1;
    std::iter::from_fn(move || loop {
        let i = if let Some(idx) = index {
            if pos == PromptIndex::NONE {
                return None;
            }
            let absolute = idx.offset + pos as usize;
            if absolute + 4 > end {
                return None;
            }
            pos = idx.next[pos as usize];
            if absolute <= start {
                continue;
            }
            absolute - start
        } else {
            let i = scan;
            if i + 4 > source.len() {
                return None;
            }
            scan += 1;
            i
        };
        if &source[i..i + 4] == needle {
            return Some(i);
        }
    })
    .take(8)
}

#[test]
fn prompt_index_preserves_hits() {
    for len in [0usize, 3, 4, 5, 95, 8192, 8193, 8240, 9100] {
        let mut ids: Vec<_> = (0..len as u64)
            .map(|i| if i % 37 < 10 { i % 37 } else { i })
            .collect();
        if len > 100 {
            ids[len - 10..].fill(u64::MAX);
        }
        let index = PromptIndex::new(&ids);
        for end in len.saturating_sub(48)..=len {
            let source = &ids[end.saturating_sub(8192)..end];
            for needle in [&[1, 2, 3, 4][..], &[u64::MAX; 4], &[4; 4]]
                .into_iter()
                .chain(source.windows(4).rev().take(2))
            {
                let expected = source
                    .windows(4)
                    .enumerate()
                    .skip(1)
                    .filter(|(_, w)| *w == needle)
                    .map(|(i, _)| i)
                    .take(8);
                assert!(source_hits(Some(&index), source, end, needle).eq(expected));
            }
        }
    }
}

// Match two consecutive source rows in the recent output. Learn the separator
// from the output, including when the prompt already contains a worked row.
fn record_draft(ids: &[u64], prompt: usize, index: Option<&PromptIndex>) -> Option<[u64; 5]> {
    record_match(ids, prompt, index, None)
}

// One committed token in the new row is sufficient only when the MTP
// seed independently matches the next token. The target verifies all five.
fn record_match(
    ids: &[u64],
    prompt: usize,
    index: Option<&PromptIndex>,
    seed: Option<u64>,
) -> Option<[u64; 5]> {
    let minimum = if seed.is_some() { 1 } else { 3 };
    ids.get(..prompt)?;
    let n = ids.len();
    let mut result = None;
    for a in n.saturating_sub(96).max(prompt.saturating_sub(48))..=n.checked_sub(5 + minimum)? {
        let end = a.min(prompt);
        let source = &ids[end.saturating_sub(8192)..end];
        for i in source_hits(index, source, end, &ids[a..a + 4]) {
            let delim = source[i - 1];
            let Some(w @ 4..=32) = source[i..].iter().take(33).position(|&x| x == delim) else {
                continue;
            };
            if ids.get(a..a + w) != Some(&source[i..i + w])
                || source.get(i + 2 * w + 1) != Some(&delim)
                || source[i..i + w] == source[i + w + 1..i + 2 * w + 1]
            {
                continue;
            }
            for b in a + w + 1..=(a + w + 16).min(n - minimum) {
                let glue = &ids[a + w..b];
                let at = |pos: usize| {
                    let r = i + (pos - a) / (b - a) * (w + 1);
                    let col = (pos - a) % (b - a);
                    if source.get(r + w) != Some(&delim) {
                        return None;
                    }
                    if col < w {
                        Some(source[r + col])
                    } else if source.get(r + 2 * w + 1) == Some(&delim) {
                        Some(glue[col - w])
                    } else {
                        None
                    }
                };
                if !(b..n).all(|p| at(p) == Some(ids[p])) {
                    continue;
                }
                let mut guess = [0; 5];
                if !guess.iter_mut().enumerate().all(|(k, x)| {
                    if let Some(v) = at(n + k) {
                        *x = v;
                        true
                    } else {
                        false
                    }
                }) {
                    continue;
                }
                if seed.is_some_and(|id| id != guess[0]) {
                    continue;
                }
                if result.replace(guess).is_some_and(|prev| prev != guess) {
                    return None;
                }
            }
        }
    }
    result
}

#[test]
fn mtp_record_checks_seed_and_committed_prefix() {
    for mut row in tokens(include_str!("../../../profiles/m1-qwen4/parcel6.ids"), 6).unwrap() {
        let prompt = row.len();
        let index = PromptIndex::new(&row);
        let expected: [u64; 5] = row[26..31].try_into().unwrap();
        row.push(row[25]);
        assert_eq!(record_draft(&row, prompt, Some(&index)), None);
        for idx in [None, Some(&index)] {
            assert_eq!(record_match(&row, prompt, idx, Some(expected[0])), Some(expected));
            assert_eq!(record_match(&row, prompt, idx, Some(u64::MAX)), None);
        }
        row[prompt] = u64::MAX;
        assert_eq!(record_match(&row, prompt, None, Some(expected[0])), None);
    }
    assert_eq!(record_match(&[], 0, None, Some(1)), None);
}

#[test]
fn record_crosses_separators() {
    for ids in tokens(include_str!("../../../profiles/m1-qwen4/parcel6.ids"), 6).unwrap() {
        let n = ids.len();
        let expected: Vec<u64> = ids[25..81]
            .chunks_exact(7)
            .flat_map(|r| r[..6].iter().chain(&ids[n - 3..]).copied())
            .collect();
        let mut seq = ids;
        seq.extend(&expected);
        for k in 3..=64 {
            assert_eq!(
                record_draft(&seq[..n + k], n, None)
                    .as_ref()
                    .map(|v| v.as_slice()),
                Some(&expected[k..k + 5]),
                "k={k}"
            );
        }
        assert_eq!(record_draft(&seq[..n + 65], n, None), None);
        seq[n + 3] = 999;
        assert_eq!(record_draft(&seq[..n + 6], n, None), None);
    }
}

#[test]
fn record_requires_evidence() {
    let mut ids = vec![0, 1, 2, 3, 4, 0, 5, 6, 7, 8, 0, 9, 10, 11, 12, 0];
    let n = ids.len();
    ids.extend([1, 2, 3, 4, 77, 5, 6, 7]);
    for k in 0..ids.len() {
        assert_eq!(record_draft(&ids[..k], n, None), None);
    }
    assert_eq!(record_draft(&ids, n, None), Some([8, 77, 9, 10, 11]));
    ids.splice(..0, [0, 1, 2, 3, 4, 0, 5, 6, 7, 8, 0, 9, 10, 99, 12, 0]);
    assert_eq!(record_draft(&ids, n * 2, None), None);
}

#[cfg(qrox_blood)]
fn template_draft(ids: &[u64], prompt: usize) -> Option<[u64; 5]> {
    #[link(name = "qrox_template", kind = "static")]
    unsafe extern "C" {
        fn qrox_template(
            ids: *const u64,
            len: usize,
            prompt: u64,
            dst: *mut u64,
            count: usize,
        ) -> u64;
        fn blood_last_trap_code() -> i32;
    }
    let mut out = [0; 5];
    // SAFETY: the generated Blood ABI takes two disjoint (pointer, length)
    // slices, borrowed only for this call. Trap status is thread-local.
    let period = unsafe {
        let result = qrox_template(
            ids.as_ptr(),
            ids.len(),
            prompt as u64,
            out.as_mut_ptr(),
            out.len(),
        );
        assert_eq!(blood_last_trap_code(), 0, "Blood template trap");
        result
    };
    (period != 0).then_some(out)
}

#[cfg(not(qrox_blood))]
fn template_draft(ids: &[u64], prompt: usize) -> Option<[u64; 5]> {
    rust_template_draft(ids, prompt)
}

#[cfg(any(not(qrox_blood), test))]
// Align two rolling output records. Copy one variable span from a third
// equally spaced source row, keeping the surrounding output syntax.
fn rust_template_draft(ids: &[u64], prompt: usize) -> Option<[u64; 5]> {
    let n = ids.len();
    for k in 8..=96.min(n / 2) {
        let (a, b) = ids[n - 2 * k..].split_at(k);
        let changes = a.iter().zip(b).filter(|(x, y)| x != y).count();
        if changes < 3 || changes * 3 > 2 * k {
            continue;
        }
        let Some(first) = (0..5).find(|&i| a[i] != b[i]) else {
            continue;
        };
        let last = (first..5).rfind(|&i| a[i] != b[i]).unwrap() + 1;
        let end = prompt.min(n - 2 * k);
        let src = &ids[end.saturating_sub(8192)..end];
        for width in (2.max(last - first)..=5).rev() {
            for start in last.saturating_sub(width)..=first.min(5 - width) {
                let range = start..start + width;
                let mut result = None;
                for (i, _) in src
                    .windows(width)
                    .enumerate()
                    .skip(1)
                    .filter(|(_, w)| *w == &a[range.clone()])
                    .take(8)
                {
                    for gap in width..=256.min((src.len() - i - width) / 2) {
                        let j = i + gap;
                        let t = j + gap;
                        if src[i - 1] != src[j - 1]
                            || src[i - 1] != src[t - 1]
                            || src[j..j + width] != b[range.clone()]
                        {
                            continue;
                        }
                        let mut guess: [u64; 5] = b[..5].try_into().unwrap();
                        guess[range.clone()].copy_from_slice(&src[t..t + width]);
                        if result.is_some_and(|prev| prev != guess) {
                            return None;
                        }
                        result = Some(guess);
                    }
                }
                if result.is_some() {
                    return result;
                }
            }
        }
    }
    None
}

fn propose(
    row: &[u64],
    prompt: usize,
    records: bool,
    columns: bool,
    template: bool,
    only: bool,
    index: Option<&PromptIndex>,
) -> Option<[u64; 5]> {
    if records {
        if let Some(g) = record_draft(row, prompt, index) {
            return Some(g);
        }
    }
    if columns {
        if let Some(g) = column_draft(row, prompt, index) {
            return Some(g);
        }
    }
    if only {
        return template_draft(row, prompt);
    }
    if template {
        if let Some(g) = template_draft(row, prompt) {
            return Some(g);
        }
    }
    draft(row)
}

// Match adjacent input rows to two output records. Use the observed
// separator and trailing field, never predict the free-form middle.
fn column_draft(ids: &[u64], prompt: usize, index: Option<&PromptIndex>) -> Option<[u64; 5]> {
    ids.get(..prompt)?;
    let n = ids.len();
    let mut result = None;
    for b in n.saturating_sub(64).max(prompt.saturating_sub(32))..=n.checked_sub(6)? {
        let end = b.min(prompt);
        let offset = end.saturating_sub(8192);
        let source = &ids[offset..end];
        for j in source_hits(index, source, end, &ids[b..b + 4]) {
            let delim = source[j - 1];
            let Some(width @ 7..=96) = source[j..].iter().take(97).position(|&x| x == delim) else {
                continue;
            };
            if j < width + 2 {
                continue;
            }
            let i = j - width - 1;
            if source[i - 1] != delim || source[i..i + 4] == source[j..j + 4] {
                continue;
            }
            let next = j + width + 1;
            if source.get(next + width) != Some(&delim) {
                continue;
            }
            // Both source rows and the next key must precede the example.
            for a in b.saturating_sub(96).max(offset + next + width + 1)..=b.saturating_sub(8) {
                if b - a < 8 || n - b > b - a + 3 || source[i..i + 4] != ids[a..a + 4] {
                    continue;
                }
                for gap in 1..=16.min(b - a - 7) {
                    let field = b - gap;
                    let len = ids[a + 4..field]
                        .iter()
                        .rev()
                        .zip(source[i + 4..i + width].iter().rev())
                        .take(16)
                        .take_while(|(x, y)| x == y)
                        .count();
                    if len < 2
                        || source[j + width - len..j + width] == source[i + width - len..i + width]
                    {
                        continue;
                    }
                    let start = field - len;
                    // At most 8 delimiter tokens, 16 field tokens, 16
                    // separator tokens and the first 4 tokens of the next row.
                    let mut buf = [0u64; 44];
                    let mut used = 0;
                    let before = (start - a - 4).min(8);
                    for part in [
                        &ids[start - before..start],
                        &source[j + width - len..j + width],
                        &ids[field..b],
                        &source[next..next + 4],
                    ] {
                        buf[used..used + part.len()].copy_from_slice(part);
                        used += part.len();
                    }
                    for k in 1..=before {
                        let expected = &buf[before - k..used];
                        for matched in 1..=expected.len().saturating_sub(5).min(n - b - 6) {
                            if (matched < k && k > 3) || ids[n - matched..] != expected[..matched] {
                                continue;
                            }
                            let guess = expected[matched..matched + 5].try_into().unwrap();
                            if result.replace(guess).is_some_and(|old| old != guess) {
                                return None;
                            }
                        }
                    }
                }
            }
        }
    }
    result
}

// Encode a unique (source start, row width, output separator width).
#[cfg(any(not(qrox_blood), test))]
fn rust_example(ids: &[u64]) -> usize {
    let n = ids.len();
    let mut found = 0;
    for glue in 1..=16 {
        for w in 4..=32 {
            if w + glue + 2 > n {
                break;
            }
            let a = n - glue - w;
            if ids[a - 2..a] != ids[n - 2..] {
                continue;
            }
            for i in n.saturating_sub(8192).max(1)..a.saturating_sub(w + 5) {
                let sep = ids[i - 1];
                if sep != ids[n - glue]
                    && ids[i + w] == sep
                    && ids[i..i + w] == ids[a..a + w]
                    && !ids[i..i + w].contains(&sep)
                    && matches!(
                        ids[i + w + 1..a].iter().take(33).position(|&v| v == sep),
                        Some(4..=32)
                    )
                {
                    if found != 0 {
                        return 0;
                    }
                    found = (i * 64 + w) * 32 + glue;
                }
            }
        }
    }
    found
}

#[cfg(qrox_blood)]
fn example(ids: &[u64]) -> usize {
    unsafe extern "C" {
        fn qrox_example(ids: *const u64, len: usize) -> u64;
        fn blood_last_trap_code() -> i32;
    }
    // SAFETY: Blood borrows the immutable slice for this call only.
    unsafe {
        let code = qrox_example(ids.as_ptr(), ids.len());
        assert_eq!(blood_last_trap_code(), 0, "Blood example trap");
        code as usize
    }
}
#[cfg(not(qrox_blood))]
use rust_example as example;

fn example_plan(ids: &[u64]) -> Option<Vec<u64>> {
    example_from_prefix(ids, ids.len())
}

fn example_from_prefix(ids: &[u64], prompt: usize) -> Option<Vec<u64>> {
    example_rows(ids, prompt, example(ids))
}

fn example_rows(ids: &[u64], prompt: usize, code: usize) -> Option<Vec<u64>> {
    if code == 0 {
        return None;
    }
    let (i, w, g) = (code / 2048, code / 32 % 64, code % 32);
    let sep = ids[i - 1];
    let source_end = (ids.len() - g - w).min(prompt);
    let mut out = Vec::new();
    for row in ids
        .get(i + w + 1..source_end)?
        .split_inclusive(|&v| v == sep)
    {
        if !(5..=33).contains(&row.len()) || row.last() != Some(&sep) {
            break;
        }
        if !out.is_empty() {
            out.extend_from_slice(&ids[ids.len() - g..]);
        }
        out.extend_from_slice(&row[..row.len() - 1]);
    }
    Some(out)
}

// Search only the original input. Never cross a separator into output syntax.
#[cfg(any(not(qrox_blood), test))]
fn rust_first_value(row: &[u64], prompt: usize) -> usize {
    let Some((input, prefix)) = row.split_at_checked(prompt) else {
        return 0;
    };
    if !(1..=4).contains(&prefix.len()) {
        return 0;
    }
    let mut found = 0;
    for i in prompt.saturating_sub(8192).max(1)..prompt.saturating_sub(prefix.len() + 5) {
        if !input[i..].starts_with(prefix) {
            continue;
        }
        let sep = input[i - 1];
        let mut rest = &input[i..];
        if (0..5).all(|r| {
            let Some(n) = rest.iter().take(33).position(|&v| v == sep) else {
                return false;
            };
            rest = &rest[n + 1..];
            n >= 4 && (r != 0 || n >= prefix.len() + 5)
        }) {
            if found != 0 {
                return 0;
            }
            found = i + prefix.len();
        }
    }
    found
}

#[cfg(qrox_blood)]
fn first_value(row: &[u64], prompt: usize) -> usize {
    unsafe extern "C" {
        fn qrox_first_value(ids: *const u64, len: usize, prompt: u64) -> u64;
        fn blood_last_trap_code() -> i32;
    }
    // SAFETY: Blood borrows the immutable input only for this call.
    unsafe {
        let offset = qrox_first_value(row.as_ptr(), row.len(), prompt as u64);
        assert_eq!(blood_last_trap_code(), 0, "Blood first value trap");
        offset as usize
    }
}
#[cfg(not(qrox_blood))]
use rust_first_value as first_value;

fn initial_copy(row: &[u64], prompt: usize) -> Option<[u64; 5]> {
    let offset = first_value(row, prompt);
    if offset == 0 {
        return None;
    }
    row.get(..prompt)?.get(offset..)?.first_chunk().copied()
}

#[test]
fn first_value_ignores_digit_with_four_apparent_rows() {
    let mut row = tokens(include_str!("../../../profiles/m1-qwen4/variable.ids"), 1)
        .unwrap()
        .remove(0);
    let prompt = row.len() - 9;
    row.truncate(prompt);
    row.push(23);
    assert_eq!(rust_first_value(&row, prompt), 19);
    assert_eq!(initial_copy(&row, prompt), Some([15, 16, 20, 17, 21]));
}

#[test]
fn first_value_requires_bounded_unique_source() {
    let table = [
        0, 1, 2, 3, 4, 5, 6, 0, 7, 8, 9, 10, 0, 11, 12, 13, 14, 0, 15, 16, 17, 18, 0, 19, 20, 21,
        22, 0,
    ];
    let mut row = table.to_vec();
    row.push(1);
    assert_eq!(initial_copy(&row, 28), Some([2, 3, 4, 5, 6]));
    row.push(2);
    assert_eq!(initial_copy(&row, 28), None);
    row[29] = 99;
    assert_eq!(initial_copy(&row, 28), None);
    let mut two = table.repeat(2);
    two.push(1);
    assert_eq!(initial_copy(&two, 56), None);
    for n in 0..=4 {
        for w in 3..=34 {
            let mut data = vec![0];
            data.extend(1..=w);
            data.extend([
                0, 70, 71, 72, 73, 0, 80, 81, 82, 83, 0, 90, 91, 92, 93, 0, 94, 95, 96, 97, 0,
            ]);
            let prompt = data.len();
            data.extend(1..=n);
            let expected = if n > 0 && w >= n + 5 && w <= 32 {
                1 + n as usize
            } else {
                0
            };
            assert_eq!(rust_first_value(&data, prompt), expected);
            assert_eq!(first_value(&data, prompt), expected);
        }
    }
}

// Match a complete value and the start of the following value. Unlike a
// wrapper match, this also works with a bare first row or a one-token join.
fn adjacent_plan(input: &[u64], generated: &[u64]) -> Option<Vec<u64>> {
    if generated.len() < 9 {
        return None;
    }
    let (prefix, key) = generated.split_at(generated.len() - 4);
    let mut found = None;
    let start = input.len().saturating_sub(8192).max(5);
    for (j, part) in input.windows(4).enumerate().skip(start) {
        if part != key {
            continue;
        }
        let sep = input[j - 1];
        let before = &input[..j - 1];
        let a = before.len().saturating_sub(33);
        let i = match before[a..].iter().rposition(|&x| x == sep) {
            Some(k) => a + k + 1,
            None if a == 0 => 0,
            None => continue,
        };
        let value = &before[i..];
        if !(4..=32).contains(&value.len()) {
            continue;
        }
        let mut rows = input[j..]
            .split_inclusive(|&x| x == sep)
            .take_while(|r| (5..=33).contains(&r.len()) && r.last() == Some(&sep));
        let Some(second) = rows.next() else { continue };
        let Some(third) = rows.next() else { continue };
        for n in 1..=16.min(prefix.len()) {
            let (head, join) = prefix.split_at(prefix.len() - n);
            if !head.ends_with(value) || join == [sep] {
                continue;
            }
            if found.is_some() {
                return None;
            }
            let mut plan = prefix.to_vec();
            plan.extend_from_slice(&second[..second.len() - 1]);
            for row in std::iter::once(third).chain(rows.clone()) {
                plan.extend_from_slice(join);
                plan.extend_from_slice(&row[..row.len() - 1]);
            }
            found = Some(plan);
        }
    }
    found
}

#[test]
fn adjacent_plan_handles_bare_first_row() {
    let input = [1, 2, 3, 4, 90, 5, 6, 7, 8, 9, 90, 10, 11, 12, 13, 90];
    let out = [1, 2, 3, 4, 52, 5, 6, 7, 8, 9, 52, 10, 11, 12, 13];
    assert_eq!(adjacent_plan(&input, &out[..9]).unwrap(), out);
    assert!(adjacent_plan(&input, &out[..8]).is_none());
    assert!(adjacent_plan(&input[..input.len() - 1], &out[..9]).is_none());
    assert!(adjacent_plan(&input.repeat(2), &out[..9]).is_none());
    let mut row = input.to_vec();
    row.extend_from_slice(&out[..10]);
    assert_eq!(online_plan(&row, input.len(), &mut 0).unwrap(), out);
    *row.last_mut().unwrap() = 777;
    assert!(online_plan(&row, input.len(), &mut 0).is_none());
}

// A verification can commit several tokens at once. Check each new boundary
// once, even if the first complete wrapper ended in the middle of a batch.
fn online_plan(row: &[u64], prompt: usize, scanned: &mut usize) -> Option<Vec<u64>> {
    scan_plan(row, prompt, scanned, true)
}

fn scan_plan(row: &[u64], prompt: usize, scanned: &mut usize, adjacent: bool) -> Option<Vec<u64>> {
    let end = (row.len() - prompt).min(128);
    while *scanned < end {
        *scanned += 1;
        let stop = prompt + *scanned;
        if let Some(rest) = example_from_prefix(&row[..stop], prompt) {
            if rest.len() >= 5 && rest.starts_with(&row[stop..]) {
                let mut plan = row[prompt..stop].to_vec();
                plan.extend(rest);
                return Some(plan);
            }
        }
        if adjacent {
            if let Some(plan) = adjacent_plan(&row[..prompt], &row[prompt..stop]) {
                if plan.len() >= row.len() - prompt + 5 && plan.starts_with(&row[prompt..]) {
                    return Some(plan);
                }
            }
        }
    }
    None
}

// Propose the opening pair after a copied value and a single delimiter.
// Never put this proposal in the persistent plan or advance the scan cursor.
// Only the verifier can turn a predicted wrapper into a committed example.
type WrapperPlan = ([u64; 3], Vec<u64>);

fn wrapper_plan(row: &[u64], prompt: usize) -> Option<WrapperPlan> {
    let (input, output) = row.split_at_checked(prompt)?;
    if !(5..=34).contains(&output.len()) {
        return None;
    }
    let opening = input.last_chunk::<2>()?;
    let mut plan = None;
    for seen in 0..=1 {
        let w = output.len() - 1 - seen;
        if !(4..=32).contains(&w) || !output.ends_with(&opening[..seen]) {
            continue;
        }
        let mut trial = row.to_vec();
        trial.extend_from_slice(&opening[seen..]);
        let code = example(&trial);
        if code % 2048 != w * 32 + 3 {
            continue;
        }
        let rest = example_rows(&trial, prompt, code)?;
        if rest.len() < 5 || plan.is_some() {
            return None;
        }
        let mut full = trial.split_off(prompt);
        full.extend(rest);
        plan = Some(([output[w], opening[0], opening[1]], full));
    }
    plan
}

// One divergent sequence can force a separate drain after verification.
// Compare the delimiter and opening tokens, never the values being copied.
fn common_wrapper<const N: usize>(plans: [Option<WrapperPlan>; N]) -> Option<[Vec<u64>; N]> {
    let key = plans.first()?.as_ref()?.0;
    plans
        .iter()
        .all(|p| p.as_ref().is_some_and(|v| v.0 == key))
        .then(|| plans.map(|v| v.unwrap().1))
}

#[test]
fn wrapper_requires_agreement_across_lanes() {
    let mut plans = std::array::from_fn::<_, 6, _>(|i| Some(([1, 2, 3], vec![i as u64])));
    assert_eq!(common_wrapper(plans.clone()).unwrap()[4], vec![4]);
    plans[1] = Some(([4, 2, 3], vec![1]));
    assert!(common_wrapper(plans.clone()).is_none());
    plans[1] = None;
    assert!(common_wrapper(plans).is_none());
}

#[test]
fn wrapper_is_only_a_tentative_suffix() {
    let input = [
        90, 1, 2, 3, 4, 90, 5, 6, 7, 8, 9, 90, 10, 11, 12, 13, 90, 50, 51,
    ];
    let output = [
        1, 2, 3, 4, 52, 50, 51, 5, 6, 7, 8, 9, 52, 50, 51, 10, 11, 12, 13,
    ];
    let mut row = input.to_vec();
    row.extend_from_slice(&output[..4]);
    let n = input.len();
    assert!(wrapper_plan(&row, n).is_none());
    for t in [52, 50] {
        row.push(t);
        let (_, plan) = wrapper_plan(&row, n).unwrap();
        assert_eq!(plan, output);
        let proposed = fields::next(&plan, &row[n..]).unwrap();
        let extended = extend_six(&plan, &row[n..], proposed).unwrap();
        let suffix = &output[row.len() - n..];
        assert_eq!(extended, suffix[..11]);
        for mismatch in 0..12 {
            let mut trial = row.clone();
            trial.extend(extended);
            let mut verified: [u64; 12] = suffix[..12].try_into().unwrap();
            verified[mismatch] = 77;
            assert_eq!(
                commit_limit(&mut trial, verified, 12),
                (mismatch + 1, mismatch)
            );
            assert_eq!(&trial[row.len()..], &verified[..=mismatch]);
        }
        for mismatch in 0..=5 {
            let mut trial = row.clone();
            trial.extend(proposed);
            let mut verified: [u64; 6] = plan[row.len() - n..][..6].try_into().unwrap();
            verified[mismatch] = 77;
            assert_eq!(commit_draft(&mut trial, verified), mismatch + 1);
            assert_eq!(&trial[row.len()..], &verified[..=mismatch]);
            if trial.len() < n + 8 {
                assert!(online_plan(&trial, n, &mut 0).is_none());
            }
        }
        assert!(online_plan(&row, n, &mut 0).is_none());
    }
    row.push(77);
    assert!(wrapper_plan(&row, n).is_none());
    assert!(online_plan(&row, n, &mut 0).is_none());
    row[n + 5] = 61;
    row[n + 6] = 62;
    assert!(wrapper_plan(&row, n).is_none());
    row.truncate(n + 5);
    row[n + 4] = 90;
    assert!(wrapper_plan(&row, n).is_none());
    row[n] = 77;
    assert!(wrapper_plan(&row, n).is_none());
}

#[test]
fn online_plan_crosses_verification_boundaries() {
    let table = [
        90, 1, 2, 3, 4, 90, 5, 6, 7, 8, 9, 90, 10, 11, 12, 13, 90, 50, 51,
    ];
    let prompt = table.len();
    let out = [
        1, 2, 3, 4, 52, 50, 51, 5, 6, 7, 8, 9, 52, 50, 51, 10, 11, 12, 13,
    ];
    let mut row = table.to_vec();
    let mut scanned = 0;
    row.extend_from_slice(&out[..6]);
    assert!(online_plan(&row, prompt, &mut scanned).is_none());
    row.extend_from_slice(&out[6..11]);
    assert_eq!(online_plan(&row, prompt, &mut scanned).unwrap(), out);
    *row.last_mut().unwrap() = 777;
    assert!(online_plan(&row, prompt, &mut 0).is_none());
    assert!(online_plan(&row, 0, &mut 0).is_none());
    let mut scanned = 0;
    assert!(online_plan(&[0; 512], 0, &mut scanned).is_none());
    assert_eq!(scanned, 128);
}

#[test]
fn replay_example() {
    for case in [
        "parcel-long",
        "variable",
        "parcel",
        "parcel6",
        "lookup-cycle",
        "lookup-copy",
        "lookup-format",
    ] {
        let read = |dir: &str| {
            std::fs::read_to_string(format!("profiles/m1-qwen4/{dir}{case}.ids"))
                .unwrap()
                .lines()
                .map(|s| {
                    s.split_whitespace()
                        .map(|t| t.parse::<u64>().unwrap())
                        .collect::<Vec<_>>()
                })
                .collect::<Vec<_>>()
        };
        let inputs = read("");
        let outputs = read("replay/");
        assert_eq!(inputs.len(), outputs.len());
        for (ids, y) in inputs.iter().zip(outputs) {
            for n in 0..=ids.len() {
                assert_eq!(example(&ids[..n]), rust_example(&ids[..n]));
            }
            if case.starts_with("parcel") || case == "variable" {
                let plan = example_plan(ids).unwrap();
                assert!(plan.starts_with(&y));
                // Move the example from the prompt to the committed output,
                // checking boundaries before and after a six-position step.
                let prompt = ids.len() - 9;
                let mut row = ids.clone();
                row.extend_from_slice(&y[..4]);
                let mut expected = ids[prompt..].to_vec();
                expected.extend_from_slice(&plan);
                for step in [1, 6, 12, 13] {
                    let mut scanned = 0;
                    let inferred = (1..=13)
                        .step_by(step)
                        .chain([13])
                        .find_map(|n| online_plan(&row[..prompt + n], prompt, &mut scanned));
                    assert_eq!(
                        inferred.as_deref(),
                        Some(expected.as_slice()),
                        "{case} {step}"
                    );
                }
                assert_eq!(fields::next(&plan, &[u64::MAX]), None);
                for j in 0..=y.len() - 5 {
                    assert_eq!(fields::next(&plan, &y[..j]).unwrap(), y[j..j + 5]);
                }
            } else {
                assert!(example_plan(ids).is_none(), "{case}");
            }
        }
    }
}

// A previous completion can propose tokens for a revision. Never put
// its tokens in the prompt or KV cache without ordinary verification.
fn prior_draft<const K: usize>(prior: &[u64], generated: &[u64]) -> Option<[u64; 5]> {
    if generated.is_empty() {
        return None;
    }
    if prior.starts_with(generated) {
        return prior.get(generated.len()..)?.first_chunk().copied();
    }
    // After an insertion or deletion, require an unambiguous anchor.
    let anchor = generated.last_chunk::<K>()?;
    let mut matches = prior.windows(K).enumerate().filter(|(_, w)| *w == anchor);
    let (at, _) = matches.next()?;
    if matches.next().is_some() {
        return None;
    }
    prior[at + K..].first_chunk().copied()
}

#[test]
fn prior_draft_resynchronizes_only_on_a_unique_suffix() {
    let prior = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10];
    assert_eq!(prior_draft::<4>(&prior, &[1]), Some([2, 3, 4, 5, 6]));
    assert_eq!(prior_draft::<4>(&prior, &[99, 2, 3, 4, 5]), Some([6, 7, 8, 9, 10]));
    assert_eq!(prior_draft::<4>(&prior, &[2, 3, 4, 5]), Some([6, 7, 8, 9, 10]));
    assert_eq!(prior_draft::<4>(&prior, &[2, 3, 4]), None);
    assert_eq!(prior_draft::<4>(&prior, &[3, 4, 5, 6]), None);
    assert_eq!(prior_draft::<4>(&[1; 12], &[2, 1, 1, 1, 1]), None);
    assert_eq!(prior_draft::<4>(&prior, &[]), None);
    assert_eq!(prior_draft::<8>(&prior, &[99, 2, 3, 4, 5]), None);
    let longer = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13];
    assert_eq!(
        prior_draft::<8>(&longer, &[99, 1, 2, 3, 4, 5, 6, 7, 8]),
        Some([9, 10, 11, 12, 13])
    );
}

// Match the longest recent suffix. Overlap allows short periodic continuations.
// Only consider complete continuations already observed in the committed context.
// A nearer, incomplete occurrence is evidence of ambiguity, never padding.
fn short_suffix(row: &[u64]) -> Option<[u64; 5]> {
    let n = row.len();
    let history = &row[n.saturating_sub(8192)..];
    for k in (3..=5.min(history.len())).rev() {
        let suffix = &history[history.len() - k..];
        let mut found = None;
        for (start, key) in history[..history.len() - 1].windows(k).enumerate() {
            if key != suffix {
                continue;
            }
            let next = *history[start + k..].first_chunk::<5>()?;
            if found.is_some_and(|prev| prev != next) {
                return None;
            }
            found = Some(next);
        }
        if found.is_some() {
            return found;
        }
    }
    None
}

// keep includes the target correction. Avoid probing weak matches repeatedly,
// but allow another copy after a short separator on a productive match.
fn suffix_pause(short: bool, keep: usize) -> (usize, usize) {
    match (short, keep) {
        (true, 1 | 2) => (9, 64),
        (true, 3..=5) => (3, 3),
        _ => (9, 0),
    }
}

#[test]
fn suffix_requires_unique_and_complete_continuation() {
    let a = [1, 2, 3, 4, 5, 6, 7, 8];
    assert_eq!(short_suffix(&[]), None);
    assert_eq!(short_suffix(&[1, 2, 1, 2]), None);
    assert_eq!(short_suffix(&[1, 2, 3, 4, 1, 2, 3]), None);
    let row = |other: &[u64]| [&a[..], other, &a[..3]].concat();
    assert_eq!(short_suffix(&row(&a)), Some([4, 5, 6, 7, 8]));
    assert_eq!(short_suffix(&row(&[1, 2, 3, 4, 5, 6, 7, 9])), None);
    assert_eq!(short_suffix(&row(&[1, 2, 3, 9])), None);
    assert_eq!(short_suffix(&row(&vec![0; 8192])), None);
}

#[test]
fn replay_short_suffix() {
    for name in [
        "lookup-copy",
        "lookup-cycle",
        "lookup-format",
        "parcel",
        "parcel-long",
        "variable",
        "story",
        "parcel6",
    ] {
        let lanes = if name == "parcel6" { 6 } else { 1 };
        let read = |dir: &str| {
            tokens(
                &std::fs::read_to_string(format!("profiles/m1-qwen4/{dir}{name}.ids")).unwrap(),
                lanes,
            )
            .unwrap()
        };
        let prompts = read("");
        let saved = read("replay/");
        if lanes == 1 {
            let mut scanned = 0;
            for n in 1..=128.min(saved[0].len()) {
                let row = [prompts[0].as_slice(), &saved[0][..n]].concat();
                if let Some(plan) = scan_plan(&row, prompts[0].len(), &mut scanned, true) {
                    let a = replay_panel(&plan, &saved[0], false);
                    let b = replay_panel(&plan, &saved[0], true);
                    eprintln!("panel {name} fixed-plan {a:?} -> {b:?}");
                    break;
                }
            }
        }
        let (base, test) = measure_suffix(name, &prompts, &saved);
        if matches!(name, "parcel" | "lookup-cycle" | "parcel6" | "variable") {
            assert!(test[0] < base[0]);
        }
        if name == "story" {
            assert_eq!(test, base);
        }
    }
}

#[test]
#[ignore = "long synthetic token replay"]
fn profile_short_suffix() {
    for lanes in [1, 6] {
        for width in [6, 10, 0] {
            let mut rng = 347u64;
            let mut next = || {
                rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1);
                rng >> 32
            };
            let (inputs, outputs): (Vec<_>, Vec<_>) = (0..lanes)
                .map(|_| {
                    let mut input = vec![];
                    let mut output = vec![];
                    while output.len() < 906 {
                        let len = if width == 0 { 5 + next() % 8 } else { width };
                        let id: Vec<_> = (0..len).map(|_| 15 + next() % 10).collect();
                        input.extend_from_slice(&id);
                        input.push(198);
                        output.extend(id);
                        output.extend([35303, 92603, 3147]);
                    }
                    input.resize(956, 198);
                    output.truncate(906);
                    (input, output)
                })
                .unzip();
            measure_suffix(&format!("synthetic-{lanes}-{width}"), &inputs, &outputs);
            if lanes == 1 {
                for period in [0, 97, 181, 241, 311, 401, 907] {
                    let mut changed = outputs[0].clone();
                    if period > 0 {
                        for i in (131..906).step_by(period) {
                            changed[i] = 77;
                        }
                    }
                    let a = replay_panel(&outputs[0], &changed, false);
                    let b = replay_panel(&outputs[0], &changed, true);
                    eprintln!("panel width={width} period={period} {a:?} -> {b:?}");
                    if period == 907 {
                        assert!(b[0] < a[0]);
                        assert_eq!(a[1], b[1]);
                    }
                    if period <= 241 {
                        assert_eq!(a, b);
                    }
                }
            }
            if lanes == 6 {
                for edit in ["replace", "insert", "delete", "periodic"] {
                    let mut changed = outputs.clone();
                    match edit {
                        "replace" => changed[2][131] = 77,
                        "insert" => {
                            changed[2].insert(131, 77);
                            changed[2].pop();
                        }
                        "delete" => {
                            changed[2].remove(131);
                            changed[2].push(77);
                        }
                        _ => {
                            for (j, i) in (131..906).step_by(97).enumerate() {
                                changed[j % 6][i] = 77;
                            }
                        }
                    }
                    measure_suffix(&format!("edited-{width}-{edit}"), &inputs, &changed);
                }
            }
        }
    }
}

#[cfg(test)]
fn measure_suffix(
    name: &str,
    prompts: &[Vec<u64>],
    saved: &[Vec<u64>],
) -> ([usize; 4], [usize; 4]) {
    let lanes = prompts.len();
    let replay = |enabled: bool, online: Option<bool>, wide: Option<bool>, direct: bool| {
        let mut scanned = vec![0; lanes];
        let mut plans = vec![None; lanes];
        let mut rows = prompts.to_vec();
        for (r, out) in rows.iter_mut().zip(saved) {
            r.push(out[0]);
        }
        let mut stats = [0usize; 4];
        let mut pause = 0usize;
        let mut search = Duration::ZERO;
        let mut next_short = 0;
        loop {
            let left = (0..lanes)
                .map(|i| saved[i].len() + prompts[i].len() - rows[i].len())
                .min()
                .unwrap();
            if left < 6 {
                break;
            }
            let start = Instant::now();
            let mut short = false;
            if let Some(adjacent) = online {
                for i in 0..lanes {
                    if plans[i].is_none() {
                        plans[i] = scan_plan(&rows[i], prompts[i].len(), &mut scanned[i], adjacent);
                    }
                }
            }
            let progress = rows
                .iter()
                .zip(prompts)
                .map(|(r, p)| r.len() - p.len())
                .min()
                .unwrap();
            let guesses = rows
                .iter()
                .enumerate()
                .map(|(i, row)| {
                    if let Some(g) = plans[i].as_ref().and_then(|p| {
                        fields::candidate(p, &row[prompts[i].len()..], pause > 0, true, false)
                    }) {
                        return Some(g);
                    }
                    if pause > 0 {
                        return None;
                    }
                    draft(row).or_else(|| {
                        if !enabled || progress < next_short {
                            return None;
                        }
                        let guess = short_suffix(row)?;
                        short = true;
                        Some(guess)
                    })
                })
                .collect::<Option<Vec<_>>>();
            let extended = wide.and_then(|resume| {
                if lanes != 6 || left < 12 || short || pause > 0 {
                    return None;
                }
                let guesses = guesses.as_ref()?;
                (0..lanes)
                    .map(|i| {
                        extend_lane(
                            plans[i].as_deref(),
                            &prompts[i],
                            &rows[i][prompts[i].len()..],
                            guesses[i],
                            resume,
                            direct,
                        )
                    })
                    .collect::<Option<Vec<_>>>()
            });
            search += start.elapsed();
            stats[0] += 1;
            stats[1] += lanes;
            if let Some(guesses) = guesses {
                let width = if extended.is_some() { 12 } else { 6 };
                stats[1] += (width - 1) * lanes;
                stats[2] += usize::from(short);
                let mut advance = width;
                for (i, g) in guesses.into_iter().enumerate() {
                    let n = rows[i].len() - prompts[i].len();
                    if let Some(extra) = &extended {
                        rows[i].extend(extra[i]);
                    } else {
                        rows[i].extend(g);
                    }
                    let (kept, hits) = commit_slice(&mut rows[i], &saved[i][n..n + width], width);
                    stats[3] += hits;
                    advance = advance.min(kept);
                }
                pause = pause.saturating_sub(advance);
                if advance < width {
                    let (delay, hold) = suffix_pause(short, advance);
                    pause = delay;
                    if hold > 0 {
                        next_short = progress + advance + hold;
                    }
                }
            } else {
                pause = usize::saturating_sub(pause, 1);
                for (i, row) in rows.iter_mut().enumerate() {
                    row.push(saved[i][row.len() - prompts[i].len()]);
                }
            }
        }
        // Count the common tail in parallel and drain uneven remainders serially.
        let left = (0..lanes)
            .map(|i| saved[i].len() + prompts[i].len() - rows[i].len())
            .min()
            .unwrap();
        stats[0] += left;
        for (i, row) in rows.iter_mut().enumerate() {
            let tail = &saved[i][row.len() - prompts[i].len()..];
            stats[0] += tail.len() - left;
            stats[1] += tail.len();
            row.extend_from_slice(tail);
            assert_eq!(&row[prompts[i].len()..], saved[i]);
        }
        (stats, search)
    };
    if lanes == 6 {
        let exact = replay(true, Some(true), Some(false), false).0;
        let resumed = replay(true, Some(true), Some(true), false).0;
        let copied = replay(true, Some(true), Some(true), true);
        println!("prompt12 {name} {resumed:?} -> {copied:?}");
        if name.starts_with("copy12-") {
            if name == "copy12-lookup-format" {
                assert_eq!(copied.0, resumed);
            } else {
                assert!(copied.0[0] < resumed[0]);
            }
            return (resumed, copied.0);
        }
        println!("wide {name} {exact:?} -> {resumed:?}");
        if name.starts_with("edited-") {
            assert!(resumed[0] < exact[0]);
            return (exact, resumed);
        }
    }
    let base = replay(false, None, None, false);
    let test = replay(true, None, None, false);
    let old = replay(true, Some(false), None, false);
    let new = replay(true, Some(true), None, false);
    println!("adjacent {name} {old:?} -> {new:?}");
    if matches!(name, "parcel" | "parcel-long" | "parcel6") {
        assert!(new.0[0] < old.0[0]);
        assert!(new.0[1] <= old.0[1]);
    }
    println!("suffix {name} {base:?} -> {test:?}");
    (base.0, test.0)
}

fn draft_match(ids: &[u64]) -> Option<(usize, usize)> {
    let (&last, prefix) = ids.split_last()?;
    let mut best = 5;
    let mut distance = None;
    // Keep nearest-match tie breaking while skipping blocks without
    // the last token. A better match must also agree at offset best.
    for (b, chunk) in prefix.chunks(32).enumerate().rev() {
        if b * 32 + chunk.len() <= best {
            break;
        }
        if !chunk.contains(&last) {
            continue;
        }
        for (i, &token) in chunk.iter().enumerate().rev() {
            let end = b * 32 + i;
            if end < best {
                return distance.map(|gap| (gap, best));
            }
            if (token != last) | (ids[end - best] != prefix[prefix.len() - best]) {
                continue;
            }
            let n = 1 + prefix
                .iter()
                .rev()
                .zip(ids[..end].iter().rev())
                .take(15)
                .take_while(|(a, b)| a == b)
                .count();
            if n > best {
                best = n;
                distance = Some(prefix.len() - end);
                if best == 16 {
                    return distance.map(|gap| (gap, best));
                }
            }
        }
    }
    distance.map(|gap| (gap, best))
}

#[cfg(test)]
fn reference_match(ids: &[u64]) -> Option<(usize, usize)> {
    let size = ids.len();
    let mut best = 5;
    let mut distance = None;
    for gap in 1..size {
        if gap + best >= size {
            break;
        }
        let n = ids
            .iter()
            .rev()
            .zip(ids[..size - gap].iter().rev())
            .take(16)
            .take_while(|(a, b)| a == b)
            .count();
        if n > best {
            best = n;
            distance = Some(gap);
            if n == 16 {
                break;
            }
        }
    }
    distance.map(|gap| (gap, best))
}

#[test]
fn suffix_search_preserves_nearest_longest() {
    let mut seed = 77u64;
    for range in [1, 2, 7, 256, 100000] {
        let mut row = Vec::new();
        for i in 0..512 {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
            let v = if i % 47 >= 30 {
                row[i - 23]
            } else {
                (seed >> 32) % range
            };
            row.push(v);
            assert_eq!(draft_match(&row), reference_match(&row));
        }
    }
}

#[test]
#[ignore]
fn profile_match() {
    use std::hint::black_box;
    for range in [4, 128, 100000] {
        let mut seed = 77u64;
        let row: Vec<_> = (0..4127)
            .map(|_| {
                seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
                (seed >> 32) % range
            })
            .collect();
        for len in [956, 4127] {
            for f in [
                reference_match as fn(&[u64]) -> Option<(usize, usize)>,
                draft_match,
            ] {
                let start = std::time::Instant::now();
                for _ in 0..16 {
                    for n in len - 128..len {
                        black_box(f(black_box(&row[..n])));
                    }
                }
                println!(
                    "range={range} len={len} ns/lookup {}",
                    start.elapsed().as_nanos() / 2048
                );
            }
        }
    }
}

fn draft(ids: &[u64]) -> Option<[u64; 5]> {
    let size = ids.len();
    draft_match(ids).map(|(gap, _)| std::array::from_fn(|j| ids[size - gap + j % gap]))
}

// Freeze the source before the first rejected token. Repetition must wrap
// within this clean interval, never through the newly inserted token.
#[derive(Clone, Copy)]
struct CopySource {
    start: usize,
    end: usize,
}

impl CopySource {
    fn rejected(row: &[u64]) -> Option<Self> {
        let (&actual, prefix) = row.split_last()?;
        let (gap, matched) = draft_match(prefix)?;
        let end = prefix.len();
        let start = end - gap;
        (matched >= 8 && actual != prefix[start]).then_some(Self { start, end })
    }

    fn resume(self, row: &[u64]) -> Option<[u64; 5]> {
        let source = &row[self.start..self.end];
        let tail = &row[self.end..];
        let mut result = None;
        // (observed, source) tokens skipped for deletion, insertion, replacement.
        for (skip, offset) in [(0, 1), (1, 0), (1, 1)] {
            if tail.len() < skip + 3 {
                continue;
            }
            let aligned = &tail[skip..];
            let at = |i: usize| source[(i + offset) % source.len()];
            if aligned.iter().enumerate().all(|(i, &id)| id == at(i)) {
                let guess = std::array::from_fn(|i| at(aligned.len() + i));
                if result.is_some_and(|prior| prior != guess) {
                    return None;
                }
                result = Some(guess);
            }
        }
        result
    }

    // An edited value can consist of several tokens. Only compare a bounded
    // suffix and require agreement on all five guesses across possible offsets.
    fn resume_span(self, row: &[u64]) -> Option<[u64; 5]> {
        let tail = &row[self.end..];
        if !(4..=9).contains(&tail.len()) {
            return None;
        }
        let source = &row[self.start..self.end];
        let mut result = None;
        let observed = tail.len() - 3;
        let suffix = &tail[observed..];
        for start in observed.saturating_sub(5)..=observed + 5 {
            let at = |i: usize| source[(start + i) % source.len()];
            if suffix.iter().enumerate().all(|(i, &id)| id == at(i)) {
                let guess = std::array::from_fn(|i| at(i + 3));
                if result.is_some_and(|prior| prior != guess) {
                    return None;
                }
                result = Some(guess);
            }
        }
        result
    }
}

#[derive(Clone, Copy)]
enum CopyRecovery {
    Ready,
    Rejected(Option<CopySource>),
}

impl CopyRecovery {
    fn candidate(
        self,
        row: &[u64],
        span: bool,
        normal: impl FnOnce() -> Option<[u64; 5]>,
    ) -> Option<[u64; 5]> {
        match self {
            Self::Ready => normal(),
            Self::Rejected(source) => {
                let source = source?;
                source
                    .resume(row)
                    .or_else(|| if span { source.resume_span(row) } else { None })
            }
        }
    }
}

// Only retry wide verification when the committed prefix can be reused.
// Bound wasted work even if short predictions succeed but longer ones fail.
struct DraftWindow {
    track_misses: bool,
    last_miss: Option<usize>,
    interval: usize,
    periodic: bool,
    confirmed: bool,
    cap: usize,
    retries: usize,
    streak: usize,
}

impl DraftWindow {
    fn new(enabled: bool, recover: bool) -> Self {
        Self {
            track_misses: enabled && recover,
            last_miss: None,
            interval: 0,
            periodic: false,
            confirmed: false,
            cap: if enabled { 36 } else { 6 },
            retries: if enabled && recover { 2 } else { 0 },
            streak: 0,
        }
    }

    // After one isolated miss, wait for 256 tokens before spending another
    // 72 positions. A second miss gives an interval and disables this path.
    fn resume_panel<'a>(
        &self,
        row: &[u64],
        prompt: usize,
        tokens: &mut Vec<u64>,
        plans: impl Iterator<Item = &'a [u64]>,
    ) {
        if tokens.len() != 35
            || self.interval != 0
            || !self
                .last_miss
                .is_some_and(|last| row.len().saturating_sub(last) >= 256)
        {
            return;
        }
        let generated = &row[prompt..];
        let Some(history) = generated.last_chunk::<36>() else {
            return;
        };
        for plan in plans {
            let Some(tail) = fields::anchored_tail(plan, generated) else {
                continue;
            };
            if tail.len() >= 71
                && tail.starts_with(tokens)
                && plan[..plan.len() - tail.len()].ends_with(history)
            {
                tokens.extend_from_slice(&tail[35..71]);
                return;
            }
        }
    }

    // A repeated field often changes at the same offset in each record.
    // Only shorten the verification covering the predicted correction.
    fn limit(&self, len: usize) -> usize {
        if let Some(last) = self.last_miss {
            let left = self.interval.saturating_sub(len - last);
            if left > 0 && left < self.cap {
                return left.next_multiple_of(6);
            }
        }
        self.cap
    }

    // Try just one short verification immediately after a recurring
    // substitution. Offsets in last_miss include the prompt. Only read
    // committed tokens, never the unverified suffix of a chained draft.
    fn after_field(&self, plan: &[u64], generated: &[u64], prompt: usize) -> Option<[u64; 5]> {
        let n = generated.len();
        if !self.periodic
            || self.cap != 6
            || self.interval < 14
            || self.last_miss?.checked_sub(prompt)? != n
        {
            return None;
        }
        let previous = n.checked_sub(self.interval)?;
        let next = plan.get(n..)?.first_chunk().copied()?;
        for end in [previous, n] {
            let start = end.checked_sub(9)?;
            if generated[start..end - 1] != plan[start..end - 1]
                || generated[end - 1] == plan[end - 1]
            {
                return None;
            }
        }
        (generated[previous..previous + 5] == plan[previous..previous + 5]).then_some(next)
    }

    fn aligned_fields(&self) -> bool {
        self.confirmed && self.interval >= 36 && self.interval.is_multiple_of(6)
    }

    // Use only committed history. Both preceding records must agree
    // with the plan through the bonus position after the same edit.
    fn repeat_field(
        &self,
        plan: &[u64],
        generated: &[u64],
        prompt: usize,
        first: [u64; 5],
        limit: usize,
    ) -> Option<Vec<u64>> {
        if !self.aligned_fields()
            || limit < 12
            || self.after_field(plan, generated, prompt)? != first
        {
            return None;
        }
        let n = generated.len();
        let prev = n.checked_sub(self.interval)?;
        let older = prev.checked_sub(self.interval)?;
        if older == 0 || generated[older - 1] == plan[older - 1] {
            return None;
        }
        let width = limit.min(36).min(self.interval - 1).min(plan.len() - n + 1) / 6 * 6;
        if width < 12 {
            return None;
        }
        for start in [older, prev] {
            if generated[start..start + width] != plan[start..start + width] {
                return None;
            }
        }
        Some(plan[n..n + width - 1].to_vec())
    }

    // The bonus token is generated directly. A changed field exactly at
    // that position leaves all draft tokens valid, but starts a new record.
    fn record_plan<'a>(
        &mut self,
        width: usize,
        keep: usize,
        row: &[u64],
        prompt: usize,
        mut plans: impl Iterator<Item = &'a [u64]>,
    ) {
        let n = row.len() - prompt;
        if keep == width
            && self.aligned_fields()
            && self.last_miss == Some(row.len() - self.interval)
            && n >= 9
            && plans.any(|p| {
                p.len() >= n
                    && p[n - 1] != row[row.len() - 1]
                    && p[n - 9..n - 1] == row[row.len() - 9..row.len() - 1]
            })
        {
            self.last_miss = Some(row.len());
            self.cap = 6;
            self.retries = self.retries.max(1);
            self.streak = 0;
            return;
        }
        self.record(width, keep, row.len());
    }

    fn record(&mut self, width: usize, keep: usize, len: usize) {
        if self.track_misses && keep < width {
            if let Some(last) = self.last_miss.replace(len) {
                // Three corrections at equal intervals earn one more
                // attempt. Normally it takes two short hits to spend it.
                self.confirmed = self.periodic && self.interval == len - last;
                self.periodic = self.interval == len - last;
                self.interval = len - last;
                if self.periodic {
                    self.retries = self.retries.max(1);
                }
            }
        }
        if self.periodic && self.cap == 6 && width >= 12 && keep == width {
            self.cap = 36;
            self.streak = 0;
            self.retries = self.retries.saturating_sub(1);
            return;
        }
        self.observe(width, keep);
    }

    fn observe(&mut self, width: usize, keep: usize) {
        if keep < width {
            self.streak = 0;
            if width > 6 {
                self.cap = 6;
            }
        } else if width == self.cap && width < 36 {
            if width == 6 {
                if self.retries == 0 {
                    return;
                }
                self.streak += 1;
                if self.streak < 2 {
                    return;
                }
                self.retries -= 1;
            }
            self.streak = 0;
            self.cap = if self.periodic {
                36
            } else {
                (2 * width).min(36)
            };
        } else {
            self.streak = 0;
        }
    }
}

// On EPYC 7763 the generic four- and five-column kernels were
// slower than scoring all six. On 9V74 only four beat packed six.
const HEAD_TRIM_LIMIT: usize = if cfg!(all(
    target_arch = "x86_64",
    target_feature = "avx512vnni",
    target_feature = "avx512vl",
    target_feature = "f16c",
    target_feature = "fma"
)) {
    4
} else {
    3
};

// Replay only for diagnostics against the finished greedy sequence. Include
// the correction (or bonus) token, and stop at the first mismatch.
fn flash_slots(ids: &[u64; 5], output: &[u64], budget: usize) -> usize {
    let matched = ids.iter().zip(output).take_while(|(a, b)| a == b).count();
    (matched + 1).min(output.len()).min(budget)
}

#[test]
fn flash_slots_bounds_correction_and_tail() {
    let ids = [1, 2, 3, 4, 5];
    assert_eq!(flash_slots(&ids, &[0, 2, 3], 6), 1);
    assert_eq!(flash_slots(&ids, &[1, 0, 3], 6), 2);
    assert_eq!(flash_slots(&ids, &[1, 2], 6), 2);
    assert_eq!(flash_slots(&ids, &[1, 2, 3, 4, 5, 6], 6), 6);
    assert_eq!(flash_slots(&ids, &ids, 4), 4);
}

// Two low-yield passes trigger a smaller draft. Two accepted guesses
// (plus the target token) immediately reopen the full window.
#[derive(Default)]
struct DraftWidth(u8);

impl DraftWidth {
    fn short(&self) -> bool {
        self.0 >= 2
    }

    fn observe(&mut self, committed: usize) {
        self.0 = if committed >= 3 { 0 } else { (self.0 + 1).min(2) };
    }
}

#[test]
fn draft_width_recovers_after_two_matches() {
    let mut policy = DraftWidth::default();
    for (advance, expected) in [(2, false), (6, false), (1, false), (2, true),
        (1, true), (3, false), (1, false)] {
        policy.observe(advance);
        assert_eq!(policy.short(), expected);
    }
}

// Position i of the target scores guess i. Keep that position to
// provide a correction, even when the draft has a weak suffix.
fn draft_live(margins: [f32; 5], budget: usize) -> usize {
    let strong = margins
        .iter()
        .take_while(|m| m.is_finite() && **m >= 1.)
        .count();
    // Saving just the bonus row can cost an extra decode on a match.
    if strong >= 4 {
        budget
    } else {
        (strong + 1).max(2).min(budget)
    }
}

// Approximate top-1 confidence with the top two scores only. Each
// additional row earns a token only when the entire prefix matches.
// The fixed cost is expressed in units of one extra verification row.
fn draft_expected_width(margins: [f32; 5], budget: usize, fixed: f32) -> usize {
    let mut best = budget.min(2);
    let (mut survival, mut tokens, mut score) = (1.0, 1.0, 0.0);
    for (i, gap) in margins.into_iter().take(budget.saturating_sub(1)).enumerate() {
        if !gap.is_finite() || gap < 0.0 {
            break;
        }
        survival /= 1.0 + (-gap).exp();
        tokens += survival;
        let width = i + 2;
        let value = tokens / (fixed + width as f32);
        if value > score {
            best = width;
            score = value;
        }
    }
    best
}

// Estimate incremental routed bytes in units of one serial row. Only
// observe positions that were actually evaluated. A correction supplies
// one negative observation, never labels for the unverified continuation.
#[derive(Default)]
struct RouteWidth {
    marginal: [(f64, u64); 5],
    reliability: [(u64, u64); 4],
}

impl RouteWidth {
    fn bin(gap: f32) -> usize {
        [1., 2., 4.].partition_point(|&t| t <= gap)
    }

    fn observe(&mut self, gaps: [f32; 5], width: usize, kept: usize, bytes: [u64; 6]) {
        if bytes[0] == 0 { return; }
        for i in 0..width - 1 {
            self.marginal[i].0 += bytes[i + 1] as f64 / bytes[0] as f64;
            self.marginal[i].1 += 1;
            if i < kept && gaps[i].is_finite() && gaps[i] >= 0. {
                let sample = &mut self.reliability[Self::bin(gaps[i])];
                sample.0 += u64::from(i + 1 < kept);
                sample.1 += 1;
            }
        }
    }

    fn choose(&self, gaps: [f32; 5], cap: usize) -> usize {
        // Avoid widening into low-confidence rows. Preserve long copies
        // where a single early cut can force an extra proposal.
        let limit = draft_live(gaps, cap);
        if limit <= 2 || gaps[..4].iter().all(|g| g.is_finite() && *g >= 1.) {
            return limit;
        }
        self.estimate(gaps, limit)
    }

    fn estimate(&self, gaps: [f32; 5], cap: usize) -> usize {
        // Two prior samples at half a row of new experts per position.
        // Reserve a quarter row per proposal for the independent drafter.
        let (mut cost, mut survival, mut tokens) = (1.25, 1., 1.);
        let (mut best, mut score) = (cap.min(2), 0.);
        for (i, gap) in gaps.into_iter().take(cap.saturating_sub(1)).enumerate() {
            if !gap.is_finite() || gap < 0. { break; }
            let (sum, count) = self.marginal[i];
            cost += (1. + sum) / (2. + count as f64);
            let (hits, trials) = self.reliability[Self::bin(gap)];
            let prior = 1. / (1. + (-f64::from(gap)).exp());
            survival *= (4. * prior + hits as f64) / (4. + trials as f64);
            tokens += survival;
            if tokens / cost > score {
                best = i + 2;
                score = tokens / cost;
            }
        }
        best
    }
}

#[test]
fn route_width_learns_only_verified_prefix_and_respects_cap() {
    let mut policy = RouteWidth::default();
    for cap in 0..=6 {
        assert_eq!(policy.choose([9.; 5], cap), cap);
        assert_eq!(policy.choose([f32::NAN; 5], cap), cap.min(2));
    }
    policy.observe([3., 0., 5., 5., 5.], 4, 2, [100, 50, 20, 10, 0, 0]);
    assert_eq!(policy.reliability, [(0, 1), (0, 0), (1, 1), (0, 0)]);
    assert_eq!(policy.marginal[2], (0.1, 1));
    assert_eq!(policy.marginal[3], (0., 0));
    let mut expensive = RouteWidth::default();
    let mut cheap = RouteWidth::default();
    for _ in 0..10 {
        expensive.observe([9.; 5], 3, 3, [100, 50, 100, 0, 0, 0]);
        cheap.observe([9.; 5], 3, 3, [100, 50, 0, 0, 0, 0]);
    }
    for cap in 0..=6 {
        for gaps in [[0.; 5], [2., 1., 0., 3., 4.], [3., 2., 1., 1., 0.]] {
            assert!(cheap.choose(gaps, cap) <= draft_live(gaps, cap));
        }
    }
    assert_eq!(expensive.choose([1.; 5], 6), 6);
    assert_eq!(expensive.choose([1., 1., 0., 0., 0.], 3), 2);
    assert_eq!(cheap.choose([1., 1., 0., 0., 0.], 3), 3);
}

fn draft_conservative_width(margins: [f32; 5], budget: usize) -> usize {
    let limit = draft_live(margins, budget);
    // Preserve long confident runs, e.g. verbatim copies.
    if limit <= 2 || margins[..4].iter().all(|m| m.is_finite() && *m >= 1.0) {
        return limit;
    }
    draft_expected_width(margins, limit, 1.0)
}

#[test]
fn expected_width_is_bounded_and_uses_only_available_scores() {
    for fixed in [1., 2., 4.] {
        for budget in 1..=6 {
            assert_eq!(draft_expected_width([20.; 5], budget, fixed), budget);
            let mut gaps = [2.; 5];
            let live = draft_expected_width(gaps, budget, fixed);
            gaps[budget - 1..].fill(f32::NAN);
            assert_eq!(draft_expected_width(gaps, budget, fixed), live);
            for i in 0..budget - 1 {
                let mut gaps = [20.; 5];
                gaps[i] = f32::NAN;
                assert_eq!(draft_expected_width(gaps, budget, fixed), (i + 1).max(2));
            }
        }
    }
    assert_eq!(draft_expected_width([0.; 5], 6, 1.), 2);
    assert_eq!(draft_expected_width([1.; 5], 6, 1.), 2);
    assert_eq!(draft_expected_width([1.; 5], 6, 4.), 4);
}

#[test]
fn conservative_width_preserves_copies_and_never_extends_verification() {
    for budget in 1..=6 {
        for n in 0..=5 {
            let mut gaps = [0.; 5];
            gaps[..n].fill(1.);
            let width = draft_conservative_width(gaps, budget);
            assert!(width >= budget.min(2) && width <= draft_live(gaps, budget));
            if n >= 4 {
                assert_eq!(width, budget);
            }
        }
    }
    assert_eq!(draft_conservative_width([1., 1., 0., 0., 0.], 6), 2);
}

#[test]
fn draft_trim_never_commits_uncomputed_outputs() {
    for strong in 0..=5 {
        let mut margins = [0.; 5];
        margins[..strong].fill(1.);
        for budget in 1..=6 {
            let live = draft_live(margins, budget);
            assert_eq!(live, [2, 2, 3, 4, 6, 6][strong].min(budget));
            for miss in 0..=5 {
                let mut scores = [1, 2, 3, 4, 5, 6];
                scores[miss] = 77;
                let mut row = vec![90, 1, 2, 3, 4, 5];
                let mut expected = row.clone();
                commit_slice(&mut expected, &scores, budget);
                expected.truncate(1 + live);
                scores[live..].fill(99);
                let (keep, _) = commit_slice(&mut row, &scores, live);
                assert_eq!(row, expected);
                assert_eq!(keep, row.len() - 1);
            }
        }
    }
    assert_eq!(draft_live([9., 8., f32::NAN, 9., 9.], 6), 3);
}

// Use the first MTP prediction as part of the search key. Only already
// committed history can supply the continuation. A tie keeps the common
// prefix so conflicting delimiters do not inflate verification width.
fn mtp_history_tail(row: &[u64], ids: &mut [u64; 5], limit: usize, short: bool) -> usize {
    history_span(row, ids, 1, limit, short)
}

// Leave one output slot for the target correction, even on a full hit.
fn copy_window(wide: bool, depth: usize, remaining: usize) -> usize {
    (if wide { 5 } else { depth }).min(remaining.saturating_sub(1))
}

// Only use an exact, anchored plan. A rejected token invalidates the
// prefix on the next pass. Never search for a new alignment in a field.
fn plan_panel<'a>(
    plan: &'a [u64],
    committed: &[u64],
    remaining: usize,
    cap: usize,
    end_pad: bool,
) -> Option<&'a [u64]> {
    if committed.is_empty() || remaining < 8 {
        return None;
    }
    let rest = plan.strip_prefix(committed)?;
    let limit = if end_pad && remaining % 6 >= 2 {
        remaining.next_multiple_of(6)
    } else {
        remaining
    };
    // No invented IDs, even in the padded portion of the last panel.
    let width = limit.min(cap).min(36).min(rest.len() + 1) / 6 * 6;
    (width >= 12).then(|| &rest[..width - 1])
}

#[test]
fn anchored_plan_reserves_a_bonus_and_falls_back_on_divergence() {
    let plan: Vec<u64> = (0..72).collect();
    assert_eq!(plan_panel(&plan, &[], 48, 36, false), None);
    assert_eq!(plan_panel(&plan, &[0, 2], 48, 36, false), None);
    for n in 1..=72 {
        for remaining in 0..=72 {
            for pad in [false, true] {
                if let Some(ids) = plan_panel(&plan, &plan[..n], remaining, 36, pad) {
                    let width = ids.len() + 1;
                    assert!(matches!(width, 12 | 18 | 24 | 30 | 36));
                    assert!(width <= remaining + if pad { 4 } else { 0 });
                    assert_eq!(ids, &plan[n..n + width - 1]);
                }
            }
        }
    }
    assert_eq!(plan_panel(&plan, &plan[..1], 63, 36, true), Some(&plan[1..36]));
    assert_eq!(plan_panel(&plan, &plan[..37], 27, 36, true), Some(&plan[37..66]));
    assert_eq!(plan_panel(&plan, &plan[..37], 27, 36, false), Some(&plan[37..60]));
}

#[test]
fn plan_panel_discards_every_unverified_suffix_after_a_mismatch() {
    let plan: Vec<u64> = (0..72).collect();
    for remaining in [8, 12, 27, 36] {
        let panel = plan_panel(&plan, &plan[..1], remaining, 36, true).unwrap();
        for miss in 0..remaining {
            let mut row = vec![0];
            row.extend_from_slice(panel);
            let mut verified = plan[1..=panel.len() + 1].to_vec();
            verified[miss] = 999;
            let (kept, accepted) = commit_slice(&mut row, &verified, remaining);
            assert_eq!((kept, accepted), (miss + 1, miss));
            assert_eq!(&row[1..], &verified[..=miss]);
            assert_eq!(plan_panel(&plan, &row, 36, 36, true), None);
        }
    }
}

fn direct_panel(plan: &[u64], committed: &[u64], remaining: usize, min: usize) -> Option<([u64; 5], usize)> {
    let rest = plan.strip_prefix(committed)?;
    let n = rest.len().min(copy_window(true, 5, remaining));
    // Require the same minimum panel length as a neural seed plus its tail.
    if committed.is_empty() || n <= min {
        return None;
    }
    let mut ids = [rest[n - 1]; 5];
    ids[..n].copy_from_slice(&rest[..n]);
    Some((ids, n))
}

#[test]
fn direct_panel_needs_exact_prefix_and_room_for_correction() {
    let plan = [1, 2, 3, 4, 5, 6, 7];
    for row in [&[][..], &[9], &[1, 9], &plan[..6], &plan[..]] {
        assert_eq!(direct_panel(&plan, row, 7, 1), None);
    }
    for remaining in 0..=8 {
        let n = copy_window(true, 5, remaining);
        for min in 1..=4 {
            let panel = direct_panel(&plan, &[1], remaining, min);
            assert_eq!(panel.is_some(), n > min);
            if let Some((ids, used)) = panel {
                assert_eq!(used, n);
                assert_eq!(&ids[..n], &plan[1..=n]);
                assert!(ids[n..].iter().all(|&id| id == plan[n]));
            }
        }
    }
}

#[test]
fn direct_panel_stops_after_any_target_correction() {
    let plan = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11];
    for rejected in 0..5 {
        let mut row = vec![1];
        let (panel, n) = direct_panel(&plan, &row, 11, 1).unwrap();
        row.extend_from_slice(&panel[..n]);
        let mut target = plan[1..=6].to_vec();
        target[rejected] = 42;
        assert_eq!(commit_slice(&mut row, &target, n + 1), (rejected + 1, rejected));
        assert_eq!(&row[1..], &target[..=rejected]);
        assert!(direct_panel(&plan, &row, 11 - row.len(), 1).is_none());
    }
}

fn copy_proposal(
    plan: Option<&[u64]>,
    row: &[u64],
    prompt: usize,
    seed: &[u64],
    min: usize,
    limit: usize,
    short: bool,
) -> Option<([u64; 5], usize)> {
    if min == 0 || seed.len() + min > limit {
        return None;
    }
    let mut guess = [0; 5];
    guess[..seed.len()].copy_from_slice(seed);
    let n = if let Some(plan) = plan {
        planned_tail(plan, &row[prompt..], &mut guess, seed.len(), limit)
    } else {
        history_span(row, &mut guess, seed.len(), limit, short)
    };
    (n >= seed.len() + min).then_some((guess, n))
}

#[test]
fn copy_after_last_neural_guess_reserves_correction() {
    let plan = [1, 2, 3, 4, 5, 6];
    let row = [99, 1];
    for depth in 1..=2 {
        for remaining in 0usize..=7 {
            let seed = &plan[1..=depth];
            let propose = |wide, min| {
                copy_proposal(Some(&plan), &row, 1, seed, min, copy_window(wide, depth, remaining), false)
            };
            assert_eq!(propose(false, 1), None);
            assert_eq!(propose(true, 0), None);
            let n = remaining.saturating_sub(1).min(5);
            for min in 1..=4 {
                let result = propose(true, min);
                assert_eq!(result.is_some(), n >= depth + min);
                if let Some((ids, used)) = result {
                    assert_eq!(used, n);
                    assert_eq!(&ids[..used], &plan[1..=n]);
                }
            }
        }
    }
    assert_eq!(copy_proposal(Some(&plan), &row, 1, &[2, 9], 1, 5, false), None);
}

fn planned_tail(
    plan: &[u64],
    committed: &[u64],
    ids: &mut [u64; 5],
    seed: usize,
    limit: usize,
) -> usize {
    let Some(rest) = plan.strip_prefix(committed) else { return seed };
    if !rest.starts_with(&ids[..seed]) {
        return seed;
    }
    let n = limit.min(rest.len());
    ids[..n].copy_from_slice(&rest[..n]);
    ids[n..].fill(rest[n - 1]);
    n
}

#[test]
fn planned_tail_checks_committed_output_and_neural_seed() {
    let plan = [3, 4, 5, 90, 91, 6];
    let mut ids = [5, 90, 0, 0, 0];
    assert_eq!(planned_tail(&plan, &[3, 1], &mut ids, 2, 5), 2);
    assert_eq!(planned_tail(&plan, &[3], &mut ids, 2, 5), 2);
    assert_eq!(ids, [5, 90, 0, 0, 0]);
    assert_eq!(planned_tail(&plan, &[3, 4], &mut ids, 2, 3), 3);
    assert_eq!(ids, [5, 90, 91, 91, 91]);
    assert_eq!(planned_tail(&plan, &[3, 4], &mut ids, 2, 5), 4);
    assert_eq!(ids, [5, 90, 91, 6, 6]);
}

// Match the complete scored prefix against committed tokens. Guesses
// participate in the key only, never in the source of a copy.
fn history_span(row: &[u64], ids: &mut [u64; 5], seed: usize, limit: usize, short: bool) -> usize {
    let history = &row[row.len().saturating_sub(8192)..];
    assert!(seed <= limit && limit <= 5 && (seed > 0 || !short));
    // Without a neural seed require four confirmed tokens in the lookup key.
    let min_match = if seed == 0 { 4 } else if short { 1 } else { 3 };
    let mut best = 0;
    let mut extra = 0;
    for (end, &token) in history.iter().enumerate() {
        if (seed > 0 && token != ids[0])
            || end < min_match
            || (seed == 0 && history[end - 1] != history[history.len() - 1])
            || end + (if short { seed + 1 } else { limit }) > history.len()
            || history[end..end + seed] != ids[..seed]
        {
            continue;
        }
        let matched = history[..end]
            .iter()
            .rev()
            .zip(history.iter().rev())
            .take(15)
            .take_while(|(a, b)| a == b)
            .count();
        if matched < min_match || matched < best {
            continue;
        }
        let next = &history[end + seed..];
        if matched > best {
            best = matched;
            // With only one or two confirmed tokens before the MTP seed,
            // risk at most that many extra positions. Never wrap a short source.
            let cap = if matched < 3 { matched } else { 5 - seed };
            extra = (limit - seed).min(cap).min(next.len());
            ids[seed..seed + extra].copy_from_slice(&next[..extra]);
        } else {
            extra = ids[seed..seed + extra]
                .iter()
                .zip(next)
                .take_while(|(a, b)| a == b)
                .count();
        }
    }
    if seed + extra == 0 {
        return 0;
    }
    let last = ids[seed + extra - 1];
    ids[seed + extra..].fill(last);
    seed + extra
}

// While MTP sleeps, only speculate on a repeated suffix. Leave room for
// the target correction and avoid scheduling a panel for a single token.
fn cold_panel(row: &[u64], remaining: usize) -> Option<([u64; 5], usize)> {
    let limit = remaining.saturating_sub(1).min(5);
    if limit < 2 {
        return None;
    }
    let mut ids = [0; 5];
    let n = history_span(row, &mut ids, 0, limit, false);
    (n >= 2).then_some((ids, n))
}

#[test]
fn cold_panel_requires_repetition_consensus_and_correction_room() {
    let row = [0, 1, 2, 3, 4, 5, 6, 7, 8, 0, 1, 2, 3];
    assert_eq!(cold_panel(&row, 6), Some(([4, 5, 6, 7, 8], 5)));
    assert_eq!(cold_panel(&row, 3), Some(([4, 5, 5, 5, 5], 2)));
    assert_eq!(cold_panel(&row, 2), None);
    assert_eq!(cold_panel(&row[..12], 6), None);
    assert_eq!(cold_panel(&[], 6), None);
    let mut conflict = row.to_vec();
    conflict.extend([4, 9, 6, 7, 8, 10, 0, 1, 2, 3]);
    assert_eq!(cold_panel(&conflict, 6), None);
}

#[test]
fn history_span_requires_full_seed_and_stops_at_conflicts() {
    let history = [1, 2, 3, 7, 8, 9, 10, 11, 1, 2, 3, 7, 8, 9, 10, 12, 1, 2, 3];
    for seed in 1..=4 {
        let mut ids = [7, 8, 9, 10, 99];
        assert_eq!(history_span(&history, &mut ids, seed, 5, false), 4);
        assert_eq!(ids, [7, 8, 9, 10, 10]);
    }
    let mut ids = [7, 77, 0, 0, 0];
    assert_eq!(history_span(&history, &mut ids, 2, 5, true), 2);
    assert_eq!(ids, [7, 77, 77, 77, 77]);
    let mut ids = [7, 8, 9, 0, 0];
    assert_eq!(history_span(&[1, 7, 8, 9, 1], &mut ids, 3, 5, true), 4);
    assert_eq!(ids, [7, 8, 9, 1, 1]);
}


#[test]
fn mtp_history_tail_respects_conflicts_and_budget() {
    let row = [
        1, 2, 3, 4, 5, 6, 7, 8, 0, 1, 2, 3, 4, 5, 6, 9, 8, 12, 1, 2, 3,
    ];
    let mut ids = [4; 5];
    assert_eq!(mtp_history_tail(&row, &mut ids, 5, false), 3);
    assert_eq!(ids, [4, 5, 6, 6, 6]);
    let row = [1, 2, 3, 4, 5, 6, 7, 8, 0, 1, 2, 3];
    for limit in 1..=5 {
        let mut ids = [4; 5];
        assert_eq!(mtp_history_tail(&row, &mut ids, limit, false), limit);
        for i in 0..=limit {
            let mut tokens = row.to_vec();
            tokens.extend(ids);
            let mut verified = [4, 5, 6, 7, 8, 9];
            verified[i] = 77;
            let (kept, matched) = commit_slice(&mut tokens, &verified, limit + 1);
            assert_eq!((kept, matched), (i + 1, i));
            assert_eq!(&tokens[row.len()..], &verified[..kept]);
        }
    }
    assert_eq!(mtp_history_tail(&row, &mut [8; 5], 5, false), 1);
    assert_eq!(
        mtp_history_tail(&[2, 3, 4, 5, 6, 2, 3], &mut [4; 5], 5, false),
        1
    );
}

#[test]
fn mtp_short_key_bounds_and_conflicts() {
    for (row, expected) in [
        (&[3, 4, 5, 6, 7, 8, 3][..], &[4, 5][..]),
        (&[2, 3, 4, 5, 6, 7, 8, 2, 3], &[4, 5, 6]),
        (&[2, 3, 4, 5, 6, 2, 3, 4, 5, 8, 2, 3], &[4, 5]),
        (&[3, 4, 5, 3, 4, 6, 3], &[4]),
        (&[3, 4, 5, 2, 3, 4, 6, 7, 2, 3], &[4, 6, 7]),
        (&[2, 3, 4, 2, 3], &[4, 2, 3]),
        (&[3, 4, 3], &[4, 3]),
        (&[3, 4], &[4]),
        (&[], &[4]),
    ] {
        for limit in 1..=5 {
            let mut ids = [4; 5];
            let n = mtp_history_tail(row, &mut ids, limit, true);
            assert_eq!(n, limit.min(expected.len()));
            assert_eq!(&ids[..n], &expected[..n]);
            assert!(ids[n..].iter().all(|&id| id == ids[n - 1]));
        }
    }
}

fn report_first_score(score: f32, bypass: bool, hit: bool, committed: usize, elapsed: Duration) {
    println!("mtp_first_score={score:.6} bypass={} hit={} committed={committed} elapsed_ms={:.3}",
        u8::from(bypass), u8::from(hit), elapsed.as_secs_f64() * 1000.);
}

#[derive(Default, Copy, Clone)]
struct MtpCost {
    committed: usize,
    calls: usize,
    proposed: usize,
    accepted: usize,
    draft: Duration,
    target: Duration,
    logits: Duration,
    recovery: Duration,
}

// Compare measured cost per committed token at adjacent depths. A miss at
// depth one in a longer batch also costs time, even if no draft was accepted.
#[derive(Default)]
struct MtpCostGuard {
    nanos: [u128; 5],
    tokens: [u128; 5],
    trials: [usize; 5],
    reference: [(u128, u128); 5],
    hold: [usize; 5],
    cuts: usize,
}
// Replay shorter prefixes of the SAME verification. Never pool different
// starting widths: high-confidence drafts are more likely to reach long widths.
#[derive(Default)]
struct ExpertPrefixes {
    // [original width - 1][prefix width - 1] -> calls, committed, logical bytes
    rows: [[[u64; 3]; 6]; 6],
}

impl ExpertPrefixes {
    fn observe(&mut self, width: usize, kept: usize, first: [u64; 6]) -> [u64; 4] {
        if first[0] == 0 {
            return [0; 4];
        }
        let mut total = 0;
        for (i, row) in self.rows[width - 1][..width].iter_mut().enumerate() {
            total += first[i];
            row[0] += 1;
            row[1] += kept.min(i + 1) as u64;
            row[2] += total;
        }
        [1, total, total - first[0], first.iter().skip(kept).sum()]
    }

    fn report(&self) {
        for (i, prefixes) in self.rows.iter().enumerate() {
            for (j, &[calls, tokens, bytes]) in prefixes.iter().enumerate() {
                if calls > 0 {
                    println!("mtp_expert_prefix={} width={} calls={calls} committed={tokens} unique_bytes={bytes}", j + 1, i + 1);
                }
            }
        }
    }
}

#[test]
fn expert_prefixes_preserve_zero_cost_positions_and_separate_widths() {
    let mut p = ExpertPrefixes::default();
    assert_eq!(p.observe(3, 2, [100, 0, 60, 0, 0, 0]), [1, 160, 60, 60]);
    assert_eq!(p.observe(3, 1, [100, 50, 20, 0, 0, 0]), [1, 170, 70, 70]);
    assert_eq!(p.observe(2, 2, [100, 70, 0, 0, 0, 0]), [1, 170, 70, 0]);
    assert_eq!(p.observe(3, 3, [0; 6]), [0; 4]);
    assert_eq!(p.rows[2][..3], [[2, 2, 200], [2, 3, 250], [2, 3, 330]]);
    assert_eq!(p.rows[1][1], [1, 2, 170]);
    assert_eq!(p.observe(6, 5, [10, 20, 30, 40, 50, 60]), [1, 210, 200, 60]);
}

// Evaluate all shorter prefixes on the same four full verifications. The
// decoder still verifies every retained draft ID. Only future proposals change.
#[derive(Default)]
struct ExpertGuard {
    samples: usize,
    tokens: [u64; 6],
    bytes: [u64; 6],
    hold: usize,
    cap: usize,
    cuts: usize,
}

impl ExpertGuard {
    fn observe(&mut self, max: usize, width: usize, kept: usize, first: [u64; 6]) -> usize {
        if self.hold > 0 {
            self.hold -= 1;
        } else if width == max + 1 && first[0] > 0 && kept > 0 {
            self.samples += 1;
            let mut sum = first[0];
            for depth in 1..=max {
                sum += first[depth];
                self.bytes[depth] += sum;
                self.tokens[depth] += kept.min(depth + 1) as u64;
            }
            if self.samples == 4 {
                let mut best = 1;
                for d in 2..=max {
                    if self.bytes[d] * self.tokens[best] < self.bytes[best] * self.tokens[d] {
                        best = d;
                    }
                }
                if best < max {
                    self.hold = 8;
                    self.cap = best;
                }
                self.samples = 0;
                self.bytes.fill(0);
                self.tokens.fill(0);
            }
        }
        if self.hold == 0 {
            max
        } else {
            self.cuts += 1;
            self.cap
        }
    }
}

#[test]
fn expert_guard_compares_matched_prefixes_and_reopens() {
    let mut guard = ExpertGuard::default();
    let traffic = [80, 40, 10, 50, 0, 0];
    // Only the third position adds a committed token on the fourth call.
    for _ in 0..3 {
        assert_eq!(guard.observe(3, 4, 2, traffic), 3);
    }
    assert_eq!(guard.observe(3, 3, 2, traffic), 3);
    assert_eq!(guard.observe(3, 4, 2, [0; 6]), 3);
    assert_eq!(guard.observe(3, 4, 3, traffic), 2);
    for _ in 0..7 {
        assert_eq!(guard.observe(3, 3, 3, traffic), 2);
    }
    assert_eq!(guard.observe(3, 3, 3, traffic), 3);
    assert_eq!(guard.cuts, 8);
    for _ in 0..4 {
        assert_eq!(guard.observe(3, 4, 4, [80, 40, 10, 0, 0, 0]), 3);
    }
    assert_eq!(guard.samples, 0);
}

impl MtpCostGuard {
    fn observe(&mut self, depth: usize, kept: usize, elapsed: Duration, next: usize) -> usize {
        let i = depth - 1;
        self.nanos[i] += elapsed.as_nanos();
        self.tokens[i] += kept as u128;
        self.trials[i] += 1;
        for h in &mut self.hold {
            *h = h.saturating_sub(1);
        }
        if self.trials[i] == 2 {
            self.reference[i] = (self.nanos[i], self.tokens[i]);
            if i > 0 {
                let (time, tokens) = self.reference[i - 1];
                if tokens > 0 && self.nanos[i] * tokens >= time * self.tokens[i] {
                    self.hold[i] = 12;
                }
            }
            // Give a later change in output structure a fresh trial.
            self.trials[i] = 0;
            self.nanos[i] = 0;
            self.tokens[i] = 0;
        }
        let cap = self.hold.iter().position(|&n| n > 0).unwrap_or(5);
        self.cuts += usize::from(next > cap);
        next.min(cap)
    }
}

#[test]
fn mtp_cost_guard_counts_committed_tokens_and_retries() {
    let mut g = MtpCostGuard::default();
    let ms = Duration::from_millis;
    assert_eq!(g.observe(1, 2, ms(10), 1), 1);
    assert_eq!(g.observe(1, 2, ms(10), 2), 2);
    assert_eq!(g.observe(2, 3, ms(13), 2), 2);
    assert_eq!(g.observe(2, 1, ms(13), 1), 1);
    for _ in 0..11 {
        assert_eq!(g.observe(1, 2, ms(10), 2), 1);
    }
    assert_eq!(g.observe(1, 2, ms(10), 2), 2);
    assert_eq!(g.observe(2, 3, ms(13), 2), 2);
    assert_eq!(g.observe(2, 3, ms(13), 3), 3);
    assert_eq!(g.observe(3, 4, ms(20), 3), 3);
    assert_eq!(g.observe(3, 4, ms(20), 4), 2);
}

// Require consecutive full passes before buying another draft position.
// Charge only the first rejected depth: later guesses were never tested.
#[derive(Default)]
struct MtpBackoff {
    misses: [u8; 5],
    streak: usize,
    calls: [usize; 5],
}
impl MtpBackoff {
    fn observe(&mut self, depth: usize, matched: usize, limit: usize) -> usize {
        debug_assert!(matched <= depth && (1..=limit).contains(&depth) && limit <= 5);
        self.calls[depth - 1] += 1;
        for penalty in &mut self.misses[1..matched.max(1)] {
            *penalty = penalty.saturating_sub(1);
        }
        if matched < depth {
            if matched > 0 {
                self.misses[matched] = (self.misses[matched] + 1).min(3);
            }
            self.streak = 0;
            return matched.max(1);
        }
        self.streak += 1;
        if depth < limit && self.streak >= 2 << self.misses[depth] {
            self.streak = 0;
            depth + 1
        } else {
            depth
        }
    }
}

#[test]
fn mtp_backoff_retries_only_after_full_passes() {
    let mut b = MtpBackoff::default();
    assert_eq!(b.observe(1, 1, 3), 1);
    assert_eq!(b.observe(1, 1, 3), 2);
    assert_eq!(b.observe(2, 1, 3), 1);
    assert_eq!([1; 4].map(|n| b.observe(1, n, 3)), [1, 1, 1, 2]);
    assert_eq!(b.observe(2, 2, 3), 2);
    assert_eq!(b.observe(2, 2, 3), 3);
    assert_eq!(b.observe(3, 0, 3), 1);
    assert_eq!(b.misses, [0; 5]);
    assert_eq!(b.calls, [6, 3, 1, 0, 0]);
    for _ in 0..32 {
        assert_eq!(b.observe(5, 4, 5), 4);
    }
    assert_eq!(b.misses[4], 3);
    assert_eq!(b.observe(5, 5, 5), 5);
}

fn capture_needed(earliest: usize, end: usize) -> bool {
    // The token at earliest is the anchor, already generated.
    end.saturating_sub(earliest + 1) >= 4
}

#[test]
fn skipping_capture_excludes_even_padded_queries() {
    for end in 1..96 {
        for earliest in 0..end + 96 {
            let mut possible = false;
            for pos in earliest..end {
                let left = end - pos - 1;
                possible |= draft_limit(left, true) >= 6 || draft_limit(left, false) >= 6;
            }
            assert_eq!(capture_needed(earliest, end), possible);
        }
    }
}

fn weak_first(margin: f32) -> bool {
    !margin.is_finite() || margin < 1.
}

#[test]
fn weak_first_checks_the_first_draft_position_only() {
    assert!(!weak_first(1.));
    assert!(weak_first(0.999));
    assert!(weak_first(f32::NAN));
    assert!(weak_first(f32::INFINITY));
}

fn weak_prefix(margins: [f32; 5]) -> bool {
    // At least two consecutive matches are needed to commit three positions.
    margins[..2].iter().any(|&m| weak_first(m))
}

#[test]
fn margin_guard_checks_only_the_first_two_matches() {
    assert!(!weak_prefix([1., 1., 0., 0., 0.]));
    assert!(weak_prefix([0.99, 8., 8., 8., 8.]));
    assert!(weak_prefix([8., 0.99, 8., 8., 8.]));
    assert!(weak_prefix([8., f32::NAN, 8., 8., 8.]));
}

// A six-column verifier needs four spare slots when only two outputs
// remain. Both the trunk context and the selected QSA layout must fit.
fn mtp_end_fits(end: usize, dense: bool, dense_fits: impl FnOnce() -> bool) -> bool {
    end <= 32768 - 4 && (!dense || dense_fits())
}

#[test]
fn mtp_end_checks_padded_context_and_dense_boundary() {
    assert!(mtp_end_fits(32764, false, || unreachable!()));
    assert!(!mtp_end_fits(32765, false, || unreachable!()));
    assert!(mtp_end_fits(32764, true, || true));
    assert!(!mtp_end_fits(32764, true, || false));
}

// Build the chain off-cache. A missing chunk leaves the short draft usable.
// Round up only when the last verification would replace four or five
// scalar passes. At most two extra positions fit the checked cache margin.
fn draft_limit(remaining: usize, tail: bool) -> usize {
    if tail && remaining <= 35 && remaining % 6 >= 4 {
        remaining.next_multiple_of(6)
    } else {
        remaining
    }
}

// Fold two or three final outputs into an existing panel only. A failed
// lookup still uses the shorter panel and never invents padding tokens.
fn copy_limit_for_tail(left: usize, tail: bool, short: bool) -> usize {
    if short && tail && (8..36).contains(&left) && matches!(left % 6, 2 | 3) {
        left.next_multiple_of(6)
    } else {
        draft_limit(left, tail)
    }
}

#[test]
fn short_copy_needs_reserved_space_and_an_existing_panel() {
    for left in 0..=72 {
        assert_eq!(copy_limit_for_tail(left, false, true), left);
        assert_eq!(copy_limit_for_tail(left, true, false), draft_limit(left, true));
        let n = copy_limit_for_tail(left, true, true);
        assert!((left..=left + 4).contains(&n));
        if n != draft_limit(left, true) {
            assert!(n >= 12 && n <= 36 && n % 6 == 0);
        }
    }
    assert_eq!(copy_limit_for_tail(27, true, true), 30);
    assert_eq!(copy_limit_for_tail(26, true, true), 30);
    assert_eq!(copy_limit_for_tail(25, true, true), 25);
}

// Skew reserves five extra cache positions per finished row.
fn group_tail<const N: usize>(done: [bool; N], skew: bool, padded: usize, four: bool) -> bool {
    skew && N == 6
        && padded < 5
        && (1..=1 + usize::from(four)).contains(&done.into_iter().filter(|&d| d).count())
}

// Compare generated lengths, not cache positions: prompts may differ.
fn catchup_slot<const N: usize>(left: [usize; N], tail: bool, wait: usize) -> Option<usize> {
    let min_width = if tail { 4 } else { 6 };
    if N != 6 || left.iter().any(|&v| v < min_width) {
        return None;
    }
    let most = left.iter().max()?;
    // Catching up cannot help if verification stays disabled until the tail.
    if most.saturating_sub(wait.max(1)) < min_width {
        return None;
    }
    let mut slow = left.iter().enumerate().filter(|(_, v)| *v == most);
    let (first, _) = slow.next()?;
    slow.next().is_none().then_some(first)
}

fn tail_budgets<const N: usize>(left: [usize; N], extend: bool) -> [usize; N] {
    // Only pad one lane. Extra positions must still be useful for the
    // other five, even when all six sequences have different lengths.
    let mut sorted = left;
    sorted.sort_unstable();
    let width = sorted[usize::from(extend && N == 6)].min(6);
    left.map(|v| v.min(width))
}

// When a copy plan ends before the next five-token proposal, verify
// only the common available span and one target-generated continuation.
fn plan_tail_width(rest: &[&[u64]], remaining: usize) -> Option<usize> {
    let n = rest.iter().map(|r| r.len()).min()?;
    (remaining >= 2 && (1..5).contains(&n)).then(|| remaining.min(n + 1))
}

#[test]
fn plan_tail_needs_a_nonempty_common_span() {
    let values = [1, 2, 3, 4, 5, 6];
    for n in 0..=6 {
        for remaining in 0..=8 {
            let mut tails = [&values[..]; 6];
            tails[4] = &values[..n];
            let width = plan_tail_width(&tails, remaining);
            if (1..=4).contains(&n) && remaining >= 2 {
                assert_eq!(width, Some((n + 1).min(remaining)));
            } else {
                assert_eq!(width, None);
            }
        }
    }
}

#[test]
fn short_copy_verifies_one_extra_target_token() {
    let prompts = tokens(include_str!("../../../profiles/m1-qwen4/parcel6.ids"), 6).unwrap();
    let outputs = tokens(
        include_str!("../../../profiles/m1-qwen4/replay/parcel6.ids"),
        6,
    )
    .unwrap();
    for (mut prompt, output) in prompts.into_iter().zip(outputs) {
        prompt.drain(39..81);
        let plan = example_plan(&prompt).unwrap();
        assert_eq!(plan, &output[..15]);
        let mut row = output[..13].to_vec();
        let tail = plan.strip_prefix(row.as_slice()).unwrap();
        let width = plan_tail_width(&[tail; 6], 6).unwrap();
        assert_eq!(width, 3);
        row.extend_from_slice(tail);
        assert_eq!(commit_slice(&mut row, &output[13..16], width), (3, 2));
        assert_eq!(row, output[..16]);
    }
}

// Even a tentative wrapper must match all committed tokens and the
// initial proposal. One missing suffix keeps all six lanes at width six.
fn extend_six(plan: &[u64], generated: &[u64], first: [u64; 5]) -> Option<[u64; 11]> {
    let next = plan.strip_prefix(generated)?.first_chunk::<11>()?;
    next.starts_with(&first).then_some(*next)
}

// A second rejection in the same batch signals correlated edits. Once
// lanes drift apart, even simultaneous edits can look like isolated ones.
#[derive(Default)]
struct RetryGate {
    disabled: bool,
}

impl RetryGate {
    fn allow(&mut self, keep: &[usize], sync: bool) -> bool {
        // Equal advances leave no new skew. Never relax the gate for a
        // subset of rejected lanes, even if they all failed at the same key.
        if sync && uniform_advance(keep) {
            return !self.disabled;
        }
        let rejected = keep.iter().filter(|&&k| k < 12).count();
        self.disabled |= rejected > 1;
        !self.disabled && rejected == 1
    }
}

// Only count synchronous corrections with an identified continuation.
// The predicted boundary affects work scheduling, never token IDs.
#[derive(Default)]
struct EditPeriod {
    last: Option<usize>,
    gap: usize,
    next: Option<usize>,
}

impl EditPeriod {
    fn observe(&mut self, pos: usize, age: usize, keep: &[usize]) {
        if !uniform_advance(keep) {
            *self = Self::default();
            return;
        }
        let edit = pos - age;
        let gap = self
            .last
            .replace(edit)
            .map_or(0, |prev| edit.saturating_sub(prev));
        self.next = (gap >= 24 && gap == self.gap).then(|| edit + gap);
        self.gap = gap;
    }

    fn width(&self, pos: usize, remaining: usize) -> usize {
        match self.next.and_then(|next| next.checked_sub(pos)) {
            // Reserve up to seven ordinary steps plus one full retry.
            // Leave room for a one-token delay when the small kernel permits.
            Some(d @ 1..=6) if remaining >= d + 7 + 12 => (d + 1).min(6),
            _ => 12,
        }
    }
}

// A full short panel can also end with a changed bonus token.
fn retry_marker<const N: usize>(keep: [usize; N], width: usize, trimmed: bool) -> [usize; N] {
    if trimmed && keep == [width; N] {
        [12; N]
    } else {
        keep
    }
}

#[test]
fn synchronous_edit_period_needs_two_equal_gaps() {
    let mut period = EditPeriod::default();
    for pos in [103, 194] {
        period.observe(pos, 3, &[4; 6]);
    }
    assert_eq!(period.width(280, 100), 12);
    period.observe(287, 5, &[12; 6]);
    assert_eq!(period.width(366, 100), 12);
    assert_eq!(period.width(367, 25), 6);
    assert_eq!(period.width(367, 24), 12);
    assert_eq!(period.width(369, 100), 5);
    assert_eq!(period.width(372, 100), 2);
    assert_eq!(period.width(373, 100), 12);
    period.observe(375, 1, &[6; 6]);
    assert_eq!(period.width(465, 100), 12);
    period.observe(467, 1, &[6, 12, 12, 12, 12, 12]);
    assert_eq!(period.width(557, 100), 12);
    assert_eq!(retry_marker([4; 6], 4, true), [12; 6]);
    assert_eq!(retry_marker([3; 6], 4, true), [3; 6]);
    assert_eq!(retry_marker([4; 6], 4, false), [4; 6]);
}

// Consume the opportunity only after one target step. A normal multi-token
// verification or rate-control delay can skip the deadline entirely.
fn take_retry<const N: usize>(
    pending: &mut Option<(usize, [usize; N])>,
    pos: usize,
    cooling: bool,
) -> Option<[usize; N]> {
    let (due, keep) = pending.take_if(|(due, _)| *due <= pos)?;
    (due == pos && (cooling || keep == [12; N])).then_some(keep)
}

fn uniform_advance(keep: &[usize]) -> bool {
    keep.len() == 6 && (1..=12).contains(&keep[0]) && keep.iter().all(|&k| k == keep[0])
}

// Wait one target step after a correction to identify a single edit.
// All six continuations must come from their own unique prompt anchors.
// The caller never arms another retry directly from a rejected retry.
fn edit_retry<const W: usize>(
    prompts: &[Vec<u64>],
    rows: &[Vec<u64>],
    keep: &[usize],
) -> Option<Vec<[u64; W]>> {
    edit_retry_at(prompts, rows, keep, 1)
}

fn edit_retry_at<const W: usize>(
    prompts: &[Vec<u64>],
    rows: &[Vec<u64>],
    keep: &[usize],
    age: usize,
) -> Option<Vec<[u64; W]>> {
    let sync = uniform_advance(keep);
    if !(1..=7).contains(&age)
        || keep.len() != 6
        || prompts.len() != 6
        || rows.len() != 6
        || (!sync && keep.iter().filter(|&&n| n == 12).count() != 5)
    {
        return None;
    }
    (0..6)
        .map(|i| {
            let generated = rows[i].get(prompts[i].len()..)?;
            let tail = if keep[i] == 12 && !sync {
                fields::prompt_tail(&prompts[i], generated)?
            } else if age > 1 {
                // Match the two most recent confirmations within five tokens
                // of the expected offset, anchored before the correction.
                let split = generated.len().checked_sub(age + 1)?;
                let source = fields::prompt_tail(&prompts[i], &generated[..split])?;
                if *source.first()? == generated[split] {
                    return None;
                }
                let key = generated.last_chunk::<2>()?;
                let mut hits = source
                    .windows(2)
                    .enumerate()
                    .take(age + 5)
                    .skip((age - 1).saturating_sub(5))
                    .filter_map(|(j, w)| (w == key).then_some(j + 2));
                let end = hits.next()?;
                if hits.next().is_some() {
                    return None;
                }
                &source[end..]
            } else {
                let (&confirmed, before) = generated.split_last()?;
                let (&correction, prefix) = before.split_last()?;
                let source = fields::prompt_tail(&prompts[i], prefix)?;
                if *source.first()? == correction {
                    return None;
                }
                // Insert, replace, or delete one source token. Require
                // unambiguous alignment even when the source repeats.
                let mut offsets = (0..=2).filter(|&k| {
                    source.get(k) == Some(&confirmed)
                        && (k != 2 || source.get(1) == Some(&correction))
                });
                let offset = offsets.next()?;
                if offsets.next().is_some() {
                    return None;
                }
                &source[offset + 1..]
            };
            tail.first_chunk().copied()
        })
        .collect()
}

enum RetryProposal {
    Wide(Vec<[u64; 11]>),
    Short(Vec<[u64; 5]>),
    Wait,
    Stop,
}

// age counts ordinary target steps after the first corrected token. Wait
// only while another full verification fits, never after a failed proposal.
fn retry_proposal(
    prompts: &[Vec<u64>],
    rows: &[Vec<u64>],
    keep: &[usize],
    age: usize,
    remaining: usize,
    wide: bool,
    span: bool,
) -> RetryProposal {
    if wide && (age == 1 || span) && remaining >= 12 {
        if let Some(rows) = edit_retry_at::<11>(prompts, rows, keep, age) {
            return RetryProposal::Wide(rows);
        }
    }
    if age == 1 && remaining >= 6 {
        if let Some(rows) = edit_retry::<5>(prompts, rows, keep) {
            return RetryProposal::Short(rows);
        }
    }
    if span && wide && age < 7 && remaining > 12 {
        RetryProposal::Wait
    } else {
        RetryProposal::Stop
    }
}

fn extend_lane(
    plan: Option<&[u64]>,
    input: &[u64],
    generated: &[u64],
    first: [u64; 5],
    resume: bool,
    direct: bool,
) -> Option<[u64; 11]> {
    match plan {
        Some(p) => extend_verified(p, generated, first, resume),
        None if direct => fields::prompt_extension(input, generated, first),
        None => None,
    }
}

#[test]
fn six_extension_prompt() {
    let input: Vec<_> = (0..60).collect();
    let h = &input[8..20];
    let g = [20, 21, 22, 23, 24];
    let check =
        |p: &[u64], history: &[u64], proposal| extend_lane(None, p, history, proposal, true, true);
    assert_eq!(
        check(&input, h, g),
        Some(std::array::from_fn(|i| 20 + i as u64))
    );
    assert_eq!(check(&input, h, [20, 21, 22, 23, 0]), None);
    assert_eq!(check(&input[..30], h, g), None);
    assert_eq!(check(&input, &h[1..], g), None);
    assert_eq!(check(&[&input[..], h].concat(), h, g), None);
    assert_eq!(extend_lane(Some(&[]), &input, h, g, true, true), None);
    assert_eq!(extend_lane(None, &input, h, g, true, false), None);
}

#[test]
fn span_retry_needs_unique_confirmations_and_room_for_a_full_panel() {
    let inputs: Vec<Vec<u64>> = (0..6).map(|i| (100 * i..100 * i + 64).collect()).collect();
    let mut rows = inputs.clone();
    for (row, prompt) in rows.iter_mut().zip(&inputs) {
        row.extend_from_slice(&prompt[..12]);
        row.extend([9999; 5]);
        row.extend_from_slice(&prompt[17..19]);
    }
    let keep = [5; 6];
    let propose =
        |age, left, wide, span| retry_proposal(&inputs, &rows, &keep, age, left, wide, span);
    let RetryProposal::Wide(next) = propose(6, 12, true, true) else {
        panic!()
    };
    for (guess, input) in next.iter().zip(&inputs) {
        assert_eq!(guess, &input[19..30]);
    }
    assert!(matches!(propose(6, 11, true, true), RetryProposal::Stop));
    assert!(matches!(propose(6, 13, false, true), RetryProposal::Stop));
    let mut ambiguous = inputs.clone();
    ambiguous[3].copy_within(17..19, 20);
    rows[3][..64].copy_from_slice(&ambiguous[3]);
    let check = |age, left, span| retry_proposal(&ambiguous, &rows, &keep, age, left, true, span);
    assert!(matches!(check(6, 13, true), RetryProposal::Wait));
    assert!(matches!(check(6, 12, true), RetryProposal::Stop));
    assert!(matches!(check(6, 13, false), RetryProposal::Stop));
    assert!(matches!(check(7, 13, true), RetryProposal::Stop));
    assert!(edit_retry_at::<11>(&inputs, &rows, &keep, 8).is_none());
}

#[test]
fn synchronized_retry_requires_all_corrections_and_one_target_step() {
    let mut gate = RetryGate::default();
    assert!(!gate.allow(&[12; 6], false));
    assert!(gate.allow(&[12; 6], true));
    assert!(gate.allow(&[4; 6], true));
    assert!(!gate.allow(&[4, 4, 4, 4, 4, 3], true));
    assert!(!gate.allow(&[4; 6], true));
    let mut pending = Some((6, [12; 6]));
    assert_eq!(take_retry(&mut pending, 5, false), None);
    assert_eq!(take_retry(&mut pending, 6, false), Some([12; 6]));
    assert_eq!(take_retry(&mut pending, 6, false), None);
    pending = Some((6, [12; 6]));
    assert_eq!(take_retry(&mut pending, 7, false), None);
    assert!(pending.is_none());
    let inputs: Vec<Vec<u64>> = (0..6).map(|i| (100 * i..100 * i + 64).collect()).collect();
    let mut rows = inputs.clone();
    for (r, input) in rows.iter_mut().zip(&inputs) {
        r.extend_from_slice(&input[..14]);
        r[76] = 9999;
    }
    let candidates = edit_retry::<11>(&inputs, &rows, &[12; 6]).unwrap();
    for (guess, input) in candidates.iter().zip(&inputs) {
        assert_eq!(guess, &input[14..25]);
    }
    rows[4][76] = inputs[4][12];
    assert!(edit_retry::<11>(&inputs, &rows, &[12; 6]).is_none());
}

#[test]
fn six_extension_edit_replay() {
    let replay = |inputs: &[Vec<u64>], outputs: &[Vec<u64>], mode: u8| {
        let mut rows = inputs.to_vec();
        for (row, out) in rows.iter_mut().zip(outputs) {
            row.push(out[0]);
        }
        let mut stats = [0; 4]; // passes, scored positions, retries, retry hits
        let mut recovery = [CopyRecovery::Ready; 6];
        let mut cooldown = 0usize;
        let mut gate = RetryGate::default();
        let mut pending: Option<(usize, [usize; 6])> = None;
        let allow_wide = mode >= 2;
        let mut period = EditPeriod::default();
        let mut age = 1;
        loop {
            let n: [usize; 6] = std::array::from_fn(|i| rows[i].len() - inputs[i].len());
            let left: [usize; 6] = std::array::from_fn(|i| outputs[i].len() - n[i]);
            let remaining = *left.iter().min().unwrap();
            if remaining < 6 {
                stats[0] += remaining;
                for i in 0..6 {
                    stats[0] += left[i] - remaining;
                    stats[1] += left[i];
                    rows[i].extend_from_slice(&outputs[i][n[i]..]);
                    assert_eq!(&rows[i][inputs[i].len()..], outputs[i]);
                }
                return stats;
            }
            stats[0] += 1;
            let mut guesses = rows
                .iter()
                .enumerate()
                .map(|(i, row)| {
                    if cooldown == 0 {
                        draft(row)
                    } else {
                        recovery[i].candidate(row, false, || draft(row))
                    }
                })
                .collect::<Option<Vec<_>>>();
            let mut retry = false;
            let mut retry_wide = None;
            let pos = *n.iter().min().unwrap();
            let due = take_retry(&mut pending, pos, cooldown > 0);
            if guesses.is_none() {
                if let Some(k) = due {
                    match retry_proposal(inputs, &rows, &k, age, remaining, allow_wide, mode >= 4) {
                        RetryProposal::Wide(v) => {
                            guesses =
                                Some(v.iter().map(|t| *t.first_chunk::<5>().unwrap()).collect());
                            if mode >= 5 {
                                period.observe(pos, age, &k);
                            }
                            retry_wide = Some(v);
                        }
                        RetryProposal::Short(v) => guesses = Some(v),
                        RetryProposal::Wait => {
                            age += 1;
                            pending = Some((pos + 1, k));
                        }
                        RetryProposal::Stop => {}
                    }
                    retry = guesses.is_some();
                }
            }
            let Some(guesses) = guesses else {
                stats[1] += 6;
                cooldown = cooldown.saturating_sub(1);
                for i in 0..6 {
                    rows[i].push(outputs[i][n[i]]);
                }
                continue;
            };
            let wide = if retry {
                retry_wide
            } else if remaining >= 12 && cooldown == 0 {
                (0..6)
                    .map(|i| {
                        extend_lane(
                            None,
                            &inputs[i],
                            &rows[i][inputs[i].len()..],
                            guesses[i],
                            false,
                            true,
                        )
                    })
                    .collect::<Option<Vec<_>>>()
            } else {
                None
            };
            let width = if wide.is_some() {
                if retry || gate.disabled {
                    12
                } else {
                    period.width(pos, remaining)
                }
            } else {
                6
            };
            let trimmed = wide.is_some() && width < 12;
            stats[1] += 6 * width;
            stats[2] += usize::from(retry);
            cooldown = 0;
            recovery.fill(CopyRecovery::Ready);
            let mut keep = [0; 6];
            for i in 0..6 {
                if let Some(extra) = &wide {
                    rows[i].extend_from_slice(&extra[i][..width - 1]);
                } else {
                    rows[i].extend(guesses[i]);
                }
                let (k, hits) = commit_slice(&mut rows[i], &outputs[i][n[i]..n[i] + width], width);
                keep[i] = k;
                if retry {
                    stats[3] += hits;
                }
                if k < width {
                    cooldown = 9;
                    recovery[i] = CopyRecovery::Rejected(CopySource::rejected(&rows[i]));
                }
            }
            if retry && width == 12 && keep.iter().any(|&n| n < 12) {
                gate.disabled = true;
            }
            age = 1;
            // Schedule from actual advances, not the full-accept marker.
            let marker = retry_marker(keep, width, trimmed);
            pending =
                (mode != 0 && !retry && (width == 12 || trimmed) && gate.allow(&marker, mode >= 3))
                    .then_some(((0..6).map(|i| n[i] + keep[i]).min().unwrap() + 1, marker));
        }
    };
    let inputs: Vec<Vec<u64>> = (0..6)
        .map(|i| (0..956).map(|j| i * 1000 + j).collect())
        .collect();
    let clean: Vec<_> = inputs
        .iter()
        .enumerate()
        .map(|(i, p)| p[10 + i..916 + i].to_vec())
        .collect();
    let mut rows = inputs.clone();
    for (row, out) in rows.iter_mut().zip(&clean) {
        row.extend_from_slice(&out[..14]);
    }
    rows[0][968] = 9999;
    let one = [11, 12, 12, 12, 12, 12];
    assert_eq!(
        edit_retry::<5>(&inputs, &rows, &one).unwrap()[0],
        [24, 25, 26, 27, 28]
    );
    assert!(edit_retry::<5>(&inputs, &rows, &[11, 11, 12, 12, 12, 12]).is_none());
    let mut short = inputs.clone();
    short[0].truncate(29);
    let mut short_rows = rows.clone();
    short_rows[0].drain(29..956);
    assert!(edit_retry::<11>(&short, &short_rows, &one).is_none());
    assert_eq!(
        edit_retry::<5>(&short, &short_rows, &one).unwrap()[0],
        [24, 25, 26, 27, 28]
    );
    let mut ambiguous = inputs.clone();
    ambiguous[0][22] = 23;
    assert!(edit_retry::<5>(&ambiguous, &rows, &one).is_none());
    ambiguous[0][22] = 22;
    ambiguous[0].copy_within(10..22, 100);
    assert!(edit_retry::<5>(&ambiguous, &rows, &one).is_none());
    for edit in [
        "clean",
        "sub",
        "insert",
        "delete",
        "two",
        "burst",
        "all",
        "delayed",
        "sync-burst",
        "sync-insert",
        "sync-delete",
        "sync-delayed",
        "offset",
    ] {
        let mut totals = [[0usize; 4]; 5];
        for shift in 0..if edit == "clean" { 1 } else { 12 } {
            let mut saved = clean.clone();
            for j in (127 + shift..900).step_by(97) {
                let lane = j % 6;
                let row = &mut saved[lane];
                match edit {
                    "sub" => row[j] = 9999,
                    "insert" => {
                        row.insert(j, 9999);
                        row.pop();
                    }
                    "delete" => {
                        row.remove(j);
                        row.push(9999);
                    }
                    "two" => {
                        row[j] = 9999;
                        saved[(lane + 1) % 6][j] = 9998;
                    }
                    "all" | "sync-burst" | "sync-insert" | "sync-delete" | "sync-delayed"
                    | "offset" => {
                        for (i, r) in saved.iter_mut().enumerate() {
                            match edit {
                                "sync-burst" => r[j..j + 5].fill(9999),
                                "sync-insert" => {
                                    r.insert(j, 9999);
                                    r.pop();
                                }
                                "sync-delete" => {
                                    r.remove(j);
                                    r.push(9999);
                                }
                                "sync-delayed" => {
                                    r[j] = 9999;
                                    r[j + 8] = 9998;
                                }
                                "offset" => r[j + i] = 9999,
                                _ => r[j] = 9999,
                            }
                        }
                    }
                    "delayed" => {
                        row[j] = 9999;
                        row[j + 8] = 9998;
                    }
                    "burst" => row[j..j + 5].fill(9999),
                    _ => {}
                }
            }
            for (mode, total) in totals.iter_mut().enumerate() {
                let run = replay(&inputs, &saved, mode as u8);
                for (sum, sample) in total.iter_mut().zip(run) {
                    *sum += sample;
                }
            }
        }
        let [a, b, c, d, e] = totals;
        println!("six retry {edit}: {a:?} -> {b:?} -> {c:?} -> {d:?} -> {e:?}");
        match edit {
            "burst" | "sync-burst" => {
                assert!(e[0] < d[0] && e[2] > 0);
                assert_eq!(e[3], 66 * e[2]);
            }
            _ => assert_eq!(d, e),
        }
        match edit {
            "all" | "sync-insert" | "sync-delete" => {
                assert!(d[0] < c[0] && d[1] < c[1]);
                assert_eq!(d[2], 96);
                assert_eq!(d[3], 66 * d[2]);
            }
            "sync-delayed" => assert_eq!(d[2], 12),
            _ => assert_eq!(c, d),
        }
        match edit {
            "clean" | "burst" | "two" | "all" | "sync-burst" | "sync-insert" | "sync-delete"
            | "sync-delayed" | "offset" => {
                assert_eq!(a, b);
                assert_eq!(b, c);
            }
            "sub" | "insert" | "delete" => {
                assert!(b[0] < a[0]);
                assert!(b[2] > 0);
                assert_eq!(b[3], b[2] * 30);
                assert!(c[0] < b[0]);
                assert_eq!(c[1], b[1]);
                assert_eq!(c[3], c[2] * 66);
            }
            "delayed" => {
                assert_eq!(c[2], 12);
                assert!(c[0] < b[0] && c[1] < b[1]);
            }
            _ => unreachable!(),
        }
    }
    // Vary both the length of an edit and the interval before the next.
    if std::env::var_os("QROX_TEST_PERIOD").is_some() {
        for (gap, drift) in [41, 72, 91, 96, 97, 98, 101, 103, 108, 121, 157, 0]
            .map(|gap| (gap, 0))
            .into_iter()
            .chain([(91, 1), (91, 4), (96, 1), (96, 4)])
        {
            let mut sums = [[0usize; 2]; 2];
            for shift in 0..12 {
                let mut saved = clean.clone();
                let mut j = 127 + shift;
                while j < 890 {
                    for row in &mut saved {
                        for k in 0..5 {
                            row[j + k] = 10000 + (j + k) as u64;
                        }
                    }
                    j += if gap == 0 {
                        23 + (j * 73 + shift * 13) % 157
                    } else if j > 410 {
                        gap + drift
                    } else {
                        gap
                    };
                }
                for (i, total) in sums.iter_mut().enumerate() {
                    let run = replay(&inputs, &saved, 4 + i as u8);
                    for j in 0..2 {
                        total[j] += run[j];
                    }
                }
            }
            println!("period={gap} drift={drift} {:?} -> {:?}", sums[0], sums[1]);
            if gap == 96 && drift == 0 {
                assert_eq!(sums[0][0], sums[1][0]);
                assert!(sums[1][1] < sums[0][1]);
            }
        }
    }
    if std::env::var_os("QROX_TEST_SPANS").is_some() {
        for len in 2..=7 {
            for sync in [false, true] {
                let mut totals = [[0usize; 4]; 2];
                for shift in 0..12 {
                    let mut saved = clean.clone();
                    let mut j = 127 + shift;
                    while j < 890 {
                        for (lane, row) in saved.iter_mut().enumerate() {
                            if sync || lane == j % 6 {
                                for (k, t) in row[j..j + len].iter_mut().enumerate() {
                                    *t = 10_000 + (j * 7 + k) as u64;
                                }
                            }
                        }
                        j += 23 + (j * 73 + shift * 13) % 157;
                    }
                    for (mode, total) in totals.iter_mut().enumerate() {
                        for (sum, v) in
                            total
                                .iter_mut()
                                .zip(replay(&inputs, &saved, 3 + mode as u8))
                        {
                            *sum += v;
                        }
                    }
                }
                println!("span={len} sync={sync} {:?} -> {:?}", totals[0], totals[1]);
            }
        }
    }
    if std::env::var_os("QROX_TEST_INTERVALS").is_some() {
        for interval in [
            23, 36, 47, 48, 49, 61, 72, 83, 95, 96, 97, 98, 101, 113, 144, 181, 229, 317, 0,
        ] {
            let mut totals = [[0usize; 4]; 2];
            for shift in 0..12 {
                let mut saved = clean.clone();
                let mut j = 127 + shift;
                while j < 900 {
                    for r in &mut saved {
                        r[j] = 9999;
                    }
                    j += if interval > 0 {
                        interval
                    } else {
                        23 + (j * 73 + shift * 13) % 157
                    };
                }
                for (mode, total) in totals.iter_mut().enumerate() {
                    let run = replay(&inputs, &saved, 2 + mode as u8);
                    for (sum, sample) in total.iter_mut().zip(run) {
                        *sum += sample;
                    }
                }
            }
            println!("interval={interval} {:?} -> {:?}", totals[0], totals[1]);
        }
    }
}

#[test]
fn six_extension_prompt_replay() {
    for name in ["lookup-copy", "lookup-format"] {
        let read = |dir: &str| {
            tokens(
                &std::fs::read_to_string(format!("profiles/m1-qwen4/{dir}{name}.ids")).unwrap(),
                1,
            )
            .unwrap()
            .remove(0)
        };
        let prompts = vec![read(""); 6];
        let saved = vec![read("replay/"); 6];
        measure_suffix(&format!("copy12-{name}"), &prompts, &saved);
    }
    let prompts: Vec<Vec<u64>> = (0..6)
        .map(|i| (0..956).map(|j| i * 1000 + j).collect())
        .collect();
    let mut saved: Vec<_> = prompts
        .iter()
        .enumerate()
        .map(|(i, p)| p[10 + i..916 + i].to_vec())
        .collect();
    let (a, b) = measure_suffix("copy12-long", &prompts, &saved);
    assert_eq!(a[1], b[1]);
    for j in (127..906).step_by(97) {
        saved[j % 6][j] = 9999;
    }
    measure_suffix("copy12-edits", &prompts, &saved);
}

// A single edit must not permanently exclude all six lanes from wide
// verification. Require a full tile of matching history after that edit.
fn extend_verified(
    plan: &[u64],
    generated: &[u64],
    first: [u64; 5],
    resume: bool,
) -> Option<[u64; 11]> {
    if !resume || plan.starts_with(generated) {
        return extend_six(plan, generated, first);
    }
    let tail = fields::anchored_tail(plan, generated)?;
    if !plan[..plan.len() - tail.len()].ends_with(generated.last_chunk::<12>()?) {
        return None;
    }
    let next = tail.first_chunk::<11>()?;
    next.starts_with(&first).then_some(*next)
}

#[test]
fn six_extension_recovers_only_after_unique_tile() {
    let plan: Vec<_> = (0..64).collect();
    let first = [24, 25, 26, 27, 28];
    for prefix in [vec![99; 11], vec![99; 12], vec![99; 13]] {
        let mut row = prefix;
        row.extend(&plan[12..24]);
        assert_eq!(extend_verified(&plan, &row, first, false), None);
        assert_eq!(
            extend_verified(&plan, &row, first, true).unwrap(),
            plan[24..35]
        );
        assert_eq!(extend_verified(&plan[..34], &row, first, true), None);
        assert_eq!(extend_verified(&plan, &row, [0; 5], true), None);
        let n = row.len();
        row[n - 12] = 99;
        assert_eq!(extend_verified(&plan, &row, first, true), None);
    }
    assert_eq!(
        extend_verified(&[1; 64], &[&[99][..], &[1; 12]].concat(), [1; 5], true),
        None
    );
}

#[test]
fn six_extension_requires_matching_history_and_proposal() {
    let plan: Vec<_> = (0..14).collect();
    let first = [3, 4, 5, 6, 7];
    assert_eq!(
        extend_six(&plan, &plan[..3], first),
        Some(std::array::from_fn(|i| i as u64 + 3))
    );
    assert_eq!(extend_six(&plan[..13], &plan[..3], first), None);
    assert_eq!(extend_six(&plan, &[0, 3, 2], first), None);
    assert_eq!(extend_six(&plan, &plan[..3], [3, 4, 5, 6, 8]), None);
}

fn chain(
    ids: &[u64],
    first: [u64; 5],
    limit: usize,
    next: impl FnMut(&[u64]) -> Option<[u64; 5]>,
) -> Vec<u64> {
    chain_with_overlap(ids, first, limit, next, None)
}

fn chain_with_overlap(
    ids: &[u64],
    first: [u64; 5],
    limit: usize,
    mut next: impl FnMut(&[u64]) -> Option<[u64; 5]>,
    fills: Option<&mut usize>,
) -> Vec<u64> {
    let limit = limit.min(36) / 6 * 6;
    assert!(limit >= 6);
    let mut row = Vec::with_capacity(ids.len() + 35);
    row.extend_from_slice(ids);
    row.extend(first);
    while row.len() - ids.len() < limit - 1 {
        let Some(chunk) = next(&row) else {
            // Search in fives, verify in sixes (including one bonus token).
            // Retry once, ending the lookup exactly at the next tile boundary.
            if let Some(fills) = fills {
                let positions = row.len() - ids.len() + 1;
                let missing = positions.next_multiple_of(6) - positions;
                if (1..5).contains(&missing) {
                    let split = row.len() - (5 - missing);
                    if let Some(tail) = next(&row[..split]) {
                        if let Some(extra) = tail.strip_prefix(&row[split..]) {
                            row.extend_from_slice(extra);
                            *fills += 1;
                        }
                    }
                }
            }
            break;
        };
        row.extend(chunk);
    }
    let width = ((row.len() - ids.len() + 1) / 6) * 6;
    row[ids.len()..ids.len() + width - 1].to_vec()
}

// A complete first panel supplies 35 predictions. Fill another 36
// without touching the caches. If lookup runs out, keep the first panel.
fn extend72(ids: &[u64], tokens: &mut Vec<u64>, mut next: impl FnMut(&[u64]) -> Option<[u64; 5]>) {
    if tokens.len() != 35 {
        return;
    }
    let mut row = Vec::with_capacity(ids.len() + 71);
    row.extend_from_slice(ids);
    row.extend_from_slice(tokens);
    for _ in 0..7 {
        let Some(chunk) = next(&row) else {
            return;
        };
        row.extend(chunk);
    }
    // Only one more candidate fits. Retry with four overlapping tokens
    // when the copy plan ends exactly at the panel boundary.
    let last = if let Some(chunk) = next(&row) {
        chunk[0]
    } else {
        let split = row.len() - 4;
        let Some(chunk) = next(&row[..split]) else {
            return;
        };
        if chunk[..4] != row[split..] {
            return;
        }
        chunk[4]
    };
    tokens.extend_from_slice(&row[ids.len() + 35..]);
    tokens.push(last);
}

#[test]
fn short_suffix_resume_panel() {
    let plan: Vec<u64> = (0..906).collect();
    let mut w = DraftWindow::new(true, true);
    let mut row = vec![88; 956];
    row.extend_from_slice(&plan[..312]);
    row[956 + 55] = 999;
    w.record(72, 56, 956 + 56);
    let run = |w: &DraftWindow, row: &[u64], plan: &[u64]| {
        let mut guesses: Vec<_> = (312..347).collect();
        w.resume_panel(row, 956, &mut guesses, std::iter::once(plan));
        guesses
    };
    assert_eq!(run(&w, &row, &plan), (312..383).collect::<Vec<_>>());
    assert_eq!(run(&w, &row, &plan[..382]).len(), 35);
    let mut bad = plan.clone();
    for i in [276, 346] {
        bad[i] = 999;
        assert_eq!(run(&w, &row, &bad).len(), 35);
        bad[i] = plan[i];
    }
    bad.copy_within(304..312, 292);
    assert_eq!(run(&w, &row, &bad).len(), 35);
    w.last_miss = Some(956 + 57);
    assert_eq!(run(&w, &row, &plan).len(), 35);
    w.record(36, 1, 956 + 58);
    assert_eq!(run(&w, &row, &plan).len(), 35);
}

#[cfg(test)]
fn replay_panel(plan: &[u64], out: &[u64], resume: bool) -> [usize; 3] {
    let mut w = DraftWindow::new(true, true);
    let mut row = vec![out[0]];
    let mut stats = [0; 3];
    let mut cooldown = 0;
    while row.len() < out.len() {
        let n = row.len();
        let left = out.len() - n;
        stats[0] += 1;
        let candidate = |ids: &[u64]| fields::candidate(plan, ids, n < cooldown, true, false);
        let Some(first) = candidate(&row).filter(|_| left >= 6) else {
            row.push(out[n]);
            w.streak = 0;
            stats[1] += 1;
            continue;
        };
        let mut g = chain(&row, first, w.limit(n).min(left), candidate);
        if left >= 72 && !w.periodic {
            if w.last_miss.is_none() {
                extend72(&row, &mut g, candidate)
            } else if resume {
                w.resume_panel(&row, 0, &mut g, std::iter::once(plan))
            }
        }
        let width = g.len() + 1;
        stats[1] += width;
        stats[2] += usize::from(width == 72);
        row.extend(g);
        let keep = commit_slice(&mut row, &out[n..n + width], width).0;
        w.record_plan(width, keep, &row, 0, std::iter::once(plan));
        if keep < width {
            cooldown = row.len() + 9;
        }
    }
    assert_eq!(row, out);
    stats
}

#[test]
fn extend72_requires_a_complete_second_panel() {
    for n in 35..=78 {
        let plan: Vec<_> = (0..n as u64).collect();
        let mut tokens = plan[..35].to_vec();
        extend72(&[99], &mut tokens, |row| {
            plan.get(row.len() - 1..)?.first_chunk().copied()
        });
        assert_eq!(tokens, &plan[..if n >= 71 { 71 } else { 35 }]);
    }
    let mut tokens = vec![0; 35];
    extend72(&[99], &mut tokens, |row| match row.len() {
        71 => None,
        67 => Some([1; 5]),
        _ => Some([0; 5]),
    });
    assert_eq!(tokens, vec![0; 35]);
}

fn chain36(
    ids: &[u64],
    first: [u64; 5],
    next: impl FnMut(&[u64]) -> Option<[u64; 5]>,
) -> Option<[u64; 35]> {
    chain(ids, first, 36, next).try_into().ok()
}

// Emit the matching prefix and exactly one token from the model.
#[cfg(test)]
fn commit_draft<const W: usize>(row: &mut Vec<u64>, verified: [u64; W]) -> usize {
    commit_limit(row, verified, W).0
}

// The final verification may fill the budget with matches alone. In that
// case no correction/bonus token is emitted and no cache will be resumed.
fn commit_limit<const W: usize>(
    row: &mut Vec<u64>,
    verified: [u64; W],
    budget: usize,
) -> (usize, usize) {
    commit_slice(row, &verified, budget)
}

// A short pass must find a real mismatch, including at its last position.
// Otherwise retain the untouched draft and run the original full pass.
fn commit_probe(
    row: &mut Vec<u64>,
    width: usize,
    budget: usize,
    ids: &[u64],
) -> Option<(usize, usize)> {
    let start = row.len() - (width - 1);
    let mismatch = row[start..]
        .iter()
        .zip(ids)
        .take(budget)
        .position(|(a, b)| a != b)?;
    row.truncate(start + mismatch);
    row.push(ids[mismatch]);
    Some((mismatch + 1, mismatch))
}

#[test]
fn probe_cannot_commit_an_unverified_suffix() {
    for width in [6usize, 12, 18, 24, 30, 36, 72] {
        for budget in 2..=width {
            for miss in 0..width {
                let draft: Vec<_> = (0..width as u64 + 1).collect();
                let mut ids: Vec<_> = (2..width as u64 + 2).collect();
                ids[miss] = 777;
                let mut gold = draft.clone();
                let expected = commit_slice(&mut gold, &ids, budget);
                for stop in std::iter::once(2).chain((6..width).step_by(6)) {
                    let mut row = draft.clone();
                    match commit_probe(&mut row, width, budget, &ids[..stop]) {
                        Some(pair) => {
                            assert_eq!(pair, expected);
                            assert_eq!(row, gold);
                        }
                        None => {
                            assert_eq!(row, draft);
                            assert!(miss >= stop.min(budget));
                        }
                    }
                }
            }
        }
    }
}

// Skip the second full-vocabulary projection after an early rejection.
fn commit72(
    row: &mut Vec<u64>,
    mut verify: impl FnMut(usize) -> io::Result<[u64; 36]>,
) -> io::Result<(usize, usize)> {
    let first = verify(0)?;
    let start = row.len() - 71;
    if first != row[start..start + 36] {
        row.truncate(start + 35);
        return Ok(commit_limit(row, first, 36));
    }
    let mut verified = [0; 72];
    verified[..36].copy_from_slice(&first);
    verified[36..].copy_from_slice(&verify(1)?);
    Ok(commit_limit(row, verified, 72))
}

#[test]
fn commit72_checks_each_rejection_boundary() {
    for matched in 0..=71 {
        let mut row: Vec<_> = (0..73u64).collect();
        let mut calls = 0;
        let result = commit72(&mut row, |panel| {
            assert_eq!(panel, calls);
            calls += 1;
            Ok(std::array::from_fn(|i| {
                let pos = panel * 36 + i;
                if pos == matched {
                    999
                } else {
                    pos as u64 + 2
                }
            }))
        })
        .unwrap();
        assert_eq!(calls, 1 + usize::from(matched >= 36));
        assert_eq!(result, (matched + 1, matched));
        assert_eq!(
            row,
            (0..matched as u64 + 2).chain([999]).collect::<Vec<_>>()
        );
    }
}

fn commit_slice(row: &mut Vec<u64>, verified: &[u64], budget: usize) -> (usize, usize) {
    assert!((1..=verified.len()).contains(&budget));
    let start = row.len() - (verified.len() - 1);
    let matched = row[start..]
        .iter()
        .zip(&verified[..budget])
        .take_while(|(a, b)| a == b)
        .count();
    row.truncate(start + matched);
    if matched < budget {
        row.push(verified[matched]);
    }
    (row.len() - start, matched)
}

#[test]
fn final_verification_respects_budget_and_first_mismatch() {
    for n in 0..=72 {
        assert_eq!(draft_limit(n, false), n);
        let padded = draft_limit(n, true);
        assert!((n..=n + 2).contains(&padded));
        if n <= 35 && n % 6 >= 4 {
            assert_eq!(padded, n.next_multiple_of(6));
        } else {
            assert_eq!(padded, n);
        }
    }
    for_width::<2>();
    for_width::<3>();
    for_width::<4>();
    for_width::<5>();
    for_width::<6>();
    for_width::<12>();
    for_width::<18>();
    for_width::<24>();
    for_width::<30>();
    for_width::<36>();
    for_width::<72>();
    fn for_width<const W: usize>() {
        for budget in 1..=W {
            for matched in 0..W {
                let mut row = vec![99];
                row.extend(1..W as u64);
                let verified: [u64; W] = std::array::from_fn(|j| {
                    if j < matched {
                        j as u64 + 1
                    } else {
                        100 + j as u64
                    }
                });
                let n = budget.min(matched + 1);
                assert_eq!(
                    commit_limit(&mut row, verified, budget),
                    (n, matched.min(budget))
                );
                assert_eq!(row[0], 99);
                assert_eq!(&row[1..], &verified[..n]);
            }
        }
    }
}

// Keep one prompt token for ordinary scoring even if all prompts are identical.
fn shared_prefix(ids: &[Vec<u64>]) -> usize {
    let n = ids.iter().map(Vec::len).min().unwrap().saturating_sub(1);
    let len = (0..n)
        .take_while(|&i| ids[1..].iter().all(|s| s[i] == ids[0][i]))
        .count();
    if len >= 6 {
        len
    } else {
        0
    }
}

#[cfg(qrox_blood)]
fn prefix_len(a: &[u64], b: &[u64]) -> usize {
    #[link(name = "qrox_template", kind = "static")]
    unsafe extern "C" {
        fn qrox_prefix_len(a: *const u64, na: usize, b: *const u64, nb: usize) -> u64;
        fn blood_last_trap_code() -> i32;
    }
    // SAFETY: both slices stay live and read-only throughout the call.
    unsafe {
        let len = qrox_prefix_len(a.as_ptr(), a.len(), b.as_ptr(), b.len());
        assert_eq!(blood_last_trap_code(), 0, "Blood prefix trap");
        assert!(len <= a.len().min(b.len()) as u64);
        len as usize
    }
}

#[cfg(not(qrox_blood))]
fn prefix_len(a: &[u64], b: &[u64]) -> usize {
    a.iter().zip(b).take_while(|(x, y)| x == y).count()
}

#[test]
fn blood_matches_rust_prefix_boundaries() {
    let a: Vec<_> = (0..4127u64).collect();
    for end in [0, 1, 5, 6, 32, 600, 944, 956, 4126, 4127] {
        let mut b = a.clone();
        assert_eq!(prefix_len(&a, &b[..end]), end);
        if end < a.len() {
            b[end] ^= 1;
        }
        assert_eq!(prefix_len(&a, &b), end);
    }
}

struct Span {
    slot: usize,
    begin: usize,
    stop: usize,
    copies: Vec<usize>,
}

// Keep a common suffix *length* for the six-column scheduler. Each branch
// can only reuse an exact prefix and must leave its last input for scoring.
fn prefix_spans(ids: &[Vec<u64>], prefix: usize, groups: bool) -> (usize, Vec<Span>) {
    let min = ids.iter().map(Vec::len).min().unwrap();
    let mut tail = min - prefix;
    let mut common = [[0; 6]; 6];
    if groups {
        assert_eq!(ids.len(), 6);
        for (i, a) in ids.iter().enumerate() {
            for (j, b) in ids[..i].iter().enumerate() {
                let end = prefix_len(a, b).min(a.len().min(b.len()) - 1);
                common[j][i] = end;
                if end >= prefix + 6 {
                    tail = tail.min(a.len().min(b.len()) - end);
                }
            }
        }
    }
    let stops: Vec<_> = ids.iter().map(|s| s.len() - tail).collect();
    let mut cursors = vec![prefix; ids.len()];
    let mut spans = Vec::new();
    for slot in 0..ids.len() {
        while cursors[slot] < stops[slot] {
            let begin = cursors[slot];
            let mut stop = stops[slot];
            let mut copies = Vec::new();
            if groups {
                for j in slot + 1..ids.len() {
                    if cursors[j] != begin || stops[j] <= begin {
                        continue;
                    }
                    let end = stops[slot].min(stops[j]).min(common[slot][j]);
                    if end >= begin + 6 {
                        copies.push(j);
                        stop = stop.min(end);
                    }
                }
            }
            for &j in &copies {
                cursors[j] = stop;
            }
            cursors[slot] = stop;
            spans.push(Span {
                slot,
                begin,
                stop,
                copies,
            });
        }
    }
    (min - tail, spans)
}

struct PrefixPlan {
    next: usize,
    roots: Vec<usize>,
    spans: Vec<Span>,
    saved: usize,
}

fn prefix_plan(ids: &[Vec<u64>], prefix: usize, groups: Option<bool>) -> PrefixPlan {
    let (next, mut spans) = prefix_spans(ids, prefix, groups.unwrap_or(true));
    let saved = spans
        .iter()
        .map(|s| (s.stop - s.begin) * s.copies.len())
        .sum::<usize>();
    // Only trade six-way batching for substantial reuse in automatic mode.
    if groups.is_none()
        && (saved < 120 || saved * 4 < ids.iter().map(|r| r.len() - prefix).sum::<usize>())
    {
        return prefix_plan(ids, prefix, Some(false));
    }
    // Every lane is read by the joint tail. Walking backwards, discard a
    // write if another branch will overwrite that lane before its first read.
    let mut needed = [true; 6];
    for span in spans.iter_mut().rev() {
        span.copies
            .retain(|&j| std::mem::replace(&mut needed[j], false));
        needed[span.slot] = true;
    }
    let roots = (1..ids.len())
        .filter(|&i| prefix > 0 && needed[i])
        .collect();
    PrefixPlan {
        next,
        roots,
        spans,
        saved,
    }
}

#[cfg(test)]
fn grouped_fixture() -> Vec<Vec<u64>> {
    include_str!("../../../profiles/m1-qwen4/groups6.ids")
        .lines()
        .map(|line| {
            line.split_whitespace()
                .map(|s| s.parse().unwrap())
                .collect()
        })
        .collect()
}

#[test]
fn prefix_copy_once_per_destination() {
    let ids = grouped_fixture();
    let plan = prefix_plan(&ids, shared_prefix(&ids), None);
    assert_eq!(plan.saved, 144);
    assert_eq!(
        plan.roots.len() + plan.spans.iter().map(|s| s.copies.len()).sum::<usize>(),
        5
    );
    let short: Vec<_> = ids.iter().map(|r| r[..16].to_vec()).collect();
    assert_eq!(prefix_plan(&short, 8, None).saved, 0);
    assert!(prefix_plan(&short, 8, Some(true)).saved > 0);
}

#[test]
#[ignore = "allocates 360 MiB of recurrent state"]
fn profile_prefix_copies() {
    let ids = grouped_fixture();
    let prefix = shared_prefix(&ids);
    let plan = prefix_plan(&ids, prefix, None);
    let (_, old) = prefix_spans(&ids, prefix, true);
    let mut layers: Vec<[gdn::State; 6]> = (0..30)
        .map(|_| std::array::from_fn(|_| gdn::State::default()))
        .collect();
    for layer in &mut layers {
        layer[0].0.fill(1.);
    }
    for pruned in [
        false, true, true, false, false, true, true, false, false, true, true, false,
    ] {
        let (roots, spans) = if pruned {
            (&plan.roots[..], &plan.spans)
        } else {
            (&[1, 2, 3, 4, 5][..], &old)
        };
        let start = Instant::now();
        for layer in &mut layers {
            fork(layer, roots);
        }
        for span in spans {
            for &j in &span.copies {
                for layer in &mut layers {
                    layer[j] = layer[span.slot].clone();
                }
            }
        }
        std::hint::black_box(&layers);
        println!(
            "pruned={pruned} copy_ms={:.3}",
            start.elapsed().as_secs_f64() * 1000.
        );
    }
}

#[test]
fn prefix_spans_preserve_history_and_scoring_position() {
    for seed in 0..64 {
        let ids: Vec<Vec<u64>> = (0..6)
            .map(|i| {
                (0..(12 + (seed + 7 * i) % 32))
                    .map(|t| {
                        if t < seed % 9 {
                            0
                        } else if t < 18 {
                            (i % 2) + 1
                        } else if t < 30 {
                            (i % 3) + 4
                        } else {
                            i + 8
                        }
                    })
                    .collect()
            })
            .collect();
        let prefix = shared_prefix(&ids);
        for pool in [false, true] {
            for groups in [Some(false), Some(true), None] {
                let PrefixPlan {
                    next: pos,
                    roots,
                    mut spans,
                    ..
                } = prefix_plan(&ids, prefix, groups);
                let tails = if pool {
                    detach_tails(&mut spans)
                } else {
                    Vec::new()
                };
                let mut rows = vec![Vec::new(); 6];
                rows[0] = ids[0][..prefix].to_vec();
                fork(&mut rows, &roots);
                for Span {
                    slot,
                    begin,
                    stop,
                    copies,
                } in spans
                {
                    assert_eq!(rows[slot].len(), begin);
                    rows[slot].extend_from_slice(&ids[slot][begin..stop]);
                    for j in copies {
                        assert!(rows[j].is_empty());
                        rows[j] = rows[slot].clone();
                    }
                }
                assert!(tails.len() <= 30);
                for (slot, t) in tails {
                    assert_eq!(rows[slot].len(), t);
                    rows[slot].push(ids[slot][t]);
                }
                let min = ids.iter().map(Vec::len).min().unwrap();
                assert!(pos < min);
                for (a, b) in rows.iter().zip(&ids) {
                    assert_eq!(a, &b[..b.len() - (min - pos)]);
                }
            }
        }
    }
}
fn fork<T: Clone>(slots: &mut [T], roots: &[usize]) {
    let (src, rest) = slots.split_first_mut().unwrap();
    for &j in roots {
        rest[j - 1].clone_from(src);
    }
}
// Defer only terminal spans. An earlier span can still supply another
// lane's prefix, and must finish before that cache is copied.
fn detach_tails(spans: &mut [Span]) -> Vec<(usize, usize)> {
    let mut seen = [false; 6];
    let mut cuts = Vec::new();
    for (i, s) in spans.iter().enumerate().rev() {
        if !std::mem::replace(&mut seen[s.slot], true) && s.copies.is_empty() {
            let n = (s.stop - s.begin) % 6;
            if n > 0 {
                cuts.push((i, n));
            }
        }
    }
    if cuts.len() < 2 {
        return Vec::new();
    }
    let mut rows = Vec::new();
    for (i, n) in cuts.into_iter().rev() {
        let s = &mut spans[i];
        s.stop -= n;
        rows.extend((s.stop..s.stop + n).map(|t| (s.slot, t)));
    }
    rows
}

fn prepare_partial<'a, A: Attention>(
    m: &Linear<A>,
    caches: &mut [A::Cache],
    order: &[usize],
    rows: impl Iterator<Item = &'a mut Residual>,
    stages: &mut [Duration; 3],
    tap: &mut Tap<'_>,
    branches: &mut Vec<Branch>,
) {
    let mut tail: Vec<_> = rows.collect();
    debug_assert_eq!(tail.len(), order.len());
    let start = Instant::now();
    let attn: Vec<_> = tail
        .iter()
        .map(|r| {
            let [branch] = m.attn_mix.mix(std::array::from_ref(r));
            branch
        })
        .collect();
    if let Some(f) = tap {
        f(&attn);
    }
    let mut inputs = [[0.; 2048]; 6];
    for (i, a) in attn.iter().enumerate() {
        inputs[i] = a.input;
    }
    let after_mix = Instant::now();
    let out = m.attn.step_slots(caches, order, &inputs);
    for ((a, res), y) in attn.iter().zip(tail.iter_mut()).zip(&out) {
        a.combine(res, y);
    }
    let after_attn = Instant::now();
    for res in tail.iter() {
        branches.extend(m.ffn_mix.mix(std::array::from_ref(res)));
    }
    stages[0] += (after_mix - start) + after_attn.elapsed();
    stages[1] += after_attn - after_mix;
}

fn tail_layer<A: Attention, const C: usize>(
    m: &Linear<A>,
    caches: &mut [A::Cache; C],
    rows: &[(usize, usize)],
    x: &mut [Residual],
    stages: &mut [Duration; 3],
    parallel_mix: bool,
    pool_attn: bool,
    pool_partial: bool,
) {
    let mut branches = Vec::with_capacity(rows.len());
    let mut left = rows;
    let (groups, tail) = x.as_chunks_mut::<6>();
    for group in groups {
        let (slots, rest) = left.split_at(6);
        left = rest;
        // Mix is independent of position, even when a six-wide group
        // straddles a sequence boundary. Cache updates stay in row order.
        let mix = |m: &Mix, r: &[Residual; 6]| {
            if parallel_mix {
                m.mix6_parallel(r)
            } else {
                m.mix(r)
            }
        };
        let start = Instant::now();
        let attn = mix(&m.attn_mix, group);
        let after_mix = Instant::now();
        if pool_attn {
            let order: [_; 6] = std::array::from_fn(|i| slots[i].0);
            let out = m
                .attn
                .step_slots(caches, &order, &attn.each_ref().map(|a| a.input));
            for ((a, res), y) in attn.iter().zip(group.iter_mut()).zip(&out) {
                a.combine(res, y);
            }
        } else {
            for ((a, res), &(slot, _)) in attn.iter().zip(group.iter_mut()).zip(slots) {
                a.combine(res, &m.attn.step(&mut caches[slot], &a.input));
            }
        }
        let after_attn = Instant::now();
        branches.extend(mix(&m.ffn_mix, group));
        stages[0] += (after_mix - start) + after_attn.elapsed();
        stages[1] += after_attn - after_mix;
    }
    if pool_partial && tail.len() >= 3 {
        let order: Vec<_> = left.iter().map(|r| r.0).collect();
        prepare_partial(
            m,
            caches,
            &order,
            tail.iter_mut(),
            stages,
            &mut None,
            &mut branches,
        );
    } else {
        for (res, &(i, _)) in tail.iter_mut().zip(left) {
            branches.push(m.prepare_one(&mut caches[i], res, stages, &mut None));
        }
    }
    let now = Instant::now();
    #[cfg(unix)]
    let _sample = FaultSample::begin();
    let outputs = m
        .ffn
        .grouped_tail(&branches.iter().map(|b| &b.input).collect::<Vec<_>>());
    for ((b, res), out) in branches.iter().zip(x).zip(outputs.iter()) {
        b.combine(res, out);
    }
    stages[2] += now.elapsed();
}

impl Model {
    fn prompt_tails<const C: usize>(
        &self,
        pass: Pass<C>,
        rows: &[(usize, usize)],
    ) -> io::Result<()> {
        let Pass {
            r,
            table,
            seq,
            execution,
            gdn,
            qsa,
            ple_cache,
            states,
            times,
            stages,
            ..
        } = pass;
        let now = Instant::now();
        println!(
            "pool_partial={} pooled_rows={}",
            execution.pool_partial,
            rows.len()
        );
        let mut x = Vec::with_capacity(rows.len());
        let mut emb = Vec::with_capacity(rows.len());
        for &(i, t) in rows {
            x.push([self.idx.token(r, seq[i][t])?; 4]);
            emb.push(ple::gather(&self.cfg, &self.tab, table, &seq[i][..=t])?);
        }
        times[0] += now.elapsed();
        for (l, m) in self.layers.iter().enumerate() {
            if l == 1 {
                let now = Instant::now();
                for ((&(i, t), res), e) in rows.iter().zip(&mut x).zip(&emb) {
                    if let Some(cache) = ple_cache {
                        cache.project(
                            &self.ple,
                            std::slice::from_mut(&mut states[i]),
                            [res],
                            [e],
                            [ple::rows(&self.cfg, &seq[i][..=t])],
                        );
                    } else if execution.parallel_ple {
                        self.ple
                            .project_batch(std::slice::from_mut(&mut states[i]), [res], [e]);
                    } else {
                        self.ple.step(&mut states[i], res, e);
                    }
                }
                times[0] += now.elapsed();
            }
            let now = Instant::now();
            match m {
                Block::Gdn(b) => {
                    tail_layer(
                        b,
                        &mut gdn[l - l / 4],
                        rows,
                        &mut x,
                        &mut stages[0],
                        execution.parallel_mix,
                        execution.pool_attn,
                        execution.pool_partial,
                    );
                    times[1] += now.elapsed();
                }
                Block::Qsa(b) => {
                    if execution.prune && l + 1 == self.layers.len() {
                        for (&(i, _), res) in rows.iter().zip(&x) {
                            let t = Instant::now();
                            let [a] = b.attn_mix.mix(std::array::from_ref(res));
                            stages[1][0] += t.elapsed();
                            let t = Instant::now();
                            b.attn
                                .cache_only(std::slice::from_mut(&mut qsa[l / 4][i]), &[a.input]);
                            stages[1][1] += t.elapsed();
                        }
                    } else {
                        tail_layer(
                            b,
                            &mut qsa[l / 4],
                            rows,
                            &mut x,
                            &mut stages[1],
                            execution.parallel_mix,
                            execution.pool_attn,
                            execution.pool_partial,
                        );
                    }
                    times[2] += now.elapsed();
                }
            }
        }
        Ok(())
    }
}

struct Pass<'a, const C: usize> {
    draft: Option<&'a mut dflash::State>,
    r: &'a mut BufReader<File>,
    table: &'a mut BufReader<File>,
    seq: &'a [Vec<u64>],
    slot: usize,
    offsets: [usize; C],
    seq_prompt: usize,
    unscored: usize,
    execution: &'a Execution,
    gdn: &'a mut [[gdn::Cache; C]],
    qsa: &'a mut [[qsa::Cache; C]],
    ple_cache: &'a mut Option<ple::ProjectionCache>,
    states: &'a mut [ple::State; 6],
    times: &'a mut [Duration; 4],
    stages: &'a mut [[Duration; 3]; 2],
}
impl Model {
    fn tile<const N: usize, const C: usize>(
        &self,
        pass: Pass<C>,
        pos: usize,
        end: usize,
    ) -> io::Result<Vec<Position<N>>> {
        let Pass {
            mut draft,
            r,
            table,
            seq,
            slot,
            offsets,
            seq_prompt,
            unscored,
            execution,
            gdn,
            qsa,
            ple_cache,
            states,
            times,
            stages,
        } = pass;

        // Teacher-forced decode uses the same schedule and cache updates as
        // ordinary generation. The reference still spans the complete input.
        let reference_end = seq_prompt;
        let seq_prompt = execution.replay_prefill.unwrap_or(seq_prompt);
        let timer = Instant::now();
        let mut tile: Vec<Position<N>> = Vec::with_capacity(end - pos);
        // Pad the temporal tile locally. Only the live prefix may enter
        // PLE history, and the row-keyed projection cache must stay coherent.
        let trim = N == 1
            && end - pos == 6
            && (2..6).contains(&execution.verify_live)
            && execution.live_ple
            && execution.reuse
            && execution.parallel_ple
            && crate::parallel::active()
            && ple_cache.is_none()
            // Widths 2 and 3 already project just the prefix. Wider
            // projections need the full suffix-trimming schedule below.
            && execution.trim_inputs
            && (execution.verify_live <= 3 || crate::linear::TRIM_SUFFIX.get()
                || (execution.mtp == 0 && execution.trim_draft));
        let input_end = if trim {
            pos + execution.verify_live
        } else {
            end
        };
        for t in pos..input_end {
            let mut x = [[[0.; 2048]; 4]; N];
            let mut emb = [[0.; 2048]; N];
            for i in 0..N {
                let row = &seq[slot + i];
                let t = t + offsets[slot + i];
                x[i] = [self.idx.token(r, row[t])?; 4];
                emb[i] = ple::gather(&self.cfg, &self.tab, table, &row[..=t])?;
            }
            tile.push((x, emb));
        }
        if trim {
            SKIPPED_INPUTS.set(SKIPPED_INPUTS.get() + end - input_end);
            tile.resize(end - pos, *tile.last().unwrap());
        }
        times[0] += timer.elapsed();
        let schedule_for = |trim_projection: bool| {
            if execution.verify_live < 6 {
                assert!(N == 1 && tile.len() == 6);
                Schedule::Tail {
                    parallel_mix: execution.parallel_mix,
                    finished: std::array::from_fn(|i| i >= execution.verify_live),
                    projection_width: if trim_projection {
                        execution.verify_live
                    } else {
                        6
                    },
                }
            } else if execution.grouped && N == 6 && execution.finished.contains(&true) {
                Schedule::Tail {
                    parallel_mix: execution.parallel_mix,
                    finished: execution.finished,
                    projection_width: 6,
                }
            } else if execution.grouped {
                Schedule::Grouped {
                    parallel_mix: execution.parallel_mix,
                }
            } else if pos < seq_prompt {
                Schedule::Shared
            } else {
                Schedule::Independent
            }
        };
        let schedule = schedule_for(execution.live_gdn);
        // Four/five-column Q8 regressed on EPYC 9V74. On M1 Pro the
        // five-column result varied with context length and system load.
        let qsa_limit = if cfg!(target_arch = "aarch64") { 4 } else { 3 };
        let qsa_schedule = schedule_for(execution.live_qsa && execution.verify_live <= qsa_limit);
        // Share experts across six sequences of six positions or one sequence of 36.
        let columns = if execution.adaptive
            && N == 1
            && pos >= seq_prompt
            && matches!(end - pos, 12 | 18 | 24 | 30 | 72)
        {
            end - pos
        } else if N == 6 && execution.six12 && pos >= seq_prompt && end - pos == 12 {
            72
        } else if N == 6 && execution.ffn36 && pos >= seq_prompt && (2..=6).contains(&(end - pos)) {
            N * (end - pos)
        } else if pos >= seq_prompt && execution.draft36 && N == 1 && end - pos == 36 {
            36
        } else if execution.prefill480 && pos < seq_prompt {
            480
        } else if execution.prefill240 && pos < seq_prompt {
            240
        } else if execution.prefill120 && pos < seq_prompt {
            120
        } else if execution.wide {
            30
        } else {
            0
        };
        let reference = if N == 1 && (end == reference_end
            || (execution.replay_prefill.is_some() && std::env::var_os("QROX_ISOLATE_LAYERS").is_some()))
        {
            std::env::var_os("QROX_REFERENCE")
                .map(std::fs::read)
                .transpose()?
        } else {
            None
        };
        let isolate = reference.is_some() && std::env::var_os("QROX_ISOLATE_LAYERS").is_some();
        let stride = if isolate { reference_end * 32768 } else { 32768 };
        if let Some(bytes) = &reference {
            if (isolate && pos != 0 && execution.replay_prefill.is_none()) || bytes.len() != self.layers.len() * stride {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    "wrong QROX_REFERENCE size",
                ));
            }
        }
        for (l, m) in self.layers.iter().enumerate() {
            if l == 1 {
                let timer = Instant::now();
                let parallel = execution.parallel_ple && crate::parallel::active();
                let tail = if parallel && N == 1 {
                    let (groups, tail) = tile.as_chunks_mut::<6>();
                    for (j, group) in groups.iter_mut().enumerate() {
                        let emb = std::array::from_fn::<_, 6, _>(|i| group[i].1[0]);
                        if let Some(cache) = ple_cache {
                            let start = pos + offsets[slot] + 6 * j;
                            cache.project(
                                &self.ple,
                                &mut states[slot..slot + 1],
                                group.each_mut().map(|(x, _)| &mut x[0]),
                                emb.each_ref(),
                                std::array::from_fn(|i| {
                                    ple::rows(&self.cfg, &seq[slot][..=start + i])
                                }),
                            );
                            continue;
                        }
                        // Only the verified prefix enters the convolution journal.
                        // commit() must drain from this width even after a rejection.
                        if execution.live_ple
                            && execution.reuse
                            && end - pos == 6
                            && (trim || (execution.mtp > 0 && matches!(execution.verify_live, 2 | 3)))
                        {
                            states[slot].draft_width = execution.verify_live;
                            let [a, b, c, d, e, _] = group.each_mut().map(|(x, _)| &mut x[0]);
                            let state = std::slice::from_mut(&mut states[slot]);
                            macro_rules! project {
                                ($($row:ident),+) => {
                                    self.ple.project_batch(state, [$($row),+], std::array::from_fn(|i| &emb[i]))
                                }
                            }
                            match execution.verify_live {
                                2 => project!(a, b),
                                3 => project!(a, b, c),
                                4 => project!(a, b, c, d),
                                5 => project!(a, b, c, d, e),
                                _ => unreachable!(),
                            }
                            continue;
                        }
                        self.ple.project_batch(
                            &mut states[slot..slot + 1],
                            group.each_mut().map(|(x, _)| &mut x[0]),
                            emb.each_ref(),
                        );
                    }
                    tail
                } else {
                    &mut tile[..]
                };
                let start = end - tail.len();
                for (j, (x, emb)) in tail.iter_mut().enumerate() {
                    if let Some(cache) = ple_cache.as_mut().filter(|_| parallel) {
                        let keys = std::array::from_fn(|i| {
                            ple::rows(&self.cfg, &seq[slot + i][..=start + j + offsets[slot + i]])
                        });
                        cache.project(
                            &self.ple,
                            &mut states[slot..slot + N],
                            x.each_mut(),
                            emb.each_ref(),
                            keys,
                        );
                    } else if parallel {
                        self.ple.project_batch(
                            &mut states[slot..slot + N],
                            x.each_mut(),
                            emb.each_ref(),
                        );
                    } else if N == 1 {
                        self.ple.step(&mut states[slot], &mut x[0], &emb[0])
                    } else {
                        self.ple
                            .step6(states, x, emb.as_slice().try_into().unwrap())
                    }
                }
                times[0] += timer.elapsed();
            }
            let timer = Instant::now();
            match m {
                Block::Gdn(b) => {
                    let mut cursor = pos;
                    let state = draft
                        .as_deref_mut()
                        .filter(|_| matches!(l, 20 | 24 | 28 | 32 | 36));
                    let mut capture = state.map(|state| {
                        if l == 20 {
                            state.begin_pass(pos);
                        }
                        move |branches: &[Branch]| {
                            state.capture(l, branches, cursor);
                            cursor += branches.len();
                        }
                    });
                    tile_block(
                        b,
                        (&mut gdn[l - l / 4][slot..slot + N]).try_into().unwrap(),
                        &mut tile,
                        &mut stages[0],
                        schedule,
                        columns,
                        execution.prefill_tail,
                        execution.pool_partial,
                        execution.temporal6,
                        capture.as_mut().map(|f| f as &mut dyn FnMut(&[Branch])),
                    );
                    times[1] += timer.elapsed();
                }
                Block::Qsa(b) => {
                    let schedule = qsa_schedule;
                    let cache: &mut [_; N] = (&mut qsa[l / 4][slot..slot + N]).try_into().unwrap();
                    // A teacher-forced reference can contain logits for every decode row.
                    let skip = if !isolate && l + 1 == self.layers.len() {
                        unscored
                    } else {
                        0
                    };
                    if skip > 0 {
                        cache_only(b, cache, &tile[..skip], &mut stages[1], schedule);
                    }
                    tile_block(
                        b,
                        cache,
                        &mut tile[skip..],
                        &mut stages[1],
                        schedule,
                        columns,
                        execution.prefill_tail,
                        execution.pool_partial,
                        false,
                        None,
                    );
                    times[2] += timer.elapsed();
                }
            }
            if let Some(bytes) = &reference {
                let rows = &bytes[l * stride..(l + 1) * stride];
                let rows = if isolate { &rows[pos * 32768..end * 32768] } else { rows };
                let mut compared = 0;
                let mut total_err = 0.;
                let mut total_norm = 0.;
                let mut worst = (0, 0.);
                let start = if isolate { 0 } else { tile.len() - 1 };
                for (i, ((x, _), row)) in tile
                    .iter()
                    .skip(start)
                    .zip(rows.chunks_exact(32768))
                    .enumerate()
                {
                    let mut err = 0.;
                    let mut norm = 0.;
                    for (x, y) in x[0].as_flattened().iter().zip(row.chunks_exact(4)) {
                        let y = f32::from_le_bytes(y.try_into().unwrap()) as f64;
                        err += (*x as f64 - y).powi(2);
                        norm += y * y;
                    }
                    let rel = (err / norm).sqrt();
                    if start + i + 1 == tile.len() && end == reference_end {
                        eprintln!("layer={l} rel_l2={rel:.8}");
                    }
                    // llama.cpp may only emit the last prompt row at layer 39.
                    if norm > 0. {
                        compared += 1;
                        total_err += err;
                        total_norm += norm;
                        if rel > worst.1 {
                            worst = (pos + i, rel);
                        }
                    }
                }
                if isolate {
                    eprintln!(
                        "residual_rows={compared} layer={l} aggregate_rel_l2={:.8} worst_pos={} worst_rel_l2={:.8}",
                        (total_err / total_norm).sqrt(), worst.0, worst.1
                    );
                }
                // Diagnostic replay only. Feed each layer the reference inputs.
                if isolate && l + 1 < self.layers.len()
                    && (execution.replay_layers.0..execution.replay_layers.1).contains(&l)
                    && pos >= execution.replay_range.0 && end <= execution.replay_range.1
                {
                    for ((x, _), src) in tile.iter_mut().zip(rows.chunks_exact(32768)) {
                        for (v, bytes) in x[0].as_flattened_mut().iter_mut().zip(src.chunks_exact(4)) {
                            *v = f32::from_le_bytes(bytes.try_into().unwrap());
                        }
                    }
                }
            }
        }

        Ok(tile)
    }

    fn probe_width<const N: usize>(
        &self,
        x: &[qrox::q8::Block],
        stream: bool,
        draft: &[u64],
        compact: bool,
    ) -> io::Result<usize> {
        #[cfg(all(
            target_arch = "x86_64",
            target_feature = "avx512vnni",
            target_feature = "avx512vl",
            target_feature = "f16c",
            target_feature = "fma"
        ))]
        if let Some((panels, true)) = &self.head16 {
            return crate::parallel::vnni::panel_probe::<N>(panels, x, draft, compact);
        }
        crate::parallel::probe_width::<N>(&self.out.blocks, x, stream, draft, compact)
    }

    fn confirm_probe(
        &self,
        row: &mut Vec<u64>,
        width: usize,
        budget: usize,
        prefix: &[qrox::q8::Block],
        stream: bool,
    ) -> io::Result<Option<(usize, usize)>> {
        macro_rules! confirm {
            ($cols:literal) => {
                commit_probe(
                    row,
                    width,
                    budget,
                    &self.verify_head::<$cols>(prefix, stream)?,
                )
            };
        }
        Ok(match prefix.len() / 64 {
            2 => commit_probe(row, width, budget, &self.verify_two(prefix, None, 0, &[])?.0),
            6 => confirm!(6),
            12 => confirm!(12),
            18 => confirm!(18),
            24 => confirm!(24),
            30 => confirm!(30),
            36 => confirm!(36),
            _ => unreachable!(),
        })
    }

    fn verify_two(
        &self,
        x: &[qrox::q8::Block],
        draft: Option<u64>,
        pair_head: u16,
        candidates: &[usize],
    ) -> io::Result<([u64; 2], usize)> {
        if let Some(head) = &self.coarse {
            return head.greedy(&self.out.blocks, x).map(|ids| (ids, 0));
        }
        #[cfg(all(
            target_arch = "x86_64",
            target_feature = "avx512vnni",
            target_feature = "avx512vl",
            target_feature = "f16c",
            target_feature = "fma"
        ))]
        if let (true, Some(panels)) = (self.pair_lanes, &self.head_lanes) {
            return crate::parallel::vnni::lanes_two(panels, x).map(|ids| (ids, 0));
        }
        #[cfg(all(
            target_arch = "x86_64",
            target_feature = "avx512vnni",
            target_feature = "avx512vl",
            target_feature = "f16c",
            target_feature = "fma"
        ))]
        if let Some((panels, true)) = &self.head16 {
            return crate::parallel::vnni::panel_two(panels, x).map(|ids| (ids, 0));
        }
        if pair_head != 0 {
            return crate::parallel::packed_pair_head(&self.out.blocks, x, pair_head)
                .map(|ids| (ids, 0));
        }
        if let Some(id) = draft {
            return crate::parallel::reject_pair_with_candidates(&self.out.blocks, x, id, candidates);
        }
        crate::parallel::trimmed_greedy::<2>(&self.out.blocks, x).map(|ids| (ids, 0))
    }

    fn verify_head<const N: usize>(
        &self,
        x: &[qrox::q8::Block],
        stream: bool,
    ) -> io::Result<[u64; N]> {
        if let (Some(head), 6) = (&self.coarse, N) {
            let ids = head.greedy::<6>(&self.out.blocks, x)?;
            return Ok(std::array::from_fn(|i| ids[i]));
        }
        #[cfg(all(
            target_arch = "x86_64",
            target_feature = "avx512vnni",
            target_feature = "avx512vl",
            target_feature = "f16c",
            target_feature = "fma"
        ))]
        if let Some((panels, true)) = &self.head16 {
            return crate::parallel::vnni::panel_head::<N>(panels, x);
        }
        crate::parallel::verify_grouped::<N>(&self.out.blocks, x, stream)
    }

    fn tiled_greedy<const N: usize>(&self, packed: &[qrox::q8::Block]) -> io::Result<[u64; N]> {
        if let Some(head) = &self.coarse {
            return head.greedy(&self.out.blocks, packed);
        }
        #[cfg(all(
            target_arch = "x86_64",
            target_feature = "avx512vnni",
            target_feature = "avx512vl",
            target_feature = "f16c",
            target_feature = "fma"
        ))]
        if let (1, Some(panels)) = (N, &self.head_lanes) {
            return Ok([crate::parallel::vnni::head_lanes(panels, packed)?; N]);
        }
        #[cfg(all(
            target_arch = "x86_64",
            target_feature = "avx512vnni",
            target_feature = "avx512vl",
            target_feature = "f16c",
            target_feature = "fma"
        ))]
        if let Some((panels, multi)) = &self.head16 {
            if N == 1 {
                return Ok([crate::parallel::vnni::head16(panels, packed)?; N]);
            }
            if *multi {
                return crate::parallel::vnni::panel_head::<N>(panels, packed);
            }
        }
        crate::parallel::greedy(&self.out.blocks, packed)
    }

    fn greedy<const N: usize>(&self, x: &[Residual; N], tiled: bool) -> io::Result<[u64; N]> {
        let mixed = self.head.mix(x);
        if tiled {
            let packed = mixed
                .iter()
                .flat_map(|b| b.input.as_chunks::<32>().0.iter().map(crate::shared::quant))
                .collect::<Vec<_>>();
            return self.tiled_greedy(&packed);
        }
        let flat = mixed.iter().flat_map(|b| b.input).collect::<Vec<_>>();
        let logits = multiply::<N>(&self.out, &flat);
        let mut best = [f32::NEG_INFINITY; N];
        let mut next = [0; N];
        for (id, row) in logits.iter().enumerate() {
            for i in 0..N {
                if !row[i].is_finite() {
                    return Err(io::ErrorKind::InvalidData.into());
                }
                if row[i] > best[i] {
                    best[i] = row[i];
                    next[i] = id as u64;
                }
            }
        }
        Ok(next)
    }

    fn decode<const N: usize>(
        &self,
        r: &mut BufReader<File>,
        table: &mut BufReader<File>,
        ids: &[Vec<u64>],
        count: usize,
        mut execution: Execution,
    ) -> io::Result<Vec<Vec<u64>>> {
        let mut gdn: Vec<[gdn::Cache; N]> = (0..30)
            .map(|_| std::array::from_fn(|_| Default::default()))
            .collect();
        let memo = execution.gdn_memo.then(|| gdn::memo::attach(&mut gdn[0]));
        for cache in gdn.iter_mut().flatten() {
            cache.pipeline = execution.pipeline;
            cache.pipeline32 = execution.pipeline32;
            cache.pipeline6 = execution.pipeline6;
            cache.temporal = execution.temporal || (N == 6 && execution.temporal6);
            cache.stripe = execution.stripe;
            cache.set_fusion(execution.gdn_fused);
        }
        let mut qsa: Vec<[qsa::Cache; N]> = (0..10)
            .map(|_| std::array::from_fn(|_| Default::default()))
            .collect();
        let mut tail_available = execution.lookup
            && (execution.draft_tail || execution.short_tail)
            && (N == 6 || ids[0].len() + count + 2 <= 32768);
        let dense = execution.skip_index && qsa::dense_only(ids, count);
        // Never run padded positions past the dense-only cache boundary.
        if N == 1 && dense && !qsa::dense_only(ids, count.saturating_add(2)) {
            tail_available = false;
        }
        let short_copy = N == 1
            && execution.short_tail
            && tail_available
            && mtp_end_fits(ids[0].len() + count, dense, || qsa::dense_only(ids, count + 4));
        let mtp_end = N == 1
            && execution.mtp > 0
            && execution.mtp_end
            && mtp_end_fits(ids[0].len() + count, dense, || qsa::dense_only(ids, count + 4));
        let mut mtp_end_calls = 0;
        // The fastest lane may only need one of six positions. Its extra
        // predictions must fit both the context and the chosen QSA cache.
        let skew = N == 6
            && execution.skew
            && execution.reuse
            && tail_available
            && ids.iter().all(|row| row.len() + count + 5 <= 32768)
            && (!dense || qsa::dense_only(ids, count + 5));
        if N == 6 && execution.lookup {
            println!("lookup_skew={skew}");
        }
        if execution.learned {
            println!("dflash_tail={tail_available}");
        } else if execution.lookup {
            println!(
                "lookup_tail={tail_available} lookup_short={}",
                execution.short_tail
            );
        }
        println!("qsa_dense_only={dense}");
        for cache in qsa.iter_mut().flatten() {
            cache.dense = dense;
            cache.share_keys = execution.share_keys;
            cache.four_keys = execution.four_keys;
            cache.index_four = execution.index_four;
            cache.share_values = execution.share_values;
            cache.serial = !execution.qsa_parallel;
            cache.parallel_rows = execution.qsa_rows;
            cache.causal_rows = execution.causal_rows;
            cache.batch_heads = execution.batch_heads;
        }
        let mut ple_cache =
            (execution.ple_cache && execution.parallel_ple).then(ple::ProjectionCache::default);
        let mut states: [ple::State; 6] = Default::default();
        let mut seq = ids.to_vec();
        let prior = match std::env::var_os("QROX_PRIOR_IDS") {
            Some(path) if execution.lookup_first && N == 1 => {
                let mut rows = tokens(&std::fs::read_to_string(path)?, 1)?;
                println!("prior_draft_tokens={}", rows[0].len());
                rows.pop()
            }
            Some(_) => return Err(io::Error::new(io::ErrorKind::InvalidInput,
                "QROX_PRIOR_IDS requires QROX_LOOKUP=1 and one sequence")),
            None => None,
        };
        let prompt = ids.iter().map(Vec::len).min().unwrap();
        let mut offsets: [usize; N] = std::array::from_fn(|i| ids[i].len() - prompt);
        let profile_q6_decode = std::env::var("QROX_PROFILE_Q6_DECODE").as_deref() == Ok("1");
        let start = Instant::now();
        #[cfg(unix)]
        FFN_FAULTS
            .set((std::env::var("QROX_FFN_FAULTS").as_deref() == Ok("1")).then_some((0, 0, 0)));
        #[cfg(unix)]
        let initial = usage()?;
        #[cfg(unix)]
        let mut boundary = None;
        let prefix = if execution.prefix && N == 6 {
            shared_prefix(ids)
        } else {
            0
        };
        let groups = if execution.prefix && N == 6 {
            execution.branches
        } else {
            Some(false)
        };
        let PrefixPlan {
            next,
            roots,
            mut spans,
            saved,
        } = prefix_plan(ids, prefix, groups);
        // Verification can temporarily run past the last requested token.
        let pad = if skew {
            5
        } else if mtp_end || short_copy {
            4
        } else if tail_available {
            2
        } else {
            0
        };
        // Reserve only through the next fork. Frozen spans keep their
        // allocation, so reserving through decode here would waste the tail.
        let forks: Vec<_> = spans
            .iter()
            .filter(|s| !s.copies.is_empty())
            .map(|s| (s.slot, s.stop))
            .collect();
        let end_for = |i: usize, pos: usize| {
            forks
                .iter()
                .find(|&&(slot, stop)| slot == i && stop > pos)
                .map_or(ids[i].len() + count - 1 + pad, |&(_, stop)| stop)
        };
        for layer in &mut qsa {
            if prefix > 0 {
                layer[0].reserve_to(prefix);
            } else {
                for (i, c) in layer.iter_mut().enumerate() {
                    c.reserve_to(end_for(i, 0));
                }
            }
        }
        let prompt_step = if execution.prefill480 && execution.grouped {
            480
        } else if execution.prefill240 && execution.grouped {
            240
        } else if execution.prefill120 && execution.grouped {
            120
        } else {
            30
        };
        let mut elapsed = Duration::ZERO;
        // Index 1 is ordinary single-token decoding, 2..=6 are live MTP widths.
        let mut decode_stages = [(0usize, Duration::ZERO, [[Duration::ZERO; 3]; 2]); 7];
        let mut first_stages = [[Duration::ZERO; 3]; 2];
        let mut stages = [[Duration::ZERO; 3]; 2];
        let mut times = [Duration::ZERO; 4];
        // Keep a bounded tile of prompt states. Visit each layer in sequence
        // order so recurrent state and KV positions match incremental decoding.
        let mut pos = 0;
        let indices: [_; N] = std::array::from_fn(|i| {
            (execution.records || execution.columns || execution.mtp_record)
                .then(|| PromptIndex::new(&ids[i]))
        });
        let mut scanned = [0; N];
        let mut discovered = 0;
        let mut next_short = 0;
        let mut suffix_batches = 0;
        let mut first_batches = 0;
        let mut wrapper_batches = 0;
        let mut examples: [_; N] =
            std::array::from_fn(|i| execution.example.then(|| example_plan(&ids[i])).flatten());
        // Neural-first copying can reuse the example's output separators without
        // enabling lookup-first scheduling. A conflicting plan vetoes raw copying.
        let mtp_plan = ((execution.mtp_copy_min > 0 || execution.mtp_plan_panel) && !execution.example)
            .then(|| example_plan(&ids[0])).flatten();
        let mut field_scanned = [0; N];
        let mut plans: [_; N] = std::array::from_fn(|i| {
            execution
                .fields
                .then(|| fields::plan(&ids[i], &self.pieces))
                .flatten()
        });
        if execution.fields {
            println!("field_plans={}", plans.iter().flatten().count());
        }
        let mut long_attempts = 0;
        let mut wide72 = 0;
        let mut short_calls = 0usize;
        let mut short_saved = 0usize;
        let mut short_fallback = 0usize;
        let mut short_probe_time = Duration::ZERO;
        let mut short_head_time = Duration::ZERO;
        let mut probe_time = Duration::ZERO;
        let mut mtp_verify = Duration::ZERO;
        let mut mtp_logits = Duration::ZERO;
        let mut mtp_recovery = Duration::ZERO;
        let mut bypass_draft = Duration::ZERO;
        let mut bypass_decode = Duration::ZERO;
        let mut mtp_record_hits = 0;
        let mut direct_calls = 0usize;
        let mut copy_hits = [0usize; 4];
        let mut copied = 0;
        let mut copy_accepted = 0;
        let mut mtp_costs = [MtpCost::default(); 4];
        let mut mtp_by_depth = [MtpCost::default(); 5];
        let mut mtp_by_match = [[MtpCost::default(); 6]; 5];
        let mut mtp_committed = 0usize;
        let full_gate = crate::moe::FULL_SPLIT.with_borrow(Clone::clone);
        let traffic = crate::moe::LIVE_TRAFFIC.with_borrow(Clone::clone).filter(|_| {
            N == 1 && (execution.mtp > 0 || (execution.learned && execution.trim_draft))
        });
        let trace_tiles = traffic.is_some()
            && std::env::var("QROX_TRACE_ROUTE_IDS").as_deref() == Ok("1")
            && std::env::var("QROX_TRACE_SCALAR_ROUTES").as_deref() == Ok("1");
        let mut traffic_totals = [0u64; 4];
        let mut prefixes = ExpertPrefixes::default();
        let mut expert_guard = ExpertGuard::default();
        let mut mtp_replayed = 0usize;
        let mut candidates = Vec::new();
        let mut probes = (0usize, 0usize);
        let mut reject_stats = (0usize, 0usize);
        let mut head_mix_profile = (0usize, 0usize, Duration::ZERO);
        let mut trimmed_heads = [(0usize, Duration::ZERO); 5];
        let mut extended_head_time = Duration::ZERO;
        let mut extended_calls = 0usize;
        let mut extended_positions = 0usize;
        let mut probe_saved = 0;
        let mut probe_fallback = 0;
        let mut drafted = 0;
        let mut overlap_fills = 0;
        let mut plan_batches = 0;
        let mut verified_positions = 0;
        let mut prior_misses = 0usize;
        let mut prior_panels = 0usize;
        let mut prior_hits = 0usize;
        let mut attempts = 0;
        let mut accepted = 0;
        let mut rate = DraftRate {
            loss_pause: N == 1 && execution.mtp_loss_pause,
            early: execution.early_rate,
            bank_savings: execution.mtp_savings,
            ..Default::default()
        };
        let guard = execution.rate_guard && execution.lookup;
        let resync = (execution.resync || execution.span)
            && execution.reuse
            && !execution.template_only
            && !execution.learned;
        let mut recovery = [CopyRecovery::Ready; N];
        let retry_enabled = resync && execution.six12_prompt && execution.six12_retry;
        let mut retry_gate = RetryGate::default();
        let mut retry: Option<(usize, [usize; N])> = None;
        let mut retry_age = 1;
        let mut period = EditPeriod::default();
        let mut period_trims = 0;
        let mut span_batches = 0;
        let mut retry_batches = 0;
        let mut wide_retries = 0;
        let allow_wide_retry = execution.six12_retry_wide;
        let mut cooldown = 0;
        let mut mtp_credit = 0u8;
        let mut time_budget = budget::Budget::default();
        let single_us = if execution.adaptive_mtp {
            match std::env::var("QROX_MTP_SINGLE_US") {
                Ok(v) => v.parse::<u64>().map_err(|_| invalid())?,
                Err(std::env::VarError::NotPresent) => 0,
                Err(_) => return Err(invalid()),
            }
        } else { 0 };
        if single_us != 0 && (N != 1 || execution.mtp == 0 || execution.mtp_history_tail) {
            return Err(invalid());
        }
        let mut backoff = MtpBackoff::default();
        let mut depth_cost = MtpCostGuard::default();
        let mut rejection = rejection::Rejection::default();
        let mut cold = mtp::ColdDraft::default();
        let mut chain_gate = mtp::ChainGate::default();
        let mut draft_run = mtp::DraftRun::default();
        let mut bands = mtp::PairBands::new(execution.mtp_weak_history);
        let mut price = calibration::PairPrice::default();
        let mut calibration = calibration::Calibration::default();
        let mut first_window = if execution.mtp_low_window {
            mtp::FirstWindow::low(execution.mtp_confidence)
        } else {
            mtp::FirstWindow::new(execution.mtp_confidence, execution.mtp_single_window)
        };
        let track_first = execution.mtp_flex || execution.mtp_first_window || execution.mtp_weak_window
            || execution.mtp_single_window || execution.mtp_low_window;
        let mut mtp_limit = if execution.adaptive_mtp || execution.mtp_backoff {
            execution.mtp.min(1)
        } else {
            execution.mtp
        };
        let mut learned_resume = 0;
        let mut pause = LearnedPause::default();
        let mut skipped = 0;
        let mut width_policy = DraftWidth::default();
        let mut route_policy = RouteWidth::default();
        if execution.dflash_score_prefix && (N != 1 || execution.bridge || !execution.trim_draft
            || !execution.grouped || !crate::parallel::active() || execution.dflash_suffix
            || execution.dflash_conservative || execution.dflash_route_width)
        {
            return Err(invalid());
        }
        if execution.dflash_route_width && (N != 1 || execution.bridge || !execution.trim_draft
            || !execution.grouped || !crate::parallel::active() || execution.dflash_conservative
            || traffic.is_none())
        {
            return Err(invalid());
        }
        if execution.dflash_adaptive_width && (N != 1 || execution.bridge
            || !execution.trim_draft || !execution.grouped || !crate::parallel::active()
            || execution.dflash_prefix3 || execution.dflash_cap2 || execution.dflash_cap3
            || self.drafter.as_ref().is_none_or(|w| w.panel_enabled))
        {
            return Err(invalid());
        }
        let mut flash_trace = Vec::new();
        let trace = std::env::var("QROX_DRAFT_TRACE").as_deref() == Ok("1");
        let mut resume = prompt + if guard { 3 } else { 0 };
        // No learned query can run before resume. Exclude positions
        // already outside its window instead of shifting the full buffer.
        let mut draft = (execution.learned && execution.mtp == 0).then(|| {
            let mut state = dflash::State::with_history(resume, execution.draft_history);
            if trace {
                println!(
                    "dflash_initial_history={}",
                    resume.min(execution.draft_history)
                );
            }
            state.pack_fc = execution.pack_fc;
            state.live_context = execution.live_context;
            state.reuse_suffix = execution.dflash_suffix;
            state.score_prefix = execution.dflash_score_prefix;
            state.probe = execution.probe_head.then_some([0; 16]);
            state
        });
        // The MTP layer reads the final residual of every position, so the
        // last trunk layer cannot skip unscored prompt positions.
        let shadow = std::env::var("QROX_MTP_SHADOW").as_deref() == Ok("1");
        if shadow && (N != 1 || self.mtp.is_none() || execution.mtp == 0 || count < 2
            || !matches!(self.mtp_coarse, Some(crate::coarse::Proposal::Two(_)))) {
            return Err(invalid());
        }
        let mut shadow_rows = shadow.then(Vec::new);
        let new_cache = || {
            let mut cache = qsa::Cache::default();
            cache.dense = dense;
            cache.share_keys = execution.share_keys;
            cache.four_keys = execution.four_keys;
            cache.index_four = execution.index_four;
            cache.share_values = execution.share_values;
            cache.serial = !execution.qsa_parallel;
            cache.reserve_to(prompt + count);
            cache
        };
        let mut mtp = self.mtp.as_ref().filter(|_| execution.mtp > 0).map(|w| {
            (mtp::State::new(new_cache(), execution.mtp_tail_pause && execution.mtp_confidence.tail_enabled()), w)
        });
        if execution.mtp_joint_ffn {
            let (state, w) = mtp.as_mut().ok_or_else(invalid)?;
            if w.shared_packed() { return Err(invalid()); }
            state.enable_joint_ffn();
            println!("mtp_joint_ffn=true");
        }
        if execution.mtp_bias {
            let (state, _) = mtp.as_mut().ok_or_else(invalid)?;
            state.enable_bias();
        }
        // Keep at most 256 residuals (+ one final tile). The first neural
        // proposal replays the original cache batches before reading any KV.
        let defer_plan = execution.mtp_defer_plan && !shadow && prompt.saturating_add(count) <= 256
            && examples[0].as_ref().or(mtp_plan.as_ref()).is_some_and(|plan| plan.len() >= count);
        let mut window = DraftWindow::new(N == 1 && execution.draft36, execution.retry);
        let mut replayed = 0;
        let mut drained = 0;
        let mut grouped_tail = 0;
        let mut caught = 0;
        let mut recovered = 0;
        let mut recovery_time = Duration::ZERO;
        let mut saved_gdn = Vec::new();
        let mut checkpoint_time = Duration::ZERO;
        while pos < prompt + count - 1 {
            // Advance longer rows and fork any shared branches first.
            // The remaining suffixes have equal lengths, but
            // all token lookups and attention positions stay local to each row.
            if pos == prefix && !spans.is_empty() {
                let now = Instant::now();
                let tails = if execution.pool_tails && crate::parallel::active() {
                    detach_tails(&mut spans)
                } else {
                    Vec::new()
                };
                for Span {
                    slot,
                    begin,
                    stop,
                    copies,
                } in std::mem::take(&mut spans)
                {
                    for begin in (begin..stop).step_by(prompt_step) {
                        let end = (begin + prompt_step).min(stop);
                        self.tile::<1, N>(
                            Pass {
                                draft: draft.as_mut(),
                                r,
                                table,
                                seq: &seq,
                                slot,
                                offsets: [0; N],
                                seq_prompt: stop,
                                unscored: if execution.prune { end - begin } else { 0 },
                                execution: &execution,
                                gdn: &mut gdn,
                                qsa: &mut qsa,
                                ple_cache: &mut ple_cache,
                                states: &mut states,
                                times: &mut times,
                                stages: &mut stages,
                            },
                            begin,
                            end,
                        )?;
                    }
                    if !copies.is_empty() {
                        for layer in &mut qsa {
                            layer[slot].freeze_prefix();
                            for &j in &copies {
                                layer[j] = layer[slot].clone();
                                layer[j].reserve_to(end_for(j, stop));
                            }
                            layer[slot].reserve_to(end_for(slot, stop));
                        }
                    }
                    for j in copies {
                        for layer in &mut gdn {
                            layer[j] = layer[slot].clone();
                        }
                        states[j] = states[slot].clone();
                    }
                }
                if !tails.is_empty() {
                    let started = Instant::now();
                    self.prompt_tails(
                        Pass {
                            draft: None,
                            r,
                            table,
                            seq: &seq,
                            slot: 0,
                            offsets: [0; N],
                            seq_prompt: prompt,
                            unscored: tails.len(),
                            execution: &execution,
                            gdn: &mut gdn,
                            qsa: &mut qsa,
                            ple_cache: &mut ple_cache,
                            states: &mut states,
                            times: &mut times,
                            stages: &mut stages,
                        },
                        &tails,
                    )?;
                    println!(
                        "pooled_positions={} pooled_ms={:.2}",
                        tails.len(),
                        started.elapsed().as_secs_f64() * 1000.
                    );
                }
                pos = next;
                if saved > 0 {
                    println!("group_saved_tokens={saved} joint_tail={}", prompt - pos);
                }
                println!(
                    "prompt_lengths={:?} extra_tokens={} extra_ms={:.2}",
                    ids.iter().map(Vec::len).collect::<Vec<_>>(),
                    offsets.iter().sum::<usize>(),
                    now.elapsed().as_secs_f64() * 1000.
                );
            }
            // After verification each cache can have a different number of
            // committed tokens. Keep using full batches until one row ends.
            let mut clock = (guard && pos >= prompt).then(Instant::now);
            let mut proposal_time = None;
            // Discard a pending retry if rate control defers verification.
            let due_retry = take_retry(&mut retry, pos, pos < cooldown);
            let mut retry_extended = false;
            let mut trimmed = false;
            let mut suffix_batch = false;
            let mut learned_batch = false;
            let prior_panel = std::cell::Cell::new(false);
            let mut mtp_depth = mtp_limit;
            let mut bypass_start = None;
            let mut first_score = None;
            let mut history_extended = false;
            let mut scored_depth = 1;
            let mut copied_tail = None;
            let mut mtp_cost_index = None;
            let mut match_cost = None;
            let mut proposal_elapsed = Duration::ZERO;
            let mut budget_start = None;
            let mut margins = [0.; 5];
            let mut suffix_limit = 6;
            let mut short_draft = execution.dflash_prefix3;
            let mut flash_ids = None;
            let mut budget = 6;
            let mut budgets = [6; N];
            let mut width = 6;
            let mut snapshot = None;
            let mut partial = false;
            if execution.lookup && pos >= prompt {
                let left: [usize; N] =
                    std::array::from_fn(|i| (ids[i].len() + count).saturating_sub(seq[i].len()));
                let remaining = *left.iter().min().unwrap();
                let mut limit = copy_limit_for_tail(remaining, tail_available, short_copy);
                if N == 6 && (1..6).contains(&remaining) && tail_available {
                    budgets = tail_budgets(left, skew);
                    if *budgets.iter().max().unwrap() >= if execution.short_tail { 2 } else { 4 } {
                        limit = 6;
                    }
                }
                // Re-check after each rejection. Every later window ends
                // within the four reserved positions, even at remaining=2.
                let end_pass = mtp_end && (2..6).contains(&remaining);
                if end_pass {
                    limit = 6;
                }
                if pos >= resume && limit >= 6 {
                    if execution.online_example {
                        for i in 0..N {
                            if examples[i].is_none() {
                                examples[i] = online_plan(&seq[i], ids[i].len(), &mut scanned[i]);
                                discovered += usize::from(examples[i].is_some());
                                if execution.fields
                                    && !self.pieces.is_empty()
                                    && examples[i].is_none()
                                    && plans[i].is_none()
                                {
                                    plans[i] = fields::online(
                                        &seq[i],
                                        ids[i].len(),
                                        &mut field_scanned[i],
                                        &self.pieces,
                                    );
                                    discovered += usize::from(plans[i].is_some());
                                }
                            }
                        }
                    }
                    let tentative = if execution.predict_wrapper && pos >= cooldown {
                        common_wrapper::<N>(std::array::from_fn(|i| {
                            if examples[i].is_none() && plans[i].is_none() {
                                wrapper_plan(&seq[i], ids[i].len())
                            } else {
                                None
                            }
                        }))
                    } else {
                        None
                    };
                    let candidate = |row: &[u64], i: usize| {
                        let input = &ids[i];
                        let waiting = pos < cooldown;
                        let generated = &row[input.len()..];
                        if !waiting {
                            if let Some(next) = prior.as_ref().and_then(|p| {
                                if prior_misses >= 2 {
                                    prior_draft::<8>(p, generated)
                                } else {
                                    prior_draft::<4>(p, generated)
                                }
                            }) {
                                if row.len() == pos + 1 {
                                    prior_panel.set(true);
                                }
                                return Some(next);
                            }
                        }
                        for p in [
                            examples[i].as_ref(),
                            plans[i].as_ref(),
                            tentative.as_ref().map(|p| &p[i]),
                        ]
                        .into_iter()
                        .flatten()
                        {
                            if let Some(next) = window.after_field(p, generated, input.len()) {
                                return Some(next);
                            }
                            if let Some(next) = fields::candidate(
                                p,
                                generated,
                                waiting,
                                execution.reuse,
                                execution.span && resync,
                            ) {
                                return Some(next);
                            }
                        }
                        let state = match (waiting, resync) {
                            (true, true) => recovery[i],
                            (true, false) => return None,
                            _ => CopyRecovery::Ready,
                        };
                        state.candidate(row, execution.span, || {
                            let index = &indices[i];
                            propose(
                                row,
                                input.len(),
                                execution.records,
                                execution.columns,
                                execution.template,
                                execution.template_only,
                                index.as_ref(),
                            )
                        })
                    };
                    let mut predictions = None;
                    let mut first_batch = false;
                    let panel = if execution.mtp_plan_panel && pos >= cooldown {
                        examples[0].as_deref().or(mtp_plan.as_deref()).and_then(|plan| {
                            plan_panel(plan, &seq[0][prompt..=pos], remaining,
                                window.limit(seq[0].len()), mtp_end)
                        }).map(<[u64]>::to_vec)
                    } else {
                        None
                    };
                    if let Some(tokens) = &panel {
                        predictions = Some(vec![tokens[..5].try_into().unwrap()]);
                        plan_batches += 1;
                    } else if !end_pass && (!execution.learned || execution.lookup_first) {
                        let can_start = execution.first_copy
                            && pos >= cooldown
                            && seq
                                .iter()
                                .zip(ids.iter())
                                .all(|(r, p)| r.len() <= p.len() + 4);
                        predictions = seq
                            .iter()
                            .enumerate()
                            .map(|(i, row)| {
                                candidate(row, i)
                                    .or_else(|| {
                                        if !can_start || examples[i].is_some() || plans[i].is_some()
                                        {
                                            return None;
                                        }
                                        let guess = initial_copy(row, ids[i].len())?;
                                        first_batch = true;
                                        Some(guess)
                                    })
                                    .or_else(|| {
                                        if !execution.short_suffix || pos < cooldown.max(next_short)
                                        {
                                            return None;
                                        }
                                        let guess = short_suffix(row)?;
                                        suffix_batch = true;
                                        Some(guess)
                                    })
                            })
                            .collect::<Option<Vec<_>>>();
                        suffix_batch &= predictions.is_some();
                        suffix_batches += usize::from(suffix_batch);
                        first_batch &= predictions.is_some();
                        first_batches += usize::from(first_batch);
                    }
                    // A fully accepted panel can still have a divergent bonus token.
                    // Check it lazily, only if ordinary lookup failed after one step.
                    if predictions.is_none() && remaining >= 6 {
                        if let Some(k) = due_retry {
                            // A retry can only be armed by a width-12 verification.
                            match retry_proposal(
                                ids,
                                &seq,
                                &k,
                                retry_age,
                                remaining,
                                allow_wide_retry,
                                execution.six12_retry_span,
                            ) {
                                RetryProposal::Wide(rows) => {
                                    if execution.six12_retry_period && execution.six12_retry_sync {
                                        period.observe(pos, retry_age, &k);
                                    }
                                    span_batches += usize::from(retry_age > 1);
                                    for (row, tokens) in seq.iter_mut().zip(rows) {
                                        row.extend(tokens);
                                    }
                                    budgets.fill(12);
                                    retry_extended = true;
                                    drafted += N * 11;
                                    long_attempts += N;
                                    wide_retries += 1;
                                }
                                RetryProposal::Short(rows) => predictions = Some(rows),
                                RetryProposal::Wait => {
                                    retry_age += 1;
                                    retry = Some((pos + 1, k));
                                }
                                RetryProposal::Stop => {}
                            }
                        }
                        retry_batches += usize::from(retry_extended || predictions.is_some());
                    }
                    let ready = !retry_extended && predictions.is_none();
                    if ready && execution.mtp_cold_copy && pos < learned_resume {
                        copied_tail = cold_panel(&seq[0][..=pos], remaining);
                    }
                    if ready && (pos >= learned_resume || copied_tail.is_some()) {
                        let proposal_start = trace.then(Instant::now);
                        let proposal = if let Some((state, weights)) = mtp.as_mut() {
                            let begin = Instant::now();
                            if single_us != 0 {
                                budget_start = Some(begin);
                            }
                            candidates.clear();
                            let plan = examples[0].as_deref().or(mtp_plan.as_deref());
                            // A complete example prefix can supply the whole speculative
                            // panel. record() retains residuals for advance() on fallback.
                            if execution.mtp_plan_first {
                                copied_tail = plan.and_then(|plan| direct_panel(
                                    plan, &seq[0][prompt..=pos], remaining, execution.mtp_copy_min,
                                ));
                            }
                            let draft = if let Some((ids, _)) = copied_tail {
                                direct_calls += 1;
                                Some((ids, 0))
                            } else {
                                let base = if execution.mtp_draft_run {
                                    draft_run.choose(pos, execution.mtp_confidence)
                                } else {
                                    execution.mtp_confidence
                                };
                                let policy = if execution.mtp_pair_price {
                                    base.price_single(price.floor())
                                } else if execution.mtp_calibrate {
                                    base.calibrated(&calibration)
                                } else if execution.mtp_flex {
                                    first_window.flex(base, &mtp_by_depth[0])
                                } else {
                                    first_window.choose(base, &mtp_by_depth[0], execution.mtp_weak_window)
                                };
                                let cap = mtp_limit.min(remaining - 1);
                                let (depth, policy) = if execution.mtp_run_cap {
                                    draft_run.plan(pos, cap, policy, execution.mtp_run_probe)
                                } else if execution.mtp_chain_probe {
                                    chain_gate.probe(pos, cap, policy)
                                } else if execution.mtp_chain_gate {
                                    chain_gate.plan(pos, cap, policy)
                                } else {
                                    (cap, policy)
                                };
                                state.propose(
                                    weights,
                                    self,
                                    r,
                                    &seq[0],
                                    pos,
                                    depth,
                                    policy
                                        .raise_first(if execution.mtp_novel_floor
                                            && matches!(self.mtp_coarse.as_ref(),
                                                Some(crate::coarse::Proposal::Two(head))
                                                    if head.new_tiles(&seq[0][..=pos], prompt, 8, 1))
                                        { 0.5 } else { 0. })
                                        .raise_first(if execution.mtp_pair_bands {
                                            bands.floor(execution.mtp_confidence)
                                        } else { 0. })
                                        .raise_first(rejection.take_floor(execution.mtp_reject_pct)),
                                    None,
                                    (trace || track_first || execution.mtp_pair_price || execution.mtp_calibrate || execution.mtp_probe_guard || execution.mtp_chain_fast || execution.mtp_pair_bands || traffic.is_some()).then_some(&mut first_score),
                                    execution.probe_head.then_some(&mut candidates),
                                    execution.mtp_copy_wide,
                                    |seed| {
                                        // Repeated field labels can precede different values.
                                        // Require an input example unless testing raw history.
                                        if execution.mtp_copy_wide && plan.is_none() && !execution.mtp_copy_history {
                                            return false;
                                        }
                                        copied_tail = copy_proposal(
                                            plan,
                                            &seq[0][..=pos],
                                            prompt,
                                            seed,
                                            execution.mtp_copy_min,
                                            copy_window(execution.mtp_copy_wide, mtp_limit, remaining),
                                            execution.mtp_short_key,
                                        );
                                        copied_tail.is_some()
                                    },
                                )?
                            };
                            let proposal = draft.map(|(mut ids, used)| {
                                mtp_end_calls += usize::from(end_pass);
                                mtp_depth = used;
                                if let Some((guess, n)) = copied_tail {
                                    scored_depth = used;
                                    if used > 0 {
                                        copy_hits[used - 1] += 1;
                                    }
                                    copied += n - used;
                                    ids = guess;
                                    mtp_depth = n;
                                    history_extended = true;
                                } else if execution.mtp_history_tail && execution.mtp == 1 && used == 1 {
                                    let row = &seq[0][..=pos];
                                    let record = if execution.mtp_record && remaining >= 6 {
                                        record_match(row, prompt, indices[0].as_ref(), Some(ids[0]))
                                    } else {
                                        None
                                    };
                                    if let Some(guess) = record {
                                        ids = guess;
                                        mtp_depth = 5;
                                        mtp_record_hits += 1;
                                    } else {
                                        mtp_depth = mtp_history_tail(
                                            row,
                                            &mut ids,
                                            5.min(remaining - 1),
                                            execution.mtp_short_key,
                                        );
                                    }
                                    history_extended = mtp_depth > 1;
                                }
                                (ids, mtp::UNSCORED)
                            });
                            proposal_elapsed = begin.elapsed();
                            if proposal.is_none() {
                                bypass_draft += proposal_elapsed;
                                bypass_start = Some(Instant::now());
                            }
                            proposal
                        } else if let (Some(state), Some(weights)) =
                            (draft.as_mut(), self.drafter.as_ref())
                        {
                            short_draft |= execution.dflash_adaptive_width && width_policy.short();
                            let short = short_draft;
                            if short && (N != 1 || execution.bridge || !execution.trim_draft
                                || !execution.grouped || !crate::parallel::active()
                                || !(execution.dflash_cap2 || execution.dflash_cap3 || execution.dflash_adaptive_width))
                            {
                                return Err(invalid());
                            }
                            if execution.dflash_suffix && (N != 1 || execution.bridge || !execution.trim_draft
                                || !execution.grouped || !crate::parallel::active() || short || width != 6)
                            {
                                return Err(invalid());
                            }
                            let proposal = state.propose(weights, self, r, &seq[0], pos, short)?;
                            suffix_limit = state.live_limit;
                            if trace && state.score_prefix {
                                println!("dflash_score_limit={suffix_limit}");
                            }
                            if let Some(probe) = &state.probe {
                                candidates.clear();
                                candidates.extend_from_slice(probe);
                            }
                            Some(proposal)
                        } else {
                            None
                        };
                        if let Some((ids, scores)) = proposal {
                            proposal_time = proposal_start.map(|start| (start, start.elapsed()));
                            margins = scores;
                            // A weak first prediction can make every later row unreachable.
                            // Retry on the next token unless the longer pause policy fired.
                            let pause_prefix = execution.margin_guard && weak_prefix(margins);
                            if pause_prefix || (execution.skip_weak_first && weak_first(margins[0])) {
                                // Keep deterministic lookup available during the pause.
                                learned_resume = pos
                                    + if !pause_prefix {
                                        1
                                    } else if execution.adaptive_pause {
                                        pause.observe(None)
                                    } else if guard && execution.early_rate {
                                        24
                                    } else {
                                        12
                                    };
                                skipped += 1;
                                if trace {
                                    println!(
                                        "draft_skip margins={margins:.2?} proposal_ms={:.3}",
                                        proposal_time.unwrap().1.as_secs_f64() * 1000.
                                    );
                                }
                                // Do not charge the failed proposal to plain decode.
                                clock = clock.map(|_| Instant::now());
                            } else {
                                learned_batch = true;
                                if trace && N == 1 && execution.mtp == 0 {
                                    flash_ids = Some(ids);
                                }
                                predictions = Some(vec![ids]);
                            }
                        }
                    }
                    if !retry_extended
                        && predictions.is_none()
                        && execution.plan_tail
                        && pos >= cooldown
                    {
                        let tails = (0..N)
                            .map(|i| {
                                let plan = examples[i].as_ref().or(plans[i].as_ref())?;
                                plan.strip_prefix(&seq[i][ids[i].len()..])
                            })
                            .collect::<Option<Vec<_>>>();
                        if let Some(tails) = tails {
                            if let Some(n) = plan_tail_width(&tails, remaining) {
                                budgets.fill(n);
                                for (row, rest) in seq.iter_mut().zip(tails) {
                                    row.extend_from_slice(&rest[..n - 1]);
                                }
                                partial = true;
                                plan_batches += 1;
                                drafted += N * (n - 1);
                            }
                        }
                    }
                    let verify_batch = partial || retry_extended || predictions.is_some();
                    if let Some(guesses) = predictions {
                        drafted += if learned_batch && execution.mtp > 0 {
                            mtp_depth
                        } else if learned_batch && short_draft {
                            2
                        } else {
                            N * 5
                        };
                        if !learned_batch && tentative.is_some() {
                            wrapper_batches += 1;
                        }
                        // A missing five-position candidate can still become
                        // available one step later, when four positions remain.
                        if remaining < 6 {
                            budget = remaining;
                            tail_available = false;
                        }
                        // Only deterministic lookups can extend a draft. DFlash
                        // predicts five tokens from committed context, never guesses.
                        let repeated =
                            if N == 1 && execution.adaptive && !learned_batch && window.periodic {
                                let prompt = ids[0].len();
                                [examples[0].as_ref(), plans[0].as_ref()]
                                    .into_iter()
                                    .flatten()
                                    .find_map(|p| {
                                        window.repeat_field(
                                            p,
                                            &seq[0][prompt..],
                                            prompt,
                                            guesses[0],
                                            limit,
                                        )
                                    })
                            } else {
                                None
                            };
                        let limit = limit.min(window.limit(seq[0].len()));
                        // A high-confidence copied value does not establish that
                        // the following input delimiter is also output syntax.
                        let awaiting_example = execution.online_example
                            && examples[0].is_none()
                            && plans[0].is_none()
                            && scanned[0] < 128
                            && !execution.records
                            && !execution.columns
                            && !execution.template;
                        let long = if panel.is_some() {
                            panel
                        } else if first_batch || suffix_batch {
                            None
                        } else if repeated.is_some() {
                            repeated
                        } else if learned_batch
                            && (awaiting_example || !execution.bridge || weak_prefix(margins))
                        {
                            None
                        } else if execution.adaptive && limit >= 12 {
                            let mut tokens = chain_with_overlap(
                                &seq[0],
                                guesses[0],
                                limit,
                                |row| candidate(row, 0),
                                execution.draft_overlap.then_some(&mut overlap_fills),
                            );
                            if execution.draft72 && remaining >= 72 && !window.periodic {
                                if window.last_miss.is_none() {
                                    extend72(&seq[0], &mut tokens, |row| candidate(row, 0));
                                } else if execution.resume72 {
                                    window.resume_panel(
                                        &seq[0],
                                        ids[0].len(),
                                        &mut tokens,
                                        [examples[0].as_deref(), plans[0].as_deref()]
                                            .into_iter()
                                            .flatten(),
                                    );
                                }
                            }
                            (tokens.len() > 5).then_some(tokens)
                        } else if limit >= 36 {
                            chain36(&seq[0], guesses[0], |row| candidate(row, 0)).map(Vec::from)
                        } else {
                            None
                        };
                        let extended = if !suffix_batch
                            && execution.six12
                            && N == 6
                            && remaining >= 12
                            && pos >= cooldown
                            && !learned_batch
                            && execution.grouped
                            && execution.tiled_head
                            && execution.verify36 != Verification::Separate
                        {
                            (0..N)
                                .map(|i| {
                                    let plan = examples[i]
                                        .as_ref()
                                        .or(plans[i].as_ref())
                                        .or_else(|| tentative.as_ref().map(|p| &p[i]));
                                    extend_lane(
                                        plan.map(Vec::as_slice),
                                        &ids[i],
                                        &seq[i][ids[i].len()..],
                                        guesses[i],
                                        execution.six12_resume && tentative.is_none(),
                                        execution.six12_prompt,
                                    )
                                })
                                .collect::<Option<Vec<_>>>()
                        } else {
                            None
                        };
                        if let Some(rows) = extended {
                            let w = if execution.six12_retry_period
                                && !retry_gate.disabled
                                && tentative.is_none()
                                && examples.iter().chain(&plans).all(Option::is_none)
                            {
                                period.width(pos, remaining)
                            } else {
                                12
                            };
                            trimmed = w < 12;
                            partial = w < 6;
                            period_trims += usize::from(trimmed);
                            budgets.fill(w);
                            drafted = drafted - N * 5 + N * (w - 1);
                            long_attempts += if trimmed { 0 } else { N };
                            for (row, tokens) in seq.iter_mut().zip(rows) {
                                row.extend_from_slice(&tokens[..w - 1]);
                            }
                        } else if let Some(tokens) = long {
                            width = tokens.len() + 1;
                            budget = remaining.min(width);
                            if budget < width {
                                tail_available = false;
                            }
                            drafted += width - 6;
                            long_attempts += 1;
                            seq[0].extend(tokens);
                        } else {
                            for (row, guess) in seq.iter_mut().zip(guesses) {
                                row.extend(guess);
                            }
                        }
                    }
                    if verify_batch {
                        // A common width keeps six-column kernels intact. Only
                        // each lane's own budget can enter the output.
                        if N == 6 {
                            width = *budgets.iter().max().unwrap();
                        }
                        let reuse = execution.reuse;
                        let now = Instant::now();
                        let pending = qsa
                            .iter()
                            .map(|c| c.each_ref().map(|row| row.checkpoint()))
                            .collect::<Vec<_>>();
                        gdn::checkpoint_at(
                            &mut gdn,
                            &mut saved_gdn,
                            reuse && execution.direct,
                            execution.after_first,
                        );
                        snapshot = Some((states.clone(), pending));
                        if reuse {
                            for state in &mut states {
                                state.draft_width = if width == 6 { 0 } else { width };
                            }
                            for c in gdn.iter_mut().flatten() {
                                c.lazy_width = if execution.lazy_recovery && N == 6 {
                                    width
                                } else {
                                    0
                                };
                                c.recording = true;
                            }
                            for c in qsa.iter_mut().flatten().filter(|c| !c.dense) {
                                c.draft_keys = Some(Vec::with_capacity(width));
                            }
                        }
                        checkpoint_time += now.elapsed();
                        verified_positions += N * width;
                        attempts += N;
                    }
                }
                // Use the same single-lane path as the final drain. Advance
                // only the unique laggard and retry the full batch immediately.
                let catch = if execution.catchup && execution.reuse && snapshot.is_none() {
                    catchup_slot(left, tail_available, resume.saturating_sub(pos))
                } else {
                    None
                };
                if remaining == 0
                    && group_tail(
                        left.map(|n| n == 0),
                        skew,
                        grouped_tail,
                        execution.group_four,
                    )
                {
                    // Fall through to the normal six-row decode. Keep padding
                    // in the history until the last grouped step.
                    if execution.group_four {
                        execution.finished = std::array::from_fn(|i| left[i] == 0);
                    }
                    grouped_tail += 1;
                } else if remaining == 0 || catch.is_some() {
                    for slot in 0..N {
                        let steps = if remaining == 0 {
                            left[slot]
                        } else {
                            usize::from(catch == Some(slot))
                        };
                        for _ in 0..steps {
                            let begin = seq[slot].len() - 1;
                            let tail = self.tile::<1, N>(
                                Pass {
                                    draft: draft.as_mut(),
                                    r,
                                    table,
                                    seq: &seq,
                                    slot,
                                    offsets: [0; N],
                                    seq_prompt: prompt,
                                    unscored: 0,
                                    execution: &execution,
                                    gdn: &mut gdn,
                                    qsa: &mut qsa,
                                    ple_cache: &mut ple_cache,
                                    states: &mut states,
                                    times: &mut times,
                                    stages: &mut stages,
                                },
                                begin,
                                begin + 1,
                            )?;
                            let now = Instant::now();
                            seq[slot].push(self.greedy(&tail[0].0, execution.tiled_head)?[0]);
                            times[3] += now.elapsed();
                            drained += usize::from(remaining == 0);
                        }
                    }
                    if remaining == 0 {
                        break;
                    }
                    // A single lane advanced, so the six confirmations are incomplete.
                    retry = None;
                    caught += 1;
                    pos += 1;
                    offsets = std::array::from_fn(|i| seq[i].len() - 1 - pos);
                    continue;
                }
            }
            if learned_batch || snapshot.is_none() {
                window.streak = 0;
            }
            let end = if snapshot.is_some() {
                pos + width
            } else if pos < prefix {
                (pos + prompt_step).min(prefix)
            } else if let Some(n) = execution.replay_prefill {
                if pos < n { (pos + prompt_step).min(n) } else { pos + 1 }
            } else if pos < prompt {
                (pos + if prompt_step >= 120 {
                    prompt_step / N
                } else if N == 1 {
                    30
                } else {
                    32
                })
                .min(prompt)
            } else {
                pos + 1
            };
            // Keep the normal six-wide causal attention and cache journal.
            // Only the FFN for the unreachable suffix can be elided. Limit
            // this mask to this pass so it cannot affect replay or prefill.
            if learned_batch && short_draft && width != 6 {
                return Err(invalid());
            }
            let mut tile_execution = execution;
            let full_budget = budget;
            if N == 1
                && learned_batch
                && width == 6
                && execution.trim_draft
                && execution.grouped
                && crate::parallel::active()
            {
                // Keep the six-row rollback journal. Limit both
                // the target computation and the number of commit slots.
                let cap = if execution.dflash_cap2 {
                    budget.min(2)
                } else if execution.dflash_cap3 || short_draft {
                    budget.min(3)
                } else {
                    budget
                };
                let cap = cap.min(suffix_limit);
                budget = if execution.dflash_route_width {
                    route_policy.choose(margins, cap)
                } else if execution.dflash_conservative && !short_draft {
                    draft_conservative_width(margins, cap)
                } else {
                    draft_live(margins, cap)
                };
                tile_execution.verify_live = budget;
                if trace {
                    println!("draft_live={budget}");
                }
            }
            if let Some(ids) = flash_ids {
                let measured = if short_draft { full_budget.min(3) } else { full_budget };
                // Confidence trims already-scored rows. Count their lost matches,
                // unlike suffix reuse where no candidates exist beyond the limit.
                let available = if execution.dflash_suffix { measured.min(suffix_limit) } else { measured };
                flash_trace.push((pos + 1, ids, available, budget));
            }
            // A short MTP draft only fills the leading columns. The others hold
            // padding, so they need neither experts nor vocabulary scores.
            if learned_batch && execution.mtp > 0 {
                assert_eq!(width, 6);
                budget = budget.min(mtp_depth + 1);
                if execution.grouped && crate::parallel::active() {
                    tile_execution.verify_live = budget;
                }
            }
            // A DFlash proposal needs at least four remaining tokens
            // even with tail padding. No later pass can move resume back.
            let capture = !execution.adaptive_pause
                || capture_needed(learned_resume.max(resume).max(pos), prompt + count);
            // Reuse the layer clocks. Exclude prompt, proposal, head and rollback.
            let before_tile = if trace && N == 1 && pos >= prompt {
                let live = if learned_batch && execution.mtp > 0 {
                    tile_execution.verify_live
                } else if end == pos + 1 && snapshot.is_none() {
                    1
                } else {
                    0
                };
                (1..=6).contains(&live).then_some((live, times[0], stages))
            } else {
                None
            };
            let pass = Pass {
                draft: draft.as_mut().filter(|_| capture),
                r,
                table,
                seq: &seq,
                slot: 0,
                offsets: if pos < prefix { [0; N] } else { offsets },
                seq_prompt: prompt,
                unscored: if !execution.prune || mtp.is_some() || snapshot.is_some() {
                    0
                } else if end < prompt {
                    end - pos
                } else {
                    end - pos - 1
                },
                execution: &tile_execution,
                gdn: &mut gdn,
                qsa: &mut qsa,
                ple_cache: &mut ple_cache,
                states: &mut states,
                times: &mut times,
                stages: &mut stages,
            };
            if pos < prefix {
                self.tile::<1, N>(pass, pos, end)?;
                pos = end;
                if pos == prefix {
                    let now = Instant::now();
                    for layer in &mut gdn {
                        fork(layer, &roots);
                    }
                    for layer in &mut qsa {
                        layer[0].freeze_prefix();
                        fork(layer, &roots);
                        layer[0].reserve_to(end_for(0, prefix));
                        for &j in &roots {
                            layer[j].reserve_to(end_for(j, prefix));
                        }
                    }
                    fork(&mut states, &roots);
                    println!(
                        "prefix_tokens={prefix} fork_ms={:.2} prefix_ms={:.2}",
                        now.elapsed().as_secs_f64() * 1e3,
                        start.elapsed().as_secs_f64() * 1e3
                    );
                }
                continue;
            }
            if learned_batch {
                if let Some(t) = &traffic {
                    t.drain();
                    t.verifying(true);
                }
            }
            let verify_start = ((trace || mtp.is_some()) && learned_batch).then(Instant::now);
            if trace_tiles {
                eprintln!("route_tile pos={pos} prompt={prompt} end={end}");
            }
            // Share the verifier scope with stolen Expert jobs. A prompt
            // tile has the same shape, even when profiling is disabled.
            let gate = full_gate.as_ref().filter(|_| learned_batch && N == 1);
            if let Some(f) = gate {
                f.store(true, std::sync::atomic::Ordering::Relaxed);
            }
            let tile = self.tile::<N, N>(pass, pos, end);
            if let Some(f) = gate {
                f.store(false, std::sync::atomic::Ordering::Relaxed);
            }
            let tile = tile?;
            if let Some((live, input, before)) = before_tile {
                let (calls, inputs, sums) = &mut decode_stages[live];
                *calls += 1;
                *inputs += times[0] - input;
                for ((dst, after), old) in sums.iter_mut().zip(stages).zip(before) {
                    for i in 0..3 {
                        dst[i] += after[i] - old[i];
                    }
                }
            }
            if learned_batch {
                if let Some(t) = &traffic {
                    t.verifying(false);
                }
            }
            if let Some((state, w)) = &mut mtp {
                if let Some(rows) = &mut shadow_rows {
                    // Replace any rejected suffix on the next forward pass.
                    if rows.len() < pos {
                        return Err(invalid());
                    }
                    rows.truncate(pos);
                    rows.extend(tile.iter().map(|(x, _)| x[0]));
                }
                if execution.mtp_bias && pos >= prompt {
                    state.commit_bias(pos, self, &tile[0].0[0]);
                }
                state.record(pos, tile.iter().map(|(x, _)| x[0]));
                if pos < prompt {
                    if defer_plan {
                        state.defer_context(end);
                    } else {
                        state.advance(w, &self.idx, r, &seq[0], end)?;
                    }
                } else if state
                    .should_flush(execution.lookup_first, (prompt + count).saturating_sub(end))
                {
                    // Only positions before this pass are known to be committed.
                    if defer_plan && state.deferring() {
                        state.defer_context(pos);
                    } else {
                        state.advance(w, &self.idx, r, &seq[0], pos)?;
                    }
                }
            }
            pos = end;
            if pos < prompt {
                continue;
            }
            let (x, _) = tile.last().unwrap();
            let timer = Instant::now();
            if let Some((old_ple, old_qsa)) = snapshot {
                let reuse = execution.reuse;
                let mut keep = [0; N];
                let accepted_before = accepted;
                if N == 1 && width == 72 {
                    wide72 += 1;
                }
                let joint = if N == 1 && width == 72 && !execution.verify72 {
                    assert_eq!(budget, 72);
                    let (n, matched) = commit72(&mut seq[0], |panel| {
                        let chunk = &tile[panel * 36..][..36];
                        let mut packed = Vec::with_capacity(36 * 64);
                        for six in chunk.chunks_exact(6) {
                            let x: [Residual; 6] = std::array::from_fn(|t| six[t].0[0]);
                            for b in &self.head.mix(&x) {
                                packed.extend(
                                    b.input.as_chunks::<32>().0.iter().map(crate::shared::quant),
                                );
                            }
                        }
                        self.verify_head::<36>(&packed, execution.verify36 == Verification::Stream)
                    })?;
                    keep[0] = n;
                    accepted += matched;
                    None
                } else if N == 6 && width == 12 {
                    // Keep each lane contiguous. A single pass shares each vocabulary
                    // tile across all lanes without changing dot product order.
                    let lanes = if execution.verify72 { 6 } else { 3 };
                    let stream = execution.verify36 == Verification::Stream;
                    for base in (0..6).step_by(lanes) {
                        let mut packed = Vec::with_capacity(lanes * 12 * 64);
                        for i in base..base + lanes {
                            for six in tile.chunks_exact(6) {
                                let x: [Residual; 6] = std::array::from_fn(|t| six[t].0[i]);
                                for b in &self.head.mix(&x) {
                                    packed.extend(
                                        b.input
                                            .as_chunks::<32>()
                                            .0
                                            .iter()
                                            .map(crate::shared::quant),
                                    );
                                }
                            }
                        }
                        let mut tokens = [0; 72];
                        if execution.verify72 {
                            tokens = self.verify_head::<72>(&packed, stream)?;
                        } else {
                            tokens[..36].copy_from_slice(&self.verify_head::<36>(&packed, stream)?);
                        }
                        for (j, &row) in tokens[..lanes * 12].as_chunks::<12>().0.iter().enumerate()
                        {
                            let (n, matched) = commit_limit(&mut seq[base + j], row, 12);
                            keep[base + j] = n;
                            accepted += matched;
                        }
                    }
                    None
                } else if width > 6
                    || (N == 6
                        && execution.verify36 != Verification::Separate
                        && execution.tiled_head)
                {
                    let mut packed = Vec::with_capacity(width * N * 64);
                    for i in 0..(width * N / 6) {
                        let inputs: [Residual; 6] = std::array::from_fn(|t| {
                            if width > 6 {
                                tile[i * 6 + t].0[0]
                            } else if width == 6 {
                                tile[t].0[i]
                            } else {
                                let j = i * 6 + t;
                                tile[j % width].0[j / width]
                            }
                        });
                        for b in &self.head.mix(&inputs) {
                            packed.extend(
                                b.input.as_chunks::<32>().0.iter().map(crate::shared::quant),
                            );
                        }
                    }
                    // The corrected input costs more to prepare. On EPYC
                    // we measured a clear gain from 24 positions.
                    let stream = execution.verify36 == Verification::Stream && width * N >= 24;
                    macro_rules! verify {
                        ($n:literal) => {{
                            let row = &mut seq[0];
                            let head_start = trace.then(Instant::now);
                            let mut early = None;
                            if let Some(compact) = execution.verify_probe {
                                let stop = self.probe_width::<$n>(
                                    &packed,
                                    stream,
                                    &row[row.len() - ($n - 1)..],
                                    compact,
                                )?;
                                if let Some(start) = head_start {
                                    probe_time += start.elapsed();
                                }
                                if stop < $n {
                                    early = self.confirm_probe(
                                        row,
                                        $n,
                                        budget,
                                        &packed[..stop * 64],
                                        stream,
                                    )?;
                                    if early.is_some() {
                                        probe_saved += $n - stop;
                                    } else {
                                        probe_fallback += 1;
                                    }
                                }
                            }
                            let (n, matched) = match early {
                                Some(pair) => pair,
                                None => commit_limit(
                                    row,
                                    self.verify_head::<$n>(&packed, stream)?,
                                    budget,
                                ),
                            };
                            if let Some(start) = head_start {
                                extended_head_time += start.elapsed();
                                extended_calls += 1;
                                extended_positions += $n;
                            }
                            keep[0] = n;
                            accepted += matched;
                            None
                        }};
                    }
                    match width {
                        12 => verify!(12),
                        18 => verify!(18),
                        24 => verify!(24),
                        30 => verify!(30),
                        36 => verify!(36),
                        72 => verify!(72),
                        2..=5 => {
                            let mut out = [0; 36];
                            let dst = &mut out[..width * 6];
                            match width {
                                2 => dst.copy_from_slice(&self.verify_head::<12>(&packed, stream)?),
                                3 => dst.copy_from_slice(&self.verify_head::<18>(&packed, stream)?),
                                4 => dst.copy_from_slice(&self.verify_head::<24>(&packed, stream)?),
                                _ => dst.copy_from_slice(&self.verify_head::<30>(&packed, stream)?),
                            }
                            Some(out)
                        }
                        6 => Some(self.verify_head::<36>(&packed, stream)?),
                        _ => unreachable!(),
                    }
                } else if width < 6 {
                    // Score six lanes per call without evaluating padded positions.
                    let mut out = [0; 36];
                    for (t, (x, _)) in tile.iter().enumerate() {
                        for (i, id) in self
                            .greedy(x, execution.tiled_head)?
                            .into_iter()
                            .enumerate()
                        {
                            out[i * width + t] = id;
                        }
                    }
                    Some(out)
                } else {
                    None
                };
                if width <= 6 {
                    for i in 0..N {
                        let verified = if let Some(ref ids) = joint {
                            let mut row = [0; 6];
                            row[..width].copy_from_slice(&ids[i * width..(i + 1) * width]);
                            row
                        } else {
                            let live = tile_execution.verify_live;
                            // Padding has no clear winner and would force the coarse
                            // head into a full scan. Repeat the last live column.
                            let last = if N == 1 && self.coarse.is_some() {
                                live - 1
                            } else {
                                5
                            };
                            let inputs = std::array::from_fn(|t| tile[t.min(last)].0[i]);
                            if N == 1
                                && execution.tiled_head
                                && ((execution.trim_head && live == 2)
                                    || (execution.trim_columns
                                        && self.coarse.is_none()
                                        && ((2..=HEAD_TRIM_LIMIT).contains(&live)
                                            || (execution.reject_head && learned_batch && (2..=6).contains(&live)))))
                            {
                                // Only the prefix reaches the vocabulary projection.
                                // Packed six-column panels may no longer have raw weights.
                                let started = trace.then(Instant::now);
                                let trim_mix = execution.trim_head_mix
                                    && execution.mtp > 0
                                    && self.head.can_mix_prefix(live);
                                let mixed = if trim_mix {
                                    self.head.mix_prefix(
                                        &inputs, live, execution.parallel_mix && crate::parallel::active(),
                                    )
                                } else {
                                    self.head.mix(&inputs)
                                };
                                if let Some(start) = started {
                                    head_mix_profile.0 += 1;
                                    head_mix_profile.1 += if trim_mix { 6 - live } else { 0 };
                                    head_mix_profile.2 += start.elapsed();
                                }
                                let packed: Vec<_> = mixed[..live]
                                    .iter()
                                    .flat_map(|b| {
                                        b.input.as_chunks::<32>().0.iter().map(crate::shared::quant)
                                    })
                                    .collect();
                                let mut ids = [0; 6];
                                match live {
                                    2 => {
                                        let draft = execution.reject_head.then(|| {
                                            let n = if partial { width } else { 6 };
                                            seq[i][seq[i].len() - (n - 1)]
                                        });
                                        let (pair, skipped) = self.verify_two(&packed, draft, execution.pair_head, &candidates)?;
                                        if !candidates.is_empty() {
                                            probes.0 += 1;
                                            probes.1 += usize::from(skipped == self.out.blocks.len() / (packed.len() / 2));
                                            candidates.clear();
                                        }
                                        ids[..2].copy_from_slice(&pair);
                                        reject_stats.0 += usize::from(skipped > 0);
                                        reject_stats.1 += skipped;
                                    }
                                    3..=6 if execution.reject_head && learned_batch => {
                                        let n = if partial { width } else { 6 };
                                        let first = seq[i].len() - (n - 1);
                                        let draft = &seq[i][first..first + live - 1];
                                        // A proven mismatch makes only the following
                                        // positions unreachable. Finish the correction.
                                        macro_rules! scan {
                                            ($n:literal) => {{
                                                let (out, skipped) = crate::parallel::reject_prefix_with_candidates::<$n>(
                                                    &self.out.blocks, &packed, draft, &candidates,
                                                )?;
                                                ids[..$n].copy_from_slice(&out);
                                                skipped
                                            }};
                                        }
                                        let skipped = match live {
                                            3 => scan!(3),
                                            4 => scan!(4),
                                            5 => scan!(5),
                                            6 => scan!(6),
                                            _ => unreachable!(),
                                        };
                                        if !candidates.is_empty() {
                                            probes.0 += 1;
                                            let rows = self.out.blocks.len() / (packed.len() / live);
                                            probes.1 += usize::from(skipped == rows * (live - 1));
                                            candidates.clear();
                                        }
                                        reject_stats.0 += usize::from(skipped > 0);
                                        reject_stats.1 += skipped;
                                    }
                                    3 => ids[..3].copy_from_slice(
                                        &crate::parallel::trimmed_greedy::<3>(
                                            &self.out.blocks,
                                            &packed,
                                        )?,
                                    ),
                                    4 => ids[..4].copy_from_slice(
                                        &crate::parallel::trimmed_greedy::<4>(
                                            &self.out.blocks,
                                            &packed,
                                        )?,
                                    ),
                                    _ => unreachable!(),
                                }
                                if let Some(start) = started {
                                    let (calls, elapsed) = &mut trimmed_heads[live - 2];
                                    *calls += 1;
                                    *elapsed += start.elapsed();
                                }
                                ids
                            } else if let (1, true, Some(compact)) =
                                (N, execution.tiled_head, execution.verify_probe)
                            {
                                // Reuse the exact six-column mixing and quantization on fallback.
                                let start = trace.then(Instant::now);
                                let mixed = self.head.mix(&inputs);
                                let packed: Vec<_> = mixed
                                    .iter()
                                    .flat_map(|b| {
                                        b.input.as_chunks::<32>().0.iter().map(crate::shared::quant)
                                    })
                                    .collect();
                                let row = &mut seq[i];
                                let probe_start = trace.then(Instant::now);
                                let stop = self.probe_width::<6>(
                                    &packed,
                                    false,
                                    &row[row.len() - 5..],
                                    compact,
                                )?;
                                short_calls += 1;
                                if let Some(t) = probe_start {
                                    short_probe_time += t.elapsed();
                                }
                                if stop == 2 {
                                    if let Some((n, matched)) =
                                        self.confirm_probe(row, 6, budget, &packed[..128], false)?
                                    {
                                        keep[i] = n;
                                        accepted += matched;
                                        short_saved += 4;
                                        if let Some(t) = start {
                                            short_head_time += t.elapsed();
                                        }
                                        continue;
                                    }
                                    short_fallback += 1;
                                }
                                let tokens = self.tiled_greedy::<6>(&packed)?;
                                if let Some(t) = start {
                                    short_head_time += t.elapsed();
                                }
                                tokens
                            } else {
                                self.greedy::<6>(&inputs, execution.tiled_head)?
                            }
                        };
                        let (n, matched) = commit_slice(
                            &mut seq[i],
                            if partial {
                                &verified[..width]
                            } else {
                                &verified
                            },
                            if N == 6 { budgets[i] } else { budget },
                        );
                        keep[i] = n;
                        accepted += matched;
                    }
                }
                if learned_batch && short_draft {
                    // A padding ID may equal the verified bonus by chance.
                    accepted = accepted_before + (accepted - accepted_before).min(2);
                }
                // Track only the first five proposed tokens, even for wide panels.
                // After two poor matches require more context until reuse pays again.
                if prior_panel.get() && !learned_batch {
                    let hits = (accepted - accepted_before).min(5);
                    prior_hits += hits;
                    prior_panels += 1;
                    prior_misses = if hits < 3 { prior_misses + 1 } else { 0 };
                }
                if let (Some((state, _)), true) = (&mut mtp, learned_batch) {
                    // A repeated padding ID can match the target's bonus
                    // token. It was never proposed by the draft model.
                    let matched = (accepted - accepted_before).min(mtp_depth);
                    if !history_extended {
                        rejection.verified(mtp_depth, matched);
                        if execution.mtp_chain_gate {
                            let score = first_score.filter(|_| execution.mtp_chain_fast || execution.mtp_probe_guard).map(|(_, p)| p);
                            chain_gate.observe(pos - width, mtp_depth, matched, score);
                        }
                        if execution.mtp_draft_run || execution.mtp_run_cap {
                            // pos already points past the padded verification batch.
                            draft_run.verified(pos - width, mtp_depth, matched);
                        }
                    }
                    if execution.mtp_backoff {
                        mtp_limit = backoff.observe(mtp_depth, matched, execution.mtp);
                    }
                    if execution.mtp_pair_bands {
                        if let Some((_, score)) = first_score {
                            bands.record(execution.mtp_confidence, score, matched > 0);
                        }
                    }
                    if execution.mtp_calibrate {
                        if let Some((_, score)) = first_score {
                            calibration.observe(score, matched > 0);
                        }
                    }
                    if track_first && first_score.is_some_and(|(_, score)| first_window.tracks(score, execution.mtp_weak_window)) {
                        first_window.observe(matched > 0);
                    }
                    accepted = accepted_before + matched;
                    if copied_tail.is_some() {
                        copy_accepted += matched.saturating_sub(scored_depth);
                    }
                    state.observe(if history_extended {
                        matched.min(scored_depth)
                    } else {
                        matched
                    });
                    let index =
                        usize::from(history_extended) * 2 + usize::from(matched < mtp_depth);
                    mtp_cost_index = Some(index);
                    if trace {
                        match_cost = Some(&mut mtp_by_match[mtp_depth - 1][matched]);
                    }
                    for cost in [&mut mtp_costs[index], &mut mtp_by_depth[mtp_depth - 1]]
                        .into_iter().chain(match_cost.as_deref_mut())
                    {
                        cost.calls += 1;
                        cost.proposed += mtp_depth;
                        cost.accepted += matched;
                        cost.draft += proposal_elapsed;
                    }
                }
                times[3] += timer.elapsed();
                // The last verified batch has no rollback, but still contributes
                // to the cost per committed token. Include setup in the total.
                let head_end = verify_start.map(|_| Instant::now());
                if let (Some(start), Some(end), true) = (verify_start, head_end, mtp.is_some()) {
                    for cost in [
                        &mut mtp_costs[mtp_cost_index.unwrap()],
                        &mut mtp_by_depth[mtp_depth - 1],
                    ].into_iter().chain(match_cost.as_deref_mut()) {
                        cost.target += timer - start;
                        cost.logits += end - timer;
                        cost.committed += keep[0];
                    }
                    mtp_verify += timer - start;
                    mtp_logits += end - timer;
                    mtp_committed += keep[0];
                }
                // Charge grouped routes only after the target has settled keep,
                // including DFlash rounds without MTP timing instrumentation.
                if learned_batch {
                    if let Some(t) = &traffic {
                        let first = t.drain();
                        let width = tile_execution.verify_live;
                        if execution.mtp_expert_guard {
                            mtp_limit = expert_guard.observe(execution.mtp, width, keep[0], first);
                        }
                        if execution.dflash_route_width {
                            route_policy.observe(margins, width, keep[0], first);
                        }
                        let stats = prefixes.observe(width, keep[0], first);
                        if execution.mtp > 0 && stats[0] != 0 {
                            if let Some((_, score)) = first_score {
                                // Use the exact integer threshold comparisons of the draft
                                // gate, even for scores immediately below a percent boundary.
                                let pct = (0..=100).rev().find(|&p| score >= p as f32 / 100.).unwrap_or(0);
                                println!("mtp_routes={width} first_pct={pct} kept={} row_bytes={} unique_bytes={} discarded_bytes={}",
                                    keep[0], first[0], stats[1], stats[3]);
                            }
                        }
                        if execution.mtp == 0 && stats[0] != 0 {
                            // Within a layer every routed expert has identical
                            // quantization and size, with eight routes per row.
                            println!("dflash_routes={width} kept={} row_bytes={} unique_bytes={} discarded_bytes={}",
                                keep[0], first[0], stats[1], stats[3]);
                        }
                        for (total, value) in traffic_totals.iter_mut().zip(stats) {
                            *total += value;
                        }
                    }
                }
                let mut report_batch = |recovery: Duration| {
                    if execution.mtp_pair_price && mtp_depth == 1 && first_score.is_some() {
                        if let (Some(start), Some(end)) = (verify_start, head_end) {
                            price.record(true, proposal_elapsed + (end - start) + recovery);
                        }
                    }
                    if execution.mtp_single_window || execution.mtp_low_window {
                        if let (Some((_, score)), Some(start), Some(end)) =
                            (first_score, verify_start, head_end)
                        {
                            first_window.record_single(
                                score, mtp_depth, proposal_elapsed + (end - start) + recovery,
                            );
                        }
                    }
                    if let (Some((start, proposal)), Some(verify), Some(end)) =
                        (proposal_time, verify_start, head_end)
                    {
                        let ms = |d: Duration| d.as_secs_f64() * 1000.;
                        let total = end - start + recovery;
                        if let Some((_, score)) = first_score {
                            report_first_score(score, false, accepted > accepted_before, keep[0], total);
                        }
                        println!("draft_keep={} width={width} margins={margins:.2?} proposal_ms={:.3} target_ms={:.3} logits_ms={:.3} recovery_ms={:.3} batch_ms={:.3} ms_per_token={:.3}",keep[0],ms(proposal),ms(timer-verify),ms(end-timer),ms(recovery),ms(total),ms(total)/keep[0] as f64);
                    }
                };
                // No cache will be read again once every lane is done.
                let done: [bool; N] = std::array::from_fn(|i| seq[i].len() == ids[i].len() + count);
                if done.iter().all(|&v| v) {
                    report_batch(Duration::ZERO);
                    break;
                }
                let now = Instant::now();
                // A grouped tail also consumes each finished slot's cache.
                let pad = group_tail(done, skew, grouped_tail, execution.group_four);
                let starts: [usize; N] = std::array::from_fn(|i| pos - width + offsets[i]);
                for (i, old) in old_ple.into_iter().take(N).enumerate() {
                    if done[i] && !pad {
                        continue;
                    }
                    if reuse {
                        states[i].commit(old, keep[i]);
                    } else if keep[i] < width {
                        states[i] = old;
                    }
                }
                for (c, pending) in qsa.iter_mut().zip(old_qsa) {
                    for (i, keys) in pending.into_iter().enumerate() {
                        if done[i] && !pad {
                            continue;
                        }
                        if reuse {
                            c[i].commit(starts[i], keep[i], keys);
                        } else if keep[i] < width {
                            c[i].rewind(starts[i], keys);
                        }
                    }
                }
                use rayon::prelude::*;
                gdn.par_iter_mut()
                    .zip_eq(&mut saved_gdn)
                    .enumerate()
                    .for_each(|(l, (cache, old))| {
                        let Block::Gdn(layer) = &self.layers[l + l / 3] else {
                            unreachable!()
                        };
                        for (i, before) in old.iter_mut().enumerate() {
                            if done[i] && !pad {
                                continue;
                            }
                            if reuse {
                                layer.attn.commit(&mut cache[i], before, keep[i]);
                            } else if keep[i] < width {
                                cache[i].restore(before);
                            }
                        }
                    });
                if N == 1 && (!learned_batch || width > 6) {
                    window.record_plan(
                        width,
                        keep[0],
                        &seq[0],
                        ids[0].len(),
                        [examples[0].as_deref(), plans[0].as_deref()]
                            .into_iter()
                            .flatten(),
                    );
                }
                let advance = *keep.iter().min().unwrap();
                pos = pos - width + advance;
                if retry_extended && advance < 12 {
                    retry_gate.disabled = true;
                }
                let marker = retry_marker(keep, width, trimmed);
                if retry_enabled
                    && !retry_extended
                    && (width == 12 || trimmed)
                    && retry_gate.allow(&marker, execution.six12_retry_sync && allow_wide_retry)
                    && examples.iter().chain(&plans).all(Option::is_none)
                    && seq
                        .iter()
                        .zip(ids)
                        .all(|(row, input)| row.len() + 7 <= input.len() + count)
                {
                    retry_age = 1;
                    retry = Some((pos + 1, marker));
                }
                let (delay, hold) = suffix_pause(suffix_batch, advance);
                if hold > 0 {
                    next_short = pos + hold;
                }
                if resync {
                    cooldown = 0;
                    recovery.fill(CopyRecovery::Ready);
                }
                for i in 0..N {
                    offsets[i] += keep[i] - advance;
                    if done[i] || keep[i] == width {
                        continue;
                    }
                    if !execution.learned {
                        if resync {
                            recovery[i] = CopyRecovery::Rejected(CopySource::rejected(&seq[i]));
                        }
                        if reuse && (execution.example || execution.fields || resync) {
                            cooldown = pos + delay;
                        } else {
                            resume = pos + delay;
                        }
                    }
                    if reuse {
                        recovered += keep[i];
                        continue;
                    }
                    if learned_batch && mtp.is_some() {
                        mtp_replayed += keep[i];
                    }
                    replayed += keep[i];
                    self.tile::<1, N>(
                        Pass {
                            draft: draft.as_mut(),
                            r,
                            table,
                            seq: &seq,
                            slot: i,
                            offsets: [0; N],
                            seq_prompt: prompt,
                            unscored: if execution.prune { keep[i] } else { 0 },
                            execution: &execution,
                            gdn: &mut gdn,
                            qsa: &mut qsa,
                            ple_cache: &mut ple_cache,
                            states: &mut states,
                            times: &mut times,
                            stages: &mut stages,
                        },
                        starts[i],
                        starts[i] + keep[i],
                    )?;
                }
                let recovery_elapsed = now.elapsed();
                recovery_time += recovery_elapsed;
                if learned_batch && mtp.is_some() {
                    mtp_costs[mtp_cost_index.unwrap()].recovery += recovery_elapsed;
                    mtp_by_depth[mtp_depth - 1].recovery += recovery_elapsed;
                    if let Some(cost) = match_cost {
                        cost.recovery += recovery_elapsed;
                    }
                    mtp_recovery += recovery_elapsed;
                    if execution.mtp_cost_guard {
                        let elapsed = proposal_elapsed + (head_end.unwrap() - verify_start.unwrap())
                            + recovery_elapsed;
                        mtp_limit = depth_cost.observe(mtp_depth, keep[0], elapsed, mtp_limit);
                    }
                }
                report_batch(recovery_elapsed);
                if learned_batch && execution.dflash_adaptive_width {
                    width_policy.observe(advance);
                }
                if learned_batch && execution.adaptive_mtp && mtp.is_some() {
                    if let Some(start) = budget_start {
                        let elapsed = start.elapsed().as_micros().min(u64::MAX as u128) as u64;
                        let (next, rest) = time_budget.observe(single_us, elapsed, advance, mtp_depth, execution.mtp);
                        mtp_limit = next;
                        learned_resume = pos + rest;
                    } else {
                        mtp_limit = next_mtp_depth(mtp_depth, execution.mtp, advance);
                        learned_resume = pos + mtp_rest(&mut mtp_credit, &mut pause, advance);
                    }
                } else if learned_batch && execution.adaptive_pause {
                    learned_resume = pos + pause.observe(Some(advance));
                    if trace {
                        println!("draft_pause={}", learned_resume - pos);
                    }
                } else if learned_batch && execution.cold_guard {
                    if let Some(state) = draft.as_mut() {
                        resume = resume.max(pos + state.backoff(advance));
                    }
                }
                if execution.mtp_cold_pause && learned_batch && first_score.is_some() {
                    learned_resume = learned_resume.max(pos + cold.observe(keep[0] > 1));
                }
                if let Some(t) = clock {
                    resume = resume.max(pos + rate.verify(keep, t.elapsed()));
                }
                continue;
            }
            let next = self.greedy(x, execution.tiled_head)?;
            for i in 0..N {
                seq[i].push(next[i]);
            }
            times[3] += timer.elapsed();
            if let Some(t) = bypass_start {
                let elapsed = t.elapsed();
                bypass_decode += elapsed;
                if let Some((guess, score)) = first_score {
                    if execution.mtp_pair_price {
                        price.record(false, proposal_elapsed + elapsed);
                    }
                    if execution.mtp_pair_bands {
                        bands.record(execution.mtp_confidence, score, guess == next[0]);
                        if execution.mtp_cold_pause {
                            learned_resume = learned_resume.max(pos + cold.observe(guess == next[0]));
                        }
                    }
                    if execution.mtp_calibrate {
                        calibration.observe(score, guess == next[0]);
                    }
                    if track_first && first_window.tracks(score, execution.mtp_weak_window) {
                        first_window.scalar_result(guess == next[0], proposal_elapsed + elapsed);
                    }
                    if trace {
                        report_first_score(score, true, guess == next[0], 1, proposal_elapsed + elapsed);
                    }
                }
            }
            if let Some(t) = clock {
                let delay = rate.scalar(N, t.elapsed(), bypass_start.is_some());
                if delay > 0 {
                    resume = resume.max(pos + delay);
                }
            }
            if pos == prompt {
                if profile_q6_decode {
                    // Exclude prompt projections, even when a worker only ran prefill.
                    rayon::broadcast(|_| {
                        crate::moe::TRIPLE_CALLS.set(0);
                        crate::moe::Q6_PACKED_CALLS.set([0; 2]);
                    });
                }
                elapsed = start.elapsed();
                #[cfg(unix)]
                {
                    boundary = Some(usage()?);
                    report_faults("first");
                }
                times.fill(Duration::ZERO);
                first_stages = stages;
                stages.fill([Duration::ZERO; 3]);
            }
        }
        let total = start.elapsed();
        if execution.mtp_cold_pause {
            println!("mtp_cold_pauses={}", cold.pauses);
        }
        #[cfg(unix)]
        if let Some(mid) = boundary {
            let end = usage()?;
            report_usage("first", &initial, &mid, elapsed);
            if count > 1 {
                report_faults("decode");
                report_usage("decode", &mid, &end, total - elapsed);
            }
        }
        if execution.online_example {
            println!("online_example_plans={discovered}");
            if execution.short_suffix {
                println!("short_suffix_batches={suffix_batches}");
            }
            if execution.first_copy {
                println!("first_copy_batches={first_batches}");
            }
            if execution.predict_wrapper {
                println!("wrapper_batches={wrapper_batches}");
            }
        }
        if retry_enabled {
            println!("six12_retry_batches={retry_batches}");
            if execution.six12_retry_period {
                println!("six12_period_trims={period_trims}");
            }
            if execution.six12_retry_span {
                println!("six12_span_batches={span_batches}");
            }
            println!("six12_wide_retries={wide_retries}");
        }
        let ms = |d: Duration| d.as_secs_f64() * 1000.;
        if execution.mtp == 0 && traffic_totals[0] > 0 {
            let [calls, unique, suffix, discarded] = traffic_totals;
            println!("dflash_expert_traffic_calls={calls} unique_bytes={unique} suffix_bytes={suffix} discarded_bytes={discarded}");
        }
        if let Some((state, _)) = &mtp {
            if let Some(rows) = shadow_rows {
                let mut replay = mtp::State::new(new_cache(), false);
                replay.replay(self.mtp.as_ref().unwrap(), self, r, &seq[0], prompt, &rows)?;
            }
            state.report();
            println!("mtp_bypass_proposal_ms={:.2} mtp_bypass_decode_ms={:.2}", ms(bypass_draft), ms(bypass_decode));
            println!("mtp_end={mtp_end} calls={mtp_end_calls}");
            if execution.mtp_copy_min > 0 || execution.mtp_cold_copy {
                println!("mtp_plan_first={} direct_calls={direct_calls}", execution.mtp_plan_first);
                println!("mtp_copy_min={} hits_by_depth={copy_hits:?} copied={copied} accepted={copy_accepted}", execution.mtp_copy_min);
            }
            if trace {
                for (i, row) in mtp_by_match.iter().enumerate() {
                    for (hits, c) in row.iter().enumerate().filter(|(_, c)| c.calls > 0) {
                        println!("mtp_match={} hits={hits} calls={} committed={} proposal_ms={:.3} target_ms={:.3} logits_ms={:.3} recovery_ms={:.3}",
                            i + 1, c.calls, c.committed, ms(c.draft), ms(c.target), ms(c.logits), ms(c.recovery));
                    }
                }
                // The tile width includes padding. Group by actual proposed depth,
                // including copied tokens, and charge misses to the same depth.
                for (i, c) in mtp_by_depth.iter().enumerate() {
                    if c.committed > 0 {
                        let total = c.draft + c.target + c.logits + c.recovery;
                        println!("mtp_depth={} calls={} proposed={} accepted={} committed={} proposal_ms={:.2} target_ms={:.2} logits_ms={:.2} recovery_ms={:.2} ms_per_token={:.3}", i+1, c.calls, c.proposed, c.accepted, c.committed, ms(c.draft), ms(c.target), ms(c.logits), ms(c.recovery), ms(total)/c.committed as f64);
                    }
                }
            }
            if execution.mtp_single_window || execution.mtp_low_window {
                let (calls, elapsed) = first_window.single_cost();
                println!("mtp_single_pairs={calls} elapsed_ms={:.2}", ms(elapsed));
            }
            println!("mtp_record={} hits={mtp_record_hits}", execution.mtp_record);
            for (kind, c) in ["full", "reject", "history_full", "history_reject"]
                .into_iter()
                .zip(mtp_costs)
            {
                if c.calls > 0 {
                    println!("mtp_outcome={kind} calls={} proposed={} accepted={} proposal_ms={:.2} target_ms={:.2} logits_ms={:.2} recovery_ms={:.2}", c.calls, c.proposed, c.accepted, ms(c.draft), ms(c.target), ms(c.logits), ms(c.recovery));
                }
            }
            if single_us != 0 {
                println!("mtp_single_us={single_us} mtp_budget_pauses={}", time_budget.pauses);
            }
            if execution.mtp_backoff {
                if execution.mtp_cost_guard {
                    println!("mtp_cost_cuts={}", depth_cost.cuts);
                }
                println!("mtp_backoff_calls={:?} penalties={:?}", backoff.calls, backoff.misses);
            }
            if execution.mtp_expert_guard {
                println!("mtp_expert_guard_cuts={}", expert_guard.cuts);
            }
            if traffic_totals[0] > 0 {
                prefixes.report();
                let [calls, unique, suffix, discarded] = traffic_totals;
                println!("mtp_expert_traffic_calls={calls} unique_bytes={unique} suffix_bytes={suffix} discarded_bytes={discarded}");
            }
            println!("mtp_committed={mtp_committed} mtp_replayed={mtp_replayed} mtp_target_ms={:.2} mtp_logits_ms={:.2} mtp_recovery_ms={:.2}",
                ms(mtp_verify), ms(mtp_logits), ms(mtp_recovery));
        }
        if let Some(d) = draft {
            d.report();
            if !flash_trace.is_empty() {
                let mut slots = [0usize; 7];
                let (mut used, mut wasted, mut lost) = (0, 0, 0);
                for (start, ids, full, live) in flash_trace {
                    let possible = flash_slots(&ids, &seq[0][start..], full);
                    slots[possible] += 1;
                    used += possible.min(live);
                    wasted += live.saturating_sub(possible);
                    lost += possible.saturating_sub(live);
                }
                println!("dflash_used={used} wasted={wasted} clipped={lost} slots={slots:?}");
            }
            if execution.margin_guard || execution.skip_weak_first {
                println!("draft_margin_skips={skipped}");
            }
        }
        if guard {
            println!("draft_rate_pauses={}", rate.pauses);
            if rate.loss_pause {
                println!("mtp_loss_pause=true early={} last_delay={}", rate.early_pauses, rate.backoff);
            }
            if execution.mtp > 0 {
                println!(
                    "mtp_savings={} covered_windows={} spent_ms={:.2} remaining_ms={:.2}",
                    rate.bank_savings, rate.covered_windows, rate.spent_ns / 1e6, rate.saved_ns / 1e6
                );
            }
            if rate.early {
                println!("draft_early_pauses={}", rate.early_pauses);
                if let Some((tokens, plain, verify)) = rate.first_sample {
                    println!(
                        "draft_first_tokens={tokens} estimated_plain_ms={:.2} verify_ms={:.2}",
                        plain / 1e6,
                        verify / 1e6
                    );
                }
            }
        }
        if execution.draft_overlap {
            println!("draft_overlap_fills={overlap_fills}");
        }
        if execution.mtp_plan_panel {
            println!("mtp_plan_panel_batches={plan_batches}");
        }
        if execution.plan_tail {
            println!("plan_tail_batches={plan_batches}");
        }
        if let Some(memo) = memo {
            let stats = memo.lock().unwrap();
            println!(
                "gdn_memo_single_miss={} single_hit={} six_miss={} six_hit={}",
                stats.single[0], stats.single[1], stats.batches[0], stats.batches[1]
            );
        }
        if let Some(cache) = ple_cache {
            println!(
                "ple_hits={} ple_misses={} ple_passes={}",
                cache.hits, cache.misses, cache.passes
            );
        }
        if trace {
            println!("mtp_unroll_head={}", execution.pair_head == crate::parallel::UNROLLED_HEAD);
            if execution.pair_head != 0 {
                println!("mtp_pair_head={}", execution.pair_head);
            }
            if execution.reject_head {
                let source = if execution.mtp == 0 { "dflash" } else { "mtp" };
                println!("{source}_probe_calls={} early_rejects={}", probes.0, probes.1);
                println!("reject_head_calls={} skipped_rows={}", reject_stats.0, reject_stats.1);
            }
            let (calls, skipped, elapsed) = head_mix_profile;
            println!("head_mix_calls={calls} skipped={skipped} mix_ms={:.3}", ms(elapsed));
            for (index, (calls, elapsed)) in trimmed_heads.into_iter().enumerate() {
                println!(
                    "trimmed_head_width={} calls={calls} total_ms={:.3}",
                    index + 2,
                    ms(elapsed)
                );
            }
        }
        if trace && short_calls > 0 {
            println!("probe6_calls={short_calls} probe6_saved_positions={short_saved} probe6_fallback={short_fallback} probe6_ms={:.3} probe6_head_ms={:.3}",ms(short_probe_time),ms(short_head_time));
        }
        if trace && extended_calls > 0 {
            println!("extended_calls={extended_calls} extended_positions={extended_positions} extended_head_ms={:.3} probe_ms={:.3}", ms(extended_head_time), ms(probe_time));
        }
        if execution.lookup {
            if execution.verify_probe.is_some() {
                println!("probe_saved_positions={probe_saved} probe_fallback={probe_fallback}");
            }
            if execution.draft72 {
                println!("draft72_batches={wide72}");
            }
            if prior.is_some() {
                println!("prior_panels={prior_panels} prior_first_five_accepted={prior_hits}");
            }
            println!("lookup template={} blood={} attempts={attempts} long_attempts={long_attempts} accepted={accepted} drafted={} replayed={replayed} checkpoint_ms={:.2} direct={} reuse={} recovered={recovered} recovery_ms={:.2} verified_positions={verified_positions} grouped_tail={grouped_tail} caught={caught} drained={drained}",execution.template,cfg!(qrox_blood),drafted,ms(checkpoint_time),execution.direct,execution.reuse,ms(recovery_time));
        }
        for (live, (calls, inputs, sums)) in decode_stages.into_iter().enumerate() {
            if calls > 0 {
                let [gm, ga, gf] = sums[0].map(ms);
                let [qm, qa, qf] = sums[1].map(ms);
                println!("decode_live={live} calls={calls} input_ms={:.3} gdn_mix_ms={gm:.3} gdn_attn_ms={ga:.3} gdn_ffn_ms={gf:.3} qsa_mix_ms={qm:.3} qsa_attn_ms={qa:.3} qsa_ffn_ms={qf:.3}", ms(inputs));
            }
        }
        let [input, gdn, qsa, head] = times.map(ms);
        let decode = total - elapsed;
        let rate = if count > 1 {
            (count - 1) as f64 / decode.as_secs_f64()
        } else {
            0.
        };
        println!("threads={} batch={N} prompt={prompt} predicted={count} first_ms={:.2} decode_ms={:.2} total_ms={:.2} per_seq_tps={rate:.3} aggregate_tps={:.3} input_ms={input:.2} gdn_ms={gdn:.2} qsa_ms={qsa:.2} head_ms={head:.2}",rayon::current_num_threads(),ms(elapsed),ms(decode),ms(total),rate*N as f64);
        for (kind, values) in ["gdn", "qsa"].into_iter().zip(stages) {
            let [mix, attn, ffn] = values.map(ms);
            println!("blocks={kind} mix_ms={mix:.2} attention_ms={attn:.2} ffn_ms={ffn:.2}");
        }
        for (kind, values) in ["gdn", "qsa"].into_iter().zip(first_stages) {
            let [mix, attn, ffn] = values.map(ms);
            println!("prefill={kind} mix_ms={mix:.2} attention_ms={attn:.2} ffn_ms={ffn:.2}");
        }
        for (i, s) in seq.iter_mut().enumerate() {
            if grouped_tail > 0 {
                s.truncate(ids[i].len() + count);
            }
            s.drain(..ids[i].len());
            println!("seq={i} ids={s:?}");
        }
        Ok(seq)
    }
}
#[test]
fn validates_ids() {
    assert!(tokens("0 248319", 1).is_ok());
    for s in ["", "\n", "-1", "248320", "3\n5"] {
        assert!(tokens(s, 1).is_err())
    }
    assert!(tokens("1 2\n3", 2).is_ok());
    assert!(tokens("1 2\n ", 2).is_err());
    assert_eq!(shared_prefix(&[vec![1; 30], vec![1; 7]]), 6);
    assert_eq!(shared_prefix(&[vec![1; 30], vec![1]]), 0);
}

#[test]
#[ignore = "requires Qwen4 UD-Q4_K_M first shard, set QROX_FIRST_SHARD"]
fn profile_prompt480_stages() {
    fn check<A: Attention + Sync, const N: usize>(
        pool: &rayon::ThreadPool,
        m: &Linear<A>,
        layer: u32,
    ) where
        A::Cache: Send,
    {
        let mut timings = [vec![], vec![], vec![]];
        let len = if N == 1 { 476 } else { 80 };
        for round in 0..7 {
            let mut it = samples().into_iter().flatten().cycle().skip(round * 17);
            let inputs: Vec<Position<N>> = (0..len)
                .map(|_| (std::array::from_fn(|_| it.next().unwrap()), [[0.; 2048]; N]))
                .collect();
            let mut expected = None;
            for k in 0..3 {
                let mode = (k + round) % 3;
                pool.broadcast(|_| crate::moe::PROMPT_PAR.set(mode == 2));
                let mut tile = inputs.clone();
                let mut cache: [A::Cache; N] = std::array::from_fn(|_| Default::default());
                let mut stages = [Duration::ZERO; 3];
                let start = std::time::Instant::now();
                pool.install(|| {
                    tile_block(
                        m,
                        &mut cache,
                        &mut tile,
                        &mut stages,
                        Schedule::Grouped { parallel_mix: true },
                        [240, 480, 480][mode],
                        true,
                        false,
                        false,
                        None,
                    )
                });
                let elapsed = start.elapsed().as_micros();
                if round > 0 {
                    timings[mode].push([
                        elapsed,
                        stages[0].as_micros(),
                        stages[1].as_micros(),
                        stages[2].as_micros(),
                    ]);
                }
                if let Some(ref gold) = expected {
                    assert!(gold == &tile, "layer={layer} N={N} mode={mode}");
                } else {
                    expected = Some(tile);
                }
            }
        }
        for (mode, t) in timings.iter_mut().enumerate() {
            let median: [u128; 4] = std::array::from_fn(|i| {
                t.sort_unstable_by_key(|v| v[i]);
                (t[2][i] + t[3][i]) / 2
            });
            println!(
                "prompt480 layer={layer} lanes={N} mode={mode} wall_mix_attn_ffn_us={median:?}"
            );
        }
    }
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(4)
        .stack_size(8 << 20)
        .build()
        .unwrap();
    let mut r = BufReader::new(File::open(std::env::var_os("QROX_FIRST_SHARD").unwrap()).unwrap());
    let idx = Index::scan(&mut r).unwrap();
    {
        let m = Linear::<gdn::Layer>::load(&mut r, &idx, 0).unwrap();
        check::<_, 1>(&pool, &m, 0);
        check::<_, 6>(&pool, &m, 0);
    }
    let m = Linear::<qsa::Layer>::load(&mut r, &idx, 3).unwrap();
    check::<_, 1>(&pool, &m, 3);
    check::<_, 6>(&pool, &m, 3);
}

#[test]
#[ignore = "requires Qwen4 UD-Q4_K_M first shard, set QROX_FIRST_SHARD"]
fn prefill_preserves_residuals_across_cache_updates() {
    fn check<A: Attention>(r: &mut BufReader<File>, idx: &Index, layer: u32) {
        let m = Linear::<A>::load(r, idx, layer).unwrap();
        let mut serial = A::Cache::default();
        let mut batched = A::Cache::default();
        for mut expected in samples().into_iter().take(3) {
            let mut actual = expected.clone();
            for x in &mut expected {
                m.step(&mut serial, x);
            }
            m.step6_timed::<Residual>(
                std::slice::from_mut(&mut batched),
                actual.as_mut_slice().try_into().unwrap(),
                &mut Default::default(),
                Schedule::Grouped { parallel_mix: true },
                &mut None,
            );
            assert!(
                expected == actual,
                "prefill residual mismatch at layer {layer}"
            );
        }
        // Cover a full prompt tile followed by partial tiles and up to five
        // scalar positions, continuing the same GDN / attention cache.
        for (columns, len) in [
            (0, 9),
            (0, 4),
            (30, 35),
            (120, 161),
            (240, 476),
            (480, 487),
            (120, 127),
        ] {
            let mut tile: Vec<Position<1>> = samples()
                .into_iter()
                .flatten()
                .cycle()
                .take(len)
                .map(|x| ([x], [[0.; 2048]]))
                .collect();
            let mut expected = tile.clone();
            for (x, _) in &mut expected {
                m.step(&mut serial, &mut x[0]);
            }
            let mut captured = Vec::new();
            let inputs: Vec<_> = tile
                .iter()
                .map(|(x, _)| m.attn_mix.mix(x)[0].input)
                .collect();
            tile_block(
                &m,
                std::array::from_mut(&mut batched),
                &mut tile,
                &mut Default::default(),
                Schedule::Grouped { parallel_mix: true },
                columns,
                true,
                true,
                false,
                Some(&mut |branches| captured.extend(branches.iter().map(|b| b.input))),
            );
            assert!(captured == inputs, "post-mix inputs at layer {layer}");
            assert!(
                tile == expected,
                "wide residual mismatch at layer {layer} width={columns}"
            );
        }
        let mut a = [[0.; 2048]; 4];
        let mut b = a;
        m.step(&mut serial, &mut a);
        m.step(&mut batched, &mut b);
        assert!(
            a == b,
            "first incremental residual mismatch at layer {layer}"
        );

        // Six independent caches with a partial tile after the full tile.
        for columns in [240, 480] {
            let mut serial: [A::Cache; 6] = Default::default();
            let mut batched: [A::Cache; 6] = Default::default();
            let mut tile: Vec<Position<6>> = samples()
                .into_iter()
                .cycle()
                .take(columns / 6 + 9)
                .map(|x| (x.try_into().unwrap(), [[0.; 2048]; 6]))
                .collect();
            let mut expected = tile.clone();
            for (rows, _) in &mut expected {
                for (state, row) in serial.iter_mut().zip(rows) {
                    m.step(state, row);
                }
            }
            tile_block(
                &m,
                &mut batched,
                &mut tile,
                &mut Default::default(),
                Schedule::Grouped { parallel_mix: true },
                columns,
                true,
                false,
                false,
                None,
            );
            assert!(
                tile == expected,
                "six-sequence residual mismatch at layer {layer} width={columns}"
            );
        }
    }
    rayon::ThreadPoolBuilder::new()
        .num_threads(4)
        .stack_size(8 << 20)
        .build()
        .unwrap()
        .install(|| {
            let path = std::env::var_os("QROX_FIRST_SHARD").unwrap();
            let mut r = BufReader::new(File::open(path).unwrap());
            let idx = Index::scan(&mut r).unwrap();
            check::<gdn::Layer>(&mut r, &idx, 0);
            check::<qsa::Layer>(&mut r, &idx, 3);
        });
}

#[test]
fn lookup_repeats_only_an_earlier_suffix() {
    assert_eq!(draft(&[]), None);
    assert_eq!(draft(&[1, 2, 3, 4]), None);
    assert_eq!(draft(&[1, 2, 1, 2, 1, 2, 1]), None);
    assert_eq!(draft(&[1, 2, 1, 2, 1, 2, 1, 2]), Some([1, 2, 1, 2, 1]));
    assert_eq!(
        draft(&[8, 9, 1, 2, 3, 4, 5, 6, 7, 8, 9, 1, 2, 3, 4]),
        Some([5, 6, 7, 8, 9])
    );
}

#[test]
fn lookup_matches_window_search_with_ties_and_overlaps() {
    let mut seed = 17u64;
    let mut ids = Vec::new();
    for _ in 0..256 {
        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
        ids.push(seed >> 63);
        let expected = (6..=ids.len().min(16)).rev().find_map(|n| {
            let suffix = &ids[ids.len() - n..];
            let start = ids[..ids.len() - 1].windows(n).rposition(|w| w == suffix)? + n;
            let mut next = ids[start..].iter().cycle();
            Some(std::array::from_fn(|_| *next.next().unwrap()))
        });
        assert_eq!(draft(&ids), expected);
    }
}

#[test]
fn prefix_requires_identical_leading_ids_and_keeps_scoring_token() {
    let mut ids = vec![vec![4; 66]; 6];
    assert_eq!(shared_prefix(&ids), 65);
    ids[5][53] = 9;
    assert_eq!(shared_prefix(&ids), 53);
    ids[2][6] = 8;
    assert_eq!(shared_prefix(&ids), 6);
    ids[1][5] = 7;
    assert_eq!(shared_prefix(&ids), 0);
    assert_eq!(shared_prefix(&vec![vec![42]; 6]), 0);
}

#[test]
fn draft_commits_only_matching_prefix_and_one_model_token() {
    for n in 0..=5 {
        let mut row = vec![999, 1, 2, 3, 4, 5];
        let mut verified = [1, 2, 3, 4, 5, 6];
        verified[n] = 77;
        assert_eq!(commit_draft::<6>(&mut row, verified), n + 1);
        assert_eq!(row[0], 999);
        assert_eq!(&row[1..], &verified[..=n]);
    }
}

#[test]
fn template_predicts_only_unambiguous_source_spans() {
    let ids = [
        90, 1, 2, 3, 90, 4, 5, 6, 90, 7, 8, 9, 20, 1, 2, 3, 21, 22, 23, 24, 20, 4, 5, 6, 21, 22,
        23, 24,
    ];
    assert_eq!(template_draft(&ids, 12), Some([20, 7, 8, 9, 21]));
    assert_eq!(template_draft(&ids, 8), None);
    let mut repeated = ids[..12].to_vec();
    repeated[10] = 99;
    repeated.extend(ids);
    assert_eq!(template_draft(&repeated, 24), None);
    assert_eq!(template_draft(&[], 0), None);
}

#[cfg(all(test, qrox_blood))]
#[test]
fn blood_matches_rust_for_every_record_boundary() {
    let source: Vec<u64> = (1..25).flat_map(|i| [90, i, 100 + i, 200 + i]).collect();
    let mut ids = source.clone();
    for row in source.chunks_exact(4) {
        for x in [20, row[1], row[2], row[3], 21, 22, 23, 24] {
            ids.push(x);
            assert_eq!(
                template_draft(&ids, source.len()),
                rust_template_draft(&ids, source.len())
            );
        }
    }
}

#[test]
fn parcel_separator_is_not_a_source_newline() {
    let rows = tokens(include_str!("../../../profiles/m1-qwen4/parcel6.ids"), 6).unwrap();
    for mut ids in rows {
        let prompt = ids.len();
        // The next number is copied verbatim, but its source separator
        // is not a valid continuation of the JSON array.
        ids.extend_from_within(25..31);
        assert_eq!(draft(&ids).unwrap()[0], 198);
        assert_eq!(template_draft(&ids, prompt), None);
        ids.extend_from_within(prompt - 3..prompt);
        assert_eq!(template_draft(&ids, prompt).unwrap(), ids[32..37]);
    }
}

#[test]
fn replay_columns() {
    let read = |path: String| {
        std::fs::read_to_string(path)
            .unwrap()
            .lines()
            .map(|s| {
                s.split_whitespace()
                    .map(|x| x.parse::<u64>().unwrap())
                    .collect::<Vec<_>>()
            })
            .collect::<Vec<_>>()
    };
    for (case, expected) in [
        ("lookup-format", [25, 30]),
        ("remapped6", [150, 180]),
        ("parcel", [50, 50]),
        ("lookup-copy", [50, 50]),
        ("lookup-cycle", [29, 29]),
        ("parcel6", [150, 150]),
    ] {
        let (prompts, outputs) = if case == "remapped6" {
            // Synthetic renumbering preserves equality, not language semantics.
            let expand = |values: &[u64]| {
                (0..6)
                    .map(|i| values.iter().map(|x| x + 100 * i).collect::<Vec<u64>>())
                    .collect::<Vec<_>>()
            };
            let mut prompts = expand(&read("profiles/m1-qwen4/lookup-format.ids".into())[0]);
            if !cfg!(debug_assertions) {
                for row in &mut prompts {
                    row.splice(..0, 100000..100000 + (4127 - row.len()) as u64);
                }
            }
            (
                prompts,
                expand(&read("profiles/m1-qwen4/replay/lookup-format.ids".into())[0]),
            )
        } else {
            (
                read(format!("profiles/m1-qwen4/{case}.ids")),
                read(format!("profiles/m1-qwen4/replay/{case}.ids")),
            )
        };
        assert_eq!(prompts.len(), outputs.len());
        for indexed in [false, true] {
            for (columns, want) in [false, true].into_iter().zip(expected) {
                let mut rows = prompts.clone();
                for (row, output) in rows.iter_mut().zip(&outputs) {
                    row.push(output[0]);
                }
                let mut attempts = 0;
                let mut accepted = 0;
                let mut steps = 0;
                let mut cooldown = 0;
                let start = Instant::now();
                let indices = prompts
                    .iter()
                    .map(|p| indexed.then(|| PromptIndex::new(p)))
                    .collect::<Vec<_>>();
                loop {
                    let n = rows[0].len() - prompts[0].len();
                    if n == outputs[0].len() {
                        break;
                    }
                    steps += 1;
                    let guesses = if cooldown == 0 && n + 6 <= outputs[0].len() {
                        rows.iter()
                            .zip(&prompts)
                            .zip(&indices)
                            .map(|((row, p), index)| {
                                propose(
                                    row,
                                    p.len(),
                                    true,
                                    columns,
                                    !columns,
                                    false,
                                    index.as_ref(),
                                )
                            })
                            .collect::<Option<Vec<_>>>()
                    } else {
                        None
                    };
                    if let Some(guesses) = guesses {
                        let mut advance = None;
                        for ((row, out), g) in rows.iter_mut().zip(&outputs).zip(guesses) {
                            attempts += 1;
                            row.extend(g);
                            let kept = commit_draft::<6>(row, out[n..n + 6].try_into().unwrap());
                            if let Some(k) = advance {
                                assert_eq!(k, kept);
                            }
                            advance = Some(kept);
                            accepted += kept - 1;
                            if kept < 6 {
                                cooldown = 9;
                            }
                        }
                    } else {
                        if cooldown > 0 {
                            cooldown -= 1;
                        }
                        for (row, out) in rows.iter_mut().zip(&outputs) {
                            row.push(out[n]);
                        }
                    }
                }
                println!(
                "replay={case} columns={columns} indexed={indexed} steps={steps} accepted={accepted}/{} us={}",
                attempts * 5,
                start.elapsed().as_micros()
            );
                assert_eq!(accepted, want);
                for ((row, p), out) in rows.iter().zip(&prompts).zip(&outputs) {
                    assert_eq!(&row[p.len()..], out);
                }
            }
        }
    }
}
#[test]
fn columns_require_neighboring_source_rows() {
    let mut ids = vec![
        99, 1, 2, 3, 4, 5, 6, 7, 99, 8, 9, 10, 11, 12, 13, 14, 99, 15, 16, 17, 18, 19, 20, 21, 99,
    ];
    let n = ids.len();
    ids.extend([
        1, 2, 3, 4, 50, 51, 52, 53, 6, 7, 54, 55, 56, 8, 9, 10, 11, 50, 60, 52, 53,
    ]);
    assert_eq!(column_draft(&ids, n, None), Some([13, 14, 54, 55, 56]));
    assert_eq!(column_draft(&ids, ids.len() + 1, None), None);
    ids[n - 1] = 98;
    assert_eq!(column_draft(&ids, n, None), None);
    for i in 0..ids.len() {
        assert_eq!(column_draft(&ids[..i], n.min(i), None), None);
    }
}

#[test]
#[ignore = "requires QROX_FIRST_SHARD for the Qwen4 vocabulary"]
fn replay_mixed_proposals() {
    let cases = ["lookup-format", "parcel", "lookup-copy"];
    let read = |file: String| {
        tokens(&std::fs::read_to_string(file).unwrap(), 1)
            .unwrap()
            .remove(0)
    };
    let prompts = cases.map(|name| read(format!("profiles/m1-qwen4/{name}.ids")));
    let outputs = cases.map(|name| read(format!("profiles/m1-qwen4/replay/{name}.ids")));
    let indices = prompts.each_ref().map(|p| PromptIndex::new(p));
    let mut r = BufReader::new(File::open(std::env::var_os("QROX_FIRST_SHARD").unwrap()).unwrap());
    Index::scan(&mut r).unwrap();
    // SAFETY: same immutable model file as in run().
    let mapped = unsafe { memmap2::Mmap::map(r.get_ref()).unwrap() };
    let mut measure = |old| {
        let start = Instant::now();
        let map = if old {
            fields::owned_pieces(&crate::gguf::owned_vocabulary(&mut r).unwrap(), &prompts)
        } else {
            fields::pieces(&crate::gguf::vocabulary(&mut r, &mapped).unwrap(), &prompts)
        };
        println!("owned={old} vocabulary_us={}", start.elapsed().as_micros());
        map
    };
    let map = match std::env::var("QROX_TEST_VOCAB").as_deref() {
        Ok("owned") => measure(true),
        Ok("mapped") => measure(false),
        _ => {
            let map = measure(false);
            assert_eq!(map, measure(true));
            map
        }
    };
    replay_online_fields(&prompts[0], &outputs[0], &map);
    for enabled in [false, true] {
        let mut times = vec![];
        for _ in 0..101 {
            let mut rows = prompts.clone();
            let start = Instant::now();
            let plans = prompts
                .each_ref()
                .map(|p| enabled.then(|| fields::plan(p, &map)).flatten());
            let mut histogram = [0; 4];
            let mut pos = 1;
            let mut steps = 0;
            for i in 0..3 {
                rows[i].push(outputs[i][0]);
            }
            while pos < 64 {
                let proposals = if pos + 6 <= 64 {
                    let p: [_; 3] = std::array::from_fn(|i| {
                        plans[i]
                            .as_ref()
                            .and_then(|plan| fields::next(plan, &rows[i][prompts[i].len()..]))
                            .or_else(|| {
                                propose(
                                    &rows[i],
                                    prompts[i].len(),
                                    true,
                                    true,
                                    false,
                                    false,
                                    Some(&indices[i]),
                                )
                            })
                    });
                    histogram[p.iter().flatten().count()] += 1;
                    p.into_iter().collect::<Option<Vec<_>>>()
                } else {
                    None
                };
                if let Some(guesses) = proposals {
                    for (i, g) in guesses.into_iter().enumerate() {
                        rows[i].extend(g);
                        assert_eq!(
                            commit_draft::<6>(
                                &mut rows[i],
                                outputs[i][pos..pos + 6].try_into().unwrap()
                            ),
                            6
                        );
                    }
                    pos += 6;
                } else {
                    for i in 0..3 {
                        rows[i].push(outputs[i][pos]);
                    }
                    pos += 1;
                }
                steps += 1;
            }
            times.push(start.elapsed().as_micros());
            for i in 0..3 {
                assert_eq!(&rows[i][prompts[i].len()..], outputs[i]);
            }
            if times.len() == 101 {
                assert_eq!(steps, if enabled { 13 } else { 33 });
                times.sort_unstable();
                println!(
                    "fields={enabled} steps={steps} histogram={histogram:?} median_us={}",
                    times[50]
                );
            }
        }
    }
}

#[test]
fn long_draft_fallback_and_all_rejection_boundaries() {
    let ids = [99];
    assert_eq!(
        chain36(&ids, [1; 5], |row| (row.len() < 16).then_some([2; 5])),
        None
    );
    let guess = chain36(&ids, [1, 2, 3, 4, 5], |row| {
        Some(std::array::from_fn(|i| (row.len() + i) as u64))
    })
    .unwrap();
    for n in 0..36 {
        let mut row = ids.to_vec();
        row.extend(guess);
        let mut verified: [u64; 36] = std::array::from_fn(|i| 1 + i as u64);
        verified[n..].fill(77);
        assert_eq!(commit_draft(&mut row, verified), n + 1);
        assert_eq!(row[0], 99);
        assert_eq!(&row[1..], &verified[..=n]);
    }
}

#[test]
fn long_draft_replays_recorded_continuations() {
    for (case, start, matches) in [
        ("lookup-copy", 3, 35),
        ("lookup-cycle", 4, 34),
        ("parcel", 6, 0),
    ] {
        let read = |dir: &str| {
            tokens(
                &std::fs::read_to_string(format!("profiles/m1-qwen4/{dir}{case}.ids")).unwrap(),
                1,
            )
            .unwrap()
            .remove(0)
        };
        let mut row = read("");
        let out = read("replay/");
        let prompt = row.len();
        row.extend_from_slice(&out[..start]);
        let guess = chain36(&row, draft(&row).unwrap(), draft).unwrap();
        row.extend(guess);
        let kept = commit_draft::<36>(&mut row, out[start..start + 36].try_into().unwrap());
        assert_eq!(kept, matches + 1, "{case}");
        assert_eq!(row[prompt..], out[..start + kept]);
    }
}

#[test]
fn learned_seed_unlocks_record_copy_and_preserves_rejection_boundaries() {
    let mut row = tokens(include_str!("../../../profiles/m1-qwen4/parcel.ids"), 1)
        .unwrap()
        .remove(0);
    let gold = tokens(
        include_str!("../../../profiles/m1-qwen4/replay/parcel.ids"),
        1,
    )
    .unwrap()
    .remove(0);
    let prompt = row.len();
    row.push(gold[0]);
    let lookup = |r: &[u64]| record_draft(r, prompt, None);
    assert_eq!(lookup(&row), None);
    let candidates = chain(&row, gold[1..6].try_into().unwrap(), 36, lookup);
    assert_eq!(candidates, gold[1..36]);
    row.extend(candidates);
    for n in 0..36 {
        let mut trial = row.clone();
        let mut verified: [u64; 36] = gold[1..37].try_into().unwrap();
        verified[n] = 99;
        assert_eq!(commit_limit(&mut trial, verified, 36), (n + 1, n));
        assert_eq!(&trial[prompt + 1..], &verified[..=n]);
    }
}

#[test]
fn overlap_recovers_every_available_tile_within_budget() {
    for available in 5usize..=40 {
        let gold: Vec<u64> = (1..=available as u64).collect();
        for remaining in 6usize..=45 {
            let mut fills = 0;
            let tokens = chain_with_overlap(
                &[99],
                *gold.first_chunk().unwrap(),
                remaining,
                |row| gold.get(row.len() - 1..)?.first_chunk().copied(),
                Some(&mut fills),
            );
            let width = |n: usize| (n + 1).min(remaining).min(36) / 6 * 6;
            assert_eq!(tokens, gold[..width(available) - 1]);
            assert_eq!(
                fills,
                usize::from(width(available) > width(available / 5 * 5))
            );
        }
    }
}

#[test]
fn overlap_rejects_any_conflicting_token() {
    for n in [10usize, 15, 20, 25] {
        let overlap = 5 - ((n + 1).next_multiple_of(6) - (n + 1));
        for conflict in 0..overlap {
            let mut fills = 0;
            let mut calls = 0;
            let tokens = chain_with_overlap(
                &[99],
                [1; 5],
                36,
                |row| {
                    calls += 1;
                    let mut chunk = [1; 5];
                    if row.len() == n + 1 {
                        return None;
                    }
                    if row.len() == n + 1 - overlap {
                        chunk[conflict] = 2;
                    }
                    Some(chunk)
                },
                Some(&mut fills),
            );
            assert_eq!(tokens, vec![1; (n + 1) / 6 * 6 - 1]);
            assert_eq!((fills, calls), (0, n / 5 + 1));
        }
    }
}

#[test]
fn adaptive_chain_stops_at_complete_tiles() {
    for remaining in 6..=70 {
        for available in 1..=7 {
            let tokens = chain(&[99], [1, 2, 3, 4, 5], remaining, |row| {
                (row.len() <= available * 5)
                    .then(|| std::array::from_fn(|i| (row.len() + i) as u64))
            });
            let width = remaining.min(available * 5 + 1) / 6 * 6;
            assert_eq!(tokens, (1..width as u64).collect::<Vec<_>>());
        }
    }
}

#[cfg(qrox_blood)]
#[test]
#[ignore = "microbenchmark for the optional Blood matcher"]
fn profile_example() {
    use std::hint::black_box;
    let mut ids: Vec<u64> = include_str!("../../../profiles/m1-qwen4/parcel.ids")
        .split_whitespace()
        .map(|s| s.parse().unwrap())
        .collect();
    for len in [ids.len(), 956, 4127] {
        ids.splice(..0, 100000..100000 + (len - ids.len()) as u64);
        let expected = rust_example(&ids);
        assert_ne!(expected, 0);
        assert_eq!(example(&ids), expected);
        for blood in [false, true, true, false] {
            let f = if blood { example } else { rust_example };
            let now = std::time::Instant::now();
            for _ in 0..10000 {
                black_box(f(black_box(&ids)));
            }
            eprintln!(
                "tokens={len} blood={blood} ns={}",
                now.elapsed().as_nanos() / 10000
            );
        }
    }
}

#[test]
fn example_requires_unique_source_and_matching_wrapper() {
    let table = [90, 1, 2, 3, 4, 90, 5, 6, 7, 8, 90, 6, 7, 8, 9, 90];
    let mut prompt = table.to_vec();
    prompt.extend([50, 51, 1, 2, 3, 4, 52, 50, 51]);
    assert_eq!(
        example_plan(&prompt).unwrap(),
        [5, 6, 7, 8, 52, 50, 51, 6, 7, 8, 9]
    );
    assert_eq!(example_plan(&[table.as_slice(), &prompt].concat()), None);
    *prompt.last_mut().unwrap() = 53;
    assert_eq!(example_plan(&prompt), None);
}

#[test]
fn example_variable_widths() {
    for width in 0..=35 {
        let mut ids = vec![90, 1, 2, 3, 4, 90];
        ids.extend(std::iter::repeat_n(5, width));
        ids.extend([90, 6, 7, 8, 9, 90, 50, 51, 1, 2, 3, 4, 52, 50, 51]);
        assert_eq!(example(&ids), rust_example(&ids));
        let mut expected = vec![5; width];
        expected.extend([52, 50, 51, 6, 7, 8, 9]);
        assert_eq!(
            example_plan(&ids),
            (4..=32).contains(&width).then_some(expected)
        );
    }
}

#[test]
fn mtp_loss_pause_prices_only_uncovered_time() {
    let mut rate = DraftRate {
        loss_pause: true,
        bank_savings: true,
        ..Default::default()
    };
    let ms = Duration::from_millis;
    rate.plain(1, ms(10));
    // One good window earns 9 ms of credit.
    for _ in 0..3 {
        assert_eq!(rate.verify([2], ms(17)), 0);
    }
    assert_eq!(rate.saved_ns, 9e6);
    // One outlier alone cannot cause a pause. After two attempts the
    // uncovered cost is 20 ms or two scalar steps.
    assert_eq!(rate.verify([1], ms(39)), 0);
    assert_eq!(rate.scalar(1, ms(10), true), 40);
    assert_eq!(rate.saved_ns, 0.);
    assert_eq!(rate.verify([1], ms(100)), 0);
    assert_eq!(rate.verify([1], ms(100)), 96);
    for _ in 0..3 {
        assert_eq!(rate.verify([2], ms(10)), 0);
    }
    assert_eq!(rate.backoff, 0);
}

#[test]
fn early_rate_scales_loss_in_plain_steps() {
    let mut rate = DraftRate {
        early: true,
        ..Default::default()
    };
    rate.plain(6, Duration::from_millis(60));
    // At 10 ms per token, two 12-token batches need 240 ms plus
    // 60 ms excess to justify cutting short the observation window.
    assert_eq!(rate.verify([2; 6], Duration::from_millis(179)), 0);
    assert_eq!(
        rate.verify([1, 3, 1, 3, 1, 3], Duration::from_millis(121)),
        24
    );
    assert_eq!(rate.batches, 0);
    assert_eq!(rate.tokens, 0);
    assert_eq!(rate.verify_ns, 0.);
    assert_eq!(rate.verify([1; 6], Duration::from_millis(120)), 48);
    assert_eq!(rate.early_pauses, 2);
    assert_eq!(rate.pauses, 2);
}

#[test]
fn early_rate_requires_low_yield_and_an_observed_baseline() {
    let mut rate = DraftRate {
        early: true,
        ..Default::default()
    };
    assert_eq!(rate.verify([1], Duration::from_secs(1)), 0);
    rate.plain(1, Duration::from_millis(10));
    assert_eq!(rate.verify([6], Duration::from_secs(1)), 0);
    assert_eq!(rate.verify([1], Duration::from_millis(50)), 12);
    assert_eq!(rate.early_pauses, 0);
    for _ in 0..3 {
        assert_eq!(rate.verify([6], Duration::from_millis(30)), 0);
    }
    for expected in [24, 48, 96, 96] {
        assert_eq!(rate.verify([2], Duration::from_millis(50)), expected);
    }
    assert_eq!(rate.early_pauses, 4);
}

#[test]
fn draft_rate_prices_each_committed_row() {
    let mut rate = DraftRate::default();
    rate.plain(6, Duration::from_millis(60));
    // 31 useful tokens at 10ms each break even despite one early miss.
    for ms in [310, 310, 310, 311, 311] {
        assert_eq!(
            rate.verify([6, 6, 6, 6, 6, 1], Duration::from_millis(ms)),
            0
        );
    }
    assert_eq!(
        rate.verify([6, 6, 6, 6, 6, 1], Duration::from_millis(311)),
        12
    );
    assert_eq!(rate.pauses, 1);
}

#[test]
fn draft_rate_counts_committed_tokens_and_caps_backoff() {
    let mut rate = DraftRate::default();
    rate.plain(1, Duration::from_millis(10));
    for (tokens, pause) in [
        (6, 0),
        (2, 12),
        (1, 24),
        (1, 48),
        (1, 96),
        (1, 96),
        (6, 0),
        (2, 12),
    ] {
        for expected in [0, 0, pause] {
            assert_eq!(rate.verify([tokens], Duration::from_millis(30)), expected);
        }
    }
    assert_eq!(rate.pauses, 6);
}

#[test]
fn wide_retry_budget() {
    for (enabled, recover) in [(false, false), (false, true), (true, false), (true, true)] {
        let mut w = DraftWindow::new(enabled, recover);
        assert_eq!(w.cap, if enabled { 36 } else { 6 });
        for retry in 0..4 {
            w.observe(w.cap, 1);
            for keep in [6, 2, 6] {
                w.observe(6, keep);
                assert_eq!(w.cap, 6);
            }
            w.observe(6, 6);
            if enabled && recover && retry < 2 {
                assert_eq!(w.cap, 12);
                w.observe(6, 6);
                assert_eq!(w.cap, 12);
                w.observe(12, 12);
                assert_eq!(w.cap, 24);
                w.observe(24, 24);
                assert_eq!(w.cap, 36);
            } else {
                assert_eq!(w.cap, 6);
            }
        }
    }
}

#[test]
fn periodic_retry_requires_equal_intervals_and_short_hits() {
    let mut w = DraftWindow::new(true, true);
    for len in [1, 50, 99] {
        w.record(36, 1, len);
        assert_eq!(w.cap, 6);
        w.record(6, 6, len + 6);
        assert_eq!(w.cap, 6);
        w.record(6, 6, len + 12);
        if len < 99 {
            assert_eq!(w.cap, 12);
            w.record(12, 12, len + 24);
            w.record(24, 24, len + 48);
        }
        assert_eq!(w.cap, 36);
    }
    assert_eq!(w.limit(136), 12);
    assert_eq!(w.limit(147), 6);
    assert_eq!(w.limit(148), 36);
    w.record(36, 1, 149);
    for len in [155, 161, 167] {
        w.record(6, 6, len);
    }
    assert_eq!(w.cap, 6);
}

#[test]
fn wide_retry_requires_committed_substitutions() {
    let plan: Vec<u64> = (0..100).collect();
    let mut row = plan[..72].to_vec();
    let mut w = DraftWindow::new(true, true);
    for end in [24, 48, 72] {
        row[end - 1] += 100;
        w.record(if end == 24 { 36 } else { 6 }, 2, 956 + end);
        if end < 72 {
            assert_eq!(w.after_field(&plan, &row[..end], 956), None);
        }
    }
    let guess = w.after_field(&plan, &row, 956).unwrap();
    assert_eq!(guess, [72, 73, 74, 75, 76]);
    assert_eq!(w.after_field(&plan[..76], &row, 956), None);
    assert_eq!(w.after_field(&plan, &row, 957), None);
    for i in 39..53 {
        let mut bad = row.clone();
        bad[i] = if i == 47 { plan[i] } else { 111 };
        assert_eq!(w.after_field(&plan, &bad, 956), None);
    }
    // A longer-than-expected replacement must be corrected by the verifier.
    row.extend(guess);
    let actual = [101, 73, 74, 75, 76, 77];
    assert_eq!(commit_limit(&mut row, actual, 6), (1, 0));
    assert_eq!(row.len(), 73);
    assert_eq!(row[72], 101);
    w.record(6, 1, 956 + row.len());
    assert!(!w.periodic);
    assert_eq!(w.after_field(&plan, &row, 956), None);
}

#[test]
fn wide_retry_aligned_bonus_and_late_rejection() {
    let plan: Vec<u64> = (0..300).collect();
    let mut row = vec![888; 956];
    row.extend_from_slice(&plan[..192]);
    let mut w = DraftWindow::new(true, true);
    for end in [48, 96, 144, 192] {
        row[956 + end - 1] = 999;
        w.record(36, 3, 956 + end);
    }
    let first = plan[192..197].try_into().unwrap();
    let repeat =
        |w: &DraftWindow, row: &[u64], limit| w.repeat_field(&plan, &row[956..], 956, first, limit);
    assert_eq!(repeat(&w, &row, 11), None);
    assert_eq!(repeat(&w, &row, 17).unwrap(), plan[192..203]);
    for i in [95, 131, 179] {
        let mut bad = row.clone();
        bad[956 + i] = if i == 95 { plan[i] } else { 999 };
        assert_eq!(repeat(&w, &bad, 36), None);
    }
    let guesses = repeat(&w, &row, 36).unwrap();
    assert_eq!(guesses, plan[192..227]);
    let mut bad = row.clone();
    bad.extend_from_slice(&guesses);
    let mut actual: [u64; 36] = plan[192..228].try_into().unwrap();
    actual[34] = 1111;
    assert_eq!(commit_limit(&mut bad, actual, 36), (35, 34));
    assert_eq!(&bad[956 + 192..], &actual[..35]);
    row.extend(guesses);
    assert_eq!(
        commit_limit::<36>(&mut row, plan[192..228].try_into().unwrap(), 36),
        (36, 35)
    );
    w.record_plan(36, 36, &row, 956, std::iter::once(plan.as_slice()));
    assert_eq!(w.limit(row.len()), 12);
    row.extend_from_slice(&plan[228..239]);
    let mut last: [u64; 12] = plan[228..240].try_into().unwrap();
    last[11] = 1000;
    assert_eq!(commit_limit(&mut row, last, 12), (12, 11));
    w.record_plan(12, 12, &row, 956, std::iter::once(plan.as_slice()));
    assert_eq!(w.last_miss, Some(956 + 240));
    assert_eq!(
        w.after_field(&plan, &row[956..], 956).unwrap(),
        plan[240..245]
    );
}

#[test]
fn replay_wide_retry() {
    let saved = tokens(
        include_str!("../../../profiles/m1-qwen4/replay/parcel.ids"),
        1,
    )
    .unwrap()
    .remove(0);
    let plan: Vec<_> = saved.iter().copied().cycle().take(906).collect();
    let run = |out: &[u64], recover, replenish, bridge: usize| {
        let mut w = DraftWindow::new(true, recover);
        w.track_misses &= replenish;
        let mut row = vec![out[0]];
        let mut resume = 0;
        let mut stats = [0usize; 3];
        while row.len() < out.len() {
            let n = row.len();
            stats[0] += 1;
            let limit = w.limit(n).min(out.len() - n);
            let candidate = |ids: &[u64]| {
                if bridge >= 2 {
                    if let Some(next) = w.after_field(&plan, ids, 0) {
                        return Some(next);
                    }
                }
                fields::candidate(&plan, ids, n < resume, true, false)
            };
            if let Some(first) = candidate(&row).filter(|_| limit >= 6) {
                let guesses = (bridge == 3)
                    .then(|| w.repeat_field(&plan, &row, 0, first, out.len() - n))
                    .flatten()
                    .unwrap_or_else(|| chain(&row, first, limit, candidate));
                let width = guesses.len() + 1;
                row.extend(guesses);
                macro_rules! verify {
                    ($k:literal) => {
                        commit_limit::<$k>(&mut row, out[n..n + $k].try_into().unwrap(), $k).0
                    };
                }
                let keep = match width {
                    6 => verify!(6),
                    12 => verify!(12),
                    18 => verify!(18),
                    24 => verify!(24),
                    30 => verify!(30),
                    36 => verify!(36),
                    _ => unreachable!(),
                };
                stats[1] += width - keep;
                stats[2] += usize::from(width > 6);
                if bridge == 3 {
                    w.record_plan(width, keep, &row, 0, std::iter::once(plan.as_slice()));
                } else {
                    w.record(width, keep, row.len());
                }
                if keep < width {
                    resume = row.len() + 9;
                }
            } else {
                w.streak = 0;
                row.push(out[n]);
            }
        }
        assert_eq!(row, out);
        stats
    };
    assert_eq!(run(&plan, false, false, 0), run(&plan, true, true, 3));
    for gap in [48, 96, 144, 216, 217] {
        let mut totals = [[0; 3]; 4];
        for offset in 0..gap {
            let mut out = plan.clone();
            for i in (offset..out.len()).step_by(gap) {
                out[i] = 42;
            }
            for (k, total) in totals.iter_mut().enumerate() {
                for (sum, v) in total.iter_mut().zip(run(&out, true, k >= 1, k)) {
                    *sum += v;
                }
            }
        }
        println!("gap={gap} fixed/replenish/bridge/repeat {totals:?}");
        if gap % 6 == 0 {
            assert!(totals[3][0] < totals[2][0]);
            assert!(totals[3][1] <= totals[2][1]);
        } else {
            assert_eq!(totals[3], totals[2]);
        }
        assert!(totals[2][0] < totals[1][0]);
        assert_eq!(totals[2][1..], totals[1][1..]);
        assert!(totals[1][0] < totals[0][0]);
        assert!(totals[1][1] < totals[0][1]);
    }
    for base in [12, 48, 96, 144] {
        let mut totals = [[0; 3]; 4];
        for seed in 1..=100u32 {
            let mut out = plan.clone();
            let mut rng = seed;
            let mut i = 0;
            loop {
                rng = rng.wrapping_mul(1664525).wrapping_add(1013904223);
                i += base / 2 + (rng >> 12) as usize % base;
                if i >= out.len() {
                    break;
                }
                out[i] = 42;
            }
            for (k, total) in totals.iter_mut().enumerate() {
                for (sum, v) in total.iter_mut().zip(run(&out, true, k >= 1, k)) {
                    *sum += v;
                }
            }
        }
        println!("irregular={base} fixed/replenish/bridge/repeat {totals:?}");
        assert!(totals[3][0] <= totals[2][0]);
        assert!(totals[3][1] * 100 <= totals[2][1] * 101);
        assert!(totals[2][0] <= totals[1][0]);
        assert_eq!(totals[2][1..], totals[1][1..]);
        // Limit increases in calls and total evaluated positions to 1%.
        assert!(totals[1][0] * 100 <= totals[0][0] * 101);
        assert!(totals[1][1] * 100 <= totals[0][1] * 101 + 100 * (plan.len() - 1));
    }
    for edit in ["insert", "delete", "replace"] {
        let mut totals = [[0; 3]; 2];
        for i in (0..plan.len()).step_by(11) {
            let mut out = plan.clone();
            match edit {
                "insert" => out.insert(i, 42),
                "delete" => {
                    out.remove(i);
                }
                _ => out[i] = 42,
            }
            for (k, total) in totals.iter_mut().enumerate() {
                for (sum, v) in total.iter_mut().zip(run(&out, k == 1, true, 3)) {
                    *sum += v;
                }
            }
        }
        println!("{edit} {totals:?}");
        assert!(totals[1][0] < totals[0][0]);
        assert_eq!(totals[1][1], totals[0][1]);
    }
}

#[test]
fn replay_plan_edits() {
    let read = |file: &str| {
        tokens(
            &std::fs::read_to_string(format!("profiles/m1-qwen4/{file}parcel.ids")).unwrap(),
            1,
        )
        .unwrap()
        .remove(0)
    };
    let prompt = read("");
    let saved = read("replay/");
    let plan = example_plan(&prompt).unwrap();
    let index = PromptIndex::new(&prompt);
    let run = |output: &[u64], mode: usize| {
        let mut row = prompt.clone();
        row.push(output[0]);
        let mut resume = 0;
        let mut stats = [0usize; 3];
        let mut n = 1;
        while n < output.len() {
            let generated = &row[prompt.len()..];
            let guess = (n + 6 <= output.len())
                .then(|| {
                    if n < resume && mode == 0 {
                        return None;
                    }
                    let planned = if mode != 0 {
                        fields::candidate(&plan, generated, n < resume, mode >= 2, mode == 3)
                    } else {
                        plan.strip_prefix(generated)
                            .and_then(|rest| rest.first_chunk().copied())
                    };
                    if n < resume {
                        return planned;
                    }
                    planned.or_else(|| {
                        propose(&row, prompt.len(), false, false, false, false, Some(&index))
                    })
                })
                .flatten();
            stats[0] += 1;
            if let Some(g) = guess {
                row.extend(g);
                let (keep, accepted) =
                    commit_limit::<6>(&mut row, output[n..n + 6].try_into().unwrap(), 6);
                stats[1] += 5;
                stats[2] += accepted;
                n += keep;
                if keep < 6 {
                    resume = n + 9;
                }
            } else {
                row.push(output[n]);
                n += 1;
            }
        }
        assert_eq!(&row[prompt.len()..], output);
        stats
    };
    assert_eq!(run(&saved, 0), run(&saved, 1));
    assert_eq!(run(&saved, 1), run(&saved, 2));
    println!("unchanged {:?}", run(&saved, 1));
    assert_eq!(run(&saved, 2), run(&saved, 3));
    for edit in ["insert", "delete", "replace", "twice"] {
        let mut stats = [[0usize; 3]; 2];
        for width in 2..=5 {
            for pos in 0..=saved.len() - width {
                let mut y = saved.clone();
                match edit {
                    "insert" => {
                        y.splice(pos..pos, vec![99999; width]);
                    }
                    "delete" => {
                        y.drain(pos..pos + width);
                    }
                    _ => {
                        y[pos..pos + width].fill(99999);
                        if edit == "twice" {
                            let second = (pos + 27) % (saved.len() - width + 1);
                            y[second..second + width].fill(99998);
                        }
                    }
                }
                for (i, total) in stats.iter_mut().enumerate() {
                    for (sum, x) in total.iter_mut().zip(run(&y, i + 2)) {
                        *sum += x;
                    }
                }
            }
        }
        println!("parcel span {edit} calls/drafted/hits {stats:?}");
        assert!(stats[1][0] < stats[0][0]);
    }
    for edit in ["insert", "delete", "replace"] {
        let mut totals = [[0; 3]; 3];
        for i in 0..saved.len() {
            let mut output = saved.clone();
            match edit {
                "insert" => output.insert(i, 15),
                "delete" => {
                    output.remove(i);
                }
                _ => output[i] = if output[i] == 15 { 16 } else { 15 },
            }
            for (k, total) in totals.iter_mut().enumerate() {
                for (sum, value) in total.iter_mut().zip(run(&output, k)) {
                    *sum += value;
                }
            }
        }
        println!("{edit} {totals:?}");
        assert!(totals[1][0] < totals[0][0]);
        assert!(totals[2][0] < totals[1][0]);
    }
}

#[test]
#[ignore = "requires QROX_FIRST_SHARD"]
fn profile_temporal6() {
    rayon::ThreadPoolBuilder::new()
        .num_threads(4)
        .stack_size(16 << 20)
        .build()
        .unwrap()
        .install(|| {
            let mut r =
                BufReader::new(File::open(std::env::var_os("QROX_FIRST_SHARD").unwrap()).unwrap());
            let idx = Index::scan(&mut r).unwrap();
            let m = Linear::<gdn::Layer>::load(&mut r, &idx, 0).unwrap();
            let mut caches: [[gdn::Cache; 6]; 2] = Default::default();
            for (i, group) in caches.iter_mut().enumerate() {
                for c in group {
                    c.set_fusion(true);
                    c.temporal = i == 1;
                    c.stripe = true;
                }
            }
            for (columns, len) in [(36, 6), (120, 20), (240, 40)] {
                let mut times = [vec![], vec![]];
                for rep in 0..10 {
                    let tile: Vec<Position<6>> = samples()
                        .into_iter()
                        .cycle()
                        .skip(rep)
                        .take(len)
                        .map(|x| (x.try_into().unwrap(), [[0.; 2048]; 6]))
                        .collect();
                    let mut pair = [tile.clone(), tile];
                    for j in 0..2 {
                        let i = (rep + j) % 2;
                        let mut stages = [Duration::ZERO; 3];
                        let start = Instant::now();
                        tile_block(
                            &m,
                            &mut caches[i],
                            &mut pair[i],
                            &mut stages,
                            Schedule::Grouped { parallel_mix: true },
                            columns,
                            true,
                            false,
                            i == 1,
                            None,
                        );
                        if rep >= 2 {
                            times[i].push((start.elapsed().as_micros(), stages[1].as_micros()));
                        }
                    }
                    assert!(pair[0] == pair[1], "columns={columns}");
                }
                let summary = times.map(|t| {
                    [false, true].map(|gdn| {
                        let mut v: Vec<_> =
                            t.iter().map(|&(a, b)| if gdn { b } else { a }).collect();
                        v.sort_unstable();
                        (v[3] + v[4]) / 2
                    })
                });
                println!(
                    "columns={columns} [layer_us,gdn_us] baseline={:?} temporal6={:?}",
                    summary[0], summary[1]
                );
            }
        });
}

#[test]
fn catchup_needs_one_laggard_and_room_for_verification() {
    assert_eq!(catchup_slot([8], true, 0), None);
    assert_eq!(catchup_slot([8; 6], true, 0), None);
    assert_eq!(catchup_slot([9, 9, 4, 7, 6, 4], true, 0), None);
    assert_eq!(catchup_slot([9, 8, 3, 7, 6, 4], true, 0), None);
    for lane in 0..6 {
        let mut left = [4; 6];
        left[lane] += 1;
        assert_eq!(catchup_slot(left, true, 0), Some(lane));
        assert_eq!(catchup_slot(left, false, 0), None);
        assert_eq!(catchup_slot(left, true, 2), None);
        assert_eq!(catchup_slot(left, true, 1), Some(lane));
    }
}

#[test]
fn grouped_tail_limits_padding() {
    assert!(!group_tail([true], true, 0, true));
    for mask in 0u32..64 {
        let done: [bool; 6] = std::array::from_fn(|i| mask & (1 << i) != 0);
        for four in [false, true] {
            assert!(!group_tail(done, false, 0, four));
            assert!(!group_tail(done, true, 5, four));
            assert_eq!(
                group_tail(done, true, 4, four),
                mask.count_ones() == 1 || (four && mask.count_ones() == 2)
            );
        }
    }
}

#[test]
fn skew_budgets_pad_at_most_one_lane() {
    for i in 0..6 {
        for j in 1..6 {
            let mut left = [9, 8, 7, 6, 5, 4];
            left.rotate_left(i);
            left[i] = j;
            let common = *left.iter().min().unwrap();
            assert_eq!(tail_budgets(left, false), [common; 6]);
            let take = tail_budgets(left, true);
            let width = *take.iter().max().unwrap();
            assert!((common..=6).contains(&width));
            assert!(take.iter().filter(|&&n| n < width).count() <= 1);
            assert_eq!(take, left.map(|v| v.min(width)));
        }
    }
    assert_eq!(tail_budgets([2, 6, 6, 6, 6, 6], true), [2, 6, 6, 6, 6, 6]);
    assert_eq!(tail_budgets([2, 6, 6, 6, 6, 2], true), [2; 6]);
}

#[test]
fn replay_six_plan_edits() {
    let prompts = tokens(include_str!("../../../profiles/m1-qwen4/parcel6.ids"), 6).unwrap();
    let saved = tokens(
        include_str!("../../../profiles/m1-qwen4/replay/parcel6.ids"),
        6,
    )
    .unwrap();
    let plans = prompts
        .iter()
        .map(|p| example_plan(p).unwrap())
        .collect::<Vec<_>>();
    let measure = |outputs: &[Vec<u64>], early, min_width, extend, span, catch| {
        let count = outputs[0].len();
        let mut rows = prompts.clone();
        for (row, y) in rows.iter_mut().zip(outputs) {
            row.push(y[0]);
        }
        let mut until = 0;
        // Scalar six-lane calls, joint verifications, single-lane steps, verified positions.
        let mut calls = [0usize; 4];
        loop {
            let n: [usize; 6] = std::array::from_fn(|i| rows[i].len() - prompts[i].len());
            let pos = *n.iter().min().unwrap();
            let left = count - n.iter().max().unwrap();
            if left == 0 {
                for i in 0..6 {
                    calls[2] += count - n[i];
                    rows[i].extend_from_slice(&outputs[i][n[i]..]);
                    assert_eq!(&rows[i][prompts[i].len()..], outputs[i]);
                }
                return calls;
            }
            let budgets = tail_budgets(n.map(|x| count - x), extend);
            let width = *budgets.iter().max().unwrap();
            let guesses = (width >= min_width)
                .then(|| {
                    (0..6)
                        .map(|i| {
                            let waiting = pos < until;
                            fields::candidate(
                                &plans[i],
                                &rows[i][prompts[i].len()..],
                                waiting,
                                early,
                                span,
                            )
                            .or_else(|| {
                                if waiting {
                                    None
                                } else {
                                    draft(&rows[i])
                                }
                            })
                        })
                        .collect::<Option<Vec<_>>>()
                })
                .flatten();
            if let Some(guesses) = guesses {
                calls[1] += 1;

                calls[3] += 6 * width;
                let mut advance = width;
                for (i, g) in guesses.into_iter().enumerate() {
                    rows[i].extend(g);
                    let mut verified = [0; 6];
                    let budget = budgets[i];
                    verified[..budget].copy_from_slice(&outputs[i][n[i]..n[i] + budget]);
                    advance = advance.min(commit_limit(&mut rows[i], verified, budget).0);
                }
                if advance < width {
                    until = pos + advance + 9;
                }
            } else if let Some(i) =
                catchup_slot(n.map(|x| count - x), min_width < 6, 0).filter(|_| catch)
            {
                rows[i].push(outputs[i][n[i]]);
                calls[2] += 1;
            } else {
                calls[0] += 1;
                for i in 0..6 {
                    rows[i].push(outputs[i][n[i]]);
                }
            }
        }
    };
    for left in [2, 3] {
        let mut totals = [[0usize; 4]; 2];
        for cycles in 0..=5 {
            let count = 1 + cycles * 6 + left;
            let outputs = saved
                .iter()
                .map(|row| row[..count].to_vec())
                .collect::<Vec<_>>();
            for (total, limit) in totals.iter_mut().zip([4, 2]) {
                let calls = measure(&outputs, true, limit, true, true, true);
                assert_eq!(calls[0] * 6 + calls[2] + calls[3], (count - 1) * 6);
                for (dst, n) in total.iter_mut().zip(calls) {
                    *dst += n;
                }
            }
        }
        println!("six short left={left} {totals:?}");
        assert_eq!(totals[0][0], left * 6);
        assert_eq!(totals[1][0], 0);
        assert_eq!(totals[1][1], totals[0][1] + 6);
    }
    let run = |outputs: &[Vec<u64>], early, tail, extend, span, catch| {
        measure(
            outputs,
            early,
            if tail { 4 } else { 6 },
            extend,
            span,
            catch,
        )
    };
    assert_eq!(
        run(&saved, false, true, false, false, false),
        run(&saved, true, true, true, false, true)
    );
    for digits_only in [false, true] {
        let mut cases = 0;
        let mut span_stats = [[0usize; 4]; 3];
        for lane in 0..6 {
            for width in 2..=5 {
                for pos in 0..=36 - width {
                    let mut y = saved.clone();
                    let edited = &mut y[lane][pos..pos + width];
                    if digits_only {
                        if !edited.iter().all(|v| (15..=24).contains(v)) {
                            continue;
                        }
                        for v in edited {
                            *v = 15 + (*v - 14) % 10;
                        }
                    } else {
                        edited.fill(99999);
                    }
                    cases += 1;
                    for (i, total) in span_stats.iter_mut().enumerate() {
                        for (sum, x) in
                            total
                                .iter_mut()
                                .zip(run(&y, true, true, true, i > 0, i == 2))
                        {
                            *sum += x;
                        }
                    }
                }
            }
        }
        let positions = |[batch, _, single, verified]: [usize; 4]| batch * 6 + single + verified;
        assert_eq!(positions(span_stats[1]), positions(span_stats[2]));
        assert!(
            span_stats[2][..3].iter().sum::<usize>() < span_stats[1][..3].iter().sum::<usize>()
        );
        println!("parcel six span digits={digits_only} cases={cases} {span_stats:?}");
        assert!(
            span_stats[1][..3].iter().sum::<usize>() < span_stats[0][..3].iter().sum::<usize>()
        );
    }
    let mut totals = [[0usize; 4]; 4];
    for lane in 0..6 {
        for pos in 0..36 {
            let mut y = saved.clone();
            y[lane][pos] = if y[lane][pos] == 15 { 16 } else { 15 };
            for (i, sum) in totals.iter_mut().enumerate() {
                for (dst, value) in
                    sum.iter_mut()
                        .zip(run(&y, i >= 1, i >= 2, i == 3, false, false))
                {
                    *dst += value;
                }
            }
        }
    }
    println!("six_replacements={totals:?}");
    assert_eq!(totals[2], totals[3]);
    for late in [1, 3, 5] {
        let mut stats = [[0usize; 4]; 2];
        for pos in 0..36 {
            let mut y = saved.clone();
            for row in &mut y[..late] {
                row[pos] = if row[pos] == 15 { 16 } else { 15 };
            }
            for (i, sum) in stats.iter_mut().enumerate() {
                for (dst, value) in sum
                    .iter_mut()
                    .zip(run(&y, true, true, i == 1, false, false))
                {
                    *dst += value;
                }
            }
        }
        println!("late={late} {stats:?}");
        if late == 5 {
            assert!(stats[1][2] < stats[0][2]);
            assert!(stats[1][..3].iter().sum::<usize>() < stats[0][..3].iter().sum::<usize>());
        } else {
            assert_eq!(stats[1], stats[0]);
        }
    }
    assert!(totals[1][..3].iter().sum::<usize>() < totals[0][..3].iter().sum::<usize>());
}

#[test]
#[ignore = "requires the first Qwen4 shard"]
fn profile_wide_retry() {
    measure_retry(false);
}

#[test]
#[ignore = "requires the first Qwen4 shard"]
fn profile_aligned_fields() {
    measure_retry(true);
}

#[cfg(test)]
fn measure_retry(aligned: bool) {
    let positions = if aligned { 48 } else { 120 };
    rayon::ThreadPoolBuilder::new()
        .num_threads(4)
        .stack_size(16 << 20)
        .build()
        .unwrap()
        .install(|| {
            let mut r =
                BufReader::new(File::open(std::env::var_os("QROX_FIRST_SHARD").unwrap()).unwrap());
            let idx = Index::scan(&mut r).unwrap();
            let m = Linear::<gdn::Layer>::load(&mut r, &idx, 0).unwrap();
            let mut times = [vec![], vec![]];
            for rep in 0..if aligned { 26 } else { 10 } {
                let tile: Vec<Position<1>> = samples()
                    .into_iter()
                    .flatten()
                    .cycle()
                    .skip(rep)
                    .take(positions)
                    .map(|x| ([x], [[0.; 2048]]))
                    .collect();
                let mut pair = [tile.clone(), tile];
                for j in 0..2 {
                    let i = (rep + j) % 2;
                    let mut cache = [gdn::Cache::default()];
                    cache[0].set_fusion(true);
                    // Recorded schedule for positions 241..289, gap 48, offset 0.
                    // The baseline discards the last three unverified positions.
                    let mut widths: &[usize] = if !aligned {
                        &[]
                    } else if i == 0 {
                        &[6, 1, 1, 1, 6, 6, 30]
                    } else {
                        &[36, 12]
                    };
                    if aligned && i == 0 {
                        pair[i].extend_from_within(..3);
                    }
                    let mut window = DraftWindow::new(true, i == 1);
                    window.observe(36, 1);
                    let mut pending = &mut pair[i][..];
                    let mut stages = [Duration::ZERO; 3];
                    let start = Instant::now();
                    while !pending.is_empty() {
                        let width = if aligned {
                            *widths.split_off_first().unwrap()
                        } else {
                            window.cap.min(pending.len())
                        };
                        let (batch, rest) = pending.split_at_mut(width);
                        if width == 1 {
                            m.step(&mut cache[0], &mut batch[0].0[0]);
                        } else {
                            tile_block(
                                &m,
                                &mut cache,
                                batch,
                                &mut stages,
                                Schedule::Grouped { parallel_mix: true },
                                if width == 6 { 0 } else { width },
                                false,
                                false,
                                false,
                                None,
                            );
                        }
                        pending = rest;
                        window.observe(width, width);
                    }
                    if rep >= 2 {
                        times[i].push(start.elapsed().as_micros());
                    }
                }
                assert!(
                    pair[0][..positions] == pair[1][..positions],
                    "residual mismatch"
                );
            }
            println!("{positions} positions, baseline/retry us {times:?}");
        });
}

#[test]
#[ignore = "requires the first Qwen4 shard"]
fn profile_skew() {
    rayon::ThreadPoolBuilder::new()
        .num_threads(4)
        .stack_size(16 << 20)
        .build()
        .unwrap()
        .install(|| {
            let mut r =
                BufReader::new(File::open(std::env::var_os("QROX_FIRST_SHARD").unwrap()).unwrap());
            let idx = Index::scan(&mut r).unwrap();
            let m = Linear::<gdn::Layer>::load(&mut r, &idx, 0).unwrap();
            for late in [1, 3, 5] {
                let mut times = [vec![], vec![]];
                for rep in 0..10 {
                    let tile: Vec<Position<6>> = samples()
                        .into_iter()
                        .cycle()
                        .skip(rep)
                        .take(6)
                        .map(|x| (x.try_into().unwrap(), [[0.; 2048]; 6]))
                        .collect();
                    let mut pair = [tile.clone(), tile];
                    for j in 0..2 {
                        let i = (rep + j) % 2;
                        let mut cache: [gdn::Cache; 6] = Default::default();
                        for c in &mut cache {
                            c.set_fusion(true);
                        }
                        let start = Instant::now();
                        let len = if i == 0 { 2 } else { 6 };
                        tile_block(
                            &m,
                            &mut cache,
                            &mut pair[i][..len],
                            &mut Default::default(),
                            Schedule::Grouped { parallel_mix: true },
                            if i == 0 { 0 } else { 36 },
                            false,
                            false,
                            false,
                            None,
                        );
                        if i == 0 {
                            for lane in 0..late {
                                for (x, _) in &mut pair[i][2..] {
                                    m.step(&mut cache[lane], &mut x[lane]);
                                }
                            }
                        }
                        if rep >= 2 {
                            times[i].push(start.elapsed().as_micros());
                        }
                    }
                    for t in 0..6 {
                        let lanes = if t < 2 { 6 } else { late };
                        assert!(
                            pair[0][t].0[..lanes] == pair[1][t].0[..lanes],
                            "late={late} t={t}"
                        );
                    }
                }
                println!("late={late} drain/skew us {times:?}");
            }
        });
}

#[test]
fn copy_source_requires_confirmed_continuation() {
    let mut row: Vec<u64> = (0..10).cycle().take(30).collect();
    assert!(CopySource::rejected(&row).is_none());
    row.push(198);
    let source = CopySource::rejected(&row).unwrap();
    row.extend([0, 1]);
    assert_eq!(source.resume(&row), None);
    row.push(2);
    assert_eq!(source.resume(&row), Some([3, 4, 5, 6, 7]));
    row.extend(3..9);
    assert_eq!(source.resume(&row), Some([9, 0, 1, 2, 3]));
    row.push(42);
    assert_eq!(source.resume(&row), None);
    row.truncate(30);
    row.extend([1, 2, 3]);
    assert_eq!(
        CopySource::rejected(&row[..31]).unwrap().resume(&row),
        Some([4, 5, 6, 7, 8])
    );
    row.truncate(30);
    row.extend([42, 1, 2, 3]);
    assert_eq!(
        CopySource::rejected(&row[..31]).unwrap().resume(&row),
        Some([4, 5, 6, 7, 8])
    );
    // Either insertion or replacement fits, but they predict different IDs.
    let ambiguous = [0, 0, 0, 0, 1, 2, 3, 4, 5, 9, 0, 0, 0];
    assert_eq!(CopySource { start: 0, end: 9 }.resume(&ambiguous), None);
}

#[test]
fn copy_span_rejects_ambiguous_and_short_suffixes() {
    let source = CopySource { start: 0, end: 10 };
    let mut row: Vec<u64> = (0..10).collect();
    row.extend([91, 92, 93, 4, 5]);
    assert_eq!(source.resume_span(&row), None);
    row.push(6);
    assert_eq!(source.resume(&row), None);
    assert_eq!(source.resume_span(&row), Some([7, 8, 9, 0, 1]));
    row.extend([7, 8, 9, 0]);
    assert_eq!(source.resume_span(&row), None);
    let ambiguous = [1, 2, 3, 4, 1, 2, 3, 5, 6, 7, 91, 92, 1, 2, 3];
    assert_eq!(source.resume_span(&ambiguous), None);
}

#[test]
fn replay_copy_resync() {
    for name in [
        "lookup-cycle",
        "lookup-copy",
        "lookup-format",
        "story",
        "parcel",
        "variable",
    ] {
        let read = |dir: &str| {
            tokens(
                &std::fs::read_to_string(format!("profiles/m1-qwen4/{dir}{name}.ids")).unwrap(),
                1,
            )
            .unwrap()
            .remove(0)
        };
        let prompt = read("");
        let saved = read("replay/");
        let replay = |outputs: &[&[u64]], enabled: bool, span: bool| {
            let mut rows = vec![prompt.clone(); outputs.len()];
            for (row, out) in rows.iter_mut().zip(outputs) {
                row.push(out[0]);
            }
            let mut recovery = vec![CopyRecovery::Ready; outputs.len()];
            let mut until = 0;
            let mut stats = [0usize; 3];
            loop {
                let pos = rows.iter().map(|r| r.len() - prompt.len()).min().unwrap();
                let left = rows
                    .iter()
                    .zip(outputs)
                    .map(|(r, o)| o.len() - (r.len() - prompt.len()))
                    .min()
                    .unwrap();
                if left == 0 {
                    break;
                }
                let guesses = (left >= 6)
                    .then(|| {
                        rows.iter()
                            .zip(&recovery)
                            .map(|(row, &state)| {
                                if pos >= until {
                                    draft(row)
                                } else if enabled {
                                    state.candidate(row, span, || draft(row))
                                } else {
                                    None
                                }
                            })
                            .collect::<Option<Vec<_>>>()
                    })
                    .flatten();
                stats[0] += 1;
                stats[1] += rows.len();
                if let Some(guesses) = guesses {
                    stats[1] += 5 * rows.len();
                    recovery.fill(CopyRecovery::Ready);
                    until = 0;
                    let mut advance = 6;
                    for (i, g) in guesses.into_iter().enumerate() {
                        let row = &mut rows[i];
                        let n = row.len() - prompt.len();
                        row.extend(g);
                        let (keep, hits) =
                            commit_limit::<6>(row, outputs[i][n..n + 6].try_into().unwrap(), 6);
                        stats[2] += hits;
                        advance = advance.min(keep);
                        if keep < 6 && enabled {
                            recovery[i] = CopyRecovery::Rejected(CopySource::rejected(row));
                        }
                    }
                    if advance < 6 {
                        until = pos + advance + 9;
                    }
                } else {
                    for (row, out) in rows.iter_mut().zip(outputs) {
                        row.push(out[row.len() - prompt.len()]);
                    }
                }
            }
            for (row, out) in rows.iter_mut().zip(outputs) {
                let tail = &out[row.len() - prompt.len()..];
                stats[0] += tail.len();
                stats[1] += tail.len();
                row.extend_from_slice(tail);
                assert_eq!(&row[prompt.len()..], *out);
            }
            stats
        };
        let run = |out: &[u64], enabled| replay(&[out], enabled, false);
        if name == "lookup-copy" {
            let mut totals = [[0usize; 3]; 2];
            for i in 1..saved.len() {
                let mut changed = saved.clone();
                changed[i] = 99999;
                let mut lanes = [saved.as_slice(); 6];
                lanes[i % 6] = &changed;
                for (j, total) in totals.iter_mut().enumerate() {
                    for (sum, x) in total.iter_mut().zip(replay(&lanes, j == 1, false)) {
                        *sum += x;
                    }
                }
            }
            println!("six mixed calls including drains/positions/hits {totals:?}");
            assert!(totals[1][0] < totals[0][0]);
        }
        for size in [1, 6] {
            let mut totals = [[0usize; 3]; 2];
            let mut outcomes = [0usize; 3];
            for width in 2..=5 {
                for i in 1..=saved.len() - width {
                    let mut changed = saved.clone();
                    changed[i..i + width].fill(99999);
                    let mut lanes = vec![saved.as_slice(); size];
                    lanes[i % size] = &changed;
                    let pair = [replay(&lanes, true, false), replay(&lanes, true, true)];
                    outcomes[match pair[1][0].cmp(&pair[0][0]) {
                        std::cmp::Ordering::Less => 0,
                        std::cmp::Ordering::Equal => 1,
                        std::cmp::Ordering::Greater => 2,
                    }] += 1;
                    for (total, sample) in totals.iter_mut().zip(pair) {
                        for (sum, x) in total.iter_mut().zip(sample) {
                            *sum += x;
                        }
                    }
                }
            }
            println!("{name} span n={size} {totals:?} wins/ties/losses {outcomes:?}");
            if name == "lookup-copy" {
                assert!(totals[1][0] < totals[0][0]);
            }
        }
        let base = run(&saved, false);
        let new = run(&saved, true);
        println!("{name} recorded calls/positions/hits {base:?} -> {new:?}");
        assert!(new[0] <= base[0]);
        if !matches!(name, "lookup-copy" | "lookup-cycle") {
            continue;
        }
        let mut totals = [[0usize; 3]; 2];
        let mut outcomes = [0usize; 3];
        for i in 1..saved.len() {
            for edit in 0..3 {
                let mut out = saved.clone();
                match edit {
                    0 => out.insert(i, 99999),
                    1 => {
                        out.remove(i);
                    }
                    _ => out[i] = 99999,
                }
                let pair = [run(&out, false), run(&out, true)];
                outcomes[if pair[1][0] < pair[0][0] {
                    0
                } else if pair[1][0] == pair[0][0] {
                    1
                } else {
                    2
                }] += 1;
                for (total, sample) in totals.iter_mut().zip(pair) {
                    for (sum, x) in total.iter_mut().zip(sample) {
                        *sum += x;
                    }
                }
            }
        }
        println!("{name} edited {totals:?} wins/ties/losses {outcomes:?}");
        assert!(totals[1][0] < totals[0][0]);
    }
}

#[test]
#[ignore = "requires the first Qwen4 shard"]
fn profile_copy_resync() {
    rayon::ThreadPoolBuilder::new()
        .num_threads(4)
        .stack_size(16 << 20)
        .build()
        .unwrap()
        .install(|| {
            let mut r =
                BufReader::new(File::open(std::env::var_os("QROX_FIRST_SHARD").unwrap()).unwrap());
            let idx = Index::scan(&mut r).unwrap();
            let m = Linear::<gdn::Layer>::load(&mut r, &idx, 0).unwrap();
            let mut times = [vec![], vec![]];
            for rep in 0..18 {
                let tile: Vec<Position<1>> = samples()
                    .into_iter()
                    .flatten()
                    .cycle()
                    .skip(rep)
                    .take(6)
                    .map(|x| ([x], [[0.; 2048]]))
                    .collect();
                let mut pair = [tile.clone(), tile];
                for j in 0..2 {
                    let i = (rep + j) % 2;
                    let mut cache = [gdn::Cache::default()];
                    cache[0].set_fusion(true);
                    let start = Instant::now();
                    if i == 0 {
                        for (x, _) in &mut pair[i] {
                            m.step(&mut cache[0], &mut x[0]);
                        }
                    } else {
                        tile_block(
                            &m,
                            &mut cache,
                            &mut pair[i],
                            &mut Default::default(),
                            Schedule::Grouped { parallel_mix: true },
                            0,
                            false,
                            false,
                            false,
                            None,
                        );
                    }
                    if rep >= 2 {
                        times[i].push(start.elapsed().as_micros());
                    }
                }
                assert!(pair[0] == pair[1], "residual mismatch");
            }
            println!("6 positions, scalar/resumed us {times:?}");
        });
}

#[cfg(test)]
fn replay_online_fields(input: &[u64], output: &[u64], map: &fields::Pieces) {
    // Move the worked record across the generation boundary. The target
    // suffix remains the same saved continuation, not a new model run.
    for moved in [3, 9, 16] {
        let n = input.len() - moved;
        let target = [&input[n..], output].concat();
        let run = |online| {
            let mut row = input[..n].to_vec();
            let index = PromptIndex::new(&row);
            let mut plan = fields::plan(&row, map);
            let mut scanned = 0;
            let mut example_scanned = 0;
            let mut calls = 0;
            let mut scored = 0;
            row.push(target[0]);
            while row.len() - n < target.len() {
                let pos = row.len() - n;
                if plan.is_none() {
                    plan = online_plan(&row, n, &mut example_scanned);
                    if online && plan.is_none() {
                        plan = fields::online(&row, n, &mut scanned, map);
                    }
                }
                let guess = plan
                    .as_ref()
                    .and_then(|p| fields::next(p, &row[n..]))
                    .or_else(|| propose(&row, n, true, true, false, false, Some(&index)));
                if let Some(g) = guess.filter(|_| pos + 6 <= target.len()) {
                    row.extend(g);
                    commit_draft::<6>(&mut row, target[pos..pos + 6].try_into().unwrap());
                    scored += 6;
                } else {
                    row.push(target[pos]);
                    scored += 1;
                }
                calls += 1;
            }
            assert_eq!(&row[n..], &target);
            (calls, scored)
        };
        let before = run(false);
        let after = run(true);
        println!("online moved={moved} {before:?} -> {after:?}");
        assert!(after.0 < before.0 && after.1 <= before.1);
    }
}

#[test]
fn bypass_cost_counts_against_speculation_only() {
    let mut rate = DraftRate::default();
    assert_eq!(rate.scalar(1, Duration::from_millis(10), false), 0);
    assert_eq!(rate.scalar(1, Duration::from_millis(14), true), 0);
    assert_eq!(rate.verify([2], Duration::from_millis(17)), 0);
    assert_eq!(rate.scalar(1, Duration::from_millis(13), true), 12);
    assert_eq!(rate.plain_ns, 10_000_000.);
    assert_eq!(rate.batches, 0);
    assert_eq!(rate.scalar(1, Duration::from_millis(18), false), 0);
    assert_eq!(rate.plain_ns, 11_000_000.);
}

#[test]
fn mtp_savings_are_bounded_and_spent_only_once() {
    let mut rate = DraftRate {
        bank_savings: true,
        early: true,
        ..Default::default()
    };
    rate.plain(1, Duration::from_millis(10));
    for _ in 0..3 {
        assert_eq!(rate.verify([5], Duration::from_millis(20)), 0);
    }
    assert_eq!(rate.saved_ns, 30_000_000.);
    // Even an early-stop sized loss fits in the previous savings.
    for _ in 0..3 {
        assert_eq!(rate.verify([1], Duration::from_millis(20)), 0);
    }
    assert_eq!(rate.covered_windows, 1);
    assert_eq!(rate.saved_ns, 0.);
    assert_eq!(rate.spent_ns, 30_000_000.);
    assert_eq!(rate.scalar(1, Duration::from_millis(20), true), 24);
    assert_eq!(rate.early_pauses, 1);
}

#[test]
fn mtp_savings_do_not_subsidize_cold_bypasses() {
    let mut rate = DraftRate {
        bank_savings: true,
        ..Default::default()
    };
    rate.plain(1, Duration::from_millis(10));
    for delay in [0, 0, 12, 0, 0, 24] {
        assert_eq!(rate.scalar(1, Duration::from_millis(11), true), delay);
    }
    assert_eq!(rate.spent_ns, 0.);
}
