#!/usr/bin/env bash
# Run from the repository root. Example: MTP_EXPERTS=true bash benches/mtp_synthetic.sh
set -eo pipefail
  packed_prefix=false
  if [[ "${MTP_PAIR:-false}" == true && "${MTP_YMM:-false}" == true && "${MTP_EXPERTS:-false}" != true ]]; then
    packed_prefix=true
    if [[ "${MTP_READS:-false}" == true || "${MTP_DUAL:-false}" == true ]] && ! grep -q 'AMD EPYC' /proc/cpuinfo; then
      echo "::notice::Skipping pair timing on non-EPYC runner before compilation"
      exit 0
    fi
    if grep -qw avx512_vnni /proc/cpuinfo; then
      RUSTFLAGS="-C target-cpu=native" cargo test --release --locked --lib packed_live_columns_preserve_journal | grep 'packed_live_columns_preserve_journal .* ok'
    fi
  fi
  if [[ "${MTP_PANEL2:-false}" == true ]] && grep -qw avx512_vnni /proc/cpuinfo && ! grep -q 'AMD EPYC' /proc/cpuinfo; then
    echo "::notice::Non-EPYC AVX-512 runner: checking paired projections only, skipping AMD timing"
    export RUSTFLAGS="-C target-cpu=native"
    cargo test --release --locked --bin qrox panel_pair_matches_raw_prefix | grep -E 'panel_pair_matches_raw_prefix .* ok'
    exit 0
  fi
  if [[ "${MTP_GDN:-false}" == true ]] && grep -qw avx512_vnni /proc/cpuinfo && ! grep -q 'AMD EPYC' /proc/cpuinfo; then
    echo "::notice::Non-EPYC AVX-512 runner: checking GDN correctness only, skipping AMD timing"
    export RUSTFLAGS="-C target-cpu=native"
    cargo test --release --locked --lib dual_matches_columns | grep 'dual_matches_columns .* ok'
    cargo test --release --locked --bin qrox fused_convolution_and_packing_match_each_step | grep 'fused_convolution_and_packing_match_each_step .* ok'
    if [[ "${MTP_EXPERTS:-false}" == true ]]; then
      cargo test --release --locked --bin qrox split_experts_match_full_rows | grep 'split_experts_match_full_rows .* ok'
    fi
    exit 0
  fi
  multi_reject=false
  if [[ "${MTP_DEFAULTS:-false}" == true && "${MTP_TAIL_GAP:-false}" == true ]]; then
    multi_reject=true
    if ! grep -q 'AMD EPYC' /proc/cpuinfo; then
      echo "::notice::Non-EPYC multi-token rejection correctness run. Exclude timings from AMD results."
    fi
  fi
  if ! grep -qw avx512_vnni /proc/cpuinfo || { [[ "${MTP_END:-false}" == false && "$multi_reject" == false && "${MTP_ROUTER:-false}" == "${MTP_PLE:-false}" ]] && ! grep -q 'AMD EPYC' /proc/cpuinfo; }; then
    echo "::notice::Skipped MTP benchmark: requires AVX-512 VNNI and EPYC except for individual router or PLE profiles"
    exit 0
  fi
  combined=false
  if [[ "${MTP_END:-false}" == true && "${MTP_EXPERTS:-false}" == true && "${MTP_DEFAULTS:-false}" == true ]]; then
    combined=true
    if ! grep -q 'AMD EPYC' /proc/cpuinfo; then
      echo "::notice::Skipped combined profile on non-EPYC"
      exit 0
    fi
  fi
  export RUSTFLAGS="-C target-cpu=native"
  cargo build --release --locked --bin qrox
  dir=$(mktemp -d)
trap 'rm -rf "$dir"' EXIT
  if [[ "${MTP_SEED:-false}" == true ]]; then export QROX_SYNTHETIC_REPEAT=1; fi
  hot_groups=false
  if [[ "${MTP_EXPERTS:-false}" == true && "${MTP_DEFAULTS:-false}" == true ]]; then
    hot_groups=true
    export QROX_SYNTHETIC_HOT=1
  fi
  mixed=false
  if [[ "$combined" == true && "${MTP_READS:-false}" == true ]]; then
    mixed=true
    export QROX_SYNTHETIC_MIXED=1
  fi
  echo "synthetic_trunk_mixed=${QROX_SYNTHETIC_MIXED:-0}"
  python3 synthetic_qwen4.py "$dir" 1 42
  model="$dir/synthetic-00001-of-00002.gguf"
  python3 -c 'print(*(10000 + i * 3731 for i in range(41)))' > "$dir/input"
  export QROX_THREADS=4 QROX_PREDICT=112 QROX_MMAP_Q8=1
  if [[ ${QROX_FLOOR_MODE:-} =~ ^(bands|cold)$ ]]; then
    for shift in 0 1; do
      echo "Synthetic draft shift=$shift"
      if (( shift )); then
        mkdir "$dir/shifted"
        QROX_SYNTHETIC_SHIFT_DRAFT=1 python3 synthetic_qwen4.py "$dir/shifted" 1 42
        model="$dir/shifted/synthetic-00001-of-00002.gguf"
      fi
      QROX_MTP_COARSE_ROWS=248320 bash benches/mtp_floor.sh "$model" "$dir/input"
    done
    exit 0
  fi
  if [[ "$packed_prefix" == true ]]; then
    if [[ "${MTP_DUAL:-false}" == true && "${MTP_READS:-false}" == true ]]; then
      export QROX_PREFIX_UNROLL=1
    elif [[ "${MTP_DUAL:-false}" == true ]]; then
      export QROX_COMPARE_DIRECT_GATE2=1
      if [[ "${MTP_GATE2:-false}" == true ]]; then
        grep -qw avx512_vnni /proc/cpuinfo || { echo "Skipping packed gates without AVX-512 VNNI"; exit 0; }
        export QROX_DUAL_GATE=1
      fi
    elif [[ "${MTP_READS:-false}" == true ]]; then
      export QROX_PREFIX_SCALES=1
    fi
    QROX_MTP_COARSE_ROWS=248320 bash benches/mtp_pack_prefix.sh "$model" "$dir/input"
    exit 0
  fi
  if [[ "$mixed" == true && "${MTP_HISTORY:-false}" == true ]]; then
    cargo test --release --locked --bin qrox prior_draft_resynchronizes_only_on_a_unique_suffix | grep 'prior_draft_resynchronizes_only_on_a_unique_suffix .* ok'
    bash benches/prior.sh "$model" "$dir/input"
    exit 0
  fi
  modes=(plain fixed1 live1 live3 fixed3 fixed5 adaptive liveauto coarse3 coarse1 coarseauto coarseprobe two1 twomix1 twoboth1 twoshared1 two3 twoboth3)
  if [[ "${MTP_DUAL:-false}" == true ]]; then
    cargo test --release --locked --lib dual_matches_columns | grep 'dual_matches_columns .* ok'
    modes=(plain twoboth1 twobothzmm1 twobothzmm1 twoboth1 twoboth1 twobothzmm1)
  fi
  if [[ "${MTP_READS:-false}" == true ]]; then
    modes=(plain twofull1 twodefault1 twoboth1 twobothhead1 twobothgrain1 twodefault1 twofull1)
  fi
  if [[ "${MTP_DEFAULTS:-false}" == true ]]; then
    cargo test --release --locked --bin qrox automatic_live_only_for_profiled_mtp
    target/release/qrox "$model" --generate "$dir/input" > "$dir/warmup.log"
    cargo test --release --locked --bin qrox reject_pair_preserves
    export QROX_DRAFT_TRACE=1
    modes=(plain twoboth1 twodefault1 twodefaultreject1 twodefaultreject1 twodefault1 twodefaultreject1 twodefault1 twoboth1 plain_end)
  fi
  if [[ "${MTP_ROUTER:-false}" == true ]]; then
    modes=(plain twoboth1 twobothroute1 twobothroute1 twoboth1 twoboth2 twobothroute2 twobothroute2 twoboth2)
  fi
  if [[ "${MTP_PLE:-false}" == true ]]; then
    cargo test --release --locked --bin qrox -- router_rows_preserve_top_eight_and_probabilities partial_commit_preserves_nine_most_recent_embeddings
    modes=(plain twoboth1 twobothple1 twobothple1 twoboth1 twoboth2 twobothple2 twobothple2 twoboth2)
  fi
  if [[ "${MTP_ROUTER:-false}" == true && "${MTP_PLE:-false}" == true ]]; then
    target/release/qrox "$model" --generate "$dir/input" > "$dir/warmup.log"
    modes=(plain twoboth1 twobothrouteple1 twobothrouteple1 twoboth1 twoboth2 twobothrouteple2 twobothrouteple2 twoboth2 plain_end)
  fi
  if [[ "${MTP_GDN:-false}" == true ]]; then
    cargo test --release --locked --lib six_matches_independent_columns
    target/release/qrox "$model" --generate "$dir/input" > "$dir/warmup.log"
    export QROX_PROFILE_GDN_PAIR=1
    cargo test --release --locked --lib dual_matches_columns | grep 'dual_matches_columns .* ok'
    cargo test --release --locked --bin qrox fused_convolution_and_packing_match_each_step | grep 'fused_convolution_and_packing_match_each_step .* ok'
    modes=(plain twogdn1 twogdnfixed1 twogdnsign1 twogdndual1 twogdndual1 twogdnsign1 twogdnfixed1 twogdn1 twogdnfixed1 twogdn1 plain_end)
  fi
  if [[ "${MTP_GAP:-false}" == true ]]; then
    cargo test --release --locked --bin qrox packed_scores_and_selection
    target/release/qrox "$model" --generate "$dir/input" > "$dir/warmup.log"
    modes=(plain twobothrouteple1 twobothrouteple3 twobothrouteplegap3 twobothrouteplegap3 twobothrouteple3 twobothrouteple1 plain_end)
  fi
  if [[ "${MTP_PAIR:-false}" == true ]]; then
    cargo test --release --locked --bin qrox fused_convolution_and_packing_match_each_step
    target/release/qrox "$model" --generate "$dir/input" > "$dir/warmup.log"
    modes=(plain twobothrouteple1 twobothrouteplepair1 twobothrouteplepair1 twobothrouteple1 twobothrouteple1 twobothrouteplepair1 plain_end)
  fi
  if [[ "${MTP_YMM:-false}" == true ]]; then
    cargo test --release --locked --lib dual_matches_columns | grep -E 'dual_matches_columns .* ok'
    target/release/qrox "$model" --generate "$dir/input" > "$dir/warmup.log"
    modes=(plain twobothrouteple1 twobothroutepleymm1 twobothroutepleymm1 twobothrouteple1 twobothrouteple1 twobothroutepleymm1 plain_end)
  fi
  if [[ "${MTP_FIRST_GAP:-false}" == true ]]; then
    target/release/qrox "$model" --generate "$dir/input" > "$dir/warmup.log"
    modes=(plain twobothrouteple1 twobothrouteplelow1 twobothrouteplemid1 twobothrouteplehigh1
           twobothrouteplemass1 twobothrouteplebypass1 twobothrouteplebypass1 twobothrouteplemass1
           twobothrouteplehigh1 twobothrouteplemid1 twobothrouteplelow1 twobothrouteple1 plain_end)
  fi
  if [[ "${MTP_PANEL2:-false}" == true ]]; then
    cargo test --release --locked --bin qrox panel_pair_matches_raw_prefix | grep -E 'panel_pair_matches_raw_prefix .* ok'
    target/release/qrox "$model" --generate "$dir/input" > "$dir/warmup.log"
    modes=(plain twobothrouteple1 twobothroutepleoldpanelio1 twobothrouteplepanelio1 twobothrouteplewidepanelio1 twobothrouteplelanepanelio1
           twobothrouteplelanepanelio1 twobothrouteplewidepanelio1 twobothrouteplepanelio1 twobothroutepleoldpanelio1 twobothrouteple1 plain_end)
  fi
  if [[ "${MTP_GATE2:-false}" == true ]]; then
    cargo test --release --locked --bin qrox mix_prefix_matches_full_tile | grep -E 'mix_prefix_matches_full_tile .* ok'
    target/release/qrox "$model" --generate "$dir/input" > "$dir/warmup.log"
    modes=(plain twobothrouteple1 twobothrouteplegate1 twobothrouteplegate1 twobothrouteple1 twobothrouteple1 twobothrouteplegate1 plain_end)
  fi
  if [[ "${MTP_BORROW:-false}" == true ]]; then
    cargo test --release --locked --bin qrox mix_prefix_matches_full_tile | grep -E 'mix_prefix_matches_full_tile .* ok'
    target/release/qrox "$model" --generate "$dir/input" > "$dir/warmup.log"
    modes=(plain twobothrouteplegate1 twobothroutepleborrowgate1 twobothroutepleborrowgate1 twobothrouteplegate1 twobothrouteplegate1 twobothroutepleborrowgate1 plain_end)
  fi
  if [[ "${MTP_SEED:-false}" == true ]]; then
    cargo test --release --locked --bin qrox mtp_history_tail | grep -E 'mtp_history_tail_respects_conflicts_and_budget .* ok'
    target/release/qrox "$model" --generate "$dir/input" > "$dir/warmup.log"
    modes=(plain twodefault1 twoseed1 plain_lookup twohybrid1 plain_wide twohybridwide1 twohybridwide1 plain_wide twohybrid1 plain_lookup twoseed1 twodefault1 plain_end)
  fi
  if [[ "${MTP_SUFFIX:-false}" == true ]]; then
    target/release/qrox "$model" --generate "$dir/input" > "$dir/warmup.log"
    modes=(plain twogdn1 twogdntrim1 twobothrouteple2 twobothroutepletrim2
           twobothrouteple3 twobothroutepletrim3 twobothrouteple4 twobothroutepletrim4
           twobothroutepletrim3 twobothrouteple3 twobothroutepletrim2 twobothrouteple2
           twogdntrim1 twogdn1 plain_end)
  fi
  if [[ "${MTP_EXPERTS:-false}" == true ]]; then
    cargo test --release --locked --bin qrox split_experts_match_full_rows | grep 'split_experts_match_full_rows .* ok'
    target/release/qrox "$model" --generate "$dir/input" > "$dir/warmup.log"
    export QROX_PROFILE_MTP_EXPERTS=1
    modes=(plain twogdn1 twogdnsplit1 twobothrouteple2 twobothrouteplesplit2
           twobothrouteple3 twobothrouteplesplit3 twobothrouteplesplit3 twobothrouteple3
           twobothrouteplesplit2 twobothrouteple2 twogdnsplit1 twogdn1 plain_end)
  fi
  if [[ "${MTP_EXPERTS:-false}" == true && "${MTP_GDN:-false}" == true ]]; then
    modes=(plain twogdn1 twogdnfixed1 twogdnfixedsplit1 twogdnsplit1
           twogdnsplit1 twogdnfixedsplit1 twogdnfixed1 twogdn1 plain_end)
  fi
  if [[ "${MTP_TAIL_GAP:-false}" == true ]]; then
    modes=(plain twobothrouteple1 twobothrouteple3 twobothrouteplekeep3 twobothroutepleprune3
           twobothroutepleprune3 twobothrouteplekeep3 twobothrouteple3 twobothrouteple1 plain_end)
  fi
  if [[ "${MTP_FIRST_GAP:-false}" == true && "${MTP_TAIL_GAP:-false}" == true && "$multi_reject" == false ]]; then
    cargo test --release --locked --bin qrox bypass_cost_counts | grep 'bypass_cost_counts_against_speculation_only .* ok'
    cargo test --release --locked --bin qrox mtp_savings_ | grep "mtp_savings_are_bounded_and_spent_only_once .* ok"
    modes=(plain twobothrouteple1 twobothrouteplerate1 twobothrouteplesaverate1
           twobothrouteplemass1 twobothrouteplemassrate1 twobothrouteplemass_saverate1
           twobothrouteplebypass1 twobothrouteplebypassrate1 twobothrouteplebypass_saverate1
           twobothrouteplebypass_saverate1 twobothrouteplebypassrate1 twobothrouteplebypass1
           twobothrouteplemass_saverate1 twobothrouteplemassrate1 twobothrouteplemass1
           twobothrouteplesaverate1 twobothrouteplerate1 twobothrouteple1 plain_end)
  fi
  if [[ "$multi_reject" == true ]]; then
    cargo test --release --locked --bin qrox reject_prefix_matches | grep 'reject_prefix_matches.* ok'
    modes=(plain twobothrouteple1 twobothrouteple2 twobothrouteplereject2 twobothrouteple3 twobothrouteplereject3
           twobothrouteple4 twobothrouteplereject4 twobothrouteple5 twobothrouteplereject5
           twobothrouteplereject5 twobothrouteple5 twobothrouteplereject4 twobothrouteple4
           twobothrouteplereject3 twobothrouteple3 twobothrouteplereject2 twobothrouteple2 twobothrouteple1 plain_end)
  fi
  if [[ "${MTP_GATE2:-false}" == true && "${MTP_TAIL_GAP:-false}" == true ]]; then
    modes=(plain twobothrouteple1 twobothrouteple2 twobothrouteplegate2 twobothrouteple3 twobothrouteplegate3
           twobothrouteplegate3 twobothrouteple3 twobothrouteplegate2 twobothrouteple2 twobothrouteple1 plain_end)
  fi
  shared_rows=false
  if [[ "${MTP_EXPERTS:-false}" == true && "${MTP_TAIL_GAP:-false}" == true ]]; then
    shared_rows=true
    cargo test --release --locked --bin qrox batched_shared_expert_matches_six_independent_projections | grep 'batched_shared_expert_matches_six_independent_projections .* ok'
    modes=(plain twogdn1 twogdnrows1 twobothrouteple2 twobothrouteplerows2 twobothrouteple3 twobothrouteplerows3
           twobothrouteplerows3 twobothrouteple3 twobothrouteplerows2 twobothrouteple2 twogdnrows1 twogdn1 plain_end)
    if [[ "${MTP_GDN:-false}" == true ]]; then
      modes=(plain twogdn1 twogdnrows1 twogdnlocal1 twogdnlocalsplit1 twogdnsplit1
             twogdnsplit1 twogdnlocalsplit1 twogdnlocal1 twogdnrows1 twogdn1 plain_end)
    fi
  fi
  if [[ "${MTP_DEFAULTS:-false}" == true && "${MTP_GATE2:-false}" == true ]]; then
    modes=(plain twogdn1 twogdnhead256x1 twogdnhead512x1 twogdnhead512x1 twogdnhead256x1 twogdn1 plain_end)
  fi
  if [[ "${MTP_DEFAULTS:-false}" == true && "${MTP_GDN:-false}" == true && "${MTP_EXPERTS:-false}" != true ]]; then
    if [[ "${MTP_YMM:-false}" == true ]]; then
      modes=(plain twogdn1 twogdncompact71x1 twogdncompact72x1 twogdncompact74x1
             twogdncompact74x1 twogdncompact72x1 twogdncompact71x1 twogdn1 plain_end)
    else
      modes=(plain twogdn1 twogdnproj256x1 twogdnproj512x1 twogdnproj513x1 twogdnproj514x1 twogdndual1
             twogdndual1 twogdnproj514x1 twogdnproj513x1 twogdnproj512x1 twogdnproj256x1 twogdn1 plain_end)
    fi
  fi
  if [[ "$hot_groups" == true ]]; then
    modes=(plain twogdn1 twogdnsplit1 twogdnhalfsplit1 twogdnquartersplit1 twogdnstacksplit1
           twogdnstacksplit1 twogdnquartersplit1 twogdnhalfsplit1 twogdnsplit1 twogdn1 plain_end)
  fi
  if [[ "${MTP_END:-false}" == true ]]; then
    if ! grep -q 'AMD EPYC' /proc/cpuinfo; then
      echo "::notice::Checking short MTP windows only. Exclude non-AMD timings."
    fi
    if [[ "${MTP_DEFAULTS:-false}" == true ]]; then
      # Keep the usual 112 outputs to measure how the last few passes
      # affect a longer decode with both accepted and rejected proposals.
      modes=(plain twogdn1 twogdnend1 twogdnend1 twogdn1 plain_end)
    else
      export QROX_PREDICT=16
      modes=(plain twogdn1 twogdnend1 twogdnend2 twogdnend3 twogdnend1 twogdn1 plain_end)
    fi
  fi
  join_profile=false
  if [[ "$combined" == true ]]; then
    export QROX_PROFILE_GDN_PAIR=1
    modes=(plain twogdn1 twogdnend1 twogdnendfastsplit1 twogdnendcutsplit1
           twogdnendcutpairsplit1 twogdnendcutwindowsplit1
           twogdnendcutwindowsplit1 twogdnendcutpairsplit1
           twogdnendcutsplit1 twogdnendfastsplit1 twogdnend1 twogdn1 plain_end)
  fi
  if [[ "$combined" == true && "${MTP_PAIR:-false}" == true ]]; then
    join_profile=true
    modes=(plain twogdn1 twogdnendcutpairsplit1 twogdnendcuttailsplit1 twogdnendcutsharedsplit1 twogdnendcutserialsplit1
           twogdnendcutlocalsplit1 twogdnendcutlocalsharedsplit1
           twogdnendcutlocalsharedsplit1 twogdnendcutlocalsplit1
           twogdnendcutserialsplit1 twogdnendcutsharedsplit1 twogdnendcuttailsplit1 twogdnendcutpairsplit1 twogdn1 plain_end)
  fi
  backoff=false
  if [[ "${MTP_DEFAULTS:-false}" == true && "${MTP_FIRST_GAP:-false}" == true ]]; then
    backoff=true
    cargo test --release --locked --bin qrox mtp_backoff_retries | grep 'mtp_backoff_retries_only_after_full_passes .* ok'
    cargo test --release --locked --bin qrox mtp_cost_guard_counts | grep 'mtp_cost_guard_counts_committed_tokens_and_retries .* ok'
    modes=(plain twobothrouteple1 twobothrouteple3 twobothroutepleauto twobothrouteplebackoff5
           twobothrouteplecostbackoff5 twobothrouteplecostbackoff5
           twobothrouteplebackoff5 twobothroutepleauto twobothrouteple3 twobothrouteple1 plain_end)
  fi
  if [[ "${MTP_DEFAULTS:-false}" == true && "${MTP_SUFFIX:-false}" == true ]]; then
    cargo test --release --locked --lib six_matches_independent_columns | grep 'six_matches_independent_columns .* ok'
    QROX_COMPARE_GDN_PREFIX=1 QROX_SCAN_COMMIT=1 cargo test --release --locked --bin qrox profile_live_gdn -- --ignored --nocapture | grep 'profile_live_gdn .* ok'
    modes=(plain twobothrouteple1 twobothrouteple3 twobothroutepleprefix3 twobothrouteple4 twobothroutepleprefix4
           twobothroutepleprefix4 twobothrouteple4 twobothroutepleprefix3 twobothrouteple3 twobothrouteple1 plain_end)
  fi
  if [[ "$combined" == true && "${MTP_DUAL:-false}" == true ]]; then
    modes=(plain twogdn1 twogdnendcutpairsplit1 twogdnendcutgatepairsplit1
           twogdnendcutdownpairsplit1 twogdnendcutbothpairsplit1
           twogdnendcutbothpairsplit1 twogdnendcutdownpairsplit1
           twogdnendcutgatepairsplit1 twogdnendcutpairsplit1 twogdn1 plain_end)
  fi
  if [[ "${MTP_SEED:-false}" == true && "${MTP_PAIR:-false}" == true ]]; then
    cargo test --release --locked --bin qrox history_span_requires | grep 'history_span_requires_full_seed_and_stops_at_conflicts .* ok'
    modes=(plain twodefault1 twoseed1 twodefault5 twodefaultcopy5 twohybridwide1 twohybridwide1 twodefaultcopy5 twodefault5 twoseed1 twodefault1 plain_end)
  fi
  if [[ "$mixed" == true ]]; then
    modes=(plain twogdn1 twogdnendcutbothpairsplit1 twogdnendcutq5twobothpairsplit1
           twogdnendcutq5planesbothpairsplit1 twogdnendcutq5colbothpairsplit1
           twogdnendcutq5colbothpairsplit1 twogdnendcutq5planesbothpairsplit1
           twogdnendcutq5twobothpairsplit1 twogdnendcutbothpairsplit1 twogdn1 plain_end)
  fi
  if [[ "$mixed" == true && "${MTP_DUAL:-false}" == true ]]; then
    modes=(plain twogdn1 twogdnendcutbothpairsplit1 twogdnendcutgrain1bothpairsplit1
           twogdnendcutgrain4bothpairsplit1 twogdnendcutgrain8bothpairsplit1
           twogdnendcutgrain8bothpairsplit1 twogdnendcutgrain4bothpairsplit1
           twogdnendcutgrain1bothpairsplit1 twogdnendcutbothpairsplit1 twogdn1 plain_end)
  fi
  if [[ "$mixed" == true && "${MTP_DUAL:-false}" == true && "${MTP_YMM:-false}" == true ]]; then
    modes=(plain twogdn1 twogdnendcutbothpairsplit1 twogdnendcutz81bothpairsplit1
           twogdnendcutz82bothpairsplit1 twogdnendcutz84bothpairsplit1
           twogdnendcutz84bothpairsplit1 twogdnendcutz82bothpairsplit1
           twogdnendcutz81bothpairsplit1 twogdnendcutbothpairsplit1 twogdn1 plain_end)
  fi
  if [[ "$mixed" == true && "${MTP_DEPTH:-false}" == true ]]; then
    # Keep the normal vocabulary and the same prompt. No repeated-output bias.
    modes=(plain twogdndepth1 twogdndepth2 twogdndepth3 twogdndepth4 twogdndepth5
           twogdndepth5 twogdndepth4 twogdndepth3 twogdndepth2 twogdndepth1 plain_end)
  fi
  if [[ "$mixed" == true && "${MTP_DEPTH:-false}" == true && "${MTP_BORROW:-false}" == true ]]; then
    modes=(plain twogdndepth1 twogdndepthold2 twogdndepth2 twogdndepth3 twogdndepthlive3
           twogdndepth4 twogdndepthlive4 twogdndepthlive4 twogdndepth4 twogdndepthlive3
           twogdndepth3 twogdndepth2 twogdndepthold2 twogdndepth1 plain_end)
  fi
  if [[ "$mixed" == true && "${MTP_DUAL:-false}" == true && "${MTP_PAIR:-false}" == true && "${MTP_DEPTH:-false}" != true ]]; then
    cargo test --release --locked --bin qrox tail_split_preserves_pair_rows | grep 'tail_split_preserves_pair_rows .* ok'
    modes=(plain twogdn1 twogdnendcutbothpairsplit1 twogdnendcutreusebothpairsplit1 twogdnendcutdown8bothpairsplit1 twogdnendcuttailbothpairsplit1 twogdnendcutowntailbothpairsplit1
           twogdnendcutqueue1bothpairsplit1 twogdnendcutqueue2bothpairsplit1
           twogdnendcutqueue2bothpairsplit1 twogdnendcutqueue1bothpairsplit1
           twogdnendcutowntailbothpairsplit1 twogdnendcuttailbothpairsplit1 twogdnendcutdown8bothpairsplit1 twogdnendcutreusebothpairsplit1 twogdnendcutbothpairsplit1 twogdn1 plain_end)
  fi
  if [[ "$mixed" == true && "${MTP_DUAL:-false}" == true && "${MTP_PAIR:-false}" == true && "${MTP_DEPTH:-false}" == true ]]; then
    modes=(plain twogdnendcutbothpairsplit1 twogdnendcutresbothpairsplit1 twogdnendcutmixbothpairsplit1 twogdnendcutrowsbothpairsplit1 twogdnendcutadaptbothpairsplit1 twogdnendconfidence1 twogdnendconfidenceinput1 twogdnendconfidence2 twogdnendconfidencepair2 twogdnendprefix5 twogdnendconfidence5
           twogdnendconfidence5 twogdnendprefix5 twogdnendconfidencepair2 twogdnendconfidence2 twogdnendconfidenceinput1 twogdnendconfidence1 twogdnendcutadaptbothpairsplit1 twogdnendcutrowsbothpairsplit1 twogdnendcutmixbothpairsplit1 twogdnendcutresbothpairsplit1 twogdnendcutbothpairsplit1 plain_end)
  fi
  if [[ "$mixed" == true && "${MTP_DUAL:-false}" == true && "${MTP_PAIR:-false}" == true && "${MTP_DEPTH:-false}" != true && "${MTP_BORROW:-false}" == true ]]; then
    cargo test --release --locked --lib dual_matches_columns | grep 'dual_matches_columns .* ok'
    modes=(plain twogdnendcutbothpairsplit1 twogdnendcutmixbufbothpairsplit1 twogdnendcutreusebothpairsplit1
           twogdnendcutz521bothpairsplit1 twogdnendcutz522bothpairsplit1 twogdnendcutz524bothpairsplit1
           twogdnendcutz524bothpairsplit1 twogdnendcutz522bothpairsplit1 twogdnendcutz521bothpairsplit1
           twogdnendcutreusebothpairsplit1 twogdnendcutmixbufbothpairsplit1 twogdnendcutbothpairsplit1 plain_end)
  fi
  if [[ "$mixed" == true && "${MTP_DUAL:-false}" == true && "${MTP_PAIR:-false}" == true && "${MTP_GATE2:-false}" == true ]]; then
    cargo test --release --locked --bin qrox reject_pair_preserves_accepted_and_corrected_ids | grep 'reject_pair_preserves_accepted_and_corrected_ids .* ok'
    a=twogdnendcutbothpairsplit1
    b=twogdnendcutprobebothpairsplit1
    if [[ "${MTP_BORROW:-false}" == true ]]; then
      cargo test --release --locked --bin qrox partial_shared_rows_keep_lane_order | grep 'partial_shared_rows_keep_lane_order .* ok'
      b=twogdnendcutaddbothpairsplit1
    fi
    modes=(plain "$a" "$b" "$b" "$a" "$b" "$a" "$a" "$b" plain_end)
  fi
  if [[ "$mixed" == true && "${MTP_GATE2:-false}" == true && "${MTP_DUAL:-false}" == true && "${MTP_PAIR:-false}" != true ]]; then
    cargo test --release --locked --bin qrox mix_prefix_matches_full_tile | grep 'mix_prefix_matches_full_tile .* ok'
    a=twogdnendcutbothpairsplit1
    b=twogdnendcutdualgbothpairsplit1
    if [[ "${MTP_BORROW:-false}" == true ]]; then
      cargo test --release --locked --lib dual_matches_columns | grep 'dual_matches_columns .* ok'
      b=twogdnendcutz91bothpairsplit1
    fi
    modes=(plain "$a" "$b" "$b" "$a" "$b" "$a" "$a" "$b" plain_end)
  fi
  if [[ "$mixed" == true && "${MTP_DEPTH:-false}" == true && "${MTP_PAIR:-false}" == true && "${MTP_DUAL:-false}" != true && "${MTP_BORROW:-false}" != true ]]; then
    # Same live kernels at every depth. Keep the one-draft reference.
    modes=(plain twogdndepth1 twogdndepth2 twogdndepthguard2 twogdndepth3 twogdndepthguard3
           twogdndepthguard3 twogdndepth3 twogdndepthguard2 twogdndepth2 twogdndepth1 plain_end)
  fi
  for mode in "${modes[@]}"; do
    export QROX_MTP_EXPERT_GUARD=0
    if [[ "$mode" == twogdndepthguard* ]]; then export QROX_MTP_EXPERT_GUARD=1; fi
    export QROX_DUAL_GATE=0
    if [[ "$mode" == *dualg* ]]; then export QROX_DUAL_GATE=1; fi
    if [[ "$mixed" == true ]]; then
      export QROX_Q45_TWO=0 QROX_Q45_SHARED_PLANES=0 QROX_Q45_COLUMNS=0
      case "$mode" in
        *q5two*) export QROX_Q45_TWO=1 ;;
        *q5planes*) export QROX_Q45_SHARED_PLANES=1 ;;
        *q5col*) export QROX_Q45_COLUMNS=1 ;;
      esac
    fi
    export QROX_MTP_COPY_MIN=0
    if [[ "$mode" == twodefaultcopy5 ]]; then export QROX_MTP_COPY_MIN=2; fi
    export QROX_MTP_Q6_TWO=off
    case "$mode" in
      *gatepairsplit1) export QROX_MTP_Q6_TWO=gate ;;
      *downpairsplit1) export QROX_MTP_Q6_TWO=down ;;
      *bothpairsplit1) export QROX_MTP_Q6_TWO=both ;;
    esac
    export QROX_MTP_END=0
    if [[ "$mode" == twogdnend* ]]; then export QROX_MTP_END=1; fi
    export QROX_MTP_GROUP_SPLIT=0 QROX_MTP_STACK_PAIR=0
    if [[ "$mode" == twogdnstacksplit1 ]]; then export QROX_MTP_GROUP_SPLIT=4 QROX_MTP_STACK_PAIR=1; fi
    if [[ "$mode" == twogdnhalfsplit1 ]]; then export QROX_MTP_GROUP_SPLIT=2; fi
    if [[ "$mode" == twogdnquartersplit1 ]]; then export QROX_MTP_GROUP_SPLIT=4; fi
    export QROX_MTP_PAIR_HEAD=0
    if [[ "$mode" == twogdnhead*x1 ]]; then export QROX_MTP_PAIR_HEAD="${mode:10:3}"; fi
    export QROX_MTP_SHARED_ROWS=0
    if [[ "$mode" == *rows? ]]; then export QROX_MTP_SHARED_ROWS=1; fi
    if [[ "$mode" == twogdnlocal* ]]; then export QROX_MTP_SHARED_ROWS=2; fi
    export QROX_MTP_TAIL_GAP=0
    export QROX_MTP_SPLIT=0
    if [[ "$mode" == *split? ]]; then export QROX_MTP_SPLIT=1; fi
    export QROX_TRIM_SUFFIX=0 QROX_MTP_TRIM_INPUTS=0 QROX_MTP_TRIM_RESIDUAL=0
    if [[ "$mode" == twogdnendcutresbothpairsplit1 ]]; then export QROX_MTP_TRIM_RESIDUAL=1; fi
    if [[ "$mode" == twogdnendconfidenceinput1 ]]; then export QROX_MTP_TRIM_INPUTS=1; fi
    if [[ "$mode" == *trim? ]]; then export QROX_TRIM_SUFFIX=1; fi
    export QROX_LOOKUP=0 QROX_DRAFT_ADAPTIVE=0
    if [[ "$mode" == plain_wide || "$mode" == twohybridwide1 ]]; then export QROX_LOOKUP=1 QROX_DRAFT_ADAPTIVE=1; fi
    if [[ "$mode" == plain_lookup || "$mode" == twohybrid* ]]; then export QROX_LOOKUP=1; fi
    export QROX_MTP_HISTORY_TAIL=0
    if [[ "$mode" == twoseed1 || "$mode" == twohybrid* ]]; then export QROX_MTP_HISTORY_TAIL=1; fi
    export QROX_BORROW_PAIR=0
    if [[ "$mode" == *borrowgate1 ]]; then export QROX_BORROW_PAIR=1; fi
    export QROX_FUSE_GATE2=0 QROX_FUSE_GATE34=0
    if [[ "$mode" == *gate[23] ]]; then export QROX_FUSE_GATE34=1; fi
    if [[ "$mode" == *gate1 ]]; then export QROX_FUSE_GATE2=1; fi
    export QROX_GDN_PANEL6=0 QROX_GDN_OUT16=0 QROX_GDN_PANEL2_ROWS=8 QROX_GDN_PANEL2_LANES=0
    if [[ "$mode" == *lanepanelio1 ]]; then export QROX_GDN_PANEL2_ROWS=16 QROX_GDN_PANEL2_LANES=1; fi
    if [[ "$mode" == *oldpanelio1 ]]; then export QROX_GDN_PANEL2_ROWS=0; fi
    if [[ "$mode" == *widepanelio1 ]]; then export QROX_GDN_PANEL2_ROWS=16; fi
    if [[ "$mode" == *panelio1 ]]; then export QROX_GDN_OUT16=1 QROX_GDN_PANEL6=1; fi
    export QROX_MTP_FIRST_GAP=0 QROX_MTP_FIRST_PCT=0 QROX_MTP_PREFIX_PCT=0 QROX_DRAFT_RATE=0 QROX_DRAFT_EARLY=0
    export QROX_MTP_SAVINGS=0
    if [[ "$mode" == *saverate1 ]]; then export QROX_MTP_SAVINGS=1; fi
    if [[ "$mode" == *rate1 ]]; then export QROX_DRAFT_RATE=1 QROX_DRAFT_EARLY=1; fi
    case "$mode" in
      twobothrouteplemass1|twobothrouteplemassrate1|twobothrouteplemass_saverate1) export QROX_MTP_FIRST_PCT=1 ;;
      twobothrouteplebypass1|twobothrouteplebypassrate1|twobothrouteplebypass_saverate1) export QROX_MTP_FIRST_PCT=40 ;;
      twobothrouteplelow1) export QROX_MTP_FIRST_GAP=0.01 ;;
      twobothrouteplemid1) export QROX_MTP_FIRST_GAP=0.05 ;;
      twobothrouteplehigh1) export QROX_MTP_FIRST_GAP=0.2 ;;
    esac
    export QROX_GDN_REUSE_PAIR=0
    if [[ "$mode" == twogdnendcutreusebothpairsplit1 ]]; then export QROX_GDN_REUSE_PAIR=1; fi
    export QROX_GDN_INPUT_PAIR=0 QROX_GDN_WINDOW6=0
    if [[ "$mode" == twogdnendcut*pairsplit1 || "$mode" == twogdnendcutwindowsplit1 ]]; then
      export QROX_GDN_INPUT_PAIR=1
      if [[ "$mode" == twogdnendcutwindowsplit1 ]]; then export QROX_GDN_WINDOW6=1; fi
    fi
    if [[ "$mode" == *pair1 || "$mode" == twogdnendconfidencepair2 ]]; then export QROX_GDN_INPUT_PAIR=1; fi
    export QROX_MTP_MIN_GAP=0
    if [[ "$mode" == *keep3 || "$mode" == *prune3 ]]; then export QROX_MTP_MIN_GAP=0.01; fi
    if [[ "$mode" == *prune3 ]]; then export QROX_MTP_TAIL_GAP=0.01; fi
    if [[ "$mode" == *gap3 ]]; then export QROX_MTP_MIN_GAP=2; fi
    export QROX_GDN_PREFIX=0 QROX_GDN_PAIR_ROWS=0 QROX_GDN_FIXED_TWO=0
    if [[ "$mode" == twogdnfixed* ]]; then export QROX_GDN_FIXED_TWO=1; fi
    if [[ "$mode" =~ ^twogdncompact(7[124])x1$ ]]; then export QROX_GDN_PAIR_ROWS=${BASH_REMATCH[1]}; unset QROX_GDN_PREFIX; fi
    if [[ "$mode" =~ cutz(8[124]|91|52[124])both ]]; then export QROX_GDN_PAIR_ROWS=${BASH_REMATCH[1]}; fi
    if [[ "$mode" == twogdnproj256x1 ]]; then export QROX_GDN_PAIR_ROWS=256; fi
    if [[ "$mode" =~ ^twogdnproj(51[234])x1$ ]]; then export QROX_GDN_PAIR_ROWS=${BASH_REMATCH[1]}; fi
    if [[ "$mode" == twogdndual1 ]]; then export QROX_GDN_PAIR_ROWS=8; fi
    if [[ "$mode" == twogdnsign1 ]]; then export QROX_GDN_PAIR_ROWS=1; fi
    if [[ "$mode" == twogdnrow2x1 ]]; then export QROX_GDN_PAIR_ROWS=2; fi
    if [[ "$mode" == twogdnrow4x1 ]]; then export QROX_GDN_PAIR_ROWS=4; fi
    if [[ "$mode" == twogdndepth* ]]; then unset QROX_GDN_PREFIX; fi
    if [[ "$mode" == twogdnfixed* || "$mode" == twogdn1 || "$mode" == twogdntrim1 || "$mode" == twogdn*split1 || "$mode" == twogdnrows1 || "$mode" == twogdnlocal* || "$mode" == twogdnhead* || "$mode" == twogdnend* ]]; then unset QROX_GDN_PREFIX; fi
    export QROX_LIVE_PLE=0
    if [[ "$mode" == twoboth*ple* ]]; then export QROX_LIVE_PLE=1; fi
    export QROX_LIVE_ROUTER=0
    if [[ "$mode" == twobothroute* ]]; then export QROX_LIVE_ROUTER=1; fi
    export QROX_HEAD_COARSE=0 QROX_DRAFT_HEAD2=0 QROX_Q8_TASKS=2
    case "$mode" in
      twobothhead1) export QROX_HEAD_COARSE=1 QROX_DRAFT_HEAD2=1 ;;
      twobothgrain1|*grain1both*) export QROX_Q8_TASKS=1 ;;
      *grain4both*) export QROX_Q8_TASKS=4 ;;
      *grain8both*) export QROX_Q8_TASKS=8 ;;
    esac
    export QROX_Q8_TAIL_ROWS=0
    if [[ "$mode" == *ymm1 ]]; then export QROX_Q8_TAIL_ROWS=ymm; fi
    if [[ "$mode" == twobothzmm1 ]]; then export QROX_Q8_TAIL_ROWS=zmm; fi
    echo "synthetic mode=$mode"
    export QROX_LIVE_MIX=0 QROX_LIVE_COLUMNS=0
    if [[ "$mode" == twomix* || "$mode" == twoboth* ]]; then export QROX_LIVE_MIX=1; fi
    if [[ "$mode" == twoshared* || "$mode" == twoboth* ]]; then export QROX_LIVE_COLUMNS=1; fi
    if [[ "$mode" == plain* ]]; then
      unset QROX_MTP QROX_MTP_COARSE QROX_MTP_DRAFT QROX_MTP_ADAPTIVE QROX_LIVE_GDN QROX_LIVE_QSA
    else
      export QROX_MTP="$model"
      export QROX_LIVE_GDN=0 QROX_LIVE_QSA=0 QROX_MTP_COARSE=0
      if [[ "$mode" == coarse* ]]; then
        export QROX_LIVE_GDN=1 QROX_LIVE_QSA=1 QROX_MTP_COARSE=1
      fi
      if [[ "$mode" == two* ]]; then export QROX_LIVE_GDN=1 QROX_LIVE_QSA=1 QROX_MTP_COARSE=2; fi
      if [[ "$mode" == live* ]]; then export QROX_LIVE_GDN=1 QROX_LIVE_QSA=1; fi
      if [[ "$mode" == adaptive || "$mode" == *auto ]]; then
        export QROX_MTP_ADAPTIVE=1 QROX_MTP_DRAFT=5
      elif [[ "$mode" == coarseprobe ]]; then
        export QROX_MTP_ADAPTIVE=1 QROX_MTP_DRAFT=1
      else
        export QROX_MTP_ADAPTIVE=0 QROX_MTP_DRAFT="${mode: -1}"
      fi
    fi
    if [[ "$mode" == twofull1 ]]; then export QROX_LIVE_GDN=0 QROX_LIVE_QSA=0; fi
    if [[ "$mode" == twogdn* || "$mode" == twodefault* || "$mode" == twoseed1 || "$mode" == twohybrid* ]]; then unset QROX_BORROW_PAIR QROX_FUSE_GATE2 QROX_LIVE_GDN QROX_LIVE_QSA QROX_LIVE_MIX QROX_LIVE_COLUMNS QROX_LIVE_ROUTER QROX_LIVE_PLE; fi
    if [[ "$mode" == twogdndepthold2 ]]; then export QROX_LIVE_GDN=0; fi
    if [[ "$mode" == twogdnendconfidence5 ]]; then export QROX_MTP_FIRST_PCT=40 QROX_MTP_PREFIX_PCT=80; fi
    if [[ "$mode" == twogdnendprefix5 ]]; then export QROX_MTP_PREFIX_PCT=80; fi
    if [[ "$mode" == twogdnendprefix5 || "$mode" == twogdnendconfidence* || "$mode" == twogdndepthlive* || ( "$mode" != twogdndepthold2 && "$mode" == twogdndepth* && "${MTP_PAIR:-false}" == true ) ]]; then
      export QROX_LIVE_GDN=1 QROX_LIVE_QSA=1 QROX_LIVE_MIX=1 QROX_LIVE_COLUMNS=1
      export QROX_LIVE_ROUTER=1 QROX_LIVE_PLE=1 QROX_BORROW_PAIR=1 QROX_FUSE_GATE2=1 QROX_GDN_PREFIX=1
    fi
    export QROX_MTP_BACKOFF=0 QROX_MTP_COST_GUARD=0
    if [[ "$mode" == *costbackoff5 ]]; then export QROX_MTP_COST_GUARD=1; fi
    if [[ "$backoff" == true ]]; then
      export QROX_GDN_PREFIX=1 QROX_BORROW_PAIR=1 QROX_FUSE_GATE2=1
      if [[ "$mode" == *backoff5 ]]; then export QROX_MTP_BACKOFF=1; fi
    fi
    if [[ "$mode" == *prefix[34] ]]; then export QROX_GDN_PREFIX=1; fi
    export QROX_MTP_PROBE_HEAD=0
    if [[ "$mode" == twogdnendcutprobebothpairsplit1 ]]; then export QROX_MTP_PROBE_HEAD=1; fi
    export QROX_MTP_REJECT_HEAD=0
    if [[ "$mode" == *reject? ]]; then export QROX_MTP_REJECT_HEAD=1; fi
    if [[ "$mode" == twogdnend*split1 ]]; then
      export QROX_GDN_FIXED_TWO=1 QROX_MTP_GROUP_SPLIT=4 QROX_MTP_STACK_PAIR=1
      if [[ "$mode" == twogdnendcut*split1 ]]; then export QROX_MTP_REJECT_HEAD=1; fi
    fi
    export QROX_MTP_COARSE_ROWS=248320 QROX_MTP_ADAPT_ROWS=0
    if [[ "$mode" == twogdnendcutadaptbothpairsplit1 ]]; then export QROX_MTP_ADAPT_ROWS=1; fi
    if [[ "$mode" == twogdnendcutrowsbothpairsplit1 || "$mode" == twogdnendcutadaptbothpairsplit1 ]]; then export QROX_MTP_COARSE_ROWS=32768; fi
    export QROX_MTP_HEAD_MIX=0
    if [[ "$mode" == twogdnendcutmixbothpairsplit1 ]]; then export QROX_MTP_HEAD_MIX=1; fi
    export QROX_MTP_DOWN8=0
    if [[ "$mode" == twogdnendcutdown8bothpairsplit1 ]]; then export QROX_MTP_DOWN8=1; fi
    export QROX_MTP_JOIN=routed QROX_MTP_SPLIT_TAIL=0
    export QROX_MTP_DIRECT_ADD=0
    if [[ "$mode" == twogdnendcutaddbothpairsplit1 ]]; then export QROX_MTP_DIRECT_ADD=1; fi
    export QROX_REUSE_MIX=0
    if [[ "$mode" == twogdnendcutmixbufbothpairsplit1 ]]; then export QROX_REUSE_MIX=1; fi
    export QROX_MTP_LOCAL_PAIR=0 QROX_MTP_QUEUE_LOCAL=0
    if [[ "$mode" == *queue1bothpairsplit1 ]]; then export QROX_MTP_QUEUE_LOCAL=1; fi
    if [[ "$mode" == *queue2bothpairsplit1 ]]; then export QROX_MTP_QUEUE_LOCAL=2; fi
    if [[ "$mode" == *tailsplit1 || "$mode" == *tailbothpairsplit1 ]]; then export QROX_MTP_SPLIT_TAIL=1; fi
    if [[ "$mode" == *owntailbothpairsplit1 ]]; then export QROX_MTP_LOCAL_PAIR=1; fi
    if [[ "$join_profile" == true && "$mode" == twogdnendcut*split1 ]]; then
      export QROX_GDN_INPUT_PAIR=1
      if [[ "$mode" == *sharedsplit1 ]]; then export QROX_MTP_JOIN=shared; fi
      if [[ "$mode" == *serialsplit1 ]]; then export QROX_MTP_JOIN=serial; fi
      if [[ "$mode" == *local* ]]; then export QROX_MTP_SHARED_ROWS=2; fi
    fi
    target/release/qrox "$model" --generate "$dir/input" > "$dir/$mode.log"
    if [[ "$mode" == twogdndepth* ]]; then
      grep -E "^(mtp_expert_guard_cuts|mtp_expert_split|mtp_calls|mtp_group_split|mtp_expert_width|mtp_end)=" "$dir/$mode.log"
    fi
    if [[ "$mode" == twogdnendcutbothpairsplit1 || "$mode" == twogdnendcutaddbothpairsplit1 ]]; then
      grep -x "mtp_direct_add=$([[ $QROX_MTP_DIRECT_ADD == 1 ]] && echo true || echo false)" "$dir/$mode.log"
      grep -E '^mtp_(join|shared_rows|expert_width)=' "$dir/$mode.log"
    fi
    if [[ "$QROX_REUSE_MIX" == 1 ]]; then grep '^mix_reuse_hits=[1-9]' "$dir/$mode.log"; fi
    if [[ "$QROX_DUAL_GATE" == 1 ]]; then grep '^dual_gate_calls=[1-9]' "$dir/$mode.log"; fi
    if [[ "$mode" == twogdnendconfidenceinput1 ]]; then
      calls=$(awk -F'[= ]' '/^mtp_calls=/{print $2}' "$dir/$mode.log")
      grep -x "mtp_skipped_inputs=$((4 * calls))" "$dir/$mode.log"
    fi
    if [[ "$mode" == twogdnendconfidence2 || "$mode" == twogdnendconfidencepair2 ]]; then
      grep -E '^gdn_conv3_calls=[1-9][0-9]* conv3_ms=' "$dir/$mode.log"
      grep -x "gdn_input_pair=$([[ $QROX_GDN_INPUT_PAIR == 1 ]] && echo true || echo false)" "$dir/$mode.log"
    fi
    if [[ "$mode" == twogdnendconfidence5 || "$mode" == twogdnendprefix5 ]]; then
      grep -E '^mtp_(calls|first_bypassed|tail_pruned|end|expert_split|group_split|prefix_pct|depth)=' "$dir/$mode.log"
      grep -qx 'mtp_prefix_pct=80' "$dir/$mode.log"
    fi
    if [[ "$join_profile" == true && "$mode" == twogdnendcut*split1 ]]; then
      calls=$(awk -F'[= ]' '/^mtp_calls=/{print $2}' "$dir/$mode.log")
      expected=Off
      if [[ $QROX_MTP_SHARED_ROWS == 2 ]]; then expected=Local; fi
      grep "^mtp_shared_rows=$expected calls=$((40 * calls)) " "$dir/$mode.log"
      grep "^mtp_join=${QROX_MTP_JOIN^} calls=$((40 * calls)) " "$dir/$mode.log"
    fi
    if [[ "$mode" == twogdnend*split1 ]]; then
      calls=$(awk -F'[= ]' '/^mtp_calls=/{print $2}' "$dir/$mode.log")
      if [[ "$mode" == twogdnendcutresbothpairsplit1 ]]; then
        grep "^mtp_skipped_residuals=$((160 * calls))$" "$dir/$mode.log"
      fi
      if [[ "$mode" == twogdnendcutmixbothpairsplit1 ]]; then
        grep "^head_mix_calls=$calls skipped=$((4 * calls)) " "$dir/$mode.log"
      fi
      if [[ "$mode" == twogdnendcutrowsbothpairsplit1 || "$mode" == twogdnendcutadaptbothpairsplit1 ]]; then
        grep '^mtp_coarse_prefix_rows=32768$' "$dir/$mode.log"
        scanned=$(awk -F'[= ]' '/^mtp_head_rows=/{print $2}' "$dir/$mode.log")
        expanded=$(awk -F= '/^mtp_expanded_steps=/{print $2}' "$dir/$mode.log")
        (( expanded <= calls * QROX_MTP_ADAPT_ROWS ))
        (( scanned >= 32768 * (calls - expanded) + 248320 * expanded && scanned <= 248320 * calls ))
      fi
      projections=$((30 * calls))
      if [[ "$QROX_MTP_PROBE_HEAD" == 1 ]]; then
        grep -E "^mtp_probe_calls=$calls early_rejects=[0-9]+$" "$dir/$mode.log"
      fi
      if [[ "$QROX_GDN_REUSE_PAIR" == 1 ]]; then
        grep -x "gdn_pair_reuses=$((projections - 30))" "$dir/$mode.log"
      else
        grep -x 'gdn_pair_reuses=0' "$dir/$mode.log"
      fi
      grep -x "q8_tasks=$QROX_Q8_TASKS" "$dir/$mode.log"
      grep "^gdn_pair_rows=$QROX_GDN_PAIR_ROWS input_calls=$projections output_calls=$projections " "$dir/$mode.log"
      grep "^gdn_conv_calls=$projections " "$dir/$mode.log"
      grep "^gdn_input_pair=$([[ $QROX_GDN_INPUT_PAIR == 1 ]] && echo true || echo false)$" "$dir/$mode.log"
      grep "^gdn_window6=$([[ $QROX_GDN_WINDOW6 == 1 ]] && echo true || echo false)$" "$dir/$mode.log"
      grep '^gdn_fixed_two=true state_calls=[1-9]' "$dir/$mode.log"
      if [[ "$mode" == twogdnendcut*split1 ]]; then grep '^reject_head_calls=[1-9]' "$dir/$mode.log"; fi
    fi
    if [[ "$mode" == *prefix[34] ]]; then
      grep -q ' gdn_prefix=true$' "$dir/$mode.log"
      for variant in "${mode/prefix/}" "$mode"; do
        grep '^mtp_calls=' "$dir/$variant.log" | cut -d']' -f1 > "$dir/$variant.counts"
      done
      diff "$dir/${mode/prefix/}.counts" "$dir/$mode.counts"
    fi
    if [[ "$mode" == *costbackoff5 ]]; then grep -E "^mtp_cost_cuts=[0-9]+$" "$dir/$mode.log"; fi
    if [[ "$mode" == *backoff5 ]]; then
      grep -E '^mtp_backoff_calls=\[[1-9][0-9]*, [1-9]' "$dir/$mode.log"
    fi
    if [[ "${MTP_END:-false}" == true && "$mode" == two* ]]; then
      expected='false calls=0'
      if [[ "$mode" == twogdnend* ]]; then expected='true calls=[1-9][0-9]*'; fi
      # Low confidence can bypass all remaining end positions.
      if [[ "$mode" == twogdnendconfidence5 ]] && grep -qx 'mtp_end=true calls=0' "$dir/$mode.log"; then
        grep -Eq '^mtp_first_bypassed=[1-9]' "$dir/$mode.log"
        expected='true calls=0'
      fi
      grep -Eq "^mtp_end=$expected$" "$dir/$mode.log"
    fi
    if [[ "$mode" == twogdnhead* ]]; then
      grep "^mtp_pair_head=$QROX_MTP_PAIR_HEAD$" "$dir/$mode.log"
      grep '^trimmed_head_width=2 calls=[1-9]' "$dir/$mode.log"
    fi
    if [[ "$mode" == *reject? ]]; then
      if [[ "$multi_reject" == true ]]; then
        grep "^trimmed_head_width=$((1 + ${mode: -1})) calls=[1-9]" "$dir/$mode.log"
      fi
      grep '^reject_head_calls=[1-9]' "$dir/$mode.log"
    fi
    if [[ "$mode" == twodefault* && "${MTP_DEFAULTS:-false}" == true ]]; then
      grep '^trimmed_head_width=2 calls=[1-9]' "$dir/$mode.log"
    fi
    if [[ "$mode" == twogdndepthold2 ]]; then grep -qx 'live_mix=false live_router=false' "$dir/$mode.log"; fi
    if [[ "$mode" == twogdndepth2 || "$mode" == twogdndepthlive* || ( "$mode" != twogdndepthold2 && "$mode" == twogdndepth* && "${MTP_PAIR:-false}" == true ) ]]; then
      grep -qx 'live_mix=true live_router=true' "$dir/$mode.log"
      grep -q ' live_columns=true$' "$dir/$mode.log"
      grep -q ' live_ple=true$' "$dir/$mode.log"
    fi
    if [[ "$mode" == twogdndepthguard* ]]; then
      grep -Eq '^mtp_expert_guard_cuts=[1-9][0-9]*$' "$dir/$mode.log"
      grep -Eq '^mtp_expert_prefix=2 width=2 calls=[1-9]' "$dir/$mode.log"
    fi
    if [[ "$mode" == twogdndepth5 ]]; then
      # Full tiles bypass partial dispatch, but verifier traffic is counted.
      grep '^mtp_expert_split=false calls=[1-9]' "$dir/$mode.log"
      awk '
        /^mtp_outcome=/ {split($2,c,"="); split($3,p,"="); calls+=c[2]; proposed+=p[2]}
        /^mtp_calls=/ {split($1,a,"="); total=a[2]}
        /^mtp_expert_width=6 / {split($2,w,"="); layers=w[2]}
        /^mtp_expert_prefix=6 width=6 / {split($3,f,"="); full=f[2]}
        END {exit !(calls > 0 && calls == total && proposed == 5*calls && layers == 40*calls && full == calls)}
      ' "$dir/$mode.log"
    elif [[ "$mode" == twogdnendconfidence5 ]] && grep -qx 'mtp_first_bypassed=110' "$dir/$mode.log"; then
      # Every draft was vetoed on the 112-token fixture. No verification work.
      grep -F 'mtp_calls=110 mtp_accepted=[0, 0, 0, 0, 0]' "$dir/$mode.log"
      grep '^mtp_expert_split=false calls=0 routes=0 groups=0 singletons=0 ' "$dir/$mode.log"
    elif [[ "${MTP_EXPERTS:-false}" == true && "$mode" == two* ]]; then
      expected=false
      if [[ "$mode" == *split? ]]; then expected=true; fi
      grep -Eq "^mtp_expert_split=$expected calls=[1-9][0-9]* routes=[1-9][0-9]* groups=[1-9][0-9]* singletons=[1-9]" "$dir/$mode.log"
    fi
    if [[ "$hot_groups" == true && "$mode" == two* ]]; then
      if [[ "$mixed" == true ]]; then
        grep -qx 'q45_fold=true' "$dir/$mode.log"
        for feature in TWO SHARED_PLANES COLUMNS; do
          var="QROX_Q45_$feature"
          on=false
          if [[ "${!var}" == 1 ]]; then on=true; fi
          grep -x "q45_${feature,,}=$on" "$dir/$mode.log"
        done
      fi
      stack=false
      if [[ "$QROX_MTP_STACK_PAIR" == 1 ]]; then stack=true; fi
      gate=false down=false
      case "$QROX_MTP_Q6_TWO" in gate|both) gate=true ;; esac
      case "$QROX_MTP_Q6_TWO" in down|both) down=true ;; esac
      grep -qx "mtp_q6_two_gate=$gate down=$down" "$dir/$mode.log"
      if [[ $QROX_MTP_LOCAL_PAIR == 1 ]]; then grep -qx 'mtp_local_pair=true' "$dir/$mode.log"; fi
      grep -qx "mtp_stack_pair=$stack" "$dir/$mode.log"
      if [[ "$mode" == twogdnendcutdown8bothpairsplit1 || "$mode" == twogdnendcutbothpairsplit1 ]]; then
        down8=false
        if [[ "$QROX_MTP_DOWN8" == 1 ]]; then down8=true; fi
        grep -qx "mtp_down8=$down8" "$dir/$mode.log"
        awk -F'[= ]' '/^mtp_expert_width=2 / { valid = ($4 > 0 && $6 > 0 && $8 > $6 && $8 <= 2 * $6) }
                     /^mtp_expert_phases=2 / { phases = ($3 == "setup_ms" && $4 > 0 && $5 == "reduce_ms" && $6 > 0) }
                     END { exit !(valid && phases) }' "$dir/$mode.log"
      fi
      if [[ "$mode" == twogdnendconfidence5 ]] && grep -qx 'mtp_first_bypassed=110' "$dir/$mode.log"; then
        grep -x 'mtp_group_split=0 multi_groups=0' "$dir/$mode.log"
      else
        grep -Eq "^mtp_group_split=$QROX_MTP_GROUP_SPLIT multi_groups=[1-9]" "$dir/$mode.log"
      fi
      {
        grep '^mtp_calls=' "$dir/$mode.log" | cut -d']' -f1
        grep '^mtp_expert_split=' "$dir/$mode.log" | cut -d' ' -f2-5
      } > "$dir/hot_counts"
      # A different proposal vocabulary can change acceptance and routing. Final IDs still match plain.
      ref="$dir/hot_ref_${QROX_MTP_EXPERT_GUARD}_${QROX_MTP_END}_${QROX_MTP_DRAFT}_${QROX_MTP_COARSE_ROWS}_${QROX_MTP_ADAPT_ROWS}"
      if [[ "$mode" == twogdnendconfidence* ]]; then ref="${ref}_confidence"; fi
      if [[ ! -f "$ref" ]]; then cp "$dir/hot_counts" "$ref"; fi
      diff -u "$ref" "$dir/hot_counts"
    fi
    if [[ "$shared_rows" == true && "$mode" == two* ]]; then
      expected=Off
      if [[ "$mode" == *rows? ]]; then expected=Parallel; fi
      if [[ "$mode" == twogdnlocal* ]]; then expected=Local; fi
      grep -Eq "^mtp_shared_rows=$expected calls=[1-9]" "$dir/$mode.log"
      {
        grep '^mtp_calls=' "$dir/$mode.log" | cut -d']' -f1
        grep '^mtp_expert_split=' "$dir/$mode.log" | cut -d' ' -f2-5
        grep '^mtp_shared_rows=' "$dir/$mode.log" | cut -d' ' -f2
      } > "$dir/counts"
      reference="$dir/counts-${mode: -1}"
      if [[ ! -f "$reference" ]]; then cp "$dir/counts" "$reference"; fi
      diff -u "$reference" "$dir/counts"
    fi
    if [[ "$mode" == *trim? ]]; then
      grep -Eq '^mtp_skipped_inputs=[1-9]' "$dir/$mode.log"
    fi
    if [[ "${MTP_GDN:-false}" == true ]]; then
      expected=false
      if [[ "$mode" == *gdn* ]]; then expected=true; fi
      if [[ "$mode" == two* ]]; then
        calls=$(awk -F'[= ]' '/^mtp_calls=/{print $2}' "$dir/$mode.log")
        (( calls > 0 ))
        # Each verification visits 30 GDN layers in this fixture.
        projections=$((30 * calls))
        fixed=false
        if [[ "$mode" == twogdnfixed* ]]; then fixed=true; fi
        grep "^gdn_fixed_two=$fixed state_calls=$projections state_ms=" "$dir/$mode.log"
        direct=0
        if [[ "$expected" == true ]]; then direct=$((2 * projections)); fi
        grep "^gdn_pair_rows=$QROX_GDN_PAIR_ROWS input_calls=$projections output_calls=$projections direct_calls=$direct " "$dir/$mode.log"
      fi
      grep -q " gdn_prefix=$expected$" "$dir/$mode.log"
    fi
    if [[ "${MTP_ROUTER:-false}" == true ]]; then
      expected=false
      if [[ "$mode" == twobothroute* ]]; then expected=true; fi
      grep -q " live_router=$expected$" "$dir/$mode.log"
    fi
    if [[ "${MTP_PLE:-false}" == true ]]; then
      expected=false
      if [[ "$mode" == twoboth*ple* ]]; then expected=true; fi
      grep -q "^ple_parallel=true live_ple=$expected$" "$dir/$mode.log"
    fi
    if [[ "$mode" == *borrowgate1 || "$mode" == twodefault1 ]]; then grep '^borrow_pair_calls=[1-9]' "$dir/$mode.log"; fi
    if [[ "$mode" == *gate[23] ]]; then
      grep '^fuse_gate34_calls=[1-9]' "$dir/$mode.log"
      # Check both the number of verifications and acceptance by position.
      for variant in "${mode/gate/}" "$mode"; do
        grep '^mtp_calls=' "$dir/$variant.log" | cut -d']' -f1 > "$dir/$variant.counts"
      done
      diff -u "$dir/${mode/gate/}.counts" "$dir/$mode.counts"
    fi
    if [[ "$mode" == *gate1 || "$mode" == twodefault1 ]]; then grep '^fuse_gate2_calls=[1-9]' "$dir/$mode.log"; fi
    if [[ "$mode" == twodefault1 ]]; then
      grep -q '^ple_parallel=true live_ple=true$' "$dir/$mode.log"
      grep -q '^live_mix=true live_router=true$' "$dir/$mode.log"
      grep -q 'live_columns=true' "$dir/$mode.log"
    fi
    if [[ "$mode" == *panelio1 ]]; then
      lanes=false
      if [[ "$mode" == *lanepanelio1 ]]; then lanes=true; fi
      grep "^gdn_panel2_lanes=$lanes$" "$dir/$mode.log"
      grep '^mtp_calls=' "$dir/$mode.log" | cut -d']' -f1 > "$dir/panel_counts"
      if [[ ! -f "$dir/panel_ref" ]]; then cp "$dir/panel_counts" "$dir/panel_ref"; fi
      diff -u "$dir/panel_ref" "$dir/panel_counts"
      grep "^gdn_panel2_rows=$QROX_GDN_PANEL2_ROWS$" "$dir/$mode.log"
      grep '^gdn16_released_bytes=[1-9]' "$dir/$mode.log"
      grep '^gdn16_pack_ms=' "$dir/$mode.log"
    fi
    if [[ "$mode" == *rate1 ]]; then
      expected=false
      if [[ "$QROX_MTP_SAVINGS" == 1 ]]; then expected=true; fi
      grep "^mtp_savings=$expected " "$dir/$mode.log"
      grep '^draft_rate_pauses=' "$dir/$mode.log"
      grep '^draft_early_pauses=' "$dir/$mode.log"
      grep '^draft_first_tokens=' "$dir/$mode.log"
    fi
    if [[ "$QROX_MTP_FIRST_PCT" != 0 ]]; then
      grep -x "mtp_first_pct=$QROX_MTP_FIRST_PCT" "$dir/$mode.log"
      grep '^mtp_first_bypassed=' "$dir/$mode.log"
    fi
    if [[ "$mode" == twobothrouteplehigh1 ]]; then grep -Eq "^mtp_first_bypassed=[1-9]" "$dir/$mode.log"; fi
    if [[ "$mode" == *prune3 ]]; then grep -Eq '^mtp_tail_pruned=[1-9]' "$dir/$mode.log"; fi
    if [[ "$mode" == *ymm1 ]]; then grep -q "^q8_tail_rows=ymm " "$dir/$mode.log"; fi
    if [[ "$mode" == *pair1 ]]; then grep '^gdn_input_pair=true$' "$dir/$mode.log"; fi
    if [[ "$mode" == *gap3 ]]; then grep -Eq '^mtp_gap_saved_steps=[1-9]' "$dir/$mode.log"; fi
    if [[ "$mode" == two* ]]; then grep -q "mtp_coarse_bits=2" "$dir/$mode.log"; fi
    if [[ "$mode" == coarse* ]]; then grep -Eq '^mtp_coarse_columns=[1-9]' "$dir/$mode.log"; fi
    if [[ "$mode" == plain_wide || "$mode" == twohybridwide1 ]]; then grep -Eq '^lookup .*long_attempts=[1-9]' "$dir/$mode.log"; fi
    grep -E '^(lookup |head_mix_calls=|ple_parallel=|q8_tail_rows=|head_coarse_|mtp_|threads=|blocks=|prefill=|live_mix=|prompt_parallel=)' "$dir/$mode.log"
    grep '^seq=0 ids=' "$dir/$mode.log" > "$dir/$mode.ids"
    diff -u "$dir/plain.ids" "$dir/$mode.ids"
    if [[ "$mode" == twodefaultcopy5 ]]; then grep -Eq '^mtp_copy_min=2 .* copied=[1-9]' "$dir/$mode.log"; fi
    if [[ "$mode" == twoseed1 ]]; then grep -q '^mtp_outcome=history_' "$dir/$mode.log"; fi
  done
  if [[ "${MTP_SEED:-false}" == true ]]; then
    # Separate correctness test. Prepend a misleading continuation
    # to force rollback after an accepted MTP seed. Never time this
    # as a throughput workload, since it uses the warmup output.
    python3 - "$dir" <<'PY'
import json, sys
from pathlib import Path
root = Path(sys.argv[1])
prompt = list(map(int, (root / 'input').read_text().split()))
generated = json.loads((root / 'plain.ids').read_text().split('ids=')[1])
# At the first verification only the first generated token and seed
# can match. Deliberately make the next token wrong.
short = generated[:2] + [(generated[2] + 1) % 248320]
(root / 'short').write_text(' '.join(map(str, short + prompt)) + '\n')
# Worked row followed by a second row whose third token is wrong.
# Preserve prompt length and final token. Only the first row is shown.
first = prompt[1:7]
sep = [prompt[0]]
rows = sep + first + sep + short + generated[3:6] + sep
record = rows + prompt[len(rows):-7] + first + prompt[-1:]
(root / 'record').write_text(' '.join(map(str, record)) + '\n')
trap = prompt[-4:] + generated[:3] + [20000, 20001, 20002, 20003]
(root / 'trap').write_text(' '.join(map(str, trap + prompt)) + '\n')
# One seed leaves two conflicting continuations. Two disambiguate them.
alt = trap.copy()
alt[6] = (alt[6] + 77) % 248320
(root / 'ambiguous').write_text(' '.join(map(str, alt + trap + prompt)) + '\n')
PY
    export QROX_PREDICT=40
    unset QROX_BORROW_PAIR QROX_FUSE_GATE2 QROX_LIVE_GDN QROX_LIVE_QSA QROX_LIVE_MIX QROX_LIVE_COLUMNS QROX_LIVE_ROUTER QROX_LIVE_PLE
    target/release/qrox "$model" --generate "$dir/trap" > "$dir/trap-plain.log"
    QROX_MTP="$model" QROX_MTP_HISTORY_TAIL=1 QROX_MTP_DRAFT=1 QROX_MTP_COARSE=2 target/release/qrox "$model" --generate "$dir/trap" > "$dir/trap-seed.log"
    diff -u <(grep '^seq=0 ids=' "$dir/trap-plain.log") <(grep '^seq=0 ids=' "$dir/trap-seed.log")
    grep '^mtp_outcome=history_reject ' "$dir/trap-seed.log"
    QROX_MTP="$model" QROX_MTP_COPY_MIN=2 QROX_MTP_DRAFT=5 QROX_MTP_COARSE=2 target/release/qrox "$model" --generate "$dir/trap" > "$dir/trap-copy.log"
    diff -u <(grep '^seq=0 ids=' "$dir/trap-plain.log") <(grep '^seq=0 ids=' "$dir/trap-copy.log")
    grep '^mtp_outcome=history_reject ' "$dir/trap-copy.log"
    QROX_PREDICT=12 target/release/qrox "$model" --generate "$dir/ambiguous" > "$dir/ambiguous-plain.log"
    QROX_PREDICT=12 QROX_MTP="$model" QROX_MTP_COPY_MIN=2 QROX_MTP_DRAFT=5 QROX_MTP_COARSE=2 \
      target/release/qrox "$model" --generate "$dir/ambiguous" > "$dir/ambiguous-copy.log"
    diff -u <(grep '^seq=0 ids=' "$dir/ambiguous-plain.log") <(grep '^seq=0 ids=' "$dir/ambiguous-copy.log")
    grep -E '^mtp_copy_min=2 hits_by_depth=\[[0-9]+, [1-9]' "$dir/ambiguous-copy.log"
    grep '^mtp_outcome=history_reject ' "$dir/ambiguous-copy.log"
    export QROX_PREDICT=8
    target/release/qrox "$model" --generate "$dir/short" > "$dir/short-plain.log"
    QROX_MTP="$model" QROX_MTP_HISTORY_TAIL=1 QROX_MTP_SHORT_KEY=1 QROX_MTP_DRAFT=1 QROX_MTP_COARSE=2 \
        target/release/qrox "$model" --generate "$dir/short" > "$dir/short-seed.log"
    diff -u <(grep '^seq=0 ids=' "$dir/short-plain.log") <(grep '^seq=0 ids=' "$dir/short-seed.log")
    grep '^mtp_outcome=history_reject ' "$dir/short-seed.log"
    target/release/qrox "$model" --generate "$dir/record" > "$dir/record-plain.log"
    QROX_MTP="$model" QROX_MTP_HISTORY_TAIL=1 QROX_MTP_RECORD=1 QROX_MTP_DRAFT=1 QROX_MTP_COARSE=2 \
        target/release/qrox "$model" --generate "$dir/record" > "$dir/record-seed.log"
    diff -u <(grep '^seq=0 ids=' "$dir/record-plain.log") <(grep '^seq=0 ids=' "$dir/record-seed.log")
    grep '^mtp_record=true hits=1$' "$dir/record-seed.log"
    grep '^mtp_outcome=history_reject calls=1 proposed=5 accepted=1 ' "$dir/record-seed.log"
  fi
