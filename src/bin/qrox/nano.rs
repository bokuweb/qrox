//! CPU compatibility path. Keep Nano's graph and embedded Jinja in llama-server.
use std::{
    fs::File,
    io::{self, BufReader},
    os::unix::process::CommandExt,
    process::Command,
};

fn configure_grammar_cache(cmd: &mut Command, slots: usize, explicit: bool) {
    if slots == 8 && !explicit {
        cmd.env("QROX_GRAMMAR_CACHE", "1");
    }
}

#[test]
fn grammar_cache_only_defaults_for_eight_slots() {
    for slots in [1, 2, 4, 8] {
        for explicit in [false, true] {
            let mut cmd = Command::new("llama-server");
            configure_grammar_cache(&mut cmd, slots, explicit);
            let set = cmd
                .get_envs()
                .any(|(k, v)| k == "QROX_GRAMMAR_CACHE" && v == Some(std::ffi::OsStr::new("1")));
            assert_eq!(set, slots == 8 && !explicit);
        }
    }
}

// Keep the packed dense layers unchanged when isolating the MoE path.
fn expert_overrides(cmd: &mut Command, mx: Option<&str>, queue: Option<&str>) -> io::Result<()> {
    for (key, value) in [("QROX_NANO_MXFP4", mx), ("QROX_NANO_QUEUE", queue)] {
        if let Some(v) = value {
            if !matches!(v, "0" | "1") {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidInput,
                    format!("expected {key}=0 or 1"),
                ));
            }
            cmd.env(key, v);
        }
    }
    if mx == Some("0") {
        cmd.env("QROX_NANO_QUEUE", "0");
    }
    Ok(())
}

#[test]
fn isolate_experts_without_changing_dense_layout() {
    for (mx, queue, expected) in [
        (None, None, ("1", "1")),
        (None, Some("0"), ("1", "0")),
        (Some("0"), Some("1"), ("0", "0")),
    ] {
        let mut cmd = Command::new("llama-server");
        configure_parallel(&mut cmd, &[], 8, None, None).unwrap();
        expert_overrides(&mut cmd, mx, queue).unwrap();
        let value = |key: &str| {
            cmd.get_envs()
                .find(|(k, _)| *k == key)
                .unwrap()
                .1
                .unwrap()
                .to_str()
                .unwrap()
        };
        assert_eq!(
            (value("QROX_NANO_MXFP4"), value("QROX_NANO_QUEUE")),
            expected
        );
        assert_eq!(value("QROX_NANO_DOT16"), "1");
        assert_eq!(value("QROX_NANO_BODY16"), "1");
    }
    assert!(expert_overrides(&mut Command::new("server"), Some("no"), None).is_err());
}

fn configure_parallel(
    cmd: &mut Command,
    args: &[String],
    slots: usize,
    dot: Option<&std::ffi::OsStr>,
    profile: Option<&std::ffi::OsStr>,
) -> io::Result<()> {
    for arg in args {
        match arg.split('=').next().unwrap() {
            "--no-repack" | "--load-mode" | "-m" | "--model" | "-np" | "--parallel" => {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidInput,
                    format!("conflicting parallel option {arg}"),
                ));
            }
            _ => {}
        }
    }
    // DOT16 reuses a Q8 panel across eight columns. Keep the previous
    // layout for shorter runs or an explicit comparison with DOT16=0.
    if slots == 8 && dot.is_none() {
        cmd.env("QROX_NANO_DOT16", "1");
    }
    for key in [
        "MMAP",
        "HEAD",
        "DENSE",
        "SINGLE",
        "WIDE",
        "MXFP4",
        "QUEUE",
        "RANGES",
        "HEAD16",
        "BODY16",
        "RETURN16",
        "LANES16",
        "STREAM_PACK",
    ] {
        cmd.env(format!("QROX_NANO_{key}"), "1");
    }
    for key in [
        "QROX_TRACE",
        "QROX_TRACE_Q8_SHAPES",
        "QROX_TRACE_WAIT",
        "QROX_NANO_QUEUE_TRACE",
        "QROX_NANO_PAGE_TRACE",
        "QROX_NANO_ZERO_TRACE",
    ] {
        cmd.env_remove(key);
    }
    match profile {
        None => {}
        Some(mode) if mode == "0" => {}
        Some(mode) if mode == "ops" || mode == "wait" => {
            cmd.env("QROX_TRACE", "types")
                .env("QROX_TRACE_Q8_SHAPES", "1")
                .env("QROX_NANO_QUEUE_TRACE", "1");
            if mode == "wait" {
                cmd.env("QROX_TRACE_WAIT", "1");
            }
        }
        _ => {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "expected QROX_NANO_PROFILE=0, ops or wait",
            ))
        }
    }
    cmd.env("QROX_NANO_PREPARE", "0").args(args);
    Ok(())
}

// An explicit -np disables llama-server's automatic unified KV selection.
// Use the same layout for both children in paired runs, including the stock
// binary, unless the caller has explicitly chosen the KV layout.
fn configure_kv(cmd: &mut Command, slots: usize, requested: bool, explicit: bool, args: &[String]) {
    if slots > 1
        && requested
        && !explicit
        && !args.iter().any(|arg| {
            matches!(
                arg.split('=').next(),
                Some("-kvu" | "--kv-unified" | "-no-kvu" | "--no-kv-unified")
            )
        })
    {
        cmd.env("LLAMA_ARG_KV_UNIFIED", "1");
    }
}

fn supported() -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        is_x86_feature_detected!("avx512vnni")
            && is_x86_feature_detected!("avx512vl")
            && is_x86_feature_detected!("avx512bw")
            && is_x86_feature_detected!("avx512vbmi")
            && is_x86_feature_detected!("f16c")
            && is_x86_feature_detected!("fma")
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        false
    }
}

// The parallel launcher has already checked Nano 95B and AVX-512 support.
// Preserve explicit settings and leave speculative replay independently opt-in.
fn configure_gdp(cmd: &mut Command, family: Option<u32>, present: impl Fn(&str) -> bool) {
    let speculative = cmd.get_args().any(|arg| {
        let flag = arg
            .to_str()
            .unwrap_or_default()
            .split('=')
            .next()
            .unwrap_or_default();
        flag.starts_with("--spec-") || matches!(flag, "-md" | "--model-draft")
    });
    if matches!(family, Some(0x19 | 0x1a))
        && !speculative
        && ![
            "QROX_NANO_GDP",
            "LLAMA_ARG_SPEC_TYPE",
            "LLAMA_ARG_SPEC_DRAFT_MODEL",
        ]
        .into_iter()
        .any(present)
    {
        cmd.env("QROX_NANO_GDP", "1");
    }
}

#[test]
fn gdp_defaults_only_for_regular_amd_parallel_decode() {
    for arg in [
        "--spec-type",
        "--spec-type=draft-mtp",
        "--spec-draft-model",
        "-md",
        "--model-draft",
    ] {
        let mut cmd = Command::new("llama-server");
        cmd.arg(arg);
        configure_gdp(&mut cmd, Some(0x1a), |_| false);
        assert_eq!(cmd.get_envs().count(), 0);
    }
    for family in [None, Some(0x19), Some(0x1a), Some(0x1b)] {
        for key in [
            "",
            "QROX_NANO_GDP",
            "LLAMA_ARG_SPEC_TYPE",
            "LLAMA_ARG_SPEC_DRAFT_MODEL",
        ] {
            let mut cmd = Command::new("llama-server");
            configure_gdp(&mut cmd, family, |name| name == key);
            let value = cmd.get_envs().find(|(k, _)| *k == "QROX_NANO_GDP");
            let enabled = key.is_empty() && matches!(family, Some(0x19) | Some(0x1a));
            assert_eq!(
                value.map(|(_, v)| v),
                enabled.then_some(Some(std::ffi::OsStr::new("1")))
            );
        }
    }
}

pub fn serve(file: &str, slots: Option<String>, extra: Option<Vec<String>>) -> io::Result<()> {
    let parallel = extra.is_some();
    if parallel && slots.is_none() {
        return Err(io::ErrorKind::InvalidInput.into());
    }
    let n = match slots.as_deref().unwrap_or("1") {
        "1" => 1,
        "2" => 2,
        "4" => 4,
        "8" => 8,
        _ => {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "expected 1, 2, 4 or 8 slots",
            ))
        }
    };
    let mut reader = BufReader::with_capacity(256 * 1024, File::open(file)?);
    let len = reader.get_ref().metadata()?.len();
    let index = super::gguf::Index::scan(&mut reader)?;
    let layers = index.nano_layers(len)?;
    eprintln!("Nano MXFP4: {layers} routed layers, {n} CPU slots");
    let server = std::env::var_os("QROX_LLAMA_SERVER")
        .unwrap_or_else(|| "build/qrox/bin/llama-server".into());
    let port = std::env::var("QROX_PORT")
        .unwrap_or_else(|_| "8080".into())
        .parse::<u16>()
        .map_err(|_| io::ErrorKind::InvalidInput)?;
    let mut cmd = Command::new(server);
    cmd.args([
        "-m",
        file,
        "--host",
        "127.0.0.1",
        "--port",
        &port.to_string(),
        "-ngl",
        "0",
        "--jinja",
        "--no-ui",
        "-np",
        &n.to_string(),
    ]);
    if !extra
        .as_deref()
        .unwrap_or_default()
        .iter()
        .any(|s| matches!(s.split('=').next(), Some("-c" | "--ctx-size")))
    {
        let ctx = match std::env::var("QROX_NANO_CTX") {
            Ok(v) => v
                .parse::<std::num::NonZeroUsize>()
                .map_err(|_| io::ErrorKind::InvalidInput)?
                .get(),
            Err(std::env::VarError::NotPresent) => 8192 * n,
            Err(_) => return Err(io::ErrorKind::InvalidInput.into()),
        };
        cmd.arg("-c").arg(ctx.to_string());
    }
    // llama.cpp selects -tb for any multi-token graph, including parallel decode.
    for (key, flag) in [("QROX_THREADS", "-t"), ("QROX_NANO_BATCH_THREADS", "-tb")] {
        if let Ok(t) = std::env::var(key) {
            let threads = t
                .parse::<std::num::NonZeroUsize>()
                .map_err(|_| io::ErrorKind::InvalidInput)?;
            cmd.arg(flag).arg(threads.to_string());
        }
    }
    let enabled = |key| std::env::var(key).as_deref() == Ok("1");
    if parallel && (layers != 28 || !supported()) {
        return Err(io::Error::new(
            io::ErrorKind::Unsupported,
            "Nano 95B parallel preset requires x86 AVX-512 VNNI/VBMI",
        ));
    }
    configure_kv(
        &mut cmd,
        n,
        [
            "QROX_NANO_PREFIX",
            "QROX_NANO_GROUP",
            "QROX_NANO_WHOLE",
            "QROX_NANO_RAGGED",
        ]
        .iter()
        .any(|&k| enabled(k)),
        std::env::var_os("LLAMA_ARG_KV_UNIFIED").is_some(),
        extra.as_deref().unwrap_or_default(),
    );
    let mmap = parallel || enabled("QROX_NANO_MMAP");
    if mmap {
        cmd.args(["--load-mode", "mmap", "--no-warmup", "--cache-ram", "0"]);
    }
    let pack16 = matches!(
        std::env::var("QROX_NANO_PACK16").as_deref(),
        Ok("1" | "test-scalar")
    );
    if !parallel
        && !enabled("QROX_NANO_STOCK_REPACK")
        && !pack16
        && !enabled("QROX_NANO_HEAD16")
        && !enabled("QROX_NANO_BODY16")
        && !enabled("QROX_NANO_RETURN16")
        && (mmap
            || enabled("QROX_NANO_DENSE")
            || enabled("QROX_NANO_HEAD")
            || enabled("QROX_NANO_MXFP4"))
    {
        cmd.arg("--no-repack");
    }
    if let Some(value) = std::env::var_os("QROX_NANO_COPY") {
        let limit = if std::env::var("QROX_NANO_CONSENSUS").as_deref() == Ok("sequence") {
            31
        } else {
            16
        };
        let depth = value
            .to_str()
            .and_then(|s| s.parse::<usize>().ok())
            .filter(|n| (1..=limit).contains(n))
            .ok_or_else(|| {
                io::Error::new(
                    io::ErrorKind::InvalidInput,
                    format!("expected QROX_NANO_COPY=1..{limit}"),
                )
            })?;
        if std::env::var_os("QROX_NANO_MTP").is_some() {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "select either Nano copy or MTP",
            ));
        }
        cmd.args([
            "--spec-type",
            "ngram-simple",
            "--spec-ngram-simple-size-n",
            "3",
            "--spec-ngram-simple-size-m",
        ])
        .arg(depth.to_string());
    }
    if let Some(path) = std::env::var_os("QROX_NANO_MTP") {
        let depth = std::env::var("QROX_NANO_DRAFT").unwrap_or_else(|_| "1".into());
        if !matches!(depth.as_str(), "1" | "2" | "3" | "4") || layers != 28 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "expected Nano 95B and draft depth 1..4",
            ));
        }
        let mut draft = BufReader::with_capacity(256 * 1024, File::open(&path)?);
        let size = draft.get_ref().metadata()?.len();
        super::gguf::Index::scan(&mut draft)?.nano_mtp(size)?;
        cmd.args(["--spec-type", "draft-mtp", "--spec-draft-model"])
            .arg(path)
            .args([
                "--spec-draft-ngl",
                "0",
                "--spec-draft-n-max",
                &depth,
                "--spec-draft-n-min",
                "1",
            ]);
        if let Ok(t) = std::env::var("QROX_THREADS") {
            cmd.arg("--spec-draft-threads").arg(t);
        }
    }
    if let Some(args) = extra {
        configure_parallel(
            &mut cmd,
            &args,
            n,
            std::env::var_os("QROX_NANO_DOT16").as_deref(),
            std::env::var_os("QROX_NANO_PROFILE").as_deref(),
        )?;
        expert_overrides(
            &mut cmd,
            std::env::var("QROX_NANO_MXFP4").ok().as_deref(),
            std::env::var("QROX_NANO_QUEUE").ok().as_deref(),
        )?;
        configure_grammar_cache(
            &mut cmd,
            n,
            std::env::var_os("QROX_GRAMMAR_CACHE").is_some(),
        );
        configure_gdp(&mut cmd, qrox::q8::nano_amd_family(), |key| {
            std::env::var_os(key).is_some()
        });
    }
    Err(cmd.exec())
}

#[test]
fn parallel_dot16_default_respects_explicit_layout() {
    use std::ffi::OsStr;
    for slots in [1, 2, 4, 8] {
        for setting in [None, Some("0"), Some("1")] {
            let mut cmd = Command::new("llama-server");
            configure_parallel(&mut cmd, &[], slots, setting.map(OsStr::new), None).unwrap();
            let override_value = cmd.get_envs().find(|(k, _)| *k == "QROX_NANO_DOT16");
            if slots == 8 && setting.is_none() {
                assert_eq!(override_value.unwrap().1, Some(OsStr::new("1")));
            } else {
                assert!(
                    override_value.is_none(),
                    "inherit explicit or shorter-run setting"
                );
            }
        }
    }
}

#[test]
fn parallel_server_options() {
    let mut cmd = Command::new("llama-server");
    configure_parallel(&mut cmd, &["-fa".into(), "on".into()], 8, None, None).unwrap();
    let env: std::collections::HashMap<_, _> = cmd.get_envs().collect();
    for key in ["QUEUE", "RANGES", "HEAD16", "BODY16", "RETURN16", "LANES16"] {
        assert_eq!(
            env[std::ffi::OsStr::new(&format!("QROX_NANO_{key}"))],
            Some(std::ffi::OsStr::new("1"))
        );
    }
    assert!(!env.contains_key(std::ffi::OsStr::new("QROX_NANO_PACK16")));
    assert_eq!(env[std::ffi::OsStr::new("QROX_NANO_QUEUE_TRACE")], None);
    assert!(cmd.get_args().eq(["-fa", "on"]));
    for arg in ["--no-repack", "--model=other", "-np"] {
        assert!(configure_parallel(&mut cmd, &[arg.into()], 8, None, None).is_err());
    }
}

#[test]
fn explicit_slots_enable_requested_sharing_without_overriding_kv_options() {
    for (n, requested, explicit, flag, auto) in [
        (1, true, false, "", false),
        (8, false, false, "", false),
        (8, true, true, "", false),
        (8, true, false, "--no-kv-unified", false),
        (8, true, false, "-no-kvu", false),
        (8, true, false, "--kv-unified", false),
        (8, true, false, "-kvu", false),
        (2, true, false, "-fa", true),
        (8, true, false, "", true),
    ] {
        let mut cmd = Command::new("llama-server");
        configure_kv(&mut cmd, n, requested, explicit, &[flag.into()]);
        let value = cmd
            .get_envs()
            .find(|(k, _)| *k == "LLAMA_ARG_KV_UNIFIED")
            .and_then(|(_, v)| v);
        assert_eq!(value, auto.then_some(std::ffi::OsStr::new("1")));
    }
}

#[test]
fn profile_preserves_parallel_preset() {
    use std::ffi::OsStr;
    for mode in ["0", "ops", "wait"] {
        let mut cmd = Command::new("llama-server");
        configure_parallel(&mut cmd, &[], 8, None, Some(OsStr::new(mode))).unwrap();
        let env: std::collections::HashMap<_, _> = cmd.get_envs().collect();
        for key in ["QROX_NANO_DOT16", "QROX_NANO_QUEUE", "QROX_NANO_MXFP4"] {
            assert_eq!(env[OsStr::new(key)], Some(OsStr::new("1")));
        }
        for (key, on, value) in [
            ("QROX_TRACE", mode != "0", "types"),
            ("QROX_NANO_QUEUE_TRACE", mode != "0", "1"),
            ("QROX_TRACE_Q8_SHAPES", mode != "0", "1"),
            ("QROX_TRACE_WAIT", mode == "wait", "1"),
            ("QROX_NANO_PAGE_TRACE", false, ""),
            ("QROX_NANO_ZERO_TRACE", false, ""),
        ] {
            assert_eq!(env[OsStr::new(key)], on.then_some(OsStr::new(value)));
        }
    }
    assert!(configure_parallel(
        &mut Command::new("llama-server"),
        &[],
        8,
        None,
        Some(OsStr::new("typo"))
    )
    .is_err());
}
