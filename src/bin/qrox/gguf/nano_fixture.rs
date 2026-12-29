//! Reproducible transport fixture for the pinned Nano GGUF. Never use for accuracy.
use super::*;
use std::io::{Cursor, Write};

#[test]
#[ignore = "requires pinned GGUF header and two raw expert ranges under build/"]
fn make_nano_fixture() -> io::Result<()> {
    let input = std::fs::read("build/nano.header")?;
    let mut r = Cursor::new(&input);
    let idx = Index::scan(&mut r)?;
    assert_eq!(idx.nano_layers(53_382_640_032)?, 28);
    assert_eq!(idx.base, 19_266_304);
    r.set_position(8);
    let count = u64le(&mut r)?;
    let keys = u64le(&mut r)?;
    let mut buf = input[..24].to_vec();
    for _ in 0..keys {
        let start = r.position() as usize;
        let key = name(&mut r)?;
        let kind = u32le(&mut r)?;
        let pos = r.position() as usize;
        skip(&mut r, kind, 1)?;
        let end = r.position() as usize;
        buf.extend(&input[start..pos]);
        match key.as_str() {
            "nemochonk.block_count" => buf.extend(4u32.to_le_bytes()),
            "nemochonk.expert_count" => buf.extend(16u32.to_le_bytes()),
            _ if kind == 9 && key.starts_with("nemochonk.") => {
                assert_eq!(end - pos, 12 + 40 * 4);
                buf.extend(&input[pos..pos + 4]);
                buf.extend(4u64.to_le_bytes());
                buf.extend(&input[pos + 12..pos + 28]);
            }
            _ => buf.extend(&input[pos..end]),
        }
    }
    let mut offsets = std::collections::HashMap::new();
    let mut size = 0u64;
    for _ in 0..count {
        let start = r.position() as usize;
        let key = name(&mut r)?;
        let t = &idx.tensors[&key];
        assert_eq!(t.rank, 4);
        let pos = r.position() as usize + 4;
        r.set_position((pos + 44) as u64);
        if key.starts_with("blk.") && key.split('.').nth(1).unwrap().parse::<usize>().unwrap() >= 4
        {
            continue;
        }
        buf.extend(&input[start..pos]);
        let mut dims = t.dims;
        if key.contains("_exps.") || key.contains("ffn_gate_inp.") || key.contains("exp_probs_b.") {
            for d in &mut dims {
                if *d == 512 {
                    *d = 16
                }
            }
        }
        for d in dims {
            buf.extend(d.to_le_bytes())
        }
        buf.extend(t.kind.to_le_bytes());
        buf.extend(size.to_le_bytes());
        offsets.insert(key, size);
        let block = match t.kind {
            0 => 128,
            8 => 34,
            30 => 64,
            39 => 17,
            _ => panic!("unexpected type"),
        };
        size += (dims.iter().product::<u64>() * block / 32).next_multiple_of(32);
    }
    buf[8..16].copy_from_slice(&(offsets.len() as u64).to_le_bytes());
    buf.resize(buf.len().next_multiple_of(32), 0);
    let mut file = std::fs::File::create_new("build/nano-fixture.gguf")?;
    file.write_all(&buf)?;
    file.set_len(buf.len() as u64 + size)?;
    let mut put = |k: &str, offset: u64, data: &[u8]| -> io::Result<()> {
        file.seek(SeekFrom::Start(buf.len() as u64 + offsets[k] + offset))?;
        file.write_all(data)
    };
    for part in ["up", "down"] {
        let raw = std::fs::read(format!("build/nano.{part}"))?;
        assert_eq!(raw.len(), 1_671_168);
        put(&format!("blk.3.ffn_{part}_exps.weight"), 0, &raw)?;
    }
    // Carry a one-hot input across the residual streams to a scripted Q8 head.
    for k in offsets.keys().filter(|k| k.contains("_mix.")) {
        for i in [0, 8, 16] {
            put(k, i, &0x3f80u16.to_le_bytes())?;
        }
    }
    put("hc_head_read.weight", 0, &1f32.to_le_bytes())?;
    put("output_norm.weight", 0, &1f32.to_le_bytes().repeat(3072))?;
    let mut bit = |k: &str, id: u64, i: u64, v: u8| -> io::Result<()> {
        put(k, id * 3264, &0x3000u16.to_le_bytes())?;
        put(k, id * 3264 + 2 + i, &[v])
    };
    // [/INST] -> [TOOL_CALLS]lookup[ARGS]{"id":7}</s>, or Hello when token 9 is suppressed.
    let seq = [4, 9, 64925, 32, 3745, 1328, 1557, 1055, 1125, 2];
    for (i, pair) in seq.windows(2).enumerate() {
        bit("token_embd.weight", pair[0], i as u64, 8)?;
        bit("output.weight", pair[1], i as u64, 8)?;
    }
    bit("output.weight", 21424, 0, 7)?;
    bit("token_embd.weight", 21424, 10, 8)?;
    bit("output.weight", 2, 10, 8)
}
