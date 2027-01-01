"""Write a small stand-in for Qwen4-35B-A3B UD-Q6_K, to run qrox end to end.
usage: python synthetic_qwen4.py DIR [NOISE [SEED]], then run qrox on DIR/synthetic-00001-of-00002.gguf

The tensors have the real names, shapes and types, except that all trunk experts
are Q6_K by default. QROX_SYNTHETIC_MIXED=1 matches the Q5_K/Q6_K split. They share random data, so both shards need about 1.2 GB on disk. The text is meaningless. The next token mostly
depends on the current one, and NOISE controls how often the MTP layer agrees."""
import os
import random
import struct
import sys

GROUP = {0: (1, 4), 1: (1, 2), 8: (32, 34), 13: (256, 176), 14: (256, 210), 30: (1, 2)}
WIDTH, VOCAB, PLE_ROWS = 2048, 248320, 160003584


def f16(x):
    return struct.pack("<e", x)


def bf16(x):
    return struct.pack("<f", x)[2:]


def size(kind, dims):
    n = 1
    for d in dims:
        n *= d
    group, width = GROUP[kind]
    return n // group * width


def text(s):
    return struct.pack("<Q", len(s)) + s.encode()


def header(tensors, meta):
    out = b"GGUF" + struct.pack("<IQQ", 3, len(tensors), len(meta)) + b"".join(meta)
    for name, kind, dims, offset in tensors:
        out += text(name) + struct.pack("<I", len(dims))
        out += struct.pack(f"<{len(dims)}Q", *dims) + struct.pack("<IQ", kind, offset)
    return out + bytes(-len(out) % 32)


def random_data(n, random_bytes):
    # Python randbytes accepts at most INT_MAX bits per call.
    chunk = 8 << 20
    data = bytearray()
    for start in range(0, n, chunk):
        data.extend(random_bytes(min(chunk, n - start)))
    return data


def dense(n, scale, random_bytes):
    data = random_data(n, random_bytes)
    data[0::34], data[1::34] = (bytes([b]) * (n // 34) for b in f16(scale))
    return data


def q5(n, scale, random_bytes):
    # Eight groups with scale 8 and min 8. The last four scale/min
    # pairs share a byte. Center random codes around 16.
    data = random_data(n, random_bytes)
    header = f16(scale) + f16(16 * scale) + bytes([8] * 8 + [0x88] * 4)
    for i, value in enumerate(header):
        data[i::176] = bytes([value]) * (n // 176)
    return data


def q6(n, scale, random_bytes):
    data = random_data(n, random_bytes)
    for i in range(16):
        data[192 + i::210] = bytes([8]) * (n // 210)
    data[208::210], data[209::210] = (bytes([b]) * (n // 210) for b in f16(scale))
    return data


def main():
    out, noise = sys.argv[1], float(sys.argv[2]) if len(sys.argv) > 2 else 1.0
    random_bytes = random.Random(int(sys.argv[3])).randbytes if len(sys.argv) > 3 else os.urandom
    rng = random.Random(1)
    experts = size(14, [WIDTH, 512, 256])
    # Regions of data. Tensors point into them and overlap.
    floats = struct.pack("<2048f", *(rng.gauss(0, 0.02) for _ in range(2048)))
    identity = bytearray(size(8, [2 * WIDTH, WIDTH]))
    # Corrupt only the synthetic draft projection to exercise long miss runs.
    shift = 1 if os.getenv("QROX_SYNTHETIC_SHIFT_DRAFT") == "1" else 0
    for row in range(WIDTH):
        col = (row + shift) % WIDTH
        at = (row * 128 + col // 32) * 34
        identity[at:at + 2] = f16(1 / 127)
        identity[at + 2 + col % 32] = 127
    regions = {
        "dense": dense(size(8, [WIDTH, VOCAB]), 1e-4 * noise, random_bytes),
        "tokens": q6(size(14, [WIDTH, VOCAB]), 0.007, random_bytes),
        "experts": q6(experts, 5e-5 * noise, random_bytes),
        "identity": identity,
        "ones": struct.pack("<f", 1) * 8192,
        "router": b"".join(floats[4 * i:] + floats[:4 * i] for i in range(256)),
        "index": b"".join(bf16(rng.gauss(0, 0.02)) for _ in range(WIDTH * 512)),
        # Projections of the PLE rows, which are all zero.
        "zeros": size(30, [WIDTH, 4 * WIDTH]),
    }
    # Optional repetition fixture. Keep full vocabulary scan costs but only
    # allow a small set of rows to produce nonzero logits.
    repeat = os.getenv("QROX_SYNTHETIC_REPEAT") == "1"
    if repeat:
        regions["repeat_head"] = size(8, [WIDTH, VOCAB])
    # Nine opposite pairs give eight winners from an 18-expert hot set.
    # Rotate the set across layers without modifying MTP or shared gates.
    hot = os.getenv("QROX_SYNTHETIC_HOT") == "1"
    if hot:
        pos = regions["router"][:9 * WIDTH * 4]
        neg = struct.pack("<18432f", *(-x for (x,) in struct.iter_unpack("<f", pos)))
        pad = bytes((256 - 18) * WIDTH * 4)
        regions["hot"] = pad + pos + neg + pad
    mixed = os.getenv("QROX_SYNTHETIC_MIXED") == "1"
    if mixed:
        regions["q5"] = q5(size(13, [WIDTH, 512, 256]), 1e-4 * noise, random_bytes)
    base, end = {}, 0
    for name, data in regions.items():
        base[name] = end
        end += -(-(data if isinstance(data, int) else len(data)) // 32) * 32
    tensors = []

    def add(name, kind, dims, region):
        offset = base[region]
        if region == "hot":
            offset += (238 - (layer * 37 % 239)) * WIDTH * 4
        if region == "dense" and name != "output.weight":
            # Both the block size and the alignment divide 544.
            room = size(8, [WIDTH, VOCAB]) - size(kind, dims)
            offset += rng.randrange(room // 544) * 544
        tensors.append((name, kind, dims, offset))
        return offset

    def mixer(prefix, rows):
        down = "down_inject" if rows == 260 else "down"
        add(f"{prefix}_norm.weight", 0, [8192], "ones")
        add(f"{prefix}_{down}.weight", 8, [8192, rows], "dense")
        add(f"{prefix}_up.weight", 8, [256, 8192], "dense")

    add("token_embd.weight", 14, [WIDTH, VOCAB], "tokens")
    add("output.weight", 8, [WIDTH, VOCAB], "repeat_head" if repeat else "dense")
    mixer("output_hc", 256)
    # The MTP layer has the same output mixer, so it can agree with the trunk.
    for name, kind, dims, offset in tensors[-3:]:
        name = name.replace("output_hc", "blk.40.nextn.hc_head")
        tensors.append((name, kind, dims, offset))
    for layer in range(41):
        b = f"blk.{layer}."
        mixer(b + "hc_attn", 260)
        mixer(b + "hc_ffn", 260)
        if layer == 40 or layer % 4 == 3:
            add(b + "attn_q.weight", 8, [WIDTH, 8192], "dense")
            add(b + "attn_k.weight", 8, [WIDTH, 512], "dense")
            add(b + "attn_v.weight", 8, [WIDTH, 512], "dense")
            add(b + "attn_output.weight", 8, [4096, WIDTH], "dense")
            add(b + "attn_q_norm.weight", 0, [256], "ones")
            add(b + "attn_k_norm.weight", 0, [256], "ones")
            add(b + "indexer.q_norm.weight", 0, [128], "ones")
            add(b + "indexer.k_norm.weight", 0, [128], "ones")
            add(b + "indexer.q_proj.weight", 30, [WIDTH, 512], "index")
            add(b + "indexer.k_proj.weight", 30, [WIDTH, 128], "index")
        else:
            add(b + "attn_qkv_gate.weight", 8, [WIDTH, 12288], "dense")
            add(b + "ssm_beta_alpha.weight", 8, [WIDTH, 64], "dense")
            add(b + "ssm_out.weight", 8, [4096, WIDTH], "dense")
            add(b + "ssm_conv1d.weight", 0, [4, 8192], "router")
            add(b + "ssm_norm.weight", 0, [128], "ones")
            add(b + "ssm_dt.bias", 0, [32], "zeros")
            add(b + "ssm_a", 0, [32], "zeros")
        kind, region = (8, "dense") if layer == 40 else (14, "experts")
        for part, dims in [("gate", [WIDTH, 512]), ("up", [WIDTH, 512]), ("down", [512, WIDTH])]:
            expert = (13, "q5") if mixed and layer < 16 and part != "down" else (kind, region)
            add(b + f"ffn_{part}_exps.weight", expert[0], dims + [256], expert[1])
            add(b + f"ffn_{part}_shexp.weight", 8, dims, "dense")
        add(b + "ffn_gate_inp.weight", 0, [WIDTH, 256], "hot" if hot and layer < 40 else "router")
        add(b + "ffn_gate_inp_shexp.weight", 0, [WIDTH], "router")
    add("blk.40.nextn.eh_proj.weight", 8, [2 * WIDTH, WIDTH], "identity")
    add("blk.40.nextn.enorm.weight", 0, [WIDTH], "ones")
    add("blk.40.nextn.hnorm.weight", 0, [8192], "ones")
    for part in ("key", "query", "conv"):
        add(f"blk.1.ple_norm_{part}.weight", 0, [8192], "ones")
    add("blk.1.ple_key.weight", 30, [WIDTH, 8192], "zeros")
    add("blk.1.ple_value.weight", 30, [WIDTH, WIDTH], "zeros")
    add("blk.1.ple_conv1d.weight", 1, [4, 8192], "zeros")

    def array(key, values):
        return text(f"qwen4exp.ple.{key}") + struct.pack(f"<IIQ{len(values)}Q", 9, 10, len(values), *values)

    rows = PLE_ROWS // 16
    meta = [
        text("general.architecture") + struct.pack("<I", 8) + text("qwen4exp"),
        array("layer_multipliers", [3, 5, 7]),
        array("head_vocab_sizes", [rows] * 16),
        array("head_offsets", [i * rows for i in range(16)]),
        text("qwen4exp.ple.eos_token_id") + struct.pack("<II", 4, 0),
    ]
    with open(os.path.join(out, "synthetic-00001-of-00002.gguf"), "wb") as f:
        f.write(header(tensors, meta))
        start = f.tell()
        for name, data in regions.items():
            f.seek(start + base[name])
            if not isinstance(data, int):
                f.write(data)
        if repeat:
            f.seek(start + base["repeat_head"])
            f.write(regions["dense"][:size(8, [WIDTH, 8])])
        f.truncate(start + end)
    with open(os.path.join(out, "synthetic-00002-of-00002.gguf"), "wb") as f:
        shape = [128, PLE_ROWS]
        f.write(header([("per_layer_token_embd.weight", 8, shape, 0)], []))
        f.truncate(f.tell() + size(8, shape))


main()
