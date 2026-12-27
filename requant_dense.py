"""Make an experimental Qwen4 UD-Q4_K_M copy with lighter dense weights."""
import argparse
import ctypes as c
from math import prod
from pathlib import Path
import struct
import sys

from weights import FORMATS, tensor_index


TARGETS = {"q4_0": 2, "q5_0": 6, "q6_k": 14}


def encoder(lib, target):
    ggml = c.CDLL(str(lib.resolve()))
    unpack = ggml.dequantize_row_q8_0
    label, width, size = FORMATS[target]
    pack = getattr(ggml, "quantize_row_" + label.replace("Q", "q") + "_ref")
    for func in (unpack, pack):
        func.argtypes = [c.c_void_p, c.c_void_p, c.c_int64]
        func.restype = None
    floats = c.create_string_buffer(4 * 32 * 32768)
    dst = c.create_string_buffer(size * (32 * 32768 // width))

    def encode(data):
        count = len(data) // 34
        if count > 32768 or not count or count * 34 != len(data) or count * 32 % width:
            raise ValueError("Invalid Q8 chunk")
        unpack(data, floats, count * 32)
        pack(floats, dst, count * 32)
        return dst[:count * 32 // width * size]
    return encode


COUNTS = {"all": 413, "body": 412, "linear": 60, "qkv": 30, "head": 1}


def selected(name, scope):
    if scope == "all":
        return True
    if scope == "body":
        return name != "output.weight"
    if scope == "head":
        return name == "output.weight"
    if scope in ("qkv", "linear"):
        return name.endswith(".attn_qkv_gate.weight") or (
            scope == "linear" and name.endswith(".ssm_out.weight"))
    raise ValueError("Unknown matrix selection")


def rewrite(src, dst, target, encode, scope="all"):
    base, entries, positions, alignment = tensor_index(src, layout=True)
    src.seek(0)
    header = bytearray(src.read(base))
    if len(header) != base:
        raise ValueError("Truncated header")
    offset = count = saved = 0
    dst.seek(base)
    for (name, shape, kind, old), pos in zip(entries, positions):
        _, width, size = FORMATS[kind]
        if not shape or shape[0] % width or old % alignment:
            raise ValueError(name)
        convert = kind == 8 and len(shape) == 2 and not name.startswith("blk.40.") and name not in (
            "token_embd.weight", "per_layer_token_embd.weight") and selected(name, scope)
        if convert and shape[0] % FORMATS[target][1]:
            raise ValueError("Row incompatible with target block size: " + name)
        struct.pack_into("<IQ", header, pos, target if convert else kind, offset)
        src.seek(base + old)
        blocks = prod(shape) // width
        count += int(convert)
        while blocks:
            chunk = min(blocks, 32768 if convert else (8 << 20) // size)
            data = src.read(chunk * size)
            if len(data) != chunk * size:
                raise ValueError("Truncated tensor " + name)
            if convert:
                data = encode(data)
                if len(data) != chunk * width // FORMATS[target][1] * FORMATS[target][2]:
                    raise ValueError("Unexpected encoded size")
                saved += chunk * size - len(data)
            dst.write(data)
            offset += len(data)
            blocks -= chunk
        pad = -offset % alignment
        dst.write(bytes(pad))
        offset += pad
    dst.seek(0)
    dst.write(header)
    return count, saved


class Verify:
    """Compare a streamed rebuild to the saved copy, including header and padding."""
    def __init__(self, file):
        self.file = file
        self.end = 0

    def seek(self, offset):
        self.file.seek(offset)

    def write(self, data):
        pos = self.file.tell()
        if self.file.read(len(data)) != data:
            raise ValueError(f"Copy differs at chunk starting at byte {pos}")
        self.end = max(self.end, pos + len(data))

    def finish(self):
        if self.file.seek(0, 2) != self.end:
            raise ValueError("Unexpected trailing data")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("first", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--type", choices=TARGETS, default="q4_0")
    p.add_argument("--scope", choices=COUNTS, default="all",
                   help="linear converts fused QKV/gate and SSM output, body excludes output.weight")
    ext = "dylib" if sys.platform == "darwin" else "so"
    p.add_argument("--lib", type=Path, default=Path("build/qrox/bin/libggml-base." + ext))
    p.add_argument("--verify-only", action="store_true", help="Check existing copy byte for byte")
    args = p.parse_args()
    suffix = "-00001-of-00002.gguf"
    if not args.first.name.endswith(suffix):
        p.error("Expected first of two shards")
    second = args.first.with_name(args.first.name[:-len(suffix)] + "-00002-of-00002.gguf")
    if not second.is_file():
        p.error("Missing second shard")
    target = TARGETS[args.type]
    encode = encoder(args.lib, target)
    first = args.out / args.first.name
    if args.verify_only:
        if not (args.out / second.name).samefile(second):
            p.error("Incorrect second shard")
        with args.first.open("rb") as src, first.open("rb") as dst:
            check = Verify(dst)
            n, saved = rewrite(src, check, target, encode, args.scope)
            check.finish()
            if n != COUNTS[args.scope]:
                raise ValueError(f"Expected {COUNTS[args.scope]} Q8_0 matrices, found {n}")
        print("Verified", args.type, n, saved, first)
        sys.exit(0)
    args.out.mkdir(parents=True, exist_ok=False)
    tmp = first.with_suffix(".partial")
    with args.first.open("rb") as src, tmp.open("xb") as dst:
        n, saved = rewrite(src, dst, target, encode, args.scope)
    if n != COUNTS[args.scope]:
        raise ValueError(f"Expected {COUNTS[args.scope]} Q8_0 matrices, found {n}")
    (args.out / second.name).symlink_to(second.resolve())
    tmp.rename(first)
    print(args.type, n, saved, first)
