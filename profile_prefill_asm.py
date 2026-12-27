"""Count VNNI instructions, broadcasts and stack references in standalone Q8 kernels, outside the ggml dispatcher."""
import argparse
from pathlib import Path
import re
import subprocess
import tempfile


def fragment(src, marker):
    start = src.index(marker)
    end = src.index("\n    }", start)
    return src[start:src.index("\n", end + 1)]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cxx", default="g++")
    parser.add_argument("--march", default="znver4")
    parser.add_argument("--target", help="optional clang cross compilation target")
    args = parser.parse_args()
    flags = [args.cxx, "-std=c++17", "-O3", "-S", "-march=" + args.march]
    if args.target:
        flags.extend(["-ffreestanding", "--target=" + args.target])
    print(subprocess.check_output([args.cxx, "--version"], text=True).splitlines()[0], *flags[1:])
    src = Path(__file__).with_name("kernels").joinpath("dense.inc").read_text()
    common = ["#include <immintrin.h>", "#include <stdint.h>",
              fragment(src, "template<int B,int R=16> struct Tile"), fragment(src, "struct Input")]
    with tempfile.TemporaryDirectory() as tmp:
        code = Path(tmp, "kernel.cpp")
        asm = Path(tmp, "kernel.s")
        for pair in (1, 2):
            for mode, marker, call in (
                ("packed", "template<int N,bool packed=false,bool resume=false",
                 "project_two<6,true>(a,b,x,nb,y,y+16,stride)"),
                ("quad", "template<int B> static void project_quad",
                 f"project_quad(a,nb/{pair},x,nb,y,stride)"),
                ("dotpair", "template<bool fused_dot=false,bool look=false,int B> static void project_registers",
                 "project_registers<true>(a,b,x,nb,y,stride)"),
                ("six-base", "template<int N,bool packed=false,bool resume=false",
                 "project_two<6,true,false,4>(a,b,x,nb,y,y+16,stride)"),
                ("six-dotpair", "template<bool fused_dot=false,bool look=false,int B> static void project_registers",
                 "project_registers<true,true>(a,b,x,nb,y,stride)"),
                ("registers", "template<bool fused_dot=false,bool look=false,int B> static void project_registers",
                 "project_registers(a,b,x,nb,y,stride)"),
            ):
                wrapper = (f'extern "C" void check(Tile<{pair}>*a,Tile<{pair}>*b,Input*x,int nb,'
                           f'float*y,int stride){{{call};}}')
                code.write_text("\n".join(common + [fragment(src, marker), wrapper, ""]))
                subprocess.run(flags + [str(code), "-o", str(asm)], check=True)
                lines = asm.read_text().splitlines()
                dots = sum(bool(re.match(r"\s*vpdpbusd\s", line)) for line in lines)
                stack = sum("(%rsp" in line and "%zmm" in line for line in lines)
                broadcasts = sum(bool(re.match(r"\s*(?:vpbroadcastd|vbroadcastss)\s", line))
                                 or "{1to16}" in line for line in lines)
                loads = sum(bool(re.match(r"\s*vmov\w+\s+[^%]*\(%[^)]*\),\s*%zmm", line))
                            and "(%rsp" not in line for line in lines)
                if not dots:
                    raise RuntimeError("no VNNI instructions found")
                print(f"{mode} pair={pair-1} vpdpbusd={dots} zmm_rsp={stack} "
                      f"broadcasts={broadcasts} zmm_mov_loads={loads}")


if __name__ == "__main__":
    main()
