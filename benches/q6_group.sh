set -eu
mkdir -p build
git show 9595108d42aa04184f3c08a5d069cab68a9eb358:src/q6.rs >build/old6.rs
{ echo '#[path="old6.rs"] mod old;'; cat benches/q6_group.rs; } > build/probe6.rs
rustc --edition 2021 -C target-cpu=native -O -A dead_code build/probe6.rs -o build/q6_group
build/q6_group "$@"
