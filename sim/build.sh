#!/bin/bash
# Builds into sim/dist/ the simulator's module, app.js (a classic script, for pages opened from a folder) and app_bg.wasm, and unpack.js, which has the
# reader of its files (pack/) in it. `build.sh fast` leaves out the module's size optimization and most of rustc's.
# Needs Rust with the wasm32-unknown-unknown target, and wasm-bindgen 0.2.132 and wasm-opt on the PATH or in SIM_TOOLS.
set -e
cd "$(dirname "$0")"
export PATH="${SIM_TOOLS:+$SIM_TOOLS:$SIM_TOOLS/node_modules/.bin:}$HOME/.rustup/toolchains/stable-x86_64-unknown-linux-gnu/bin:$PATH"
PROFILE=release; [ "$1" = fast ] && PROFILE=fast
BUILT=target/wasm32-unknown-unknown
smaller() { nice -n 19 wasm-opt -O3 --enable-simd --enable-bulk-memory --enable-sign-ext --enable-nontrapping-float-to-int --enable-reference-types --enable-multivalue --enable-mutable-globals --enable-bulk-memory-opt "$1" -o "$2"; }
nice -n 19 cargo build -q --profile $PROFILE --target wasm32-unknown-unknown -p app -j 3
mkdir -p dist
wasm-bindgen --target no-modules --no-typescript --out-dir dist "$BUILT/$PROFILE/app.wasm"
[ "$1" = fast ] || smaller dist/app_bg.wasm dist/app_bg.wasm
RUSTFLAGS="-C target-feature=+simd128" nice -n 19 cargo build -q --release --target wasm32-unknown-unknown -p pack --lib # Half as fast without
smaller "$BUILT/release/pack.wasm" "$BUILT/release/pack.small.wasm"
page=$(<page/unpack.js)
echo "${page/@MODULE@/$(base64 -w 0 "$BUILT/release/pack.small.wasm")}" > dist/unpack.js
ls -la dist | awk 'NR>3{print $5, $9}'
