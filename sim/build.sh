#!/bin/bash
# Builds the simulator's module into sim/dist/: app.js (a classic script, for pages opened from a folder) and app_bg.wasm. `build.sh fast` leaves out the size optimization and most of rustc's.
# Needs Rust with the wasm32-unknown-unknown target, and wasm-bindgen 0.2.132 (and wasm-opt, if not fast) on the PATH or in SIM_TOOLS.
set -e
cd "$(dirname "$0")"
export PATH="${SIM_TOOLS:-/home/psharpe/gh/Feather-RC-Glider-simulator/.scratch/tools}:$HOME/.rustup/toolchains/stable-x86_64-unknown-linux-gnu/bin:$PATH"
PROFILE=release; [ "$1" = fast ] && PROFILE=fast
nice -n 19 cargo build -q --profile $PROFILE --target wasm32-unknown-unknown -p app -j 3
mkdir -p dist
wasm-bindgen --target no-modules --no-typescript --out-dir dist "target/wasm32-unknown-unknown/$PROFILE/app.wasm"
[ "$1" = fast ] || nice -n 19 "$(command -v wasm-opt || echo "${SIM_TOOLS:-/home/psharpe/gh/Feather-RC-Glider-simulator/.scratch/tools}/node_modules/.bin/wasm-opt")" -O3 --enable-simd --enable-bulk-memory --enable-sign-ext --enable-nontrapping-float-to-int --enable-reference-types --enable-multivalue --enable-mutable-globals --enable-bulk-memory-opt dist/app_bg.wasm -o dist/app_bg.wasm
ls -la dist | awk 'NR>3{print $5, $9}'
