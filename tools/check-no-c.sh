#!/bin/sh
# Nothing that this project is built from may compile C or C++, or link to a library that isn't Rust.
set -eu
cd "$(dirname "$0")/.."
bad=0
for target in x86_64-unknown-linux-gnu aarch64-unknown-linux-gnu; do
    tree=$(cargo tree --locked --workspace --all-features -e normal,build,dev --target "$target" --prefix none --format '{p}')
    found=$(printf '%s\n' "$tree" | grep -E '^(cc|cmake|bindgen|pkg-config|vcpkg|nasm-rs|cxx(-build)?|[A-Za-z0-9_-]+-sys) v' | sort -u || true)
    if [ -n "$found" ]; then
        printf 'for %s, these compile or link C:\n%s\n' "$target" "$found" >&2
        bad=1
    fi
done
[ "$bad" = 0 ] && echo "no C or C++ in the tree"
exit "$bad"
