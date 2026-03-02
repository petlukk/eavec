#!/usr/bin/env bash
# Build eavec SIMD kernels.
#
# Usage:
#   ./build_kernels.sh              # uses 'ea' from PATH
#   EA_BIN=/path/to/ea ./build_kernels.sh
set -euo pipefail

# Resolve to absolute path so subshells (cd "$LIB_DIR") can find it
_ea_input="${EA_BIN:-ea}"
if [[ "$_ea_input" == */* ]]; then
    EA="$(cd "$(dirname "$_ea_input")" && pwd)/$(basename "$_ea_input")"
else
    EA="$_ea_input"
fi
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
LIB_DIR="$SCRIPT_DIR/src/eavec/lib"
KERNEL_DIR="$SCRIPT_DIR/kernels"

# Detect shared library extension
case "$(uname -s)" in
    MINGW*|MSYS*|CYGWIN*|Windows_NT)
        EXT=".dll"
        PREFIX=""
        ;;
    *)
        EXT=".so"
        PREFIX="lib"
        ;;
esac

mkdir -p "$LIB_DIR"

for kernel in similarity search; do
    OUTNAME="${PREFIX}${kernel}${EXT}"
    echo "Compiling ${kernel}.ea -> ${OUTNAME}"
    (cd "$LIB_DIR" && "$EA" "$KERNEL_DIR/${kernel}.ea" --lib -o "$OUTNAME")
done

rm -f "$LIB_DIR"/*.o

echo "Done. Libraries in $LIB_DIR:"
ls -la "$LIB_DIR"/${PREFIX}*${EXT}
