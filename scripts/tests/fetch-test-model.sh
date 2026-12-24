#!/bin/sh
# Downloads the tiny (~1 MB) stories260K test model used by the
# [e2e] integration tests. The file is gitignored; tests SKIP
# cleanly when it is absent, so running this is optional.
#
# With an argument it downloads another model instead: an embedding
# model for the [bert] tests,
#   bge     bge-small-en-v1.5 Q8_0 (36 MB)
#   e5      e5-small-v2 Q8_0 (37 MB)
#   bge-m3  bge-m3 Q8_0 (635 MB)
#   nomic   nomic-embed-text v1.5 Q8_0 (146 MB)
#   qwen2   Qwen2.5 0.5B Instruct Q8_0 (676 MB), the qwen2 golden
# the Qwen2.5-VL 7B vision tower, for the [qwen-vision] tests,
#   qwen2.5-vl-mmproj  llama.cpp's mmproj, F16 (1.35 GB)
# or the model of scripts/ops/cloud-validate.sh's CUDA benchmark,
#   llama-1b  Llama 3.2 1B Instruct Q4_K_M (808 MB)
# Every file is pinned to a commit and checked by sha256. A file
# already at its final path with that sha256 is kept; else it lands
# under a temporary name next to it first, so a test never sees a
# partial or changed file at the final path.
set -eu

dir="$(cd "$(dirname "$0")/../.." && pwd)/tests/models"
mkdir -p "$dir"
# tests/models may be a link to another disk: work in the directory it
# points to, so the final mv is a rename on one filesystem.
dir="$(cd "$dir" && pwd -P)"

# fetch REPO COMMIT FILE SHA256 [NAME]: REPO under ggml-org unless it
# has a /; FILE may hold a folder; NAME is the local name (FILE's).
fetch() {
    out="$dir/${5:-$3}"
    case "$1" in */*) repo="$1" ;; *) repo="ggml-org/$1" ;; esac
    if [ -f "$out" ]; then
        echo "verifying $out" >&2
        if [ "$(shasum -a 256 "$out" | cut -d' ' -f1)" = "$4" ]; then
            echo "$4  $out"
            return
        fi
        echo "sha256 mismatch: downloading $out again" >&2
    fi
    curl -fSL -o "$out.part" \
        "https://huggingface.co/$repo/resolve/$2/$3"
    got="$(shasum -a 256 "$out.part" | cut -d' ' -f1)"
    if [ "$got" != "$4" ]; then
        echo "sha256 mismatch: $got" >&2
        rm -f "$out.part"
        exit 1
    fi
    mv "$out.part" "$out"
    echo "$4  $out"
}

case "${1:-}" in
bge)
    fetch bge-small-en-v1.5-Q8_0-GGUF \
        f2068edd9b54f2a369549ccc71f70ed273a2a801 \
        bge-small-en-v1.5-q8_0.gguf \
        f046db1dc724cf4f6f0a0c5917e922823b73eb1d27b8f9a9c2797f7866974804
    ;;
e5)
    fetch e5-small-v2-Q8_0-GGUF \
        14aa7ca88ca627e2ea0051929636561158e289ab \
        e5-small-v2-q8_0.gguf \
        afdfb5c342d2efc2a051c426dd1d00913495d5f2bbceaea100d2f3892aa31cbc
    ;;
bge-m3)
    fetch bge-m3-Q8_0-GGUF \
        9eba04c5d75ba5a1595e45de734d36bef4e5cb98 \
        bge-m3-q8_0.gguf \
        aa473d51f451a22f0fcf39ba3330c14bed38a385712b1113440f69df4047a173
    ;;
nomic)
    fetch nomic-ai/nomic-embed-text-v1.5-GGUF \
        0188c9bf409793f810680a5a431e7b899c46104c \
        nomic-embed-text-v1.5.Q8_0.gguf \
        3e24342164b3d94991ba9692fdc0dd08e3fd7362e0aacc396a9a5c54a544c3b7
    ;;
qwen2)
    fetch Qwen/Qwen2.5-0.5B-Instruct-GGUF \
        9217f5db79a29953eb74d5343926648285ec7e67 \
        qwen2.5-0.5b-instruct-q8_0.gguf \
        ca59ca7f13d0e15a8cfa77bd17e65d24f6844b554a7b6c12e07a5f89ff76844e
    ;;
qwen2.5-vl-mmproj)
    fetch Qwen2.5-VL-7B-Instruct-GGUF \
        508edd0afaa66bb9e9f40587acc2184f02daf1f6 \
        mmproj-Qwen2.5-VL-7B-Instruct-f16.gguf \
        c24a7f5fcfc68286f0a217023b6738e73bea4f11787a43e8238d4bb1b8604cde
    ;;
llama-1b)
    fetch bartowski/Llama-3.2-1B-Instruct-GGUF \
        067b946cf014b7c697f3654f621d577a3e3afd1c \
        Llama-3.2-1B-Instruct-Q4_K_M.gguf \
        6f85a640a97cf2bf5b8e764087b1e83da0fdb51d7c9fab7d0fece9385611df83 \
        llama-3.2-1b-q4_k_m.gguf
    ;;
"")
    # ggml-org/models moved to ggml-org/models-moved (a redirect).
    fetch models-moved \
        499bc8821c6b12b4e53c5bffcb21ec206f212d81 \
        tinyllamas/stories260K.gguf \
        270cba1bd5109f42d03350f60406024560464db173c0e387d91f0426d3bd256d \
        stories260K.gguf
    ;;
*)
    models="bge|e5|bge-m3|nomic|qwen2|qwen2.5-vl-mmproj|llama-1b"
    echo "usage: $0 [$models]" >&2
    exit 2
    ;;
esac
