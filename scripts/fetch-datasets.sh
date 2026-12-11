#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DATA_DIR="${ROOT}/data"
mkdir -p "${DATA_DIR}"

sha256_file() {
  if command -v sha256sum >/dev/null 2>&1; then
    sha256sum "$1"
  else
    shasum -a 256 "$1"
  fi
}

fetch_bemula() {
  local dest="${DATA_DIR}/bemula"
  if [[ -d "${dest}/.git" ]]; then
    echo "[fetch] already present: ${dest}"
  else
    echo "[fetch] cloning Nboxff/bemula-benchmark (shallow)..."
    git init -q "$dest"
    git -C "$dest" remote add origin https://github.com/Nboxff/bemula-benchmark.git
  fi
  local revision=e8b7a3cb0b19f4c6354d86b98a23cde021696f02
  if ! git -C "$dest" rev-parse --verify HEAD >/dev/null 2>&1; then
    git -C "$dest" fetch --depth 1 origin "$revision"
    git -C "$dest" checkout --detach "$revision"
  fi
  [[ "$(git -C "$dest" rev-parse HEAD)" == "$revision" ]] || {
    echo "Expected BEMULA $revision, leaving existing checkout unchanged" >&2
    exit 1
  }
}

# Fetch `url` to `dest` and fail unless it hashes to `sha256` (pinned 2026-12-04).
fetch_pinned() {
  local url="$1" dest="$2" sha256="$3"
  mkdir -p "$(dirname "${dest}")"
  [[ -f "${dest}" ]] || { curl -fsSL "${url}" -o "${dest}.tmp" && mv "${dest}.tmp" "${dest}"; }
  sha256_file "${dest}" | grep -q "^${sha256} " \
    || { echo "[fetch] sha256 mismatch: ${dest}" >&2; exit 1; }
  sha256_file "${dest}"
}

# LoCoMo (snap-research/locomo@3eb6f2c, CC BY-NC 4.0): 10 conversations, 1,986 QA.
fetch_locomo() {
  fetch_pinned \
    "https://raw.githubusercontent.com/snap-research/locomo/3eb6f2c585f5e1699204e3c3bdf7adc5c28cb376/data/locomo10.json" \
    "${DATA_DIR}/locomo/locomo10.json" \
    79fa87e90f04081343b8c8debecb80a9a6842b76a7aa537dc9fdf651ea698ff4
  fetch_tokenizer
}

fetch_tokenizer() {
  # BLEU-1 as the Mem0 paper computes it tokenizes with nltk.word_tokenize,
  # which needs the punkt_tab tables (harness/proxima_bench/suites/locomo_metrics.py).
  local punkt="${DATA_DIR}/nltk_data/tokenizers/punkt_tab.zip"
  fetch_pinned \
    "https://raw.githubusercontent.com/nltk/nltk_data/gh-pages/packages/tokenizers/punkt_tab.zip" \
    "${punkt}" e57f64187974277726a3417ca6f181ec5403676c717672eef6a748a7b20e0106
  [[ -d "${punkt%.zip}" ]] || unzip -q "${punkt}" -d "$(dirname "${punkt}")"
}

# XQuAD (google-deepmind/xquad@7d30520, CC BY-SA 4.0): the same 1,190 SQuAD
# questions and 240 paragraphs in English and German, for EN/DE embedding pairs.
fetch_xquad() {
  local rev=7d30520c717524000f0d9d2f9c10a069acd9d285
  fetch_pinned "https://raw.githubusercontent.com/google-deepmind/xquad/${rev}/xquad.en.json" \
    "${DATA_DIR}/xquad/xquad.en.json" e4c57d1c9143aaa1c5d265ba5987a65f4e69528d2a98f29d6e75019b10344f29
  fetch_pinned "https://raw.githubusercontent.com/google-deepmind/xquad/${rev}/xquad.de.json" \
    "${DATA_DIR}/xquad/xquad.de.json" 990b5d746746ed65ed4702ea5f35f99ffa4e2f1c390c07d003642acd937916f9
}

case "${1:-}" in
  longmemeval)
    fetch_pinned "https://huggingface.co/datasets/xiaowu0162/longmemeval-cleaned/resolve/main/longmemeval_s_cleaned.json" \
      "$DATA_DIR/longmemeval_s_cleaned.json" d6f21ea9d60a0d56f34a05b609c79c88a451d2ae03597821ea3d5a9678c3a442 ;;
  locomo) fetch_locomo ;;
  tokenizer) fetch_tokenizer ;;
  bemula) fetch_bemula ;;
  xquad) fetch_xquad ;;
  *) echo "Usage: $0 {longmemeval|locomo|tokenizer|bemula|xquad}" >&2; exit 2 ;;
esac
