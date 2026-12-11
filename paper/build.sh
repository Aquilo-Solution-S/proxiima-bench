#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
uv run --frozen python paper/generate_figures.py
cd paper
latexmk -pdf -interaction=nonstopmode -halt-on-error main.tex
