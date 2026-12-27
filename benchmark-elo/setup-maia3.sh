#!/bin/sh
set -eu
cd "$(dirname "$0")"
python -m venv .venv
.venv/bin/python -m pip install --index-url https://download.pytorch.org/whl/cpu torch==2.15.0
.venv/bin/python -m pip install https://github.com/CSSLab/maia3/archive/1e13597c42d4858b7cfd7cfdae01e297263364b2.zip
.venv/bin/maia3-cache --model 5m --revision b6559de2398d7140b985f28fd2c19fb5e47ddabe
