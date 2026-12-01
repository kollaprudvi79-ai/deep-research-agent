#!/usr/bin/env bash
# Download the PEP sources (public domain) into data/peps.
set -euo pipefail
mkdir -p data
if [ ! -d data/peps/.git ]; then
  git clone --depth 1 https://github.com/python/peps data/peps
else
  git -C data/peps pull --ff-only
fi
echo "$(ls data/peps/peps/pep-*.rst | wc -l) PEPs in data/peps/peps"
