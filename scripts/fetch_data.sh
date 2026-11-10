#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."

url=https://huggingface.co/datasets/ggml-org/ci/resolve/main/wikitext-2-raw-v1.zip
zip_sum=ef7edb566e3e2b2d31b29c1fdb0c89a4cc683597484c3dc2517919c615435a11
test_sum=173c87a53759e0201f33e0ccf978e510c2042d7f2cb78229d9a50d79b9e7dd08

mkdir -p data
if [ ! -f data/wikitext-2-raw-v1.zip ]; then
    curl -sS -L -o data/wikitext-2-raw-v1.zip "$url"
fi
echo "$zip_sum  data/wikitext-2-raw-v1.zip" | sha256sum -c -
python3 -c "import zipfile; zipfile.ZipFile('data/wikitext-2-raw-v1.zip').extract('wikitext-2-raw/wiki.test.raw', 'data')"
echo "$test_sum  data/wikitext-2-raw/wiki.test.raw" | sha256sum -c -
