#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."

url=https://www.cs.virginia.edu/stream/FTP/Code/stream.c
sum=a52bae5e175bea3f7832112af9c085adab47117f7d2ce219165379849231692b
dir=third_party/stream
size=50000000
times=20

mkdir -p "$dir"
if [ ! -f "$dir/stream.c" ]; then
    curl -sS -L -o "$dir/stream.c" "$url"
fi
echo "$sum  $dir/stream.c" | sha256sum -c -

gcc -O3 -march=native -fopenmp -DSTREAM_ARRAY_SIZE=$size -DNTIMES=$times "$dir/stream.c" -o "$dir/stream"
echo "built $dir/stream (array $size doubles, $times trials)"
