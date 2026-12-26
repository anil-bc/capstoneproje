#!/usr/bin/env bash
# Download CIFAR-10 (official binary release, 162 MB) and verify its checksum.
set -euo pipefail
cd "$(dirname "$0")"; mkdir -p data; cd data
curl -fL -o cifar.tgz https://www.cs.toronto.edu/~kriz/cifar-10-binary.tar.gz
echo "c32a1d4ab5d03f1284b67883e8d87530  cifar.tgz" | md5sum -c -
tar xzf cifar.tgz && ls cifar-10-batches-bin
