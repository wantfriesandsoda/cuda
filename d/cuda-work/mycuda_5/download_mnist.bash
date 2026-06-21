#!/bin/bash
# USE common MNIST
# Downloads and decompresses the MNIST dataset into ./data/
# Source: https://storage.googleapis.com/cvdf-datasets/mnist/

set -e
mkdir -p data
cd data

BASE="https://storage.googleapis.com/cvdf-datasets/mnist"

FILES=(
    "train-images-idx3-ubyte.gz"
    "train-labels-idx1-ubyte.gz"
    "t10k-images-idx3-ubyte.gz"
    "t10k-labels-idx1-ubyte.gz"
)

for f in "${FILES[@]}"; do
    name="${f%.gz}"
    if [ -f "$name" ]; then
        echo "Already exists: $name"
    else
        echo "Downloading $f ..."
        wget -q --show-progress "$BASE/$f"
        echo "Decompressing $f ..."
        gunzip "$f"
        echo "Done: $name"
    fi
done

echo ""
echo "MNIST ready in: $(pwd)"
ls -lh *idx*

# EOF
