#!/usr/bin/env bash
# Download the release assets into release_assets/, check them against scripts/SHA256SUMS
# and unpack them into data/.
#   bash scripts/fetch_assets.sh               both archives
#   bash scripts/fetch_assets.sh checkpoints   fine-tuned codecs and variance heads (300 MB), unpacked into data/codec_finetune/
#   bash scripts/fetch_assets.sh umaps         per-pixel U maps (350 MB), unpacked into data/downstream_results/
set -euo pipefail

# Public folder on the file share; both archives can also be downloaded from it in a browser
SHARE="https://partage.imt.fr/index.php/s/C6twZ7Kn68GM7Lj"
CHECKPOINTS_URL="$SHARE/download?path=%2F&files=urd_checkpoints_v1.tar"
UMAPS_URL="$SHARE/download?path=%2F&files=urd_umaps_v1.tar.gz"

cd "$(dirname "$0")/.."
mkdir -p release_assets

fetch() {  # fetch <archive> <url>
    local f=$1 url=$2
    curl -fL --retry 3 -o "release_assets/$f" "$url"
    (cd release_assets && awk -v f="$f" '$2 == f' ../scripts/SHA256SUMS | sha256sum -c -)
    tar -xf "release_assets/$f" -C data
}

for asset in ${*:-checkpoints umaps}; do
    case $asset in
        checkpoints) fetch urd_checkpoints_v1.tar "$CHECKPOINTS_URL"; echo "Checkpoints in data/codec_finetune/." ;;
        umaps)       fetch urd_umaps_v1.tar.gz "$UMAPS_URL"; echo "U maps in data/downstream_results/." ;;
        *)           echo "Unknown asset '$asset': use checkpoints or umaps." >&2; exit 1 ;;
    esac
done
