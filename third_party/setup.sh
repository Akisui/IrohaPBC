#!/bin/bash
# Fetch the third-party code at the commits the paper's numbers were produced with.
# Run from the repository root:  bash third_party/setup.sh
set -euo pipefail
cd "$(dirname "$0")"

fetch() {  # name, url, commit
  if [ ! -d "$1/.git" ]; then git clone --quiet "$2" "$1"; fi
  git -C "$1" checkout --quiet "$3"
  echo "$1 at $(git -C "$1" rev-parse --short HEAD)"
}

fetch PeCA   https://github.com/Rathgrith/PeCA.git            81168dacb6be0f8d29d711ab11c6cbc5798b8ad5
fetch dinov3 https://github.com/facebookresearch/dinov3.git   6876159a11b4df116f30f667f8c9888617df0751
fetch DACoN  https://github.com/kzmngt/DACoN.git              b21bb0072b89dea4fe6343b4beb79278873be696   # matcher DACoN v1.0
fetch BasicPBC https://github.com/ykdai/BasicPBC.git          223bf783dea63770fcced4612ecf153883ce91cf   # matcher BasicPBC

# BasicPBC imports basicsr.version, a file its setup.py generates.
[ -f BasicPBC/basicsr/version.py ] || printf "__version__ = '1.4.2'\n__gitsha__ = '223bf78'\nversion_info = (1, 4, 2)\n" > BasicPBC/basicsr/version.py

# PeCA's release imports `peca.data`, but the directory is not in its repository (its .gitignore
# excludes `data/`).  The dataset classes are DACoN's (MIT); ../baselines/peca/peca_data_init.py is that
# code with the imports pointed at peca.utils.
mkdir -p PeCA/code/src/peca/data
cp ../baselines/peca/peca_data_init.py PeCA/code/src/peca/data/__init__.py

# SAM 2.1 is a matcher in Table 1; PeCA loads it through the sam2 package.
pip install --quiet "git+https://github.com/facebookresearch/sam2.git@2b90b9f5ceec907a1c18123530e92e794ad901a4"

cat <<'NOTE'

Checkpoints to place in ./checkpoints (see README, "Checkpoints"):
  dinov3_vitl16_pretrain_lvd1689m-8aa4cbdd.pth   DINOv3 ViT-L/16 (request at https://github.com/facebookresearch/dinov3)
  dacon_v1_1.pth                                 DACoN v1.1 (https://github.com/kzmngt/DACoN#test)
  dacon_v1_0.pth                                 DACoN v1.0 (same page), only for --matcher dacon_v1_0
  momiji_lora.pt                                 the LoRA weights and region pooling of Momiji (this release)
The other matchers (DINOv2, SAM 2.1, ConvNeXt, SigLIP 2, CLIP) are downloaded by their libraries on first use.
BasicPBC: place its checkpoints in third_party/BasicPBC/ckpt as its README describes (ckpt/basicpbc.pth).
NOTE
