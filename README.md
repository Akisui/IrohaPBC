# Iroha: Iterative Refinement Guided by Line-Typed Context for Anime Paint-Bucket Colorization

**Paper:** [arXiv:2612.19348](https://arxiv.org/abs/2612.19348)

Code and weights for the paper. The package reproduces the PaintBucket
rows of Table 1 and the PaintBucket settings of the appendix (Fig. S2, Tables S5, S6 and S9): Iroha on the eight existing matchers,
our region matchers Aoba and Momiji, and the prior refinement method PeCA, under the four reference
protocols of the paper.

A colorist paints a few frames of a cut (the keyframes, used as references). The method colors every
region of the remaining frames with one of the reference colors.

* **Iroha** is a training-free refinement for any region matcher. It starts from the matcher's region
  features, describes every region by the colors of the regions it touches, separately for each line
  type between them (black, red, blue, other), links regions of adjacent frames, and refines the
  colors of all regions of a cut together over five rounds.
* **Aoba** and **Momiji** are our region matchers. Aoba fuses a frozen whole-image and a frozen
  region-crop DINOv3 view. Momiji adds a whole-image DINOv3 view adapted with LoRA and trained with
  the region-matching loss of inference. **Iroha-Aoba** and **Iroha-Momiji** are these matchers
  followed by Iroha.

```
iroha/                     the method (the refinement itself needs numpy and scipy only)
  update.py                direct matching, neighbor colors, temporal links, rounds, view fusion   Sec. 3.1-3.5
  contacts.py              contact graph per line type                                            Sec. 3.2
  views.py                 the frozen and the fine-tuned DINOv3 views of a region                 Sec. 3.5
  protocols.py             keyframes and the protocols K-1, K-2, K-all, Adj                       Sec. 4.1
  data.py  metrics.py      dataset reader, metrics
scripts/
  reproduce.sh             one setting from scratch, all arms
  extract_views.py         DINOv3 views of every region (GPU)
  run_iroha.py             Iroha on a matcher, or our region matchers (CPU)
  evaluate.py              scores, next to the numbers of the paper
  render.py                the colored frames as images
baselines/peca/            six matchers and PeCA, run with PeCA's own code
baselines/dacon/           DACoN v1.0, run with DACoN's own code
baselines/basicpbc/        BasicPBC, run with BasicPBC's own code
finetune/make_subset.py    the 1,800 training frames of Momiji (Sec. 4.1)
finetune/train.py          LoRA fine-tuning of Momiji's view (Sec. 3.5.2)
checkpoints/momiji_lora.pt the LoRA weights and region pooling of Momiji (27 MB)
expected/paper_numbers.json  region accuracy of every arm of the paper on PBC-Real and PBC-3D
third_party/setup.sh       third-party code at pinned commits
```

No dataset is included. The PaintBucket datasets and the DINOv3 / DINOv2 weights are obtained from
their own sources under their own licenses (below).

## 1. Setup

```bash
conda create -n iroha python=3.12 -y && conda activate iroha
pip install torch==2.11.0 torchvision==0.26.0 --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt          # the CUDA 12.8 build of torch 2.11, as in the paper; see the file
bash third_party/setup.sh                # PeCA, DACoN, BasicPBC, DINOv3 and SAM 2 at pinned commits
cp datasets.example.json datasets.json   # then set the dataset roots
```

**Hardware.** One GPU. The DINOv3 views are computed in bfloat16 and need a GPU with CUDA compute
capability 8.0 or higher (RTX 30 series or newer). On older GPUs PyTorch has no memory-efficient
attention kernel for bfloat16, and one attention layer of the whole-frame view asks for more than
12 GiB. Peak GPU memory on PBC-Real as reported by `nvidia-smi` on our server: 5.0 GB for the views,
5.7 GB for DACoN v1.1. Iroha itself runs on the CPU with less than 1 GB of memory.

**Datasets.** All follow the PaintBucket format (`<scene>/{line,seg,gt}/0000.png`, `seg/0000.json`).

| name in `datasets.json` | data | how to obtain |
|---|---|---|
| `pbc_3d` | PBC-3D (PaintBucket-Character), test split: 10 characters, 150 clips, 3,000 frames | download link in the [BasicPBC](https://github.com/ykdai/BasicPBC#data-download) repository |
| `pbc_real` | PBC-Real: 20 hand-drawn clips, 200 frames | access is granted by the BasicPBC authors on request (non-commercial) |

`root` is the folder that directly contains the scene folders: for PBC-3D the ten character folders
(`<root>/Bocchi/line/0000.png` must exist), for PBC-Real the twenty clip folders
(`<root>/closeeye/line/0000.png` must exist). The ten test characters of PBC-3D are one level below
`test/`: `dataset/test/PaintBucket_Char_v2` in BasicPBC's layout,
`dataset/PaintBucket_Char_v2/test/PaintBucket_Char_v2` in DACoN's. The scripts stop with a message
when they find no clip under `root`. To check both roots before any GPU step:

```bash
python -c "from iroha import config, data; print({n: len(data.list_clips(*config.dataset(n))) for n in ('pbc_3d', 'pbc_real')})"
# {'pbc_3d': 150, 'pbc_real': 20}
```

`clip_length` is `20` for PBC-3D (a character folder holds 15 clips of 20 frames) and `null` for
PBC-Real (one clip per folder). Any other data in the same format can be added as a new entry.

**Checkpoints**, in `checkpoints/`:

| file | what | source |
|---|---|---|
| `dinov3_vitl16_pretrain_lvd1689m-8aa4cbdd.pth` | DINOv3 ViT-L/16 (keep this file name) | [facebookresearch/dinov3](https://github.com/facebookresearch/dinov3) (DINOv3 License) |
| `dacon_v1_1.pth`, `dacon_v1_0.pth` | DACoN v1.1 and v1.0 | [kzmngt/DACoN](https://github.com/kzmngt/DACoN#test) |
| `momiji_lora.pt` | LoRA weights and region pooling of Momiji | this package |

DINOv2 and the other matchers (SAM 2.1, ConvNeXt, SigLIP 2, CLIP) are downloaded by their libraries
on first use. BasicPBC's checkpoint goes to `third_party/BasicPBC/ckpt/basicpbc.pth`, as its README describes.
BasicPBC imports `torch_scatter`; where that package has no build for the installed torch,
`baselines/basicpbc/scatter_fallback.py` takes its place.

## 2. Reproduce Table 1

Table 1 reports region accuracy under K-all, pooled over all target regions of a dataset (the
region outside the character is left out). One command per setting (dataset, protocol, matcher).
Our region matchers:

```bash
bash scripts/reproduce.sh pbc_real kall none
```

An existing matcher, alone, with PeCA and with Iroha:

```bash
bash scripts/reproduce.sh pbc_real kall dacon_v1_1
```

For PBC-3D, replace the first argument:

```bash
bash scripts/reproduce.sh pbc_3d kall none
bash scripts/reproduce.sh pbc_3d kall dacon_v1_1
```

Under K-all the PBC-3D table has `frames 2250` and `regions 151505` in every row. The values of the
paper are Aoba 85.66, Momiji 88.46, Iroha-Aoba 89.15 and Iroha-Momiji 90.67, and for DACoN v1.1
matcher 86.14, PeCA 86.40 and X+Iroha 88.93. `evaluate.py` reads every target frame before it prints
the rows, which takes a few minutes on PBC-3D.

Each command prints, for every arm, the region accuracy next to the value of the paper, followed by
the five metrics of the PaintBucket benchmark (mean over the target frames, as in the appendix).
Our run of this package on PBC-Real (with `scripts/reproduce.sh`, the arms `matcher` and `PeCA` are
printed above `X` as well):

```
pbc_real / kall / none
arm                  Acc   paper   diff   benchmark:        Acc  Acc-Thres    Pix-Acc  Pix-F-Acc Pix-B-MIoU  frames  regions
Aoba               90.02   90.02  -0.00                   90.39      93.12      99.34      97.99      99.81     142    12710
Momiji             90.91   90.91  -0.00                   91.37      93.97      99.45      98.33      99.91     142    12710
Iroha-Aoba         92.07   92.07  +0.00                   92.35      94.98      99.63      98.78      99.84     142    12710
Iroha-Momiji       92.52   92.52  -0.00                   92.78      95.32      99.73      98.99      99.92     142    12710

pbc_real / kall / dacon_v1_1
arm                  Acc   paper   diff   benchmark:        Acc  Acc-Thres    Pix-Acc  Pix-F-Acc Pix-B-MIoU  frames  regions
X                  89.21   89.21  +0.00                   89.72      92.45      98.74      98.24      98.93     142    12710
X+Iroha            91.49   91.49  +0.00                   91.91      94.70      98.84      99.00      98.87     142    12710
```

| step | command | device |
|---|---|---|
| matcher alone, and its features `X` | `python baselines/peca/run_peca.py --dataset D --protocol P --matcher M --method matcher` | GPU |
| matcher + PeCA | `... --method peca` | GPU |
| DINOv3 views (once per dataset) | `python scripts/extract_views.py --dataset D` | GPU |
| Iroha, all arms | `python scripts/run_iroha.py --dataset D --protocol P --matcher M` (or `--matcher none`) | CPU |
| scores | `python scripts/evaluate.py --dataset D --protocol P --matcher M` | CPU |
| colored frames as images | `python scripts/render.py --dataset D --protocol P --matcher M` | CPU |

PeCA is the slowest step and needs the most memory. To leave it out, run the steps of the table by
hand without `--method peca`: the last two steps need only the features exported by the matcher step.

Features and views are computed once per
dataset and reused by every protocol. Everything is written under `work/` (set `IROHA_WORK` to move
it), and every step can be resumed.

**Images.** A prediction (`work/predictions/<dataset>/<protocol>/<matcher>/<arm>/<scene>/<frame:04d>.npz`)
holds one color per region: `native_ids`, the region ids of `seg/<frame>.png`, and `rgba`, the color
of each. `scripts/render.py` fills the regions with these colors and writes one image per target frame,
in the format of the dataset's `gt/` images:

```bash
python scripts/render.py --dataset pbc_real --protocol kall --matcher none                       # every arm
python scripts/render.py --dataset pbc_real --protocol kall --matcher none --arms Iroha-Momiji   # one arm
# work/images/pbc_real/kall/none/Iroha-Momiji/<scene>/<frame:04d>.png
```

**Arms.** The names used by the scripts and in `expected/paper_numbers.json`:

| arm | in the paper | produced by |
|---|---|---|
| `matcher` | X: the matcher with its own inference | `baselines/peca/run_peca.py --method matcher` |
| `PeCA` | X + PeCA | `baselines/peca/run_peca.py --method peca` |
| `X` | X matched directly (Eq. 1), the start of Iroha | `scripts/run_iroha.py --matcher M` |
| `X+Iroha` | X + Iroha | `scripts/run_iroha.py --matcher M` |
| `Aoba`, `Momiji` | our region matchers, matched directly | `scripts/run_iroha.py --matcher none` |
| `Iroha-Aoba`, `Iroha-Momiji` | Iroha-Aoba, Iroha-Momiji | `scripts/run_iroha.py --matcher none` |

In Iroha-Aoba and Iroha-Momiji, the appearance similarity and the temporal links use the same fused
feature of the region matcher.

**Protocols** (`iroha/protocols.py`). A clip of *n* frames has max(2, ceil(*n*/4)) keyframes, evenly
spaced and always including the first and the last frame. They are the references. `k1`: a target
sees its nearest keyframe. `k2`: the nearest keyframe on each side. `kall`: all keyframes of the
clip (the protocol of Table 1). `adj`: frames *t*-1 and *t*+1 (the protocol of DACoN). PeCA runs
under exactly the same references: its runner receives the groups of `iroha/protocols.py`, and the
script checks that the two agree before any inference.

**Matchers** (`--matcher`): `dacon_v1_1`, `dinov2_vitl14`, `sam2_1_large`, `dinov3_convnext_l`,
`siglip2_vit_b16`, `clip_vit_l14`. The first five are PeCA's own configurations. CLIP goes through
PeCA's generic timm path with the small adapter `baselines/peca/clip_adapter.py`.

Two more matchers run from their own repositories, because PeCA's code does not include them (so
they have no `PeCA` arm; `scripts/reproduce.sh` handles both):

* `dacon_v1_0`: `python baselines/dacon/export_features.py --dataset D --version 1_0` writes DACoN's
  region features, and all arms come from `scripts/run_iroha.py`. Arm `X` is the matcher alone.
* `basicpbc`: BasicPBC matches a target frame to one reference frame and has no region feature that
  can be compared across frames. `python baselines/basicpbc/export_assignments.py --dataset D
  --protocol P` runs it against every reference of a target and stores, per target region, the share
  it assigns to each reference color. Arm `X` is BasicPBC's own answer (the color with the largest
  share), and Iroha takes this share as the appearance score. `X+Iroha` has no temporal links, since
  there is no feature to build them from.

**Agreement with the paper.** We ran this package on the machine of the paper, with the matcher
features and the frozen views of the paper's runs and with the Momiji view extracted again from
`checkpoints/momiji_lora.pt`. It produced 122 accuracies: PBC-Real for all eight matchers and our region
matchers, and PBC-3D for DACoN v1.1, DACoN v1.0, SAM 2.1 and our region matchers, under all four
protocols, plus BasicPBC on PBC-3D under K-1. Of these, 117 equal the values printed in the paper,
and 5 differ by 0.01 points. The DINOv3 views are computed in bfloat16. On other hardware or library
versions, expect differences of a few hundredths of a point.
A fresh clone in a fresh environment on our server gave Aoba 90.02, Momiji 90.86, Iroha-Aoba 92.05
and Iroha-Momiji 92.53 on PBC-Real under K-all with the default PyPI build of torch 2.11.0 (CUDA 13.0);
the CUDA 12.8 build is the one of the paper.

## 3. How the comparison is kept equal

* **Same regions.** All methods color the regions of `seg/*.png` as given, all of them except the
  region outside the character. `baselines/peca/run_peca.py` feeds PeCA through an adapter that
  exposes exactly these regions, and the features `X` it exports are the ones Iroha starts from.
* **Same references.** See Protocols above.
* **No target color at inference.** Target frames are loaded with placeholder colors in the PeCA
  runs, and `scripts/run_iroha.py` reads the colors of reference frames only. `scripts/evaluate.py`
  is the only script that opens the colors of a target frame.
* **PeCA as released.** PeCA is configured by its own `peca.config` from its component files, and
  its three modules are untouched. Our changes to its runner are listed at the top of
  `baselines/peca/same_video_iroha.py` (reference groups and three export hooks).
* **One set of constants.** Temperature 0.05, neighbor weight 0.5, temporal weight 2.0 and five
  rounds (`iroha/update.py`), for every matcher, dataset and protocol.

## 4. Iroha on another matcher

Iroha needs one file per frame with one feature vector per region:

```
work/features/<dataset>/<name>/<scene>/<frame:04d>.npz
    native_ids   int32   [R]      region ids of seg/<frame>.png, ascending, without the exterior region
    features     float32 [R, D]   any dimension D; no normalization needed
```

`iroha.data.read_frame(root, scene, frame)` returns the regions of a frame (`native_ids[retained]` is
the list above, `region_map` gives the pixels of each). Then

```bash
python scripts/run_iroha.py --dataset pbc_real --protocol kall --matcher <name>
python scripts/evaluate.py --dataset pbc_real --protocol kall --matcher <name>
```

A matcher that outputs an assignment instead of features (like BasicPBC) is read from
`work/assignments/<dataset>/<name>/<protocol>/<scene>/<frame:04d>.npz` (`native_ids`, `colors` [K, 4],
`mass` [R, K]); see `baselines/basicpbc/export_assignments.py`.

The method itself is one call, `iroha.update.run_arm("X+Iroha", features, frame, reference, labels,
contacts)` (or `"Iroha-Momiji"` with the views of `scripts/extract_views.py`).
`scripts/run_iroha.py` shows how the inputs are assembled for one group of frames.

## 5. Training Momiji's view

`checkpoints/momiji_lora.pt` is the checkpoint behind every Momiji number of the paper: LoRA of rank 16
on DINOv3 ViT-L/16 and the attention pooling of the region tokens, trained for 4,000 steps on the
training split of PaintBucket-Character (the training set of DACoN), with the checkpoint of step 2,500
selected on two held-out characters. To train it again:

```bash
python finetune/make_subset.py --source /path/to/PaintBucket_Char_v2/train/PaintBucket_Char_v2 --out data/pbc_char_ft
python finetune/train.py --train pbc_char_ft_train --val pbc_char_ft_val --out runs/momiji
python scripts/extract_views.py --dataset pbc_real --views ft --ft-checkpoint runs/momiji/best.pt
```

`make_subset.py` takes from each of the ten training characters nine clips of 20 consecutive frames,
evenly spaced over the character (1,800 frames), and holds out Ryo and TheBoss for checkpoint
selection; the two dataset names are declared in `datasets.json` as the script prints.

## 6. Third-party code and licenses

| | commit | license | use |
|---|---|---|---|
| [PeCA](https://github.com/Rathgrith/PeCA) | `81168da` | MIT | baseline; runs six matchers. `baselines/peca/same_video_iroha.py` derives from its `same_video.py` |
| [DACoN](https://github.com/kzmngt/DACoN) | `b21bb00` | MIT | matcher (checkpoint); dataset classes in `baselines/peca/peca_data_init.py`; the benchmark metrics |
| [DINOv3](https://github.com/facebookresearch/dinov3) | `6876159` | DINOv3 License | backbone of the views |
| [SAM 2](https://github.com/facebookresearch/sam2) | `2b90b9f` | Apache-2.0 | matcher |
| [BasicPBC](https://github.com/ykdai/BasicPBC) | `223bf78` | S-Lab License 1.0 | datasets, matcher |

The files under `iroha/`, `scripts/` and `finetune/` are ours. `checkpoints/momiji_lora.pt` holds
LoRA weights and a pooling head for DINOv3 and is used together with the DINOv3 weights under the
DINOv3 License.
