# PhyperGait

PhyperGait is a skeleton-based gait recognition model that combines physical
skeletal graphs with adaptive hypergraphs. This repository provides the model,
training and evaluation code, configurations, and identity split protocols for
CASIA-B, CCPG, and SUSTech1K.

## News

- Our paper, *Decoupling Anatomy and Coordination: Collaborative Physical–Hypergraph Learning for Skeleton-Based Gait Recognition*, has been accepted by AAAI2027.

## Contents

- `fastposegait/modeling/models/phypergait.py`: PhyperGait model.
- `configs/PhyperGait/`: configurations for CASIA-B, CCPG, and
  SUSTech1K.
- `datasets/`: train/test identity split protocols only; no samples are
  included.
- `fastposegait/`: training and evaluation framework.
- `scripts/`: distributed training and evaluation launchers.

## Environment

Recommended environment:

- Linux
- Python 3.9 or newer
- CUDA-capable GPU(s)
- A PyTorch build compatible with the installed CUDA runtime

Install the Python packages with:

```bash
python -m pip install -r requirements.txt
```

For GPU execution, install the appropriate PyTorch and torchvision builds for
the local CUDA runtime before installing the remaining requirements if needed.

## Data preparation

The datasets are not redistributed. Prepare an authorized local copy of each
dataset by preprocessing each sequence into one or more pickle files arranged as:

```text
LOCAL_DATASET_ROOT/
  subject_id/
    sequence_type/
      view/
        pose.pkl
```

Each pickle file must contain a sequence of per-frame COCO-format pose arrays.
All pickle files under the same sequence directory must contain the same
number of frames. The included JSON files define the exact training and test
identity splits.

Before running an experiment, open the selected YAML file and replace:

```yaml
dataset_root: REPLACE_WITH_LOCAL_DATASET_ROOT
```

with the local processed-data directory. Do not change
`dataset_partition`; it already points to the included split protocol.

## Configurations

The package includes:

```text
configs/PhyperGait/PhyperGait_for_casiab.yaml
configs/PhyperGait/PhyperGait_for_ccpg.yaml
configs/PhyperGait/PhyperGait_for_sustech1k.yaml
```

## Training

Run commands from the repository root. CASIA-B is used as the launcher default:

```bash
CUDA_VISIBLE_DEVICES=0 bash scripts/train.sh
```

To select another dataset, pass its configuration explicitly:

```bash
CUDA_VISIBLE_DEVICES=0 bash scripts/train.sh \
  configs/PhyperGait/PhyperGait_for_ccpg.yaml
```

The number of distributed processes is inferred from
`CUDA_VISIBLE_DEVICES`. Training logs and checkpoints are written under
`output/<dataset>/PhyperGait/<save_name>/`.

All provided configurations train for 40,000 iterations and save the final
checkpoint at iteration 40,000.

## Evaluation

After training, evaluate with the same configuration:

```bash
CUDA_VISIBLE_DEVICES=0 bash scripts/test.sh \
  configs/PhyperGait/PhyperGait_for_ccpg.yaml
```

Training and evaluation use the same `save_name`, and evaluation loads
iteration 40,000 by default. To specify the saved iteration explicitly:

```bash
CUDA_VISIBLE_DEVICES=0 bash scripts/test.sh \
  configs/PhyperGait/PhyperGait_for_ccpg.yaml 40000
```

## Reproducibility notes

- Random seeds are initialized from the distributed rank.
- Deterministic cuDNN behavior is enabled by the training framework.
- Each process is assigned one visible GPU.
- The optimizer, scheduler, sampling parameters, augmentations, architecture
  parameters, and evaluation protocol are specified in each YAML file.
- Checkpoints and raw datasets are not included.

## Acknowledgments

We thank the [OpenGait](https://github.com/ShiqiYu/OpenGait) and
[FastPoseGait](https://github.com/BNU-IVC/FastPoseGait) projects for sharing
their work with the gait recognition community.

## Contact

If you have questions about PhyperGait, please contact
[Hanyue Du](https://duhanyue349.github.io/) at
[duhanyue349@163.com](mailto:duhanyue349@163.com).
