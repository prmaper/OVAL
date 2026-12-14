# OVAL

Implementation of **Object-Aware Visual Fusion and Image-Guided Adversarial Learning for Cross-Subject Brain-to-Image Retrieval**.

This release contains the EEG and MEG training/evaluation entry points, model and data code, and the OGSV/GPV image and feature-preparation scripts. Neural datasets, stimulus images, generated masks, cached features, pretrained weights, checkpoints, and experiment logs are not included.

## Method and evaluation

- Retrieval alignment uses standard symmetric, diagonal-positive InfoNCE (`base/utils.py::ClipLoss`).
- Both datasets use train/validation/test batches of 1024/200/200, AdamW with weight decay 1e-4, and an initial temperature of 0.07.
- The EEG model uses the 17 occipital/parietal channels and TSConv-style backbone. The MEG entry uses the 271-sensor configuration.
- U$^2$-Net masks are used to form OGSV; GPV is produced with a 31-by-31 Gaussian blur. Frozen RN101 CLIP features are extracted offline and projected during training.
- The score head predicts the OGSV weight from the cached, unprojected OGSV feature. Spherical interpolation combines the projected views with GPV weight `alpha = 1 - ogsv_weight`.
- The subject discriminator predicts one of nine EEG or three MEG source labels per fold. It uses a brain--visual outer product with hidden dimension 32. The visual input to the discriminator is detached. The active subject loss has a fixed weight of 0.02. Only the reversed gradient into the brain encoder is scaled by the GRL schedule.
- The GRL schedule uses normalized progress over the full run and a 0.5 threshold. With a 50-epoch run, its contribution becomes nonzero at about epoch 5.5, after the first five epochs.
- Each leave-one-subject-out (LOSO) fold trains on nine EEG or three MEG source subjects, selects the checkpoint using source-subject responses to the 200 test concepts, and evaluates the held-out subject. This is cross-subject evaluation; the 200 concepts are shared between source-subject validation and held-out-subject evaluation.
- `run_seed.sh` uses five seeds: 13, 16, 21684, 42, and 763.

## Environment

The included `environment.yml` is an exported Linux/CUDA environment based on Python 3.10. Create it with:

```bash
conda env create -f environment.yml
conda activate oval
```

The environment was recorded with CUDA 12.1 packages. For a different CUDA setup, install a compatible PyTorch/torchvision pair first, then install the remaining dependencies from `requirements.txt`.

## Data and feature preparation

The training code expects the publicly released UBP-preprocessed THINGS-EEG data and the THINGS-MEG preprocessed data. It does not reimplement the EEG preprocessing used in the reported experiments. Download the data and stimulus images from their public sources and place them under the paths configured in `configs/OVAL_EEG.yaml` and `configs/OVAL_MEG.yaml`.

For EEG, the default paths are:

```text
data/things-eeg/Preprocessed_data_250Hz_whiten/sub-01/{train,test}.pt
data/things-eeg/Image_set_Resize/{train_images,test_images}/...
data/things-eeg/masks/{train_images,test_images}/...
```

For MEG, use the corresponding MEG stimuli and masks:

```text
data/things-meg/Preprocessed_data/sub-01/{train,test}.pt
data/things-meg/Image_set_Resize/{train_images,test_images}/...
data/things-meg/masks/{train_images,test_images}/...
```

Use 224 x 224 RGB inputs in `Image_set_Resize/` so both views apply the 31 x 31 blur at the same resolution. Each mask must match the image's relative path under `Image_set_Resize/` with the extension changed to `.png`. The first command writes OGSV images under `guided/`. The second extracts OGSV and GPV features. Run the pair for your dataset from the repository root.

```bash
# EEG (default)
python preprocess/generate_guided_from_masks.py --dataset EEG
python preprocess/extract_all_ogsv_gpv_openclip_features.py --dataset EEG

# MEG
python preprocess/generate_guided_from_masks.py --dataset MEG
python preprocess/extract_all_ogsv_gpv_openclip_features.py --dataset MEG
```

To use a different image, mask and guided-image root, set `OVAL_THINGS_EEG_ROOT` or `OVAL_THINGS_MEG_ROOT`. Features are written to `features/things-eeg/RN101_guided/` or `features/things-meg/RN101_guided/`, matching the training configurations. Check the exported `.images.txt` files against the trial order for each split before training.

U$^2$-Net mask generation itself uses the official pretrained U$^2$-Net implementation and weights; those third-party files are not vendored here. The EEG data are available from the UBP authors' public THINGS-EEG release. Follow the dataset providers' terms and cite the datasets and preprocessing sources.

## Training and evaluation

This implementation follows the manuscript equations and settings. The reported scores have not been independently reproduced with this release.

Run one EEG LOSO pass:

```bash
python main_clip.py --config configs/OVAL_EEG.yaml --brain_data EEG \
  --vision_backbone RN101 --brain_backbone TSconvL --epoch 50 --lr 3e-4 --gpu 0
```

Run one MEG LOSO pass:

```bash
python main_clip_meg.py --config configs/OVAL_MEG.yaml --brain_data MEG \
  --vision_backbone RN101 --brain_backbone TSconvL --epoch 50 --lr 3e-4 --gpu 0
```

Run the five-seed EEG command sequence from the paper:

```bash
bash run_seed.sh
```

Checkpoints and TensorBoard logs are written under `exp/`. Each LOSO fold selects its checkpoint by source-subject validation Top-1 accuracy; the target subject is only used for final evaluation.

## Acknowledgements and references

We thank the authors of HyFI, ATM, and UBP for sharing their code. We consulted these implementations while developing OVAL and used the [preprocessed THINGS-EEG2 data](https://huggingface.co/datasets/Haitao999/things-eeg) released by the UBP authors.

- **HyFI** - Jo et al. [HyFI: Hyperbolic Feature Interpolation for Brain-Vision Alignment](https://arxiv.org/abs/2603.22721). AAAI 2026. [Code](https://github.com/ku-milab/HyFI)
- **ATM** - Li et al. [Visual Decoding and Reconstruction via EEG Embeddings with Guided Diffusion](https://arxiv.org/abs/2403.07721). NeurIPS 2024. [Code](https://github.com/ncclab-sustech/EEG_Image_decode)
- **UBP** - Wu et al. [Bridging the Vision-Brain Gap with an Uncertainty-Aware Blur Prior](https://arxiv.org/abs/2503.04207). CVPR 2025. [Code](https://github.com/HaitaoWuTJU/Uncertainty-aware-Blur-Prior)

## License

No license is currently included in this repository.
