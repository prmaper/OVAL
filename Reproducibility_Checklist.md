# Reproducibility Checklist

| Item | Availability | Notes |
| --- | --- | --- |
| Raw data and stimulus images | Yes | THINGS-EEG2 raw/preprocessed data and visual stimuli are publicly available from OSF at https://osf.io/3jk45/. Stimulus images are in the `image_set` directory. |
| Preprocessed EEG data | Yes | We use the UBP authors' public preprocessed THINGS-EEG2 release at https://huggingface.co/datasets/Haitao999/things-eeg, specifically `Preprocessed_data_250Hz_whiten/`. |
| EEG preprocessing code | Yes | EEG preprocessing is provided by the official UBP repository at https://github.com/HaitaoWuTJU/Uncertainty-aware-Blur-Prior. OVAL uses the released preprocessed EEG data directly. |
| U²-Net mask generation code | Yes | Foreground masks are generated with the official pretrained U²-Net repository at https://github.com/xuebinqin/U-2-Net, without additional U²-Net fine-tuning. |
| OVAL image/view construction code | Yes | Mask post-processing, Guided Filter, OGSV/GPV image construction, and OpenCLIP feature extraction entry points are provided in `preprocess/`. |
| Third-party repositories and large data | Not repackaged | Download them from the public URLs above and place them under the recommended local directory structure. |
