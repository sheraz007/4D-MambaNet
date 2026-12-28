# Model zoo

Checkpoints are distributed via **GitHub Releases** (`v1.0` and `v1.1`), not git. This command downloads all of them into `checkpoints/` and verifies them against `checkpoints.sha256` and `checkpoints_v1.1.sha256`:

```bash
bash tools/scripts/download_checkpoints.sh
```

Release pages: [v1.0](https://github.com/sheraz007/4D-MambaNet/releases/tag/v1.0), [v1.1](https://github.com/sheraz007/4D-MambaNet/releases/tag/v1.1)

## VoD — best epoch by R11 entire-area mAP (seeds 0–3, eval batch size 8)

| Model | Seed 0 | Seed 1 | Seed 2 | Seed 3 | Mean R11 |
|---|---|---|---|---|---|
| Radar M3-Net (repro.) | [ep78](https://github.com/sheraz007/4D-MambaNet/releases/download/v1.0/vod_m3net_seed0_ep78_weights.pth) | [ep61](https://github.com/sheraz007/4D-MambaNet/releases/download/v1.0/vod_m3net_seed1_ep61_weights.pth) | [ep73](https://github.com/sheraz007/4D-MambaNet/releases/download/v1.0/vod_m3net_seed2_ep73_weights.pth) | [ep73](https://github.com/sheraz007/4D-MambaNet/releases/download/v1.0/vod_m3net_seed3_ep73_weights.pth) | 54.65 ± 0.88 |
| **4D-MambaNet** | [ep78 (56.226)](https://github.com/sheraz007/4D-MambaNet/releases/download/v1.0/vod_4d_mambanet_seed0_ep78_weights.pth) | [ep79 (56.156)](https://github.com/sheraz007/4D-MambaNet/releases/download/v1.0/vod_4d_mambanet_seed1_ep79_weights.pth) | [ep80 (56.154)](https://github.com/sheraz007/4D-MambaNet/releases/download/v1.0/vod_4d_mambanet_seed2_ep80_weights.pth) | [ep71 (55.797)](https://github.com/sheraz007/4D-MambaNet/releases/download/v1.0/vod_4d_mambanet_seed3_ep71_weights.pth) | **56.08 ± 0.19** |

## TJ4D — best by mAP_3D

| Model | Seed 0 | Seed 1 | Seed 2 | Seed 3 | Mean mAP_3D / mAP_BEV |
|---|---|---|---|---|---|
| **4D-MambaNet** | [ep71](https://github.com/sheraz007/4D-MambaNet/releases/download/v1.0/tj4d_4d_mambanet_seed0_ep71_weights.pth) | [ep74](https://github.com/sheraz007/4D-MambaNet/releases/download/v1.0/tj4d_4d_mambanet_seed1_ep74_weights.pth) | [ep76](https://github.com/sheraz007/4D-MambaNet/releases/download/v1.0/tj4d_4d_mambanet_seed2_ep76_weights.pth) | [ep58](https://github.com/sheraz007/4D-MambaNet/releases/download/v1.0/tj4d_4d_mambanet_seed3_ep58_weights.pth) | **34.60 ± 0.57** / **39.63 ± 0.30** |

## Release v1.1: controls and TJ4DRadSet baseline (best epoch, seeds 0–3, eval batch size 8)

| Model | Config | Seed 0 | Seed 1 | Seed 2 | Seed 3 | Mean |
|---|---|---|---|---|---|---|
| Radar M3-Net (repro.) w/o RCS, VoD | `vod/ablation_control/m3net_no_rcs_input.yaml` | [ep63](https://github.com/sheraz007/4D-MambaNet/releases/download/v1.1/vod_m3net_no_rcs_seed0_ep63_weights.pth) | [ep64](https://github.com/sheraz007/4D-MambaNet/releases/download/v1.1/vod_m3net_no_rcs_seed1_ep64_weights.pth) | [ep79](https://github.com/sheraz007/4D-MambaNet/releases/download/v1.1/vod_m3net_no_rcs_seed2_ep79_weights.pth) | [ep58](https://github.com/sheraz007/4D-MambaNet/releases/download/v1.1/vod_m3net_no_rcs_seed3_ep58_weights.pth) | 52.85 ± 0.46 (R11 mAP) |
| Radar M3-Net (repro.), no sequence mixer, VoD | `vod/ablation_control/m3net_no_mixer.yaml` | [ep72](https://github.com/sheraz007/4D-MambaNet/releases/download/v1.1/vod_m3net_no_mixer_seed0_ep72_weights.pth) | [ep73](https://github.com/sheraz007/4D-MambaNet/releases/download/v1.1/vod_m3net_no_mixer_seed1_ep73_weights.pth) | [ep63](https://github.com/sheraz007/4D-MambaNet/releases/download/v1.1/vod_m3net_no_mixer_seed2_ep63_weights.pth) | [ep67](https://github.com/sheraz007/4D-MambaNet/releases/download/v1.1/vod_m3net_no_mixer_seed3_ep67_weights.pth) | 54.65 ± 0.77 (R11 mAP) |
| Radar M3-Net (repro.), TJ4DRadSet | `tj4d/m3net_repro.yaml` | [ep57](https://github.com/sheraz007/4D-MambaNet/releases/download/v1.1/tj4d_m3net_seed0_ep57_weights.pth) | [ep60](https://github.com/sheraz007/4D-MambaNet/releases/download/v1.1/tj4d_m3net_seed1_ep60_weights.pth) | [ep72](https://github.com/sheraz007/4D-MambaNet/releases/download/v1.1/tj4d_m3net_seed2_ep72_weights.pth) | [ep68](https://github.com/sheraz007/4D-MambaNet/releases/download/v1.1/tj4d_m3net_seed3_ep68_weights.pth) | 33.53 ± 0.41 (mAP_3D) |

The models with a PTv3 stage (Radar M3-Net with and without RCS, VoD and TJ4DRadSet) use a random serialization order at inference, so that repeated evaluations differ. `results/released_code_check.csv` and `results/additional_checks.csv` list the values of one re-evaluation for each seed. The checkpoints of the other ablation models are available on request.

## SHA256 (weights-only), release v1.0

```
8a3ad1cbfda38f00060a6179af2de055446faf69e9224fcf1590c00c237aaae9  vod_4d_mambanet_seed0_ep78_weights.pth
0af342d669569f33c12f00b57c63c44cd5a03fa652a4ec30d3820a824251ea42  vod_4d_mambanet_seed1_ep79_weights.pth
d75a1962ba9ef7bceaf2a0ba0e60c3fe9fce4a997f83f9b5c39255c1c0143e21  vod_4d_mambanet_seed2_ep80_weights.pth
d276fa41ee7a5537f6a253669615db4871a9403d363bafc50d07a70d3e084518  vod_4d_mambanet_seed3_ep71_weights.pth
0bd500cd4cc8ba79c06e7820da658b8c5e26f515ca6f1bb414604e7a7c59e13b  vod_m3net_seed0_ep78_weights.pth
476495b9f5968c2bbb392349a2450c9e5b7fd2ec0f255ec994049dac9691f1c2  vod_m3net_seed1_ep61_weights.pth
9a2f7304b6f1923d060fea2a95981afbdd01d275692b424dc6a988c3869efc8a  vod_m3net_seed2_ep73_weights.pth
823663b9470def078d4681f95bc7457cee4a50d32699cc11cc0d631ed3aee81a  vod_m3net_seed3_ep73_weights.pth
4e5d3ac995f0325da7b05791ab43b5243b84e2e18227520240238493385c58c3  tj4d_4d_mambanet_seed0_ep71_weights.pth
18f6536deb4109c367a5407a726a83221940574c1fa53e95371accb5448cdd86  tj4d_4d_mambanet_seed1_ep74_weights.pth
53a005711829fe87735fdc97748ba94475a26324f881c3bff71ffea97aa516ce  tj4d_4d_mambanet_seed2_ep76_weights.pth
5904868be6bdf5a47a7cb23602a5975a4caa53e66c0fdd9039cdd66926993ad5  tj4d_4d_mambanet_seed3_ep58_weights.pth
```
