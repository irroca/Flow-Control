# Step 3 · SD3.5 Medium with Canny ControlNet

## Solver and guidance study

The 50 ref30 photos contribute two seeds each. All 900 new renders passed the noise, control, token and pooled embedding hash checks against the five Phase 4 arms. The merged panel retains all 500 historical rows unchanged. Calls count DiT and ControlNet forwards, in that order, with a two-branch CFG batch.

**Damped AB2 offers the strongest balance among the training-free 6+2 arms.** At α = 0.5 it improves net_512 on 49 of 50 photos and lowers LPIPS on 46 versus move. The SigLIP interval includes zero. Compared with the trained move_conv head, it improves net_512 on 43 photos but has higher mean LPIPS. Undamped AB2 maximizes edge alignment, with lower text scores and poorer reference similarity than move.

Reducing the last CFG value to 2.75 lowers both net_512 and SigLIP for Euler and damped AB2. Uniform spacing and three-interval Heun yield the lowest SigLIP scores. Heun uses trapezoidal corrections at the ends of the intervals, including zero, with ControlNet on the first two predictors only.

### Structure and detail

| Arm | Calls | net_512 | net_1024 | F1 | Pred. density | HF share |
|---|---:|---:|---:|---:|---:|---:|
| split | 6+2 | 0.1130 | 0.2018 | 0.3069 | 0.0345 | 0.8146 |
| move | 6+2 | 0.1407 | 0.2369 | 0.3623 | 0.0365 | 0.7563 |
| move_conv | 6+2 | 0.1578 | 0.2591 | 0.3975 | 0.0425 | 0.7392 |
| full | 6+6 | 0.0944 | 0.1576 | 0.2474 | 0.0290 | 0.8176 |
| full30 | 30+30 | 0.1891 | 0.2518 | 0.4285 | 0.0576 | 0.6178 |
| move_ab2 | 6+2 | 0.2085 | 0.2989 | 0.4547 | 0.0458 | 0.6425 |
| move_ab2_damped | 6+2 | 0.1752 | 0.2724 | 0.4153 | 0.0419 | 0.6944 |
| move_dpm2m | 6+2 | 0.1652 | 0.2610 | 0.3970 | 0.0394 | 0.7063 |
| default_dpm2m | 6+2 | 0.1998 | 0.2852 | 0.4263 | 0.0461 | 0.6800 |
| heun3 | 6+2 | 0.1579 | 0.2356 | 0.3731 | 0.0508 | 0.6379 |
| move_last_low_cfg | 6+2 | 0.1362 | 0.2350 | 0.3589 | 0.0358 | 0.7630 |
| move_ab2_cfg | 6+2 | 0.1702 | 0.2694 | 0.4107 | 0.0413 | 0.7027 |
| uniform_hold | 6+2 | 0.0694 | 0.1563 | 0.2484 | 0.0331 | 0.8866 |
| full_move | 6+6 | 0.1328 | 0.2113 | 0.3326 | 0.0346 | 0.7400 |

### Text and image similarity

LPIPS measures distance to the paired full30 render. Lower is better. CLIP is 100 times the cosine. PickScore uses the raw scaled logit.

| Arm | SigLIP | CLIP | PickScore | DINO source | DINO ref | LPIPS ↓ |
|---|---:|---:|---:|---:|---:|---:|
| split | 0.0761 | 28.1780 | 19.3856 | 0.3593 | 0.5170 | 0.4769 |
| move | 0.0954 | 29.5343 | 20.0621 | 0.4107 | 0.6904 | 0.4116 |
| move_conv | 0.0961 | 29.6875 | 20.0612 | 0.4151 | 0.6934 | 0.3694 |
| full | 0.0754 | 28.2626 | 19.4718 | 0.3449 | 0.5278 | 0.4884 |
| full30 | 0.1186 | 30.6855 | 20.9130 | 0.4590 | 1.0000 | 0.0000 |
| move_ab2 | 0.0917 | 28.9362 | 19.7367 | 0.3949 | 0.6376 | 0.4224 |
| move_ab2_damped | 0.0973 | 29.5046 | 20.0222 | 0.4160 | 0.6967 | 0.3930 |
| move_dpm2m | 0.0965 | 29.4113 | 19.9937 | 0.4114 | 0.6746 | 0.4172 |
| default_dpm2m | 0.0809 | 28.1398 | 19.2395 | 0.3647 | 0.5081 | 0.4688 |
| heun3 | 0.0359 | 25.6403 | 18.3563 | 0.2293 | 0.2964 | 0.5951 |
| move_last_low_cfg | 0.0928 | 29.3573 | 19.9981 | 0.4028 | 0.6802 | 0.4140 |
| move_ab2_cfg | 0.0950 | 29.3228 | 19.9594 | 0.4076 | 0.6861 | 0.3948 |
| uniform_hold | 0.0425 | 25.8853 | 18.5611 | 0.2641 | 0.3564 | 0.5245 |
| full_move | 0.0994 | 29.7750 | 20.1858 | 0.4112 | 0.7095 | 0.4007 |

### Paired differences

Raw A minus B with 95% percentile intervals from 20,000 photo resamples after averaging the two seeds. These comparisons are exploratory and have no multiplicity adjustment.

| A minus B | net_512 | SigLIP | LPIPS ↓ |
|---|---:|---:|---:|
| move_ab2 − move | +0.0678 [+0.0548, +0.0825] | -0.0036 [-0.0073, -0.0000] | +0.0108 [+0.0006, +0.0213] |
| move_ab2_damped − move | +0.0345 [+0.0272, +0.0426] | +0.0019 [-0.0009, +0.0050] | -0.0185 [-0.0229, -0.0143] |
| move_dpm2m − move | +0.0245 [+0.0188, +0.0309] | +0.0011 [-0.0011, +0.0034] | +0.0056 [+0.0021, +0.0093] |
| default_dpm2m − move | +0.0591 [+0.0413, +0.0780] | -0.0144 [-0.0228, -0.0070] | +0.0572 [+0.0459, +0.0684] |
| heun3 − move | +0.0172 [-0.0060, +0.0386] | -0.0595 [-0.0705, -0.0485] | +0.1835 [+0.1632, +0.2041] |
| move_last_low_cfg − move | -0.0045 [-0.0064, -0.0029] | -0.0026 [-0.0036, -0.0017] | +0.0024 [+0.0017, +0.0032] |
| move_ab2_cfg − move | +0.0295 [+0.0228, +0.0368] | -0.0003 [-0.0031, +0.0027] | -0.0168 [-0.0208, -0.0128] |
| uniform_hold − move | -0.0713 [-0.0942, -0.0502] | -0.0529 [-0.0638, -0.0422] | +0.1129 [+0.0976, +0.1274] |
| full_move − move | -0.0079 [-0.0142, -0.0016] | +0.0040 [+0.0014, +0.0067] | -0.0109 [-0.0151, -0.0069] |
| move_ab2_damped − move_conv | +0.0174 [+0.0102, +0.0259] | +0.0012 [-0.0016, +0.0041] | +0.0236 [+0.0184, +0.0289] |
| move_ab2 − full30 | +0.0194 [+0.0034, +0.0364] | -0.0268 [-0.0325, -0.0214] | +0.4224 [+0.3992, +0.4449] |
| move_ab2_cfg − move_ab2_damped | -0.0050 [-0.0066, -0.0036] | -0.0023 [-0.0032, -0.0014] | +0.0018 [+0.0009, +0.0026] |
| full − split | -0.0185 [-0.0267, -0.0108] | -0.0006 [-0.0048, +0.0036] | +0.0115 [+0.0088, +0.0142] |

### Distribution metrics

Each arm contributes 100 renders. The reference sets contain 100 full30 renders or 50 unique COCO photos. Small panels make FID and KID unstable. Unbiased polynomial KID is unscaled and can be negative. The JSON also includes a seed-zero-only comparison with COCO.

| Arm | FID full30 ↓ | KID full30 ↓ | FID COCO ↓ | KID COCO ↓ |
|---|---:|---:|---:|---:|
| split | 174.85 | 0.01402 | 238.26 | 0.02644 |
| move | 128.48 | 0.00080 | 214.77 | 0.01149 |
| move_conv | 130.15 | 0.00078 | 215.44 | 0.01118 |
| full | 171.54 | 0.01438 | 239.17 | 0.02863 |
| full30 | — | — | 180.35 | 0.00119 |
| move_ab2 | 142.63 | 0.00577 | 213.86 | 0.01371 |
| move_ab2_damped | 126.41 | -0.00035 | 205.27 | 0.00859 |
| move_dpm2m | 127.87 | 0.00043 | 206.51 | 0.01030 |
| default_dpm2m | 178.17 | 0.01593 | 235.27 | 0.02425 |
| heun3 | 267.37 | 0.06216 | 312.72 | 0.07528 |
| move_last_low_cfg | 134.26 | 0.00224 | 219.17 | 0.01342 |
| move_ab2_cfg | 130.15 | 0.00047 | 208.98 | 0.00979 |
| uniform_hold | 226.37 | 0.04530 | 282.89 | 0.06187 |
| full_move | 118.80 | -0.00136 | 204.17 | 0.00860 |

## ControlNet mechanism

Sixteen dev photos each use one Phase 2 seed. On both grids the paired net_512 and SigLIP intervals for full versus hold include zero. The stronger evidence on these photos is for the grid change. Moving an evaluation to the beginning improves both metrics even with six fresh controls. The 50-photo test comparison on the move grid shows a clearer tradeoff. Refreshing every step costs 0.0079 net_512 while gaining 0.0040 SigLIP and lowering LPIPS by 0.0109.

| Arm | Calls | net_512 | SigLIP | CLIP | PickScore | DINO source |
|---|---:|---:|---:|---:|---:|---:|
| full | 6+6 | 0.0634 | 0.0789 | 29.6471 | 19.7842 | 0.2927 |
| full_move | 6+6 | 0.0841 | 0.0960 | 30.0003 | 19.9636 | 0.3636 |
| hold_default | 6+2 | 0.0644 | 0.0766 | 29.3126 | 19.6181 | 0.2919 |
| move | 6+2 | 0.0873 | 0.0944 | 29.5421 | 19.8572 | 0.3685 |
| move_ctrl_decay | 6+6 | 0.0780 | 0.1050 | 30.5740 | 20.2562 | 0.3722 |

| Dev contrast | net_512 [95% CI] | SigLIP [95% CI] | PickScore [95% CI] |
|---|---:|---:|---:|
| full − hold_default | -0.0009 [-0.0154, +0.0185] | +0.0022 [-0.0017, +0.0064] | +0.1661 [+0.0332, +0.3129] |
| full_move − move | -0.0032 [-0.0153, +0.0124] | +0.0016 [-0.0058, +0.0090] | +0.1063 [+0.0007, +0.2242] |
| full_move − full | +0.0207 [+0.0031, +0.0402] | +0.0171 [+0.0043, +0.0318] | +0.1793 [-0.2101, +0.5080] |
| move_ctrl_decay − full_move | -0.0061 [-0.0107, -0.0015] | +0.0090 [+0.0039, +0.0147] | +0.2927 [+0.1096, +0.4709] |
| move_ctrl_decay − move | -0.0092 [-0.0203, +0.0050] | +0.0106 [+0.0026, +0.0188] | +0.3990 [+0.2092, +0.5842] |

### Same-state residual comparisons

At each state the probe compares a fresh call with the residual stored at the most recent hold refresh on that trajectory. Norms include all residual blocks and both CFG branches. The velocity distance measures the effect on the guided flow before applying the solver. A zero residual has undefined cosine. Diagnostic calls are excluded from generation counts. Each full trajectory adds four DiT probes. Hold adds four DiT and four ControlNet probes.

On move's final interval the held residual is about 30% larger than the fresh one while their cosine averages 0.944. Under hold_default, the biggest velocity discrepancy occurs at the last tiny interval. Weighting by interval length gives about 0.51 there, compared with 8.32 on the preceding interval. The move grid instead ends with a large interval of width 0.4322. Cutting its late control scales to 0.4 and zero in the full_move arm improves text scores and reduces edge alignment. This is consistent with a strength tradeoff. The interventions do not isolate residual magnitude from direction or earlier trajectory changes.

#### full

| Call | Sigma | Applied L2 | Fresh L2 | Held L2 | Cosine | Velocity Δ L2 |
|---|---:|---:|---:|---:|---:|---:|
| 1 | 1.00000 | 7352.9 | 7352.9 | 7352.9 | 1.0000 | 0.00 |
| 2 | 0.92334 | 7480.9 | 7480.9 | 7352.9 | 0.9213 | 37.65 |
| 3 | 0.81892 | 6543.4 | 6543.4 | 7352.9 | 0.8448 | 43.62 |
| 4 | 0.66833 | 5477.4 | 5477.4 | 5477.4 | 1.0000 | 0.00 |
| 5 | 0.43223 | 4238.2 | 4238.2 | 5477.4 | 0.9442 | 19.69 |
| 6 | 0.00893 | 2851.1 | 2851.1 | 5477.4 | 0.6718 | 54.19 |

#### full_move

| Call | Sigma | Applied L2 | Fresh L2 | Held L2 | Cosine | Velocity Δ L2 |
|---|---:|---:|---:|---:|---:|---:|
| 1 | 1.00000 | 7352.9 | 7352.9 | 7352.9 | 1.0000 | 0.00 |
| 2 | 0.96167 | 7985.4 | 7985.4 | 7352.9 | 0.9595 | 31.36 |
| 3 | 0.92334 | 7505.3 | 7505.3 | 7352.9 | 0.9238 | 34.63 |
| 4 | 0.81892 | 6603.6 | 6603.6 | 7352.9 | 0.8461 | 42.52 |
| 5 | 0.66833 | 5561.5 | 5561.5 | 5561.5 | 1.0000 | 0.00 |
| 6 | 0.43223 | 4280.8 | 4280.8 | 5561.5 | 0.9444 | 20.51 |

#### hold_default

| Call | Sigma | Applied L2 | Fresh L2 | Held L2 | Cosine | Velocity Δ L2 |
|---|---:|---:|---:|---:|---:|---:|
| 1 | 1.00000 | 7352.9 | 7352.9 | 7352.9 | 1.0000 | 0.00 |
| 2 | 0.92334 | 7352.9 | 7480.9 | 7352.9 | 0.9213 | 37.65 |
| 3 | 0.81892 | 7352.9 | 6547.7 | 7352.9 | 0.8442 | 42.56 |
| 4 | 0.66833 | 5477.1 | 5477.1 | 5477.1 | 1.0000 | 0.00 |
| 5 | 0.43223 | 5477.1 | 4231.0 | 5477.1 | 0.9441 | 19.66 |
| 6 | 0.00893 | 5477.1 | 2831.0 | 5477.1 | 0.6651 | 57.06 |

#### move

| Call | Sigma | Applied L2 | Fresh L2 | Held L2 | Cosine | Velocity Δ L2 |
|---|---:|---:|---:|---:|---:|---:|
| 1 | 1.00000 | 7352.9 | 7352.9 | 7352.9 | 1.0000 | 0.00 |
| 2 | 0.96167 | 7352.9 | 7985.4 | 7352.9 | 0.9595 | 31.36 |
| 3 | 0.92334 | 7352.9 | 7510.0 | 7352.9 | 0.9238 | 34.60 |
| 4 | 0.81892 | 7352.9 | 6609.8 | 7352.9 | 0.8457 | 43.13 |
| 5 | 0.66833 | 5557.7 | 5557.7 | 5557.7 | 1.0000 | 0.00 |
| 6 | 0.43223 | 5557.7 | 4268.8 | 5557.7 | 0.9444 | 20.28 |

#### move_ctrl_decay

| Call | Sigma | Applied L2 | Fresh L2 | Held L2 | Cosine | Velocity Δ L2 |
|---|---:|---:|---:|---:|---:|---:|
| 1 | 1.00000 | 7352.9 | 7352.9 | 7352.9 | 1.0000 | 0.00 |
| 2 | 0.96167 | 7985.4 | 7985.4 | 7352.9 | 0.9595 | 31.36 |
| 3 | 0.92334 | 7505.3 | 7505.3 | 7352.9 | 0.9238 | 34.63 |
| 4 | 0.81892 | 6603.6 | 6603.6 | 7352.9 | 0.8461 | 42.52 |
| 5 | 0.66833 | 2780.8 | 2780.8 | 2780.8 | 1.0000 | 0.00 |
| 6 | 0.43223 | 0.0 | 0.0 | 2780.8 | — | 33.41 |

## VAE ablation

A joint win requires move_conv to beat split on both net_512 and SigLIP. On the full historical panel, 145/200 photos win after averaging the two seeds, with 77/200 winning on both seeds separately. The matched subset starts at 38/50 and 16/50. Deterministic mode preserves the former and raises the latter to 18/50. The identities of the winning photos can change.

The crossed run swaps the two sampled control latents within each photo, keeping noise and text fixed. Together with the historical sample rows, this gives four noise × control combinations per photo. Mode uses the posterior mode for both branches and both noise draws.

| VAE pairing | Δ net_512 | Δ SigLIP | Seed 0 | Seed 1 | Mean wins | Both win | Edge flips | Text flips |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| sample | +0.04480 | +0.02005 | 28 | 30 | 38 | 16 | 13 | 19 |
| mode | +0.04491 | +0.02023 | 30 | 30 | 38 | 18 | 12 | 19 |
| cross | +0.04491 | +0.02028 | 29 | 30 | 35 | 17 | 11 | 19 |

### Within-photo variance of the move_conv minus split differences

After centering the four sampled differences on each photo, the two row means measure the noise effect and the two column means measure the control effect. The remainder is their interaction. The table divides each mean squared component by total mean squared variation, pooling the 50 photos. These shares describe continuous score differences in this two-by-two design. They cannot assign the historical 68-photo gap in binary wins to specific causes.

| Metric | Initial noise | Control VAE | Interaction |
|---|---:|---:|---:|
| net_512 | 99.551% | 0.192% | 0.257% |
| siglip | 99.610% | 0.212% | 0.178% |

## Reproduction checks

The pipeline matched the decoded RGB bytes of all four Phase 4 PNGs for coco000000134722, seed 110721, on GPU 3. The noise, control, token and pooled hashes also matched. All 93 local unit tests passed. AB2 integrates a linear velocity exactly within 1e-6 given exact starting history. With Euler startup its first-interval error remains. Linear CFG decays from 4.5 to 2.0 by default and was tested separately from the nine study arms.

| Arm | Calls | RGB SHA-256 |
|---|---:|---:|
| split | 6+2 | `e219e30cddbff0b5ffa4abb9a96268665a452002c14a72007c2a6135bff05304` |
| move | 6+2 | `d9f9816e81227b2b274349ea9adeb0b987de32ae7b2508ea1d4ecdfc89cfeb51` |
| move_conv | 6+2 | `b424d881f770be70d6641b42052219a0a1da6e8919323b452844d9581fbb04a3` |
| full | 6+6 | `5b8efce56859309c7666736d5f99482357e7a8116ecb9df0637114e86e09d596` |

### Run from the remote project root

```sh
CUDA_VISIBLE_DEVICES=3 .venv/bin/python -Bu scripts/diag_control_mechanism.py
CUDA_VISIBLE_DEVICES=3 .venv/bin/python -Bu scripts/eval_training_free.py
```

The frozen encoder source at `phase2/encode.py` and `configs/base.lock.json` determine the text cache keys. Generated PNGs and per-image metadata remain under `runs/step3/` on the server. The six CSV and JSON outputs are in `results/refined/` on both machines.
