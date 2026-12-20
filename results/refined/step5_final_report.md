# Step 5B · Phase 4 final benchmark
Nine six-step arms share 200 test photos and two seeds per photo. Each uses six DiT and two ControlNet calls except `full`, which uses six of each. The 50-photo ref30 subset includes the earlier screening images and a 30+30 Euler reference. It overlaps the main panel.

**Main finding.** `move_lora_ab2` led the nine arms on net_512, F1, SigLIP, PickScore and source DINO, and had the lowest FID and KID. Euler LoRA had slightly higher CLIP cosine. The paired AB2 minus Euler interval included zero (−0.00087 to +0.00054). On ref30, AB2 LoRA exceeded full30 on net_512 and trailed it on PickScore. The SigLIP interval included zero.

The evaluator verified 2,200 historical rows and scored 1,500 new images. It extracted Inception pool3 features again for every arm. Both LoRA arms use merged FP16 checkpoint `ckpt_0144`. AB2 uses α = 0.25 with LoRA and 0.5 elsewhere.

## Full test set · 400 images per arm

| Arm | net_512 | net_1024 | f1 | pred_density | hf_share |
|---|---:|---:|---:|---:|---:|
| split | 0.08551 | 0.16158 | 0.25970 | 0.03142 | 0.80120 |
| move | 0.10571 | 0.18556 | 0.30417 | 0.03361 | 0.74706 |
| move_conv | 0.12279 | 0.20450 | 0.33563 | 0.03950 | 0.72963 |
| full | 0.06973 | 0.12508 | 0.21081 | 0.02702 | 0.80055 |
| move_ab2_damped | 0.14052 | 0.21793 | 0.35420 | 0.03908 | 0.68084 |
| move_conv_retrain | 0.12678 | 0.20728 | 0.34040 | 0.04024 | 0.72384 |
| move_ab2_conv | 0.15107 | 0.22580 | 0.37043 | 0.04319 | 0.67030 |
| move_lora | 0.18736 | 0.24733 | 0.43041 | 0.05700 | 0.63756 |
| move_lora_ab2 | 0.20821 | 0.25969 | 0.45402 | 0.06145 | 0.58249 |

| Arm | siglip | clip_cos | clip_score | pick_score | dino_src |
|---|---:|---:|---:|---:|---:|
| split | 0.08209 | 0.28733 | 28.73307 | 19.72220 | 0.35969 |
| move | 0.10202 | 0.30077 | 30.07697 | 20.34987 | 0.41519 |
| move_conv | 0.10243 | 0.30123 | 30.12276 | 20.36352 | 0.41688 |
| full | 0.08275 | 0.28794 | 28.79421 | 19.82430 | 0.34801 |
| move_ab2_damped | 0.10341 | 0.30047 | 30.04735 | 20.35238 | 0.42104 |
| move_conv_retrain | 0.10282 | 0.30121 | 30.12118 | 20.36602 | 0.41769 |
| move_ab2_conv | 0.10396 | 0.30140 | 30.13993 | 20.37575 | 0.42327 |
| move_lora | 0.11692 | 0.30653 | 30.65302 | 20.84275 | 0.46064 |
| move_lora_ab2 | 0.11836 | 0.30638 | 30.63754 | 20.90092 | 0.46881 |

FID and unscaled unbiased KID compare all 400 images with 200 COCO source photos. Lower values indicate closer distributions. These estimates depend on sample size.

| Arm | FID | KID |
|---|---:|---:|
| split | 180.924 | 0.025082 |
| move | 159.967 | 0.014251 |
| move_conv | 159.814 | 0.013733 |
| full | 181.475 | 0.024933 |
| move_ab2_damped | 153.676 | 0.011690 |
| move_conv_retrain | 159.304 | 0.013406 |
| move_ab2_conv | 153.935 | 0.011713 |
| move_lora | 139.788 | 0.006168 |
| move_lora_ab2 | 135.485 | 0.004990 |

## Paired differences for move_lora_ab2
Each cell shows move_lora_ab2 minus the comparator, its 95% percentile interval, and photo wins/ties/losses. The paired bootstrap averaged seeds within each photo before 20,000 resamples with seed 971. Intervals are unadjusted for multiple comparisons.

| Comparator | net_512 | siglip |
|---|---:|---:|
| move_lora | +0.02086 [+0.01840, +0.02335] 177/0/23 | +0.00143 [+0.00069, +0.00220] 129/0/71 |
| move_ab2_conv | +0.05714 [+0.04908, +0.06543] 170/0/30 | +0.01440 [+0.01215, +0.01665] 170/0/30 |
| move_ab2_damped | +0.06769 [+0.05953, +0.07608] 175/0/25 | +0.01494 [+0.01269, +0.01723] 168/0/32 |
| move | +0.10251 [+0.09407, +0.11098] 193/0/7 | +0.01634 [+0.01393, +0.01881] 165/0/35 |
| split | +0.12270 [+0.11384, +0.13164] 197/0/3 | +0.03627 [+0.03188, +0.04081] 188/0/12 |

| Comparator | pick_score | dino_src |
|---|---:|---:|
| move_lora | +0.05818 [+0.03833, +0.07793] 130/0/70 | +0.00817 [+0.00448, +0.01206] 129/0/71 |
| move_ab2_conv | +0.52517 [+0.45931, +0.59297] 176/0/24 | +0.04554 [+0.03506, +0.05629] 144/0/56 |
| move_ab2_damped | +0.54855 [+0.48168, +0.61680] 178/0/22 | +0.04776 [+0.03695, +0.05880] 147/0/53 |
| move | +0.55106 [+0.48069, +0.62339] 176/0/24 | +0.05362 [+0.04212, +0.06521] 156/0/44 |
| split | +1.17872 [+1.06775, +1.29248] 190/0/10 | +0.10912 [+0.09061, +0.12857] 163/0/37 |

## Paired ref30 subset · 100 images per arm
DINO and LPIPS compare each image with the corresponding full30 output. Higher DINO and lower LPIPS indicate closer agreement.

| Arm | net_512 | siglip | pick_score | dino_ref | lpips_ref |
|---|---:|---:|---:|---:|---:|
| split | 0.11298 | 0.07605 | 19.38560 | 0.51699 | 0.47689 |
| move | 0.14071 | 0.09535 | 20.06214 | 0.69040 | 0.41160 |
| move_conv | 0.15778 | 0.09611 | 20.06123 | 0.69340 | 0.36945 |
| full | 0.09444 | 0.07542 | 19.47181 | 0.52777 | 0.48837 |
| move_ab2_damped | 0.17522 | 0.09730 | 20.02222 | 0.69665 | 0.39305 |
| move_conv_retrain | 0.16149 | 0.09656 | 20.06089 | 0.69211 | 0.36422 |
| move_ab2_conv | 0.18670 | 0.09836 | 20.03166 | 0.70055 | 0.35697 |
| move_lora | 0.21717 | 0.11453 | 20.58316 | 0.73226 | 0.34173 |
| move_lora_ab2 | 0.23901 | 0.11631 | 20.65631 | 0.73257 | 0.34498 |
| full30 | 0.18915 | 0.11856 | 20.91297 | 1.00000 | 0.00000 |

| Comparator | net_512 | siglip | pick_score |
|---|---:|---:|---:|
| full30 | +0.04986 [+0.03561, +0.06455] 42/0/8 | -0.00225 [-0.00703, +0.00206] 23/0/27 | -0.25666 [-0.37824, -0.13798] 14/0/36 |
