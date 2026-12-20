# Step 4B · Trajectory-aligned LoRA

Validation selected **ckpt_0144** for merged FP16 move/hold Euler (6+2).
The 50-photo panel was used only after selection.

## Training

192 photos, three passes, rank 16, 576 microsteps, 144 updates. Each update covered all four prefix indices. Learning rate warmed up for 12 updates to 6e-5 then decayed to 6e-6.
Peak allocation was 16.43 GiB. Microsteps averaged 8.64 seconds.

The eight-step check averaged 10.84 s with 16.43 GiB peak allocation and gradient norms 0.0911 and 0.0891. Sobel contributed 2.75%, so its weight increased from 1.1 to 1.5.

|Loss|Weight|Share of training loss|
|---|---:|---:|
|prefix|0.35|14.69%|
|intermediate|0.35|20.35%|
|endpoint|0.8|20.40%|
|gradient|0.4|8.73%|
|lpips|0.8|27.31%|
|pixel|0.25|4.75%|
|sobel|1.5|3.78%|

## Disjoint validation

24 photos with cached full30 references. Eligible checkpoints matched or beat move on net_512, F1, and both FID and KID against source and full30. Ranking adds the mean and minimum signed gain over move, scaling LPIPS by 0.05, PickScore by 0.5, SigLIP by 0.01 and net_512 by 0.02. Damped baseline uses alpha 0.5. The winner also ran with AB2 alpha 0.25. Screening required a Pareto improvement over Euler and the same guards for the optional AB2 arm.

|arm|net_512|f1|siglip|pick_score|clip_score|dino_ref|lpips_ref|hf_share|fid_source|fid_full30|balanced_gain|guarded|
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
|move|0.07749|0.34556|0.09737|20.18529|30.05334|0.66417|0.45790|0.81240|268.25409|182.51096|0.00000|True|
|move_ab2_damped|0.11441|0.39095|0.10144|20.21958|30.24360|0.63804|0.43368|0.75946|263.77690|181.07607|0.77041|False|
|ckpt_0144|0.17619|0.46243|0.11988|20.65873|30.74372|0.72842|0.32555|0.69530|239.47294|135.45541|3.64182|True|
|ckpt_0288|0.12972|0.42749|0.11337|20.44663|30.42766|0.71418|0.30754|0.73558|238.14726|136.44271|2.45801|True|
|ckpt_0432|0.13709|0.42991|0.11869|20.63586|31.11080|0.76675|0.29642|0.71277|240.58606|129.44801|3.21199|True|
|ckpt_0576|0.13807|0.43421|0.11642|20.55963|30.99616|0.75087|0.29342|0.72304|241.02971|136.78613|2.99190|True|
|ckpt_0144_ab2|0.20173|0.48372|0.12030|20.69503|30.61990|0.74290|0.32989|0.64237|236.17305|125.40670|4.04067|True|

## Ref30 screening

50 photos × 2 paired seeds. Lower LPIPS is better.

|arm|net_512|f1|siglip|pick_score|clip_score|dino_ref|lpips_ref|hf_share|
|---|---:|---:|---:|---:|---:|---:|---:|---:|
|split|0.11298|0.30687|0.07605|19.38560|28.17804|0.51699|0.47689|0.81460|
|move|0.14071|0.36230|0.09535|20.06214|29.53425|0.69040|0.41160|0.75633|
|move_conv|0.15778|0.39746|0.09611|20.06123|29.68749|0.69340|0.36945|0.73918|
|full|0.09444|0.24740|0.07542|19.47181|28.26258|0.52777|0.48837|0.81760|
|full30|0.18915|0.42847|0.11856|20.91297|30.68548|1.00000|0.00000|0.61782|
|move_ab2_damped|0.17522|0.41528|0.09730|20.02222|29.50464|0.69665|0.39305|0.69444|
|move_conv_retrain|0.16149|0.40321|0.09656|20.06089|29.67569|0.69211|0.36422|0.73407|
|move_ab2_conv|0.18670|0.43518|0.09836|20.03166|29.71695|0.70055|0.35697|0.68258|
|move_lora|0.21717|0.48562|0.11453|20.58316|30.22182|0.73226|0.34173|0.67222|
|move_lora_ab2|0.23901|0.50786|0.11631|20.65631|30.17967|0.73257|0.34498|0.62174|

### Step 5A · LoRA AB2 minus LoRA Euler

This additional screen uses alpha 0.25 and leaves the validation selection unchanged. The table uses paired photo bootstrap intervals. Lower LPIPS is better.

|Metric|Delta|95% interval|
|---|---:|---|
|net_512|+0.02184|+0.01611 to +0.02783|
|net_1024|+0.01209|+0.00758 to +0.01692|
|f1|+0.02224|+0.01525 to +0.03007|
|pred_density|+0.00387|+0.00267 to +0.00507|
|hf_share|-0.05047|-0.05507 to -0.04608|
|siglip|+0.00178|+0.00035 to +0.00331|
|clip_cos|-0.00042|-0.00228 to +0.00122|
|clip_score|-0.04215|-0.22789 to +0.12195|
|pick_score|+0.07315|+0.03475 to +0.11220|
|dino_src|+0.00556|-0.00096 to +0.01227|
|dino_ref|+0.00031|-0.00767 to +0.00761|
|lpips_ref|+0.00325|+0.00027 to +0.00608|

[Six paired comparisons](step5_lora_ab2_visual.jpg)

### Euler LoRA minus baseline

95% percentile intervals from 20,000 photo bootstrap draws after averaging seeds. Negative LPIPS deltas favor LoRA.

|Baseline|Metric|Delta|95% interval|Wins / ties / losses|
|---|---|---:|---|---|
|move|net_512|+0.07646|+0.06089 to +0.09344|48 / 0 / 2|
|move|siglip|+0.01918|+0.01434 to +0.02417|41 / 0 / 9|
|move|pick_score|+0.52101|+0.35368 to +0.69418|45 / 0 / 5|
|move|lpips_ref|-0.06987|-0.09444 to -0.04538|40 / 0 / 10|
|full30|net_512|+0.02802|+0.01526 to +0.04096|36 / 0 / 14|
|full30|siglip|-0.00402|-0.00897 to +0.00038|18 / 0 / 32|
|full30|pick_score|-0.32981|-0.45633 to -0.20554|11 / 0 / 39|
|full30|lpips_ref|+0.34173|+0.32049 to +0.36380|0 / 0 / 50|
|move_ab2_conv|net_512|+0.03047|+0.01540 to +0.04637|34 / 0 / 16|
|move_ab2_conv|siglip|+0.01617|+0.01192 to +0.02049|45 / 0 / 5|
|move_ab2_conv|pick_score|+0.55150|+0.39911 to +0.71173|44 / 0 / 6|
|move_ab2_conv|lpips_ref|-0.01524|-0.03579 to +0.00564|32 / 0 / 18|

## Distribution

Lower is better. KID is unscaled and unbiased. Small samples make these estimates noisy.

### all_vs_source

|arm|fid|kid|
|---|---:|---:|
|split|238.26222|0.02644|
|move|214.77224|0.01149|
|move_conv|215.44230|0.01118|
|full|239.16689|0.02863|
|full30|180.35010|0.00119|
|move_ab2_damped|205.26633|0.00859|
|move_conv_retrain|214.85441|0.01081|
|move_ab2_conv|206.05572|0.00869|
|move_lora|184.03095|0.00270|
|move_lora_ab2|176.63543|0.00150|

### seed0_vs_source

|arm|fid|kid|
|---|---:|---:|
|split|244.21882|0.02531|
|move|221.64108|0.00862|
|move_conv|224.04243|0.00865|
|full|244.79161|0.02787|
|full30|187.70557|-0.00119|
|move_ab2_damped|216.71442|0.00670|
|move_conv_retrain|223.24958|0.00825|
|move_ab2_conv|215.33098|0.00611|
|move_lora|198.92421|0.00104|
|move_lora_ab2|187.57167|-0.00087|

### ref_vs_full30

|arm|fid|kid|
|---|---:|---:|
|split|174.84954|0.01402|
|move|128.47754|0.00080|
|move_conv|130.15225|0.00078|
|full|171.53553|0.01438|
|move_ab2_damped|126.40539|-0.00035|
|move_conv_retrain|130.25050|0.00069|
|move_ab2_conv|126.23626|-0.00047|
|move_lora|106.15370|-0.00277|
|move_lora_ab2|101.49925|-0.00320|

[Six source edge-density strata, first replica](step4b_ref30_visual_check.jpg)
