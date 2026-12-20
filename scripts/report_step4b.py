"""Build the Step 4B report from verified local artifacts."""
import csv
import json
import math
from hashlib import sha256
from pathlib import Path

from PIL import Image

OUT = Path("results/refined")


def read(name):
    return json.loads((OUT / f"step4b_{name}.json").read_bytes())


def table(name):
    with (OUT / f"step4b_{name}.csv").open() as file:
        return list(csv.DictReader(file))


def main():
    val = table("val_summary")
    selection = read("selection")
    dist = read("ref30_dist")
    runs = table("ref30_summary")
    rows = table("ref30_rows")
    paired = table("ref30_paired")
    h = sha256()
    for name in ("adapter_config.json", "adapter_model.safetensors"):
        h.update((OUT / "adapters/move_lora" / name).read_bytes())
    assert h.hexdigest() == selection["digest"] == dist["digest"]
    assert [r["arm"] for r in val if r["selected"] == "True"] == [selection["checkpoint"]]
    assert len(val) == 7 and all(int(r["n"]) == 24 for r in val)
    arms = {r["arm"] for r in runs}
    ab2 = "move_lora_ab2" in arms
    assert len(arms) == 9 + int(ab2)
    assert ab2 == ("move_lora_ab2" in dist["arms"])
    assert ab2 or not selection["include_ab2"]
    if ab2:
        assert dist["arms"]["move_lora_ab2"] == dict(grid="move", policy="hold", solver="ab2", ab2_alpha=.25)
        with Image.open(OUT / "step5_lora_ab2_visual.jpg") as image:
            assert image.size == (2304, 2352)
            image.verify()
    assert len(rows) == 100 * len(arms)
    assert len(paired) == len(arms)*(len(arms)-1)*12
    ids = {r["id"] for r in rows}
    assert len(ids) == 50 and ids.isdisjoint(selection["validation_ids"])
    assert all(len({r["seed"] for r in rows if r["id"] == i and r["arm"] == a}) == 2
               for i in ids for a in arms)
    with Image.open(OUT / "step4b_ref30_visual_check.jpg") as image:
        assert image.size == (2688, 2352)
        image.verify()
    telemetry = read("train_telemetry")
    history = telemetry["history"]
    assert len(history) == 576
    for i in range(0, 576, 4):
        assert sorted(r["k"] for r in history[i:i+4]) == list(range(4))
        assert math.isfinite(history[i+3]["grad_norm"])
    lines = ["# Step 4B · Trajectory-aligned LoRA", "",
             f"Validation selected **{selection['checkpoint']}** for merged FP16 move/hold Euler (6+2).",
             "The 50-photo panel was used only after selection.", "",
             "## Training", "",
             "192 photos, three passes, rank 16, 576 microsteps, 144 updates. Each update covered "
             "all four prefix indices. Learning rate warmed up for 12 updates to 6e-5 then decayed to 6e-6.",
             f"Peak allocation was {telemetry['peak_gib']:.2f} GiB. Microsteps averaged "
             f"{telemetry['seconds_per_step']:.2f} seconds.", "",
             "The eight-step check averaged 10.84 s with 16.43 GiB peak allocation and gradient norms "
             "0.0911 and 0.0891. Sobel contributed 2.75%, so its weight increased from 1.1 to 1.5.", "",
             "|Loss|Weight|Share of training loss|", "|---|---:|---:|"]
    for k, w in telemetry["weights"].items():
        share = sum(r["parts"][k] for r in history)/sum(r["loss"] for r in history)
        lines.append(f"|{k}|{w}|{share:.2%}|")
    lines.extend(["", "## Disjoint validation", "",
                  "24 photos with cached full30 references. Eligible checkpoints matched or beat move "
                  "on net_512, F1, and both FID and KID against source and full30. Ranking adds the mean "
                  "and minimum signed gain over move, scaling LPIPS by 0.05, PickScore by 0.5, "
                  "SigLIP by 0.01 and net_512 by 0.02. Damped baseline uses alpha 0.5. "
                  "The winner also ran with AB2 alpha 0.25. Screening required a Pareto improvement "
                  "over Euler and the same guards for the optional AB2 arm.", ""])

    def show(data, names):
        lines.extend(["|arm|"+"|".join(names)+"|", "|---|"+"---:|"*len(names)])
        for r in data:
            fields = [str(r[k]) if k == "guarded" else f"{float(r[k]):.5f}" for k in names]
            lines.append("|"+r["arm"]+"|"+"|".join(fields)+"|")
        lines.append("")

    names = ["net_512", "f1", "siglip", "pick_score", "clip_score", "dino_ref", "lpips_ref", "hf_share"]
    show(val, names + ["fid_source", "fid_full30", "balanced_gain", "guarded"])
    lines.extend(["## Ref30 screening", "", "50 photos × 2 paired seeds. Lower LPIPS is better.", ""])
    show(runs, names)
    if ab2:
        lines.extend(["### Step 5A · LoRA AB2 minus LoRA Euler", "",
                      "This additional screen uses alpha 0.25 and leaves the validation selection unchanged. "
                      "The table uses paired photo bootstrap intervals. Lower LPIPS is better.", "",
                      "|Metric|Delta|95% interval|", "|---|---:|---|"])
        for r in paired:
            if r["arm_a"] == "move_lora_ab2" and r["arm_b"] == "move_lora":
                lines.append(f"|{r['metric']}|{float(r['delta']):+.5f}|"
                             f"{float(r['low']):+.5f} to {float(r['high']):+.5f}|")
        lines.extend(["", "[Six paired comparisons](step5_lora_ab2_visual.jpg)", ""])
    lines.extend(["### Euler LoRA minus baseline", "", "95% percentile intervals from 20,000 photo "
                  "bootstrap draws after averaging seeds. Negative LPIPS deltas favor LoRA.", "",
                  "|Baseline|Metric|Delta|95% interval|Wins / ties / losses|", "|---|---|---:|---|---|"])
    for r in paired:
        if (r["arm_a"] == "move_lora" and r["arm_b"] in ("move", "move_ab2_conv", "full30")
                and r["metric"] in ("net_512", "siglip", "pick_score", "lpips_ref")):
            lines.append(f"|{r['arm_b']}|{r['metric']}|{float(r['delta']):+.5f}|"
                         f"{float(r['low']):+.5f} to {float(r['high']):+.5f}|"
                         f"{r['wins']} / {r['ties']} / {r['losses']}|")
    lines.extend(["", "## Distribution", "", "Lower is better. KID is unscaled and unbiased. "
                  "Small samples make these estimates noisy.", ""])
    for mode in ("all_vs_source", "seed0_vs_source", "ref_vs_full30"):
        lines.extend([f"### {mode}", ""])
        show([dict(arm=a, **d) for a, d in dist[mode].items()], ["fid", "kid"])
    lines.append("[Six source edge-density strata, first replica](step4b_ref30_visual_check.jpg)")
    (OUT / "step4b_report.md").write_text("\n".join(lines)+"\n")


if __name__ == "__main__":
    main()
