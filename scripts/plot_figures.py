"""Run --photos in the inference checkout, --plots in the analysis checkout."""
import argparse
import csv
import json
from hashlib import sha256
from pathlib import Path

R = Path("results/refined")
OUT = R / "figures"


def read(name):
    return json.loads((R / (name + ".json")).read_bytes())


def rows(name):
    with (R / (name + ".csv")).open() as file:
        return list(csv.DictReader(file))


def table(name):
    return {r["arm"]: r for r in rows(name)}


def photos():
    import cv2
    import numpy as np
    from PIL import Image, ImageDraw, ImageFont, ImageOps

    cases = {c["id"]: c for c in json.loads(Path("data/phase4/cases.json").read_bytes())}
    panel = read("step4b_ref30_dist")["visual_rows"]
    roots = dict.fromkeys(("split", "move", "full30"), Path("ref_runs/phase4"))
    roots["move_ab2_conv"] = Path("runs/step4/heads") / read("heads/move_ab2_conv")["weights_sha256"]
    for arm in ("move_lora", "move_lora_ab2"):
        roots[arm] = Path("runs/step4/ref30") / read("step4b_selection")["digest"]
    latency = table("latency_summary")
    dist = read("final_phase4_dist")["all_vs_source"]
    labels = ["Living room", "Canopy bed", "Marina", "Shorebird", "Kitchen", "Street sign"]
    for portrait in (False, True):
        arms = ["Input + Canny", *([] if portrait else ["split"]), "move", "move_ab2_conv",
                *(["move_lora"] if portrait else []), "move_lora_ab2", "full30"]
        size = 512 if portrait else 448
        indices = [4] if portrait else [0, 1, 2, 3, 5]
        stride = size + 6
        canvas = Image.new("RGB", (6*stride+6, 108+stride*(2 if portrait else 5)), "#112335")
        draw = ImageDraw.Draw(canvas)

        def label(x, y, text, px, color="white"):
            draw.text((x, y), text, font=ImageFont.load_default(size=px), fill=color, anchor="mm")

        for j, arm in enumerate(arms):
            x = 6+j*stride+size//2
            label(x, 32, arm + ("  (Ours)" if arm == "move_lora_ab2" else ""), 31,
                  "#64e6cb" if arm == "move_lora_ab2" else "white")
            desc = "COCO  /  Canny overlay"
            if j:
                calls = "30+30" if arm == "full30" else "6+2"
                desc = f"{calls}   /   {float(latency[arm]['median_ms'])/1000:.2f} s"
                if arm in dist:
                    desc += f"   /   FID {dist[arm]['fid']:.1f}"
            label(x, 76, desc, 23, "#c6d6e6")
        for i, idx in enumerate(indices):
            name, seed = panel[idx]
            case = cases[name]
            assert sha256(Path(case["image"]).read_bytes()).hexdigest() == case["sha256"]
            rgb = np.array(ImageOps.fit(Image.open(case["image"]).convert("RGB"), (1024,)*2,
                                        Image.Resampling.LANCZOS))
            rgb[cv2.Canny(cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY), 100, 200)>0] = [0,255,240]
            for j, arm in enumerate(arms):
                im = Image.open(roots[arm]/name/str(seed)/(arm+".png")) if j else Image.fromarray(rgb)
                assert im.size == (1024,1024) and (not j or im.format == "PNG")
                x, y = 6+j*stride, 108+i*stride
                canvas.paste(im.resize((size,size), Image.Resampling.LANCZOS), (x,y))
                if portrait:
                    canvas.paste(im.crop((270,0,782,512)), (x,y+stride))
                if not j:
                    for dy, title in [(0, labels[idx])] + ([(stride, "2x detail")] if portrait else []):
                        bottom = y+dy+size
                        draw.rectangle((x,bottom-42,x+176,bottom-1),fill="#112335")
                        label(x+88,bottom-22,title,23)
        canvas.save(OUT/("fig5_limitations_portrait.jpg" if portrait else "fig1_hero_comparison.jpg"),
                    quality=97, subsampling=0)


def plots():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    from flow_control.schedules import sigma_grid, refresh_indices

    ink, teal, blue, gold = "#142e45", "#007666", "#3365a5", "#ad4d18"
    plt.rcParams.update({"font.size": 10, "text.color": ink, "axes.labelcolor": ink,
                         "axes.spines.top": False, "axes.spines.right": False,
                         "axes.edgecolor": "#b1c4cf", "axes.titleweight": "bold",
                         "axes.titlecolor": ink, "axes.titlepad": 14})

    def save(fig, name):
        fig.savefig(OUT / (name+".png"), dpi=300, bbox_inches="tight", pad_inches=.25)
        plt.close(fig)

    main = table("final_phase4_summary")
    ref = table("final_phase4_ref_summary")
    timing = table("latency_summary")
    dist = read("final_phase4_dist")["all_vs_source"]
    delta = next(r for r in rows("final_phase4_paired") if
                 (r["arm_a"], r["arm_b"], r["metric"]) == ("move_lora_ab2","move_lora","pick_score"))
    names = list(timing)
    names.insert(3, "move_conv")
    fig = plt.figure(figsize=(16, 6.3))
    fig.text(.03,.95,"A    Latency and preference  /  50 paired photos",weight="bold",size=14)
    fig.text(.48,.95,"B    Quality by method  /  200 photos × 2 seeds",weight="bold",size=14)
    left = fig.add_axes([.065,.21,.285,.63])
    right = fig.add_axes([.365,.21,.065,.63],sharey=left)
    left.spines["right"].set_visible(False)
    right.spines["left"].set_visible(False)
    right.tick_params(left=False,labelleft=False)
    left.set(xlim=(2.4,4),ylim=(19.25,21.1),ylabel="PickScore ↑")
    right.set(xlim=(17.9,18.3),xticks=[18.12])
    for ax, side in [(left,1),(right,0)]:
        ax.grid(axis="y",alpha=.25)
        ax.plot([side],[0],transform=ax.transAxes, marker=[(-.5,-1),(.5,1)],ms=12,
                color=ink,clip_on=False)
    for i,a in enumerate(names,1):
        if a not in timing:
            continue
        ax = right if a=="full30" else left
        x,y = float(timing[a]["median_ms"])/1000,float(ref[a]["pick_score"])
        color = gold if ax is right else teal if "lora" in a else blue
        ax.scatter(x,y,c=color,s=55,zorder=3)
        label, yy = {3:("3, 5–7",20.05),8:("8",20.49),9:("9",20.78)}.get(i,(str(i),y+.09))
        if i not in (5,6,7):
            ax.annotate(label,(x,y),(x+(.13 if i in (3,8,9) else 0),yy),ha="center",weight="bold",
                        arrowprops=dict(arrowstyle="-",color=color) if i in (3,8,9) else None)
    speed = float(timing["move_lora_ab2"]["speedup_vs_full30"])
    left.text(3.05,20.71,f"{speed:.2f}× faster\nthan full30",color=teal,weight="bold",size=13)
    for i,arm in enumerate(["split","move","move_ab2_conv","move_lora_ab2","full30"]):
        left.text(3.02,20.40-.093*i,f"{names.index(arm)+1:>2}   net_512   {float(ref[arm]['net_512']):.4f}",
                  fontsize=9, family="monospace", color=teal if "lora" in arm else ink)
    fig.text(.25,.115,"L40 median seconds  /  broken time axis",ha="center")
    fig.text(.03,.025,"Numbers match B.   10 = full30   •   4 has no cool-run timing.",size=10)
    ax = fig.add_axes([.625,.18,.35,.67])
    fields = ["fid","siglip","pick_score","net_512","hf_share"]
    values = np.array([[float((dist if k=="fid" else main)[a][k]) for k in fields] for a in names[:-1]])
    score = values * [-1,1,1,1,-1]
    ax.imshow((score-score.min(0))/np.ptp(score,axis=0),aspect="auto",cmap="BuGn",vmin=-.08,vmax=1.75)
    ax.set_xticks(range(5),["FID ↓","SigLIP ↑","PickScore ↑","net_512 ↑","hf_share ↓"])
    ax.xaxis.tick_top()
    ax.set_yticks(range(9),[f"{i}   {a}" for i,a in enumerate(names[:-1],1)])
    for (i,j),v in np.ndenumerate(values):
        ax.text(j,i,f"{v:.{2 if j==0 else 4}f}",ha="center",va="center",
                weight="bold" if score[i,j]==score[:,j].max() else "normal")
    ax.tick_params(length=0,pad=8)
    fig.text(.48,.09,"Darker = better within column. FID uses COCO sources. Bold marks the column leader.")
    fig.text(.48,.025,"AB2 − Euler with LoRA   /   PickScore Δ {:+.4f}   [95% CI {:+.4f}, {:+.4f}]".format(
        *(float(delta[k]) for k in ["delta","low","high"])),color=teal,weight="bold")
    save(fig,"fig2_pareto_tradeoff")

    mech = read("step3_mechanism")
    assert len({r["id"] for r in rows("step3_vae_ablation")}) == 50
    fig, axes = plt.subplots(2,3,figsize=(16,7),gridspec_kw={"height_ratios":[2,1]})
    fig.subplots_adjust(wspace=.35,hspace=.46)
    a,b,c = axes[0]
    a.set_title("A    FlowMatch grids")
    b.set_title("B    Same-state control probes")
    c.set_title("C    Preference vs alignment  /  ref30")
    grids = ["default","split","move","uniform"]
    widths = []
    for g,color,style in zip(grids,[ink,gold,teal,blue],["-","--","-.",":"]):
        s = sigma_grid(grid=g)
        indices = list(refresh_indices(s))
        a.plot(s,style,color=color,label=f"{g}  {tuple(indices)}",lw=2)
        a.scatter(indices,np.array(s)[indices],c=color,s=50)
        widths.append([f"{v:.3f}" for v in -np.diff(s)])
    a.set(xlabel="Evaluation index  /  dots = hold refresh",ylabel="σ",xticks=range(7))
    a.legend(frameon=False,fontsize=9,loc="lower left")
    trace = mech["dev"]["step_means"]["full_move"]
    for key,color,style in [("held_l2",gold,"s--"),("fresh_l2",blue,"o-")]:
        vals = [r[key] for r in trace]
        b.plot(range(1,7),vals,style,color=color,label=f"{key[:-3]}   {vals[-1]:,.1f}")
    b.legend(frameon=False)
    b.set(xlabel="Step on full_move trajectory",ylabel="Residual L2",xticks=range(1,7))
    for arm,r in table("step4b_ref30_summary").items():
        x,y = float(r["net_512"]),float(r["pick_score"])
        color = teal if "lora" in arm else gold if arm=="full30" else blue
        c.scatter(x,y,c=color,s=44)
        if arm in ("move_lora","move_lora_ab2","full30","split","full"):
            c.annotate(arm,(x,y),xytext=(-4,7),textcoords="offset points",
                       ha="right" if x>.18 else "left",fontsize=9)
    c.text(.149,19.79,"Frozen DiT",color=blue)
    c.set(xlabel="net_512 ↑",ylabel="PickScore ↑",ylim=(19.25,21.15))
    for ax in axes[0]:
        ax.grid(alpha=.16)
    d,e,f = axes[1]
    for ax in (d,e):
        ax.axis("off")
    d.set_title("Interval widths  /  hᵢ = σᵢ − σᵢ₊₁",size=11)
    e.set_title("2 × 2 crossed variance  /  head − split",size=11)
    shares = [[f"{100*item['share'][key]:.2f}%" for key in ("noise","control","interaction")]
              for item in mech["vae"]["components"].values()]
    for ax,data,cols,labels in [(d,widths,list("012345"),grids),
                                (e,shares,["Noise","CN VAE","Interaction"],["net_512","SigLIP"])]:
        t = ax.table(cellText=data,colLabels=cols,rowLabels=labels,cellLoc="center",
                     bbox=[.13,.1,.91,.84])
        t.auto_set_font_size(False)
        t.set_fontsize(9)
        for (i,j),cell in t.get_celld().items():
            cell.set_edgecolor("white")
            cell.set_facecolor("#cce8e6" if i==0 else "#eff4f8")
    mse = read("heads/move_spatial_t")["val_mse_fraction"]
    f.barh(list(mse),list(mse.values()),color=[blue,blue,teal],height=.63)
    f.invert_yaxis()
    f.set(xlim=(0,1),ylabel="Index")
    f.set_title("move_spatial_t  /  validation MSE fraction",size=11)
    for i,v in enumerate(mse.values()):
        f.text(v+.02,i,f"{v:.3f}",va="center")
    save(fig,"fig3_mechanism_diagnostics")

    fig,ax = plt.subplots(figsize=(15,4.6))
    ax.axis("off")
    stages = [
        ("01   Schedule & control",blue,["Move one node to high noise","σ₀     σ₁     σ₂     σ₃     σ₄     σ₅",
         "CN₀   →   reuse through index 3","CN₄   →   reuse at index 5","6 DiT   +   2 ControlNet"]),
        ("02   Trajectory distillation",teal,["On-policy prefix   /   k ∈ {0, 1, 2, 3}","Velocity Charbonnier",
         "Tail BPTT     z₄   →   z₅   →   z₆","512 px VAE crop   /   LPIPS + Sobel","Train DiT LoRA   •   freeze CN"]),
        ("03   Merged inference",gold,["Merge LoRA into FP16 DiT","Euler start   /   damped AB2",
         "α = 0.25   •   reuse prior velocity","No extra network calls",
         f"L40   {float(timing['move_lora_ab2']['median_ms'])/1000:.2f} s    /    {speed:.2f}×"])]
    for i,(title,color,lines) in enumerate(stages):
        x = i*.348
        ax.add_patch(plt.Rectangle((x,.05),.304,.9,color="#eff4f8"))
        ax.add_patch(plt.Rectangle((x,.76),.304,.19,color=color))
        ax.text(x+.152,.855,title,color="white",weight="bold",ha="center",va="center",size=13)
        for j,line in enumerate(lines):
            ax.text(x+.152,.665-j*.13,line,ha="center",va="center",size=11,
                    color=color if j==4 else ink,weight="bold" if j==4 else "normal")
        if i:
            ax.annotate("",(x-.004,.5),(x-.04,.5),arrowprops=dict(arrowstyle="-|>",lw=2,color=ink))
    save(fig,"fig4_method_architecture")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--photos", action="store_true")
    parser.add_argument("--plots", action="store_true")
    args = parser.parse_args()
    OUT.mkdir(exist_ok=True, parents=True)
    if args.photos:
        photos()
    if args.plots or not args.photos:
        plots()
