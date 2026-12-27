import argparse, json
from pathlib import Path
import numpy as np, pandas as pd, torch
from .io import discover, read_pair
from .split import make_split, load_split
from .metrics import binary_metrics
from .model import TinyUNet

def norm(x):
    center = np.array([-15., -20.], dtype="float32")[:, None, None]
    clean = np.where(np.isfinite(x), x, center)
    return np.clip((clean - center) / 30., -2, 2)
def records_for(root, split, name):
    ids=set(split["chips"][name]); return [r for r in discover(root) if r["chip_id"] in ids]
def threshold(x): return x[1] < -17.0

def model_scores(model, x):
    with torch.no_grad():
        logits = model(torch.from_numpy(norm(x)[None].astype("float32")))
        if not torch.isfinite(logits).all():
            raise FloatingPointError("Non-finite model logits during inference")
        return torch.sigmoid(logits)[0,0].numpy()

def select_threshold(model, records):
    scores=[]; truths=[]; valids=[]
    for r in records:
        x,y,v,_=read_pair(r); scores.append(model_scores(model,x)); truths.append(y==1); valids.append(v)
    best=(.5,-1.)
    for t in np.arange(.1,.91,.05):
        vals=[binary_metrics(s>t,y,v)["f1"] for s,y,v in zip(scores,truths,valids)]
        mean=float(np.mean(vals))
        if mean>best[1]: best=(float(t),mean)
    return best

def evaluate(args):
    split=load_split(args.split); rows=[]; out=Path(args.out); out.mkdir(parents=True, exist_ok=True)
    model=None
    model_threshold=.5
    if args.run and (Path(args.run)/"model.pt").exists():
        model=TinyUNet(); model.load_state_dict(torch.load(Path(args.run)/"model.pt", map_location="cpu")); model.eval()
        model_threshold=json.loads((Path(args.run)/"config.json").read_text()).get("threshold", .5)
    for r in records_for(args.data_root, split, "test"):
        x,y,valid,profile=read_pair(r); pred=threshold(x)
        if model:
            pred=model_scores(model,x)>model_threshold
        m=binary_metrics(pred,y==1,valid); rows.append({"event":r["event"],"chip_id":r["chip_id"],"method":"model" if model else "vh_threshold",**m})
        if args.out:
            import rasterio
            p=out/"maps"; p.mkdir(exist_ok=True)
            layers=np.stack([((pred & ~(y==1)) & valid), ((~pred & (y==1)) & valid)]).astype("uint8")
            with rasterio.open(p/f"{r['chip_id']}_errors.tif","w",**{**profile,"count":2,"dtype":"uint8","nodata":0}) as dst: dst.write(layers)
            import matplotlib.pyplot as plt
            fig, axes=plt.subplots(1,3,figsize=(12,4)); axes[0].imshow(x[1],cmap="gray"); axes[0].set_title("VH dB"); axes[1].imshow(layers[0],cmap="Reds"); axes[1].set_title("False positives"); axes[2].imshow(layers[1],cmap="Blues"); axes[2].set_title("Missed floods")
            for ax in axes: ax.axis("off")
            fig.tight_layout(); fig.savefig(p/f"{r['chip_id']}_errors.png",dpi=120); plt.close(fig)
    df=pd.DataFrame(rows); df.to_csv(out/"per_event_metrics.csv", index=False)
    summary = {}
    for event, group in df.groupby("event"):
        summary[event] = {metric: {stat: float(value) if np.isfinite(value) else None for stat, value in group[metric].agg(["mean", "median", "std"]).items()} for metric in ["iou", "f1", "precision", "recall"]}
    (out/"metrics_summary.json").write_text(json.dumps(summary, indent=2, default=float))

def preprocess(args):
    split=load_split(args.split); out=Path(args.out); out.mkdir(parents=True,exist_ok=True)
    stats=[]
    for r in records_for(args.data_root, split, "train"):
        x,y,v,_=read_pair(r); stats.append(x[:,v].mean(axis=1))
    if stats: np.save(out/"train_band_means.npy", np.mean(stats,axis=0))

def train(args):
    split=load_split(args.split); out=Path(args.out); out.mkdir(parents=True,exist_ok=True)
    model=TinyUNet(); opt=torch.optim.Adam(model.parameters(),lr=1e-3)
    positives=negatives=0
    train_records=records_for(args.data_root,split,"train")
    for r in train_records:
        _,y,v,_=read_pair(r); positives += int(((y==1)&v).sum()); negatives += int(((y==0)&v).sum())
    if positives == 0 or negatives == 0:
        raise ValueError("Training split needs both valid flood and non-flood pixels")
    pos_weight=torch.tensor([negatives/positives],dtype=torch.float32)
    loss_fn=torch.nn.BCEWithLogitsLoss(pos_weight=pos_weight, reduction="none")
    model.train()
    for _ in range(args.epochs):
        for r in train_records:
            x,y,v,_=read_pair(r); xx=torch.from_numpy(norm(x)[None].astype("float32")); yy=torch.from_numpy((y==1)[None,None].astype("float32")); mask=torch.from_numpy(v[None,None])
            logits=model(xx)
            if not torch.isfinite(logits).all():
                raise FloatingPointError(f"Non-finite logits for {r['chip_id']}")
            loss=(loss_fn(logits,yy)*mask).sum()/mask.sum().clamp_min(1); opt.zero_grad(); loss.backward(); opt.step()
            if not torch.isfinite(loss):
                raise FloatingPointError(f"Non-finite loss for {r['chip_id']}")
            if not all(torch.isfinite(p).all() for p in model.parameters()):
                raise FloatingPointError(f"Non-finite model weights for {r['chip_id']}")
            loss.backward() if False else None
    torch.save(model.state_dict(),out/"model.pt")
    model.eval(); val_threshold,val_f1=select_threshold(model,records_for(args.data_root,split,"validation"))
    (out/"config.json").write_text(json.dumps({"epochs":args.epochs,"pos_weight":float(pos_weight.item()),"threshold":val_threshold,"validation_f1":val_f1},indent=2)+"\n")

def report(args):
    out=Path(args.out); df=pd.read_csv(out/"per_event_metrics.csv")
    lines=["# Flood mapping benchmark report","", "## Scope", "Offline Sen1Floods11 SAR benchmark with event/geography holdout. This is not a validated warning system.", "", "## Results"]
    for event,g in df.groupby("event"):
        lines.append(f"- **{event}**: IoU {g.iou.mean():.3f}, F1 {g.f1.mean():.3f}, precision {g.precision.mean():.3f}, recall {g.recall.mean():.3f} (n={len(g)})")
    lines += ["", "## Automated error analysis", "Permanent-water and urban reference masks were not downloaded with S1/LabelHand, so those categories are not identifiable from this run. Error maps are provided for manual inspection; nodata pixels are excluded.", "", "## Limitations", "The split uses country/event-name groups as a geographic holdout proxy. Labels may contain ambiguity, and the small model is intentionally minimal. Results are offline benchmark evidence only."]
    (out/"report.md").write_text("\n".join(lines)+"\n")

def main():
    p=argparse.ArgumentParser(); sub=p.add_subparsers(dest="cmd",required=True)
    s=sub.add_parser("make-split"); s.add_argument("--data-root",required=True); s.add_argument("--out",required=True); s.add_argument("--seed",type=int,default=11); s.set_defaults(func=lambda a: make_split(a.data_root,a.out,a.seed))
    s=sub.add_parser("evaluate"); s.add_argument("--data-root",required=True); s.add_argument("--split",required=True); s.add_argument("--out",required=True); s.add_argument("--run"); s.set_defaults(func=evaluate)
    s=sub.add_parser("preprocess"); s.add_argument("--data-root",required=True); s.add_argument("--split",required=True); s.add_argument("--out",required=True); s.set_defaults(func=preprocess)
    s=sub.add_parser("train"); s.add_argument("--data-root",required=True); s.add_argument("--split",required=True); s.add_argument("--out",required=True); s.add_argument("--epochs",type=int,default=3); s.set_defaults(func=train)
    s=sub.add_parser("report"); s.add_argument("--out",required=True); s.set_defaults(func=report)
    args=p.parse_args(); args.func(args)

if __name__ == "__main__":
    main()
