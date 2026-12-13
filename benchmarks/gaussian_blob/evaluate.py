"""Evaluate a Gaussian-blob optical-flow run against its clean ground truth."""
from pathlib import Path
import argparse
import json
import hashlib
import os
import sys

# Direct invocation from a conda Python executable on Windows needs its DLLs.
_dll_handles = []
if os.name == "nt":
    pyroot = Path(sys.executable).parent
    paths = [pyroot, pyroot/"Library"/"bin", pyroot/"Scripts"]
    os.environ["PATH"] = os.pathsep.join(map(str, paths)) + os.pathsep + os.environ.get("PATH", "")
    _dll_handles = [os.add_dll_directory(str(p)) for p in paths if p.is_dir()]

import numpy as np
import pandas as pd
import tifffile
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from common.metrics import endpoint_error, angular_error_deg, safe_mean, safe_median, safe_percentile


def load_config(path):
    path = Path(path).resolve()
    cfg = json.loads(path.read_text(encoding="utf-8-sig"))
    cfg["paths"] = {key: (path.parent / value).resolve()
                    for key, value in cfg["paths"].items()}
    return cfg


def read_json(p):
    return json.loads(p.read_text(encoding="utf-8-sig"))


def write_json(p, obj):
    def clean(x):
        if isinstance(x, dict):
            return {k: clean(v) for k,v in x.items()}
        if isinstance(x, list):
            return [clean(v) for v in x]
        if isinstance(x, np.generic):
            return clean(x.item())
        if isinstance(x,float) and not np.isfinite(x):
            return None
        return x
    p.write_text(json.dumps(clean(obj),indent=2,allow_nan=False)+"\n",encoding="utf-8")


def truth_directory(dataset):
    clean = dataset / "ground_truth"
    if clean.is_dir():
        return clean
    metadata = read_json(dataset / "noise_parameters.json")
    truth = (dataset / metadata["truth_source"]).resolve()
    if not truth.is_dir():
        raise FileNotFoundError(truth)
    return truth


def pair_files(folder, prefix):
    files = sorted(folder.glob(prefix+"_*.npz"))
    if not files:
        raise FileNotFoundError(f"No {prefix} NPZ files in {folder}")
    ids = [int(p.stem.rsplit("_",1)[1]) for p in files]
    if ids != list(range(len(files))):
        raise ValueError(f"Missing, duplicate or nonzero-start {prefix} pair indices")
    return files


def vector_table(dataset, run, min_speed):
    truth = truth_directory(dataset)
    truths = pair_files(truth, "truth")
    predictions = pair_files(run/"validation", "validation")
    frames = sorted((dataset/"frames").glob("frame_*.tif"))
    if len(predictions)!=len(truths) or len(frames)!=len(truths)+1:
        raise ValueError("Require one validation field for every consecutive reference frame pair")
    if [p.name for p in frames] != [f"frame_{i:05d}.tif" for i in range(len(frames))]:
        raise ValueError("Reference frame indices must be consecutive from zero")
    params = read_json(run/"parameters.json")
    recorded = params.get("paths", {}).get("input_images")
    if recorded:
        source = Path(recorded)
        if source.is_dir() and source.resolve() != (dataset/"frames").resolve():
            original = sorted(source.glob("frame_*.tif"))
            def digest(p):
                return hashlib.sha256(p.read_bytes()).digest()
            if len(original) != len(frames) or any(
                p.name != q.name or digest(p) != digest(q) for p,q in zip(original,frames)):
                raise ValueError("Recorded pipeline input images differ from the selected dataset")
        elif not source.is_dir():
            print("Note: original pipeline input path is unavailable; verify selected dataset identity.", file=sys.stderr)
    if params.get("visualization",{}).get("VelocityInversion") != 1:
        raise ValueError("VelocityInversion must be 1 (image coordinate convention)")
    rows=[]
    for i,(p,t) in enumerate(zip(predictions,truths)):
        with np.load(p) as a, np.load(t) as g:
            x,y = a["x"].ravel(),a["y"].ravel()
            if not np.isfinite(x).all() or not np.isfinite(y).all():
                raise ValueError("Nonfinite grid coordinates")
            xi,yi=x.astype(int),y.astype(int)
            if not np.array_equal(x,xi) or not np.array_equal(y,yi):
                raise ValueError("Only exact integer sampling coordinates are supported")
            h,w=g["u"].shape
            if (xi<0).any() or (yi<0).any() or (xi>=w).any() or (yi>=h).any():
                raise ValueError("Sampling point outside reference image")
            if len(set(zip(xi,yi)))!=len(xi):
                raise ValueError("Duplicate sampling points")
            u,v=g["u"][yi,xi].astype(float),g["v"][yi,xi].astype(float)
            valid=g["valid"][yi,xi].astype(bool)
            plume=g["plume_mask"][yi,xi].astype(bool)&valid
            U,V=a["u_output"].ravel().astype(float),a["v_output"].ravel().astype(float)
            ru,rv=a["u_raw"].ravel().astype(float),a["v_raw"].ravel().astype(float)
            pu,pv=a["u_processed"].ravel().astype(float),a["v_processed"].ravel().astype(float)
            finite=np.isfinite(U)&np.isfinite(V)
            retained=a["valid_mask"].ravel().astype(bool)
            s,es=np.hypot(u,v),np.hypot(U,V)
            epe=endpoint_error(U,V,u,v)
            angle=angular_error_deg(U,V,u,v)
            angle[~finite|(s<min_speed)|(es<min_speed)]=np.nan
            fraction=np.divide(u*U+v*V,s*s,out=np.full_like(s,np.nan),where=s>0)
            rel=np.divide(100*epe,s,out=np.full_like(s,np.nan),where=s>0)
            rows.append(pd.DataFrame(dict(pair=i,x=xi,y=yi,truth_valid=valid,plume=plume,
                finite=finite,retained=retained,consistency_pass=a["consistency_mask"].ravel(),
                u_true=u,v_true=v,u_est=U,v_est=V,u_raw=ru,v_raw=rv,
                u_processed=pu,v_processed=pv,speed_true=s,speed_est=es,
                epe=epe,epe_raw=endpoint_error(ru,rv,u,v),
                epe_processed=endpoint_error(pu,pv,u,v),relative_epe_pct=rel,
                parallel_ratio=fraction,angle_deg=angle,
                fb_error=a["consistency_error"].ravel(),confidence=a["confidence"].ravel())))
    return pd.concat(rows,ignore_index=True)


def metrics(d, min_speed):
    n=len(d); f=d[d.finite]; k=d[d.finite & d.retained]
    speed_ratio=np.divide(k.speed_est.to_numpy(),k.speed_true.to_numpy(),
                         out=np.full(len(k),np.nan),where=k.speed_true.to_numpy()>0)
    return dict(n_truth_valid=n,n_finite=len(f),n_retained=len(k),
        retention_pct=100*len(k)/n if n else np.nan,
        consistency_pass_pct=100*safe_mean(d.consistency_pass),
        raw_mean_epe=safe_mean(d.epe_raw),processed_mean_epe=safe_mean(d.epe_processed),
        all_finite_mean_epe=safe_mean(f.epe),all_finite_median_epe=safe_median(f.epe),
        all_finite_p95_epe=safe_percentile(f.epe,95),
        mean_epe=safe_mean(k.epe),median_epe=safe_median(k.epe),
        p95_epe=safe_percentile(k.epe,95),rmse_epe=np.sqrt(safe_mean(k.epe**2)),
        mean_relative_epe_pct=safe_mean(k.relative_epe_pct),
        mean_u_true=safe_mean(d.u_true),mean_v_true=safe_mean(d.v_true),
        mean_u=safe_mean(k.u_est),mean_v=safe_mean(k.v_est),
        mean_u_bias=safe_mean(k.u_est-k.u_true),mean_v_bias=safe_mean(k.v_est-k.v_true),
        mean_speed=safe_mean(k.speed_est),mean_speed_true=safe_mean(d.speed_true),
        mean_speed_ratio_pct=100*safe_mean(speed_ratio),
        mean_parallel_ratio_pct=100*safe_mean(k.parallel_ratio),
        mean_angle_deg=safe_mean(k.angle_deg),median_angle_deg=safe_median(k.angle_deg),
        p95_angle_deg=safe_percentile(k.angle_deg,95),angle_n=int(k.angle_deg.notna().sum()),
        angle_coverage_pct=100*safe_mean(k.angle_deg.notna()),
        near_zero_pct=100*safe_mean(k.speed_est<min_speed),
        median_fb_error=safe_median(d.fb_error),median_confidence=safe_median(d.confidence),
        zero_flow_baseline_epe=safe_mean(d.speed_true))


def regions(df):
    valid=df[df.truth_valid]
    return [("all_valid",valid),("plume",valid[valid.plume]),
            ("outside_plume",valid[~valid.plume])]


def plots(dataset, df, pairs, out):
    fig,ax=plt.subplots(2,2,figsize=(11,8),layout="constrained")
    fields=["mean_epe","mean_parallel_ratio_pct","retention_pct","mean_angle_deg"]
    titles=["Mean endpoint error (px/frame)","Recovered motion along truth (%)",
            "Retention (%)","Directional error (degrees)"]
    for region in pairs.region.unique():
        t=pairs[pairs.region==region]
        for a,k,title in zip(ax.ravel(),fields,titles):
            a.plot(t.pair,t[k],label=region)
            a.set(title=title,xlabel="Frame pair"); a.grid(alpha=.25)
    ax[0,0].legend()
    ax[0,1].axhline(100,color="black",ls="--",lw=1)
    fig.savefig(out/"metrics_over_time.png",dpi=160); plt.close(fig)
    i=int(df.pair.max()//2)
    im=tifffile.imread(dataset/"frames"/f"frame_{i:05d}.tif")
    q=df[(df.pair==i)&df.plume]; k=q[q.finite&q.retained]
    fig,ax=plt.subplots(1,3,figsize=(13,4.6),layout="constrained")
    for a,t,uc,vc,title in [(ax[0],q,"u_true","v_true","Ground truth"),
                            (ax[1],k,"u_est","v_est","Retained estimate")]:
        a.imshow(im,cmap="gray",vmin=0,vmax=1.1)
        a.quiver(t.x,t.y,t[uc],t[vc],color="cyan",angles="xy",scale_units="xy",scale=.18)
        a.set(title=title,xlim=(0,im.shape[1]-1),ylim=(im.shape[0]-1,0))
    ax[2].imshow(im,cmap="gray",vmin=0,vmax=1.1)
    upper=max(1.,safe_percentile(k.epe,95)) if len(k) else 1.
    sc=ax[2].scatter(k.x,k.y,c=k.epe,s=30,vmin=0,vmax=upper,cmap="magma")
    ax[2].set_title("Plume EPE"); fig.colorbar(sc,ax=ax[2],label="px/frame")
    fig.suptitle(f"Frame pair {i}; identical arrow scale")
    fig.savefig(out/"truth_comparison.png",dpi=160); plt.close(fig)


def evaluate(dataset, run, out, min_speed=.1, make_plots=True):
    dataset,run,out=map(lambda p:Path(p).resolve(),(dataset,run,out))
    if out.exists():
        raise FileExistsError(out)
    if not np.isfinite(min_speed) or min_speed<=0:
        raise ValueError("minimum angular speed must be positive")
    df=vector_table(dataset,run,min_speed)
    summaries=[dict(region=r,**metrics(d,min_speed)) for r,d in regions(df)]
    pairs=pd.DataFrame([dict(pair=int(i),region=r,**metrics(d,min_speed))
        for i,pair in df.groupby("pair") for r,d in regions(pair)])
    out.mkdir(parents=True,exist_ok=False)
    df.to_csv(out/"vector_errors.csv",index=False)
    pairs.to_csv(out/"per_frame_metrics.csv",index=False)
    pd.DataFrame(summaries).to_csv(out/"summary.csv",index=False)
    write_json(out/"summary.json",dict(dataset=str(dataset),pipeline_output=str(run),
        minimum_angular_speed=min_speed,pairs=int(df.pair.nunique()),regions=summaries,
        units="px/frame",bias_convention="estimate minus truth"))
    if make_plots:
        plots(dataset,df,pairs,out)
    return summaries


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config",type=Path,default=HERE/"config.json")
    parser.add_argument("--dataset",type=Path,required=True,
        help="Path relative to shipped datasets, e.g. clean/round_up; or absolute dataset path")
    parser.add_argument("--run-dir",type=Path,required=True)
    parser.add_argument("--output",type=Path)
    parser.add_argument("--no-plots",action="store_true")
    a=parser.parse_args()
    cfg=load_config(a.config)
    dataset=cfg["paths"]["datasets"]/a.dataset
    out=a.output or a.run_dir/"gaussian_blob_validation"
    summaries=evaluate(dataset,a.run_dir,out,cfg["evaluate"]["minimum_angular_speed"],not a.no_plots)
    plume=next(r for r in summaries if r["region"]=="plume")
    print("Plume mean EPE:",plume["mean_epe"],"retention (%):",plume["retention_pct"])
    print("Saved:",out.resolve())


if __name__=="__main__":
    main()
