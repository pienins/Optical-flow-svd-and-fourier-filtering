"""Generate clean or noisy translating Gaussian blobs without modifying shipped data."""
from pathlib import Path
import argparse
import json
import os

import numpy as np
import tifffile as tif

HERE = Path(__file__).resolve().parent


def load_config(path):
    path = Path(path).resolve()
    cfg = json.loads(path.read_text(encoding="utf-8-sig"))
    cfg["paths"] = {key: (path.parent / value).resolve()
                    for key, value in cfg["paths"].items()}
    return cfg


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def generate_clean(cfg, root):
    g = cfg["generate"]
    w, h, n = g["width"], g["height"], g["n_frames"]
    if min(w, h, n) < 2:
        raise ValueError("width, height and n_frames must be at least 2")
    x, y = np.meshgrid(np.arange(w), np.arange(h))
    cx, cy = g["initial_center"]
    border = g["ground_truth_border_px"]
    threshold = g["plume_envelope_threshold"]
    for name, c in g["cases"].items():
        sx, sy, u, v = map(float, (c["sigma_x"], c["sigma_y"], c["u"], c["v"]))
        if min(sx, sy) <= 0:
            raise ValueError("Gaussian widths must be positive")
        textured = c["textured"]
        p = root / "clean" / name
        frames, gt = p / "frames", p / "ground_truth"
        frames.mkdir(parents=True, exist_ok=False)
        gt.mkdir()
        for i in range(n):
            dx, dy = x - (cx + u*i), y - (cy + v*i)
            envelope = np.exp(-.5*((dx/sx)**2+(dy/sy)**2))
            modulation = (1 + g["texture_amplitude"] * np.cos(
                2*np.pi*dy/g["texture_period_px"])) if textured else 1.
            im = (g["background_intensity"] + g["plume_amplitude"] *
                  envelope * modulation).astype("f4")
            tif.imwrite(frames / f"frame_{i:05d}.tif", im)
            if i < n-1:
                valid = ((x >= border) & (x < w-border) & (y >= border) & (y < h-border) &
                         (x+u >= border) & (x+u < w-border) &
                         (y+v >= border) & (y+v < h-border))
                np.savez_compressed(gt / f"truth_{i:05d}.npz",
                    u=np.full(x.shape, u, dtype="f4"), v=np.full(x.shape, v, dtype="f4"),
                    valid=valid, plume_mask=valid & (envelope >= threshold))
        write_json(p / "parameters.json", dict(
            width=w, height=h, frames=n, sigma_x=sx, sigma_y=sy, u=u, v=v,
            axial_texture=textured, truth="analytic translation, image axes x right y down",
            plume_mask=f"Gaussian envelope >= {threshold}",
            intensity="fixed background and amplitude; no noise or diffusion",
            initial_center=[cx, cy], background_intensity=g["background_intensity"],
            plume_amplitude=g["plume_amplitude"], ground_truth_border_px=border,
            texture_amplitude=g["texture_amplitude"], texture_period_px=g["texture_period_px"]))
        print("GENERATED", p, flush=True)


def perlin(rng, h, w, cell):
    y,x = np.meshgrid(np.arange(h)/cell, np.arange(w)/cell, indexing="ij")
    ix=x.astype(int); iy=y.astype(int); fx=x-ix; fy=y-iy
    theta=rng.uniform(0,2*np.pi,(int(iy.max())+2,int(ix.max())+2))
    gx=np.cos(theta); gy=np.sin(theta)
    def dot(dx,dy):
        return gx[iy+dy,ix+dx]*(fx-dx)+gy[iy+dy,ix+dx]*(fy-dy)
    def fade(a):
        return a*a*a*(a*(a*6-15)+10)
    sx=fade(fx); sy=fade(fy)
    return (1-sy)*((1-sx)*dot(0,0)+sx*dot(1,0))+sy*((1-sx)*dot(0,1)+sx*dot(1,1))


def perturb(im, noise, level, rng, cfg):
    amount = None
    if noise == "gaussian":
        raw=im+rng.normal(0,level,im.shape)
    elif noise == "laplace":
        raw=im+rng.laplace(0,level/np.sqrt(2),im.shape)
    elif noise == "salt_pepper":
        amount=min(1.,level**2/float(np.mean((im**2+(1-im)**2)/2)))
        where=rng.random(im.shape)<amount
        salt=rng.random(im.shape)<.5
        raw=np.where(where,salt.astype(float),im)
    elif noise == "perlin":
        a,b=cfg["perlin_cell_sizes_px"]
        z=perlin(rng,*im.shape,a)+cfg["perlin_secondary_weight"]*perlin(rng,*im.shape,b)
        z=(z-z.mean())/max(z.std(),1e-12)
        raw=im+level*z
    else:
        raise ValueError(noise)
    lo, hi=cfg["clip_range"]
    return np.clip(raw,lo,hi).astype("f4"),float(np.mean((raw<lo)|(raw>hi))),amount


def generate_noise(cfg, root, clean_root):
    noise_cfg=cfg["noise"]
    levels=noise_cfg["target_rms"]
    if any(not 0 < level <= 1 for level in levels):
        raise ValueError("Noise RMS must be positive and at most 1")
    if len({round(level*1000) for level in levels}) != len(levels):
        raise ValueError("RMS values collide in directory names")
    if set(noise_cfg["case_seed_order"]) != set(cfg["generate"]["cases"]):
        raise ValueError("case_seed_order must name the configured cases")
    for ci,case in enumerate(noise_cfg["case_seed_order"]):
        clean=clean_root / case
        src=sorted((clean/"frames").glob("frame_*.tif"))
        # Noise-only mode uses the actual reference dataset, not geometry settings.
        if len(src)<2 or len(list((clean/"ground_truth").glob("truth_*.npz")))!=len(src)-1:
            raise ValueError(f"Incomplete clean dataset: {clean}")
        for ni,noise in enumerate(noise_cfg["types"]):
            for level in levels:
                level_name=f"rms{int(round(level*1000)):03d}"
                name=f"{case}__{noise}__{level_name}"
                dst=root/"noise_sweep"/case/noise/level_name
                frames=dst/"frames"
                frames.mkdir(parents=True,exist_ok=False)
                # Reuse the initial RNG state across levels, matching the original sweep.
                rng=np.random.default_rng(np.random.SeedSequence([noise_cfg["seed"],ci,ni]))
                acc=[]; clip=[]; imp=[]; sig=[]; diffs=[]
                for i,f in enumerate(src):
                    im=tif.imread(f).astype(float)
                    a,c,p=perturb(im,noise,level,rng,noise_cfg)
                    tif.imwrite(frames/f"frame_{i:05d}.tif",a)
                    acc.append(float(np.mean((a-im)**2))); clip.append(c)
                    sig.append(float(np.mean((im-im.mean())**2)))
                    if p is not None: imp.append(p)
                    diffs.append(a-im)
                rms=float(np.sqrt(np.mean(acc)))
                write_json(dst/"noise_parameters.json",dict(
                    dataset=name,case=case,noise=noise,target_rms=level,actual_rms=rms,
                    snr_db=float(10*np.log10(np.mean(sig)/np.mean(acc))),
                    clipped_fraction=float(np.mean(clip)),
                    expected_impulse_fraction=float(np.mean(imp)) if imp else None,
                    actual_changed_fraction=float(np.mean(np.abs(diffs)>1e-7)),
                    seed=noise_cfg["seed"],case_seed_index=ci,noise_seed_index=ni,
                    independent_noise_per_frame=True,
                    perlin_cell_sizes_px=noise_cfg["perlin_cell_sizes_px"] if noise=="perlin" else None,
                    truth_source=Path(os.path.relpath(clean/"ground_truth",dst)).as_posix(),
                    frames=len(src),intensity_range=noise_cfg["clip_range"]))
                print("GENERATED",dst,flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config",type=Path,default=HERE/"config.json")
    parser.add_argument("--mode",choices=("clean","noise","all"),default="all")
    parser.add_argument("--output",type=Path,help="New generated dataset root")
    parser.add_argument("--clean-root",type=Path,help="Clean dataset directory for noise-only mode")
    a=parser.parse_args()
    cfg=load_config(a.config)
    root=(a.output or cfg["paths"]["generated_root"]).resolve()
    shipped=cfg["paths"]["datasets"]
    if root==shipped or shipped in root.parents:
        parser.error("Refusing to generate into shipped reference datasets")
    if a.mode in ("clean","all") and (root/"clean").exists():
        raise FileExistsError(root/"clean")
    if a.mode in ("noise","all") and (root/"noise_sweep").exists():
        raise FileExistsError(root/"noise_sweep")
    if a.mode in ("clean","all"):
        generate_clean(cfg,root)
    if a.mode in ("noise","all"):
        clean_root=(root/"clean" if a.mode=="all" else
                    a.clean_root or (shipped/"clean"))
        generate_noise(cfg,root,clean_root)


if __name__=="__main__":
    main()
