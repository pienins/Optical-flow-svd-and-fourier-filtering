# Benchmark generation and validation

## Ground-truth conventions

Optical flow is a finite **inter-frame displacement**, not necessarily the instantaneous Eulerian velocity at the first frame. In a synthetic test, ground truth should use the same temporal correspondence and sampling locations as the estimator. With image coordinates $x$ right and $y$ down, the measured displacement is $\mathbf d=(u,v)$ in `px/frame pair` (typically written `px/frame` for consecutive frames). To convert to `mm/s`, multiply by `pixel_size_mm / frame_interval_s`.

## Layout

Benchmarks are organized by flow scenario. Each scenario folder holds its source and configuration; generated images and evaluation results are written to the locations set in its `config.json` (relative paths are resolved against that file).

```text
benchmarks/
├── common/metrics.py               shared metric definitions (EPE, angular error, safe statistics)
├── homogeneous_constant_flow/      generate.py, evaluate.py, config.json
├── gaussian_blob/                   generate.py, evaluate.py, config.json, datasets/
└── evaluators/                     Rankine evaluator, not yet migrated (generator missing)
```

`motionless/`, `shear_flow/` and `rankine_vortex/` will be added when their scripts are available.

## Homogeneous constant flow (`benchmarks/homogeneous_constant_flow/`)

```bash
python benchmarks/homogeneous_constant_flow/generate.py        # writes frames + ground truth
python run.py --config /path/to/pipeline_config.json           # with diagnostics.SaveValidationData = true
python benchmarks/homogeneous_constant_flow/evaluate.py        # after setting paths.pipeline_output_dir
```

Both scripts read the same `config.json` (or `--config PATH`). Its default settings are 512×512 images, 100 frames, ~4000 visible tracer particles, Gaussian particle width 1.1 px, approximate peak 220, random seed 42 and `(u, v) = (1, 0)` px/frame. Do **not** mistake this for the historical `(8, −20)` run. Every particle center evolves as

$$x_i(t)=x_i(0)+t u_0,\qquad y_i(t)=y_i(0)+t v_0.$$

Subpixel positions are bilinearly splatted onto four pixels, Gaussian blurred, fixed-intensity scaled, clipped to 8-bit, and saved as TIFF. Particles are initially seeded beyond the image extent to support entries/exits. Output goes to `<generated_root>/synthetic_uniform_u<u>_v<v>/`, with decimal points written as `p` and minus signs as `m` (e.g. `synthetic_uniform_u8_vm20`, matching the historical archive name). That folder contains `frames/`, `true_vector_values.npz` (arrays `u_gt`, `v_gt`; scalars `true_u`, `true_v`, `true_speed`) and `parameters.json`. The generator refuses to write into a folder that already contains frames unless `generate.overwrite_existing = true`, so frames from an earlier, longer sequence cannot be silently mixed in.

The evaluator derives the ground-truth folder from the same flow parameters, so only `paths.pipeline_output_dir` must be set to the run directory produced by `run.py`. It writes `uniform_validation_per_frame.csv`, `uniform_validation_summary.txt` and four plots to `<pipeline_output_dir>/synthetic_validation_results/`. It refuses runs recorded with `VelocityInversion ≠ 1`, because their `u_output`/`v_output` are no longer in image coordinates.

These scripts were migrated from the originals (still preserved in `Generation_testing_unfirom_flow/`). With identical settings, the migrated generator produced byte-identical frames, ground truth and `parameters.json`, and the migrated evaluator produced identical CSV, summary and plots on the same pipeline run (checked 24 Nov 2026). `tests/test_benchmarks.py` runs generate → pipeline → evaluate on a small sequence.


## Translating Gaussian blob benchmark (`benchmarks/gaussian_blob/`)

This benchmark ships 52 deterministic image sequences (4 clean, 48 noisy), 24 float32 TIFF frames each at 98 x 82 pixels. The prescribed field is a uniform finite translation, not a velocity field confined to the bright plume. The plume mask selects informative points for separate evaluation. Preview videos are intentionally not included.

The clean image is $I(x,y,t)=0.15+0.65G(x,y,t)M(y,t)$, where
$G=\exp[-((x-37-ut)^2/\sigma_x^2+(y-52-vt)^2/\sigma_y^2)/2]$.
For textured_up, $M=1+0.35\cos(2\pi(y-52-vt)/10)$; otherwise $M=1$.
Coordinates are image axes (+u right, +v down).

| Case | sigma_x (px) | sigma_y (px) | u (px/frame) | v (px/frame) |
|---|---:|---:|---:|---:|
| round_up | 7 | 7 | 0 | -1 |
| elongated_up | 5 | 15 | 0 | -1 |
| elongated_right | 5 | 15 | 1 | 0 |
| textured_up | 5 | 15 | 0 | -1 |

The ground-truth arrays u, v, valid and plume_mask are defined at the source frame of each pair. The valid mask requires source and destination points to be at least four pixels from the image boundary (upper bound exclusive); the plume additionally requires $G\ge0.1$. The clean textured signal can reach 1.0275; the original clean images are deliberately not clipped.

Noise types: Gaussian (standard deviation equal to target RMS), Laplace (scale RMS/sqrt(2)), salt-and-pepper (equal probabilities of salt and pepper; impulse rate chosen from expected squared difference), and two-scale Perlin noise (cell sizes 12 and 6 pixels, secondary weight 0.5, combined field standardized). Target RMS levels are 0.01, 0.03 and 0.06 relative to intensity range 0–1. All noisy images are clipped to [0,1], so actual RMS includes clipping. Noise parameters record actual RMS, SNR, clipping fraction, seed and indices. The RNG uses SeedSequence([20261202, case_index, noise_index]), resetting for each strength so the strengths share the underlying draws, but successive frames use separate draws. Order is explicit in the benchmark config.

The dataset directory has clean/<case>/frames/ and noise_sweep/<case>/<noise>/<rms>/frames/. Ground truth is stored once per clean case; each noisy dataset has a portable relative truth_source in its noise_parameters.json. In particular rms010 denotes target RMS 0.01. No duplicated ground truth is necessary.

Use shipped images directly, or regenerate without modifying them:

```bash
python benchmarks/gaussian_blob/generate.py --mode all
```

The default output is benchmarks/gaussian_blob/generated/ (ignored by Git). Choose --mode clean or --mode noise to generate only that category; noise-only defaults to shipped clean images, or accepts --clean-root. Existing generated directories are refused rather than overwritten. Set --config to use a modified benchmark configuration.

For optical flow, copy the repository root config.json to a new file, set paths.input_images to the chosen frames directory and paths.output_root to a writable results directory (paths relative to that config file), set run.MaxFramePairs to null, diagnostics.SaveValidationData to true and visualization.VelocityInversion to 1. Then run:

```bash
python run.py --config /path/to/pipeline_config.json
python benchmarks/gaussian_blob/evaluate.py --dataset clean/elongated_up --run-dir /path/to/elongated_up_run_1
```

For a noisy dataset select e.g. --dataset noise_sweep/elongated_up/gaussian/rms030 and the actual pipeline run directory. The current pipeline names noisy output folders from the RMS leaf, e.g. rms030_run_1, so use unique run IDs or separate output roots for different cases and noise types. No changes to the optical-flow algorithm are required. The evaluator writes vector_errors.csv, per_frame_metrics.csv, summary.csv/json and two validation plots to gaussian_blob_validation inside the run directory (or --output). It accepts a full absolute dataset path for regenerated data. It requires a complete consecutive run, integer sample coordinates, and VelocityInversion=1. If recorded input paths still exist, it checks that input TIFFs match; otherwise the user must verify dataset identity.

Report all-valid, plume and outside-plume regions separately. EPE is the Euclidean displacement error; report raw, processed, all-finite and retained errors, plus retention relative to all truth-valid sampled points. Angle is undefined for speeds below 0.1 px/frame (configurable); report angular coverage. Component bias is estimate minus truth. Parallel recovery is 100 times the estimated displacement projected onto truth divided by squared true speed. Low forward-backward error and high retention do not establish accuracy, especially for axial motion of elongated smooth plumes. Background outside the plume is weakly textured but still has prescribed translation; do not score it against zero motion.

## Rankine vortex benchmark

A Rankine vortex has piecewise tangential speed

$$
v_{\theta}(r)=\begin{cases}\Omega r,& r\le R,\\ \Omega R^2/r,&r>R,\end{cases}
\qquad \Omega=V_R/R,
$$

with $r=\sqrt{(x-c_x)^2+(y-c_y)^2}$. A tracer orbit has angular increment $\Delta\theta=\Omega\Delta t$ inside the core and $\Delta\theta=\Omega R^2\Delta t/r^2$ outside. For an exact finite-displacement benchmark, rotate the initial point by $\Delta\theta$, then define **ground truth as the final minus initial Cartesian position** (the chord), not the local tangent multiplied by $\Delta t$. This is particularly important at large angular displacements. These equations describe a suitable Rankine benchmark; **the Rankine generator used for the archived run is not in this repository**, so its implementation-specific details are not yet verified.

The Rankine evaluator expects `true_vector_values.npz` keys `u_gt`, `v_gt`, `speed_gt`, `radius_gt`, `radial_gt`, `tangential_gt`, `continuous_tangential_speed_gt`, `continuous_vorticity_gt`, `continuous_divergence_gt`, `center_x`, `center_y`, `core_radius_px`, `boundary_tangential_speed_px`, `omega_core_rad_per_frame`. The historical run's name indicates `R80`, `vb3`, and `(cx,cy)=(255.5,255.5)`; **filenames alone are not adequate proof of the generating parameter values**.

## Evaluators

The homogeneous and Rankine evaluators read `validation_*.npz`, look up ground truth at the sampled `x`, `y`, and report per-pair and summary metrics, with a 24-pixel interior exclusion by default. The Rankine evaluator (`benchmarks/evaluators/evaluate_2wcf_rankine_test.py`) additionally uses a minimum true speed of 0.25 px/frame for angular/relative error, 14 radial bins, radial/tangential bias, center error and a binned core-radius proxy. It has not been migrated yet: **edit `SYNTHETIC_TEST_DIR` and `PIPELINE_OUTPUT_DIR`** in the script before use, and it still contains its own copies of the metric functions.

### Metrics

Endpoint error (EPE) compares estimated and independently known vectors at the same sample point:

$$\mathrm{EPE}_i=\sqrt{(u_i-\hat u_i)^2+(v_i-\hat v_i)^2}.$$

The two vectors' angular error is $\theta_i=\cos^{-1}[(\mathbf d_i\cdot\hat{\mathbf d}_i)/(\|\mathbf d_i\|\|\hat{\mathbf d}_i\|)]$; it is undefined if either magnitude is zero. Component bias is $\mathbf d_i-\hat{\mathbf d}_i$. Retention is retained candidates divided by all candidates on the sampled grid (or separately inside the interior ROI). The **median EPE on retained points can decrease merely because difficult vectors were rejected**. Always report EPE together with retention, and ideally evaluate unfiltered output on the common complete grid or compare methods at matched retention.

The Rankine script's `estimate_center_from_vectors` uses $\mathbf d\cdot(\mathbf x-\mathbf c)=0$, which is exact for an infinitesimal tangent vector but **not for a finite rotation chord**. A finite rotation instead yields $\mathbf d\cdot(\mathbf x-\mathbf c)=-\|\mathbf d\|^2/2$ for perfect circular orbits. Therefore its center-error metric may contain a systematic bias; correct and validate this before citing it scientifically. Similarly, its `recovered_core_radius_px` is a coarse bin-center proxy, not a fitted core radius.

## Publication-grade experimental matrix

At minimum use identical input frames and seeds across methods, then vary one factor at a time: explicit solver with information-aware ridge off/on; spatial prior off/on; image warp vs coefficient warp; consistency mask off/on; confidence smoothing off/on; SVD off/on. Fix all other parameters. Vary translation magnitude and direction (including zero), vortex core radius/angular displacement, seed, noise and particle density. Record median/mean/p95 EPE, component bias, angular error, retained fraction, spatial maps, timing, input hashes, code commit, and environment. Don't compare unrelated code revisions/settings as though they were a single-factor ablation.
