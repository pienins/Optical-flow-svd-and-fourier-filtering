"""Regression tests for the shipped Gaussian-blob benchmark."""
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import tifffile

ROOT=Path(__file__).resolve().parents[1]
BENCH=ROOT/"benchmarks"/"gaussian_blob"


def load(name):
    spec=importlib.util.spec_from_file_location("gaussian_blob_"+name,BENCH/(name+".py"))
    mod=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


generate=load("generate")
evaluate=load("evaluate")


class GaussianBlobTests(unittest.TestCase):
    def test_reference_regeneration(self):
        cfg=generate.load_config(BENCH/"config.json")
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            generate.generate_clean(cfg,root)
            generate.generate_noise(cfg,root,root/"clean")
            shipped=BENCH/"datasets"
            files=sorted(shipped.rglob("*.tif"))
            self.assertEqual(len(files),1248)
            self.assertEqual(len(list(root.rglob("*.tif"))),1248)
            for p in files:
                np.testing.assert_array_equal(tifffile.imread(p),tifffile.imread(root/p.relative_to(shipped)))
            truths=sorted(shipped.rglob("*.npz"))
            self.assertEqual(len(truths),92)
            for p in truths:
                with np.load(p) as a,np.load(root/p.relative_to(shipped)) as b:
                    for k in a.files:
                        np.testing.assert_array_equal(a[k],b[k])

    def test_vertical_error_retention_and_noise_truth(self):
        dataset=BENCH/"datasets"/"noise_sweep"/"elongated_up"/"gaussian"/"rms030"
        gt=BENCH/"datasets"/"clean"/"elongated_up"/"ground_truth"
        self.assertEqual(evaluate.truth_directory(dataset),gt)
        with tempfile.TemporaryDirectory() as tmp:
            run=Path(tmp)/"run"; val=run/"validation"; val.mkdir(parents=True)
            params={"visualization":{"VelocityInversion":1},"paths":{"input_images":str(dataset/"frames")}}
            (run/"parameters.json").write_text(json.dumps(params))
            for i,p in enumerate(sorted(gt.glob("truth_*.npz"))):
                with np.load(p) as g:
                    y,x=np.nonzero(g["plume_mask"])
                    x,y=x[:2],y[:2]
                z=np.zeros(2,dtype=float); v=np.array([0.,-1.])
                np.savez(val/f"validation_{i:05d}.npz",x=x,y=y,
                    u_raw=z,v_raw=v,u_processed=z,v_processed=v,u_output=z,v_output=v,
                    valid_mask=np.array([True,False]),consistency_mask=np.ones(2,bool),
                    consistency_error=z,confidence=np.ones(2))
            out=Path(tmp)/"evaluation"
            s=evaluate.evaluate(dataset,run,out,make_plots=False)
            p=next(x for x in s if x["region"]=="plume")
            self.assertAlmostEqual(p["all_finite_mean_epe"],.5)
            self.assertAlmostEqual(p["mean_epe"],1.)
            self.assertAlmostEqual(p["retention_pct"],50.)
            self.assertAlmostEqual(p["angle_coverage_pct"],0.)
            self.assertTrue((out/"summary.json").exists())
            params["visualization"]["VelocityInversion"]=-1
            (run/"parameters.json").write_text(json.dumps(params))
            with self.assertRaisesRegex(ValueError,"VelocityInversion"):
                evaluate.vector_table(dataset,run,.1)


if __name__=="__main__":
    unittest.main()
