"""Run the trace-driven real-time testbed on THIS machine (edge device, workstation, GPU box, ...).
Usage:  python scripts/realtime_testbed.py [--threads 2 1] [--no-int8] [--label my-device]
Needs results_real/cache/pooled_ensemble.pkl (stage D of the paper run) and results_real/E_cer_calibration.csv.
Writes results_real/H_testbed_<label>_detection.csv and _explanation.csv."""
import argparse, json, platform, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import pandas as pd
import rxids.realexp as rx
from rxids.deployment.testbed import run_testbed

ap = argparse.ArgumentParser()
ap.add_argument("--threads", type=int, nargs="+", default=[2, 1])
ap.add_argument("--no-int8", action="store_true")
ap.add_argument("--label", default=platform.node() or "this-machine")
ap.add_argument("--n-flows", type=int, default=20000)
a = ap.parse_args()
rx.configure("paper")
R = rx.pooled_ensemble()
cal = pd.read_csv(rx.p("E_cer_calibration.csv"))
lams = {f"cer_a{a_:.2f}": float(cal[(cal.score == "entropy") & (cal.alpha == a_)]["lambda"].iloc[0]) for a_ in (0.1, 0.2)}
w = json.load(open(rx.p("D_fwc_weights.json")))["weights"]
det, exp = run_testbed(R, rx.load_member, rx.p(f"H_testbed_{a.label}.csv"), threads=tuple(a.threads),
                       int8=(False,) if a.no_int8 else (False, True), n_flows=a.n_flows, cer_lambdas=lams, fwc_weights=w, label=a.label)
print(det.round(3).to_string()); print(exp.round(3).to_string())
