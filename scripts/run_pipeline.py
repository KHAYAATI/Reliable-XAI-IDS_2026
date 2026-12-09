"""Command-line entry point (Linux, macOS, Windows). Runs the same stages as the notebook.

    python scripts/run_pipeline.py --download                  # fetch the two corpora (SHA-256 checked)
    python scripts/run_pipeline.py --profile paper             # all stages, reuse existing result files
    python scripts/run_pipeline.py --profile paper --fresh     # recompute every stage
    python scripts/run_pipeline.py --stages A B D              # selected stages only
    python scripts/run_pipeline.py --paper                     # regenerate figures and tables
"""
import argparse
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

# main output of each stage: with reuse (default) a stage whose file exists is skipped, as in the notebook;
# G, G2, G3 (statistics) always run, and the S10* stages resume from their own partial files.
MAIN_OUT = {"A": "A_split_audit.csv", "B": "B_in_domain.csv", "C": "C_cross_corpus.csv", "D": "D_faithfulness.csv",
            "E": "E_cer_repeated_validity.csv", "F": "F_air_sweep.csv", "H": "H_latency.csv", "B2": "B2_extra.csv"}
# same order as the notebook notebooks/COLAB_T4_full_run.ipynb
ALL = ["A", "B", "C", "D", "E", "F", "G", "H", "B2", "G2", "G3",
       "S10D", "S10B", "S10C", "S10B2", "S10F", "G", "G2", "G3"]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--profile", default="paper", choices=["quick", "paper", "full10"])
    ap.add_argument("--stages", nargs="*", default=None, help="stages to run (default: all)")
    ap.add_argument("--fresh", action="store_true", help="recompute stages whose result files exist")
    ap.add_argument("--download", action="store_true", help="download and verify the datasets first")
    ap.add_argument("--paper", action="store_true", help="regenerate figures and tables (and the PDF if the LaTeX sources are present)")
    a = ap.parse_args()
    if a.download:
        subprocess.run([sys.executable, str(ROOT / "scripts" / "download_public_mirrors.py")], check=True)
    if a.stages is not None or not a.paper:
        import rxids.realexp as rx
        import rxids.seeds10  # noqa: F401  (registers the S10* stages)
        rx.configure(a.profile)
        todo = []
        for st in (a.stages or ALL):
            if not a.fresh and st in MAIN_OUT and rx.p(MAIN_OUT[st]).exists():
                print(f"[reuse] stage {st}: {MAIN_OUT[st]} exists (use --fresh to recompute)")
            else:
                todo.append(st)
        if todo:
            rx.run(todo)
    if a.paper:
        subprocess.run([sys.executable, str(ROOT / "scripts" / "make_real_figures_tables.py")], check=True)
        if (ROOT / "manuscript" / "manuscript.tex").exists() and shutil.which("latexmk"):
            subprocess.run(["latexmk", "-pdf", "-interaction=nonstopmode", "manuscript.tex"], cwd=ROOT / "manuscript", check=True)
        else:
            print("figures in figures_real/, tables and number macros in manuscript/generated/")


if __name__ == "__main__":
    main()
