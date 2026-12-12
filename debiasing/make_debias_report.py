"""Self-contained HTML viewer for the debiasing runs (debias_mcq.ipynb / steerkit/mcq.py): reports/debias.html.

Open it through the Jupyter server you already forward (no extra port):
    http://localhost:8888/files/hack/reports/debias.html

    python make_debias_report.py            # build once
    python make_debias_report.py --watch    # rebuild whenever a run changes (leave running in the background)

Jupyter serves files in a sandbox, so the page cannot load anything: the runs (index + scores.csv of each run) are
embedded, and the page computes the bias metrics from the scores in the browser, so partly finished runs show too.
Template: viewer/debias_template.html.
"""
import argparse, csv, json, time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
TEMPLATE = ROOT / "viewer" / "debias_template.html"
OUT = ROOT / "reports" / "debias.html"


def log(*a): print(time.strftime("%H:%M:%S"), *a, flush=True)


def runs_of(d):
    """Last entry per run in runs.jsonl, newest first."""
    last = {}
    for line in (d / "runs.jsonl").read_text().splitlines():
        if line.strip():
            r = json.loads(line); last[r["run_id"]] = r
    return list(last.values())[::-1]


def build():
    t0 = time.time()
    with open(ROOT / "concept_vectors" / "prompts.csv", newline="") as f:
        qdim = {r["question_id"]: r["bias_dimension"] for r in csv.DictReader(f)}
    models, n_runs = {}, 0
    for d in sorted(RESULTS.glob("*/debias_mcq")):
        if not (d / "runs.jsonl").exists(): continue
        runs = runs_of(d); scores = {}
        for r in runs:
            f = d / "runs" / r["run_id"] / "scores.csv"
            if f.exists(): scores[r["run_id"]] = f.read_text()
        models[d.parent.name] = dict(runs=runs, scores=scores); n_runs += len(runs)
    data = dict(models=models, qdim=qdim, built=time.strftime("%Y-%m-%d %H:%M:%S"))
    js = "const DATA=" + json.dumps(data, ensure_ascii=False).replace("</", "<\\/") + ";"
    page = TEMPLATE.read_text(encoding="utf-8").replace("/*DATA*/", js, 1)
    OUT.parent.mkdir(exist_ok=True)
    tmp = OUT.with_suffix(".tmp"); tmp.write_text(page, encoding="utf-8"); tmp.replace(OUT)
    log(f"wrote {OUT} ({OUT.stat().st_size / 2**20:.1f} MiB, {n_runs} runs) in {time.time() - t0:.1f}s")


def stamp():
    """mtimes and sizes of everything the page depends on."""
    fs = [TEMPLATE] + [p for d in RESULTS.glob("*/debias_mcq") for p in d.rglob("*") if p.is_file()]
    return sorted((str(p), p.stat().st_mtime, p.stat().st_size) for p in fs)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--watch", action="store_true", help="rebuild when runs change")
    ap.add_argument("--every", type=float, default=20, help="seconds between checks in --watch mode")
    a = ap.parse_args()
    build()
    if not a.watch: return
    last = stamp()
    while True:
        time.sleep(a.every)
        try:
            now = stamp()
            if now != last:
                time.sleep(3); last = stamp(); build()
        except Exception as e:
            log("build failed:", e)


if __name__ == "__main__":
    main()
