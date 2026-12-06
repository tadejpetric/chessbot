"""Run direct LC0 evaluations and retain per-move CSVs and backend logs."""

import csv
import io
import math
import os
import resource
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
ENGINE = Path(os.environ.get("LC0_ENGINE", ROOT / "lc0-cpu-local/release/lc0")).resolve()
POSITIONS = {
    "start": "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
    "after-e4": "rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq e3 0 1",
}


def main():
    threads = int(sys.argv[1]) if len(sys.argv) > 1 else 4
    output = ROOT / "results" / f"blas-{threads}"
    output.mkdir(exist_ok=True)
    failed = False
    for network in sorted((ROOT / "nets").glob("*.pb.gz")):
        for label, fen in POSITIONS.items():
            name = f"{network.name.removesuffix('.pb.gz')}-{label}"
            run = subprocess.run(
                [str(ENGINE), "backendbench", "--evaluate", "--backend=blas",
                 f"--backend-opts=threads={threads}", f"--weights={network}",
                 "--policy-softmax-temp=1",
                 f"--fen={fen}"],
                capture_output=True, text=True, timeout=180, cwd=ENGINE.parent,
            )
            (output / f"{name}.log").write_text(run.stderr)
            rows = list(csv.DictReader(io.StringIO(run.stdout)))
            try:
                assert run.returncode == 0 and len(rows) == 20
                priors = [float(row["prior"]) for row in rows]
                assert all(0 <= p <= 1 for p in priors)
                assert math.isclose(sum(priors), 1.0, abs_tol=1e-5)
                q, d = (float(rows[0][field]) for field in ("q", "d"))
                assert 0 <= d <= 1 and abs(q) <= 1 - d + 1e-6
            except (AssertionError, KeyError, ValueError):
                print(f"{name}: FAILED (see log)", flush=True)
                failed = True
                continue
            (output / f"{name}.csv").write_text(run.stdout)
            top = sorted(rows, key=lambda row: float(row["prior"]), reverse=True)[:3]
            moves = ", ".join(f"{r['move']} {float(r['prior']):.1%}" for r in top)
            print(f"{name}: {float(rows[0]['inference_ms']):.1f} ms, "
                  f"Q={q:+.3f}, D={d:.3f}, {moves}", flush=True)
    peak_mib = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss / 1024
    print(f"Peak child RSS across evaluations {peak_mib:.0f} MiB")
    return int(failed)


if __name__ == "__main__":
    sys.exit(main())
