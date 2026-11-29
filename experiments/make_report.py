"""
Write docs/REPORT.md from whatever experiment results exist in data/experiments/.

Every number in the report is computed from the result files, so re-running an
experiment and then this script keeps the write-up honest. Sections whose data
is missing say how to produce it.

    python experiments/make_report.py
"""

from __future__ import annotations

import argparse
import datetime as dt
import os
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
for _path in (ROOT, ROOT / "benchmarks"):  # works whether run as a script or imported
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

from experiments import method_crossover, precision_accuracy, roofline, sampling_scaling  # noqa: E402
from experiments._common import DATA_DIR, FIG_DIR, REPORT_PATH, load_json  # noqa: E402


def fmt_s(seconds: float | None) -> str:
    if seconds is None:
        return "—"
    if seconds < 1e-3:
        return f"{seconds * 1e6:.0f} µs"
    if seconds < 1:
        return f"{seconds * 1e3:.1f} ms"
    return f"{seconds:.2f} s"


def missing(only: str) -> str:
    return f"_Not run yet. Run `python experiments/run_experiments.py --only {only}`._\n"


class Report:
    def __init__(self, data_dir: Path, fig_dir: Path, report_path: Path):
        self.data_dir, self.fig_dir, self.report_path = data_dir, fig_dir, report_path
        self.findings: list[str] = []
        self.sections: list[str] = []

    def figure(self, name: str, alt: str) -> str:
        path = self.fig_dir / name
        if not path.exists():
            return ""
        rel = os.path.relpath(path, self.report_path.parent).replace(os.sep, "/")
        return f"![{alt}]({rel})\n"

    def load(self, name: str) -> dict[str, Any] | None:
        return load_json(self.data_dir / f"{name}.json")


def section_precision(r: Report) -> None:
    out = ["## 1. What float32 costs and what it buys\n",
           "The same circuit is evolved in float32 and in float64 on the same GPU, and the two final states "
           "are compared (L2 distance and infidelity). HEA depth is swept to see how rounding error grows with "
           "gate count; evolution time is recorded for both precisions.\n"]
    data = r.load(precision_accuracy.NAME)
    if not data:
        r.sections.append("".join(out) + missing("precision"))
        return
    s = precision_accuracy.analyze(data)
    if s["same_precision"]:
        out.append(f"> Both runs used {data['precisions'].get('low_actual')} (profile `{data.get('profile')}`), "
                   "so this run only checks the pipeline. Run it on a GPU for real numbers.\n\n")
    out.append("| Circuit | Qubits | Layers | Gates | float64 / float32 time | L2 error | Infidelity |\n"
               "|---|---|---|---|---|---|---|\n")
    rows = sorted(data["records"], key=lambda x: (x["circuit"], x["qubits"], x["layers"] or 0))
    for x in rows:
        out.append(f"| {x['circuit'].upper()} | {x['qubits']} | {x['layers'] or '—'} | {x['gates']:,} | "
                   f"{x['speedup']:.2f}× | {x.get('l2_error', float('nan')):.2e} | "
                   f"{x.get('infidelity', float('nan')):.2e} |\n")
    fit = s.get("error_fit")
    if fit:
        growing = fit["exponent"] > 0.05
        g5 = s["gates_until"]["1e-05"]
        limit = f"about **{g5:,.0f} gates**" if growing and g5 < 1e12 else "beyond any practical circuit size"
        if growing:
            out.append(f"\nThe float32 error grows as **gates^{fit['exponent']:.2f}** (R² = {fit['r2']:.2f}). An "
                       "exponent near 0.5 means rounding errors add up like a random walk rather than drifting "
                       f"systematically. Extrapolating, the L2 error stays below 10⁻⁵ up to {limit}.\n")
        else:
            out.append(f"\nThe float32 error shows no clear growth with gate count (fitted exponent "
                       f"{fit['exponent']:.2f}); the largest L2 error seen is {s['max_l2_error']:.1e}.\n")
        best = max(s["speedup"].items(), key=lambda kv: kv[1]["median_speedup"], default=None)
        if best:
            c, v = best
            speed = (f"**float32 is {v['median_speedup']:.1f}× faster than float64**"
                     if v["median_speedup"] >= 1.05
                     else f"**float32 gives no real speedup over float64** ({v['median_speedup']:.2f}×)")
            error = (f"its error grows only as gates^{fit['exponent']:.2f} and stays below 10⁻⁵ up to {limit}"
                     if growing else f"its error stays at {s['max_l2_error']:.1e} or below")
            r.findings.append(f"{speed} ({c.upper()}, {v['qubits']} qubits), and {error}.")
    out.append("\n" + r.figure("precision_error_vs_gates.png", "float32 error vs gates")
               + r.figure("precision_speedup.png", "float32 speedup"))
    r.sections.append("".join(out))


def section_roofline(r: Report) -> None:
    out = ["## 2. How close to the hardware limit, and can runtime be predicted?\n",
           "A gate streams the whole state through memory once, so time per gate ≈ 2 × state bytes ÷ bandwidth. "
           "Time per gate is the slope of evolution time against gate count (HEA at several depths), which "
           "cancels fixed costs. A model fitted on HEA alone then predicts GHZ and QFT runtimes.\n"]
    found = False
    for profile in ("gpu", "cpu"):
        data = r.load(f"{roofline.NAME}_{profile}")
        if not data:
            continue
        found = True
        s = roofline.analyze(data)
        peak = data.get("peak_bandwidth") or {}
        out.append(f"\n### {data['target']} ({profile.upper()})\n\n")
        if peak:
            out.append(f"Reference bandwidth: **{peak['gbs']:.1f} GB/s** ({peak['source']}).\n\n")
        auto = s["levels"].get("auto") or {}
        fits = auto.get("fits") or {}
        if fits:
            out.append("| Qubits | State size | Time per gate | Effective bandwidth | Share of peak |\n"
                       "|---|---|---|---|---|\n")
            for n, f in fits.items():
                share = f"{f['bandwidth_gbs'] / s['peak_gbs']:.1%}" if s.get("peak_gbs") else "—"
                out.append(f"| {n} | {f['state_bytes'] / 1024**2:,.1f} MiB | {fmt_s(f['seconds_per_gate'])} | "
                           f"{f['bandwidth_gbs']:.2f} GB/s | {share} |\n")
        if auto.get("mape") is not None:
            per = ", ".join(f"{c.upper()} {e:.0%}" for c, e in auto["mape_by_circuit"].items())
            out.append(f"\nModel fitted on HEA only: mean prediction error **{auto['mape']:.0%}** ({per}).\n")
        fusion = s.get("fusion") or {}
        for label, entry in fusion.items():
            if label == "qubits":
                continue
            times = ", ".join(f"{'auto' if k == 'auto' else ('off' if k == '0' else k)}: {fmt_s(v)}"
                              for k, v in entry["times"].items())
            out.append(f"\nFusion sweep, {label} at {fusion['qubits']} qubits: {times}. Best: "
                       f"**{entry['best_level']}** ({entry.get('gain_vs_auto', 1):.2f}× vs default).\n")
        if profile == "gpu" and auto.get("fraction_of_peak") is not None:
            msg = (f"**{data['target']} reaches {auto['bandwidth_gbs']:.0f} GB/s effective bandwidth "
                   f"({auto['fraction_of_peak']:.0%} of the reference)** at {auto['largest_qubits']} qubits")
            if auto.get("mape") is not None:
                mape = max(auto["mape"], 0.01)  # never claim better than 1 %
                msg += f"; a model fitted on HEA alone predicts unseen circuits within {mape:.0%} on average"
            r.findings.append(msg + ".")
            best = [e for k, e in fusion.items() if k != "qubits" and e.get("gain_vs_auto", 1) > 1.05]
            if best:
                e = max(best, key=lambda e: e["gain_vs_auto"])
                r.findings.append(f"**Tuning gate fusion (CUDAQ_FUSION_MAX_QUBITS={e['best_level']}) gives "
                                  f"{e['gain_vs_auto']:.2f}× over CUDA-Q's default** on the best circuit.")
        if profile == "cpu" and auto.get("fraction_of_peak") is not None:
            r.findings.append(f"**qpp-cpu applies gates at only {auto['bandwidth_gbs']:.2f} GB/s, "
                              f"{auto['fraction_of_peak']:.1%} of this machine's memory copy bandwidth**: "
                              "the CPU baseline is far from memory-bound (see section 4).")
        tag = f"_{profile}"
        out.append("\n" + r.figure(f"roofline_bandwidth{tag}.png", "effective bandwidth")
                   + r.figure(f"roofline_fusion{tag}.png", "fusion sweep")
                   + r.figure(f"roofline_model{tag}.png", "model prediction"))
    r.sections.append("".join(out) + ("" if found else missing("roofline")))


def section_crossover(r: Report) -> None:
    out = ["## 3. Simulation method vs circuit structure\n",
           "State vectors need 2ⁿ amplitudes whatever the circuit; tensor networks scale with entanglement. "
           "Each method runs until it exceeds the time budget or memory. Half-chain entanglement entropy of "
           "each output state explains the differences.\n\n"]
    data = r.load(method_crossover.NAME)
    if not data:
        r.sections.append("".join(out) + missing("crossover"))
        return
    s = method_crossover.analyze(data)
    out.append("| Circuit | Method | Largest size reached | Time there | Entropy at largest size |\n"
               "|---|---|---|---|---|\n")
    for circuit, info in s["circuits"].items():
        ent = info["entropy"]
        ent_txt = f"{ent['bits']:.2f} bits ({ent['fraction_of_max']:.0%} of max) at {ent['qubits']}q" if ent else "—"
        for target, m in info["methods"].items():
            label = method_crossover.METHOD_LABELS.get(target, target)
            out.append(f"| {circuit.upper()} | {label} | {m['max_qubits']} qubits | "
                       f"{fmt_s(m['seconds_at_max'])} | {ent_txt} |\n")
        for target, c in info["crossovers"].items():
            label = method_crossover.METHOD_LABELS.get(target, target)
            if c["beyond_state_vector"]:
                r.findings.append(f"**{circuit.upper()}: {label} reaches {info['methods'][target]['max_qubits']} "
                                  "qubits, past the state-vector memory wall**"
                                  + (f" (entropy {ent['bits']:.1f} bits at {ent['qubits']} qubits)." if ent else "."))
    out.append("\n> `tensornet-mps` truncates bond dimension by default, so on highly entangled circuits it is "
               "fast because it is approximate.\n\n")
    out.append(r.figure("method_crossover.png", "method crossover") + r.figure("method_entanglement.png", "entropy"))
    r.sections.append("".join(out))


def section_sampling(r: Report) -> None:
    out = ["## 4. Where does `sample()` spend its time? (CPU simulator investigation)\n",
           "Reading the source: qpp-cpu (Quantum++ at the commit CUDA-Q 0.15 bundles) computes the 2ⁿ "
           "probabilities once and draws each shot with `std::discrete_distribution`, which should cost "
           "~log(2ⁿ) per shot. But every gate is applied as `state = qpp::apply(state, …)`, a generic qudit "
           "routine that returns a new state vector. The measurements below test both points.\n\n"]
    data = r.load(sampling_scaling.NAME)
    if not data:
        r.sections.append("".join(out) + missing("sampling"))
        return
    s = sampling_scaling.analyze(data)
    out.append("| Target | Qubits | Evolution | Cost per extra shot | Sampling share at 1,000 shots |\n"
               "|---|---|---|---|---|\n")
    for target, per_n in s["fits"].items():
        for n, f in sorted(per_n.items(), key=lambda kv: int(kv[0])):
            share = f"{f['sampling_share_at_1000']:.0%}" if f["sampling_share_at_1000"] is not None else "—"
            out.append(f"| {target} | {n} | {f['evolution_ms']:.2f} ms | {f['per_shot_us']:.2f} µs | {share} |\n")
    for target, g in s["per_shot_growth"].items():
        slope = g["log2_slope_per_qubit"]
        verdict = ("roughly doubles per qubit: O(2ⁿ) work per shot" if slope > 0.6
                   else "barely grows with size: consistent with one probability pass plus O(log 2ⁿ) per shot")
        out.append(f"\n{target}: per-shot cost {verdict} (log₂ slope {slope:.2f} per qubit).\n")
        r.findings.append(f"**{target} sampling: per-shot cost {verdict.split(':')[0]}** (log₂ slope {slope:.2f}).")
    out.append("\n" + r.figure("sampling_vs_shots.png", "sample time vs shots")
               + r.figure("sampling_per_shot.png", "per-shot cost")
               + "\nA draft upstream issue built from these numbers is in "
                 "[upstream_issue_draft.md](upstream_issue_draft.md).\n")
    r.sections.append("".join(out))


def hardware_line(r: Report) -> str:
    for name in (precision_accuracy.NAME, method_crossover.NAME, sampling_scaling.NAME, "roofline_gpu", "roofline_cpu"):
        data = r.load(name)
        if data and data.get("system"):
            sysinfo = data["system"]
            gpus = ", ".join(f"{g['name']} ({(g.get('memory_bytes') or 0) / 1024**3:.0f} GiB)"
                             for g in sysinfo.get("gpus") or []) or "none"
            cores = sysinfo.get("logical_cpus")
            return (f"**Hardware:** GPU {gpus}; CPU {sysinfo.get('cpu')} ({cores} logical cores); "
                    f"CUDA-Q {sysinfo.get('cudaq_version')}.\n")
    return ""


def tidy(text: str) -> str:
    """Insert the blank lines Markdown needs: around headings and before tables, quotes, images and notes."""
    out: list[str] = []
    for line in text.split("\n"):
        prev = out[-1] if out else ""
        block = line.startswith(("|", ">", "![", "_Not run", "#"))
        same_block = (prev.startswith("|") and line.startswith("|")) or (prev.startswith(">") and line.startswith(">"))
        if prev.strip() and ((block and not same_block) or prev.startswith("#")):
            out.append("")
        out.append(line)
    return "\n".join(out).replace("\n\n\n", "\n\n").strip() + "\n"


def build(data_dir: Path = DATA_DIR, fig_dir: Path = FIG_DIR, report_path: Path = REPORT_PATH) -> Path:
    r = Report(data_dir, fig_dir, report_path)
    for section in (section_precision, section_roofline, section_crossover, section_sampling):
        section(r)
    today = dt.date.today().isoformat()
    head = ["# Choosing a GPU simulation setup for CUDA-Q: speed, precision and method\n\n",
            f"_Generated by `experiments/make_report.py` on {today} from the files in `data/experiments/`. "
            "Every number below is computed from those files._\n\n", hardware_line(r), "\n## Key findings\n\n"]
    head += [f"- {f}\n" for f in r.findings] or ["_No experiment results yet._\n"]
    tail = ["\n## Reproduce\n\n```bash\npip install -r requirements.txt\n"
            "python experiments/run_experiments.py          # all experiments (GPU), then this report\n"
            "python experiments/run_experiments.py --quick  # a few minutes, to check the setup\n```\n"]
    report_path.parent.mkdir(parents=True, exist_ok=True)
    document = "".join(head) + "\n" + "\n".join(r.sections) + "".join(tail)
    report_path.write_text(tidy(document), encoding="utf-8")
    return report_path


def main(argv: list[str] | None = None) -> Path:
    parser = argparse.ArgumentParser(description="Write docs/REPORT.md from experiment results")
    parser.add_argument("--data-dir", default=str(DATA_DIR))
    parser.add_argument("--fig-dir", default=str(FIG_DIR))
    parser.add_argument("--output", default=str(REPORT_PATH))
    args = parser.parse_args(argv)
    path = build(Path(args.data_dir), Path(args.fig_dir), Path(args.output))
    print(f"[report] wrote {path}")
    return path


if __name__ == "__main__":
    main()
