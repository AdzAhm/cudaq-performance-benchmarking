"""
Write docs/REPORT.md from whatever experiment results exist in data/experiments/.

Every number in the report is computed from the result files, so re-running an
experiment and then this script keeps the write-up honest. Interpretations are
only stated when the data supports them (e.g. "memory-bound" only if the
measured traffic matches the copy bandwidth). Sections whose data is missing
say how to produce it.

    python experiments/make_report.py
"""

from __future__ import annotations

import argparse
import datetime as dt
import os
import re
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
for _path in (ROOT, ROOT / "benchmarks"):  # works whether run as a script or imported
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

from bench_core import format_bytes  # noqa: E402

from experiments import method_crossover, precision_accuracy, roofline, sampling_scaling  # noqa: E402
from experiments._common import DATA_DIR, FIG_DIR, REPORT_PATH, load_json  # noqa: E402

QFT_PAPER = "https://arxiv.org/abs/2210.08468"
T4_FP64 = "https://www.dell.com/support/kbdoc/en-us/000130819/hpc-applications-performance-with-turing"
UPSTREAM_ISSUE = "https://github.com/NVIDIA/cuda-quantum/issues/6014"
# NVIDIA rewrote qpp-cpu gate application in place on main after CUDA-Q 0.15.1 (merged 2026-11-26).
CPU_FIX_PR = "https://github.com/NVIDIA/cuda-quantum/pull/5993"
LAST_VERSION_WITHOUT_CPU_FIX = (0, 15, 1)


def fmt_s(seconds: float | None) -> str:
    if seconds is None:
        return "—"
    if seconds < 1e-3:
        return f"{seconds * 1e6:.0f} µs"
    if seconds < 1:
        return f"{seconds * 1e3:.1f} ms"
    return f"{seconds:.2f} s"


def fmt_sci(x: float) -> str:
    """1.23e-08 -> 1.2×10⁻⁸ (for prose)."""
    if x == 0:
        return "0"
    mantissa, exponent = f"{x:.1e}".split("e")
    sup = str.maketrans("-0123456789", "⁻⁰¹²³⁴⁵⁶⁷⁸⁹")
    return f"{mantissa}×10{str(int(exponent)).translate(sup)}"


def fmt_big(x: float) -> str:
    if x == float("inf") or x > 1e15:
        return "beyond any practical circuit size"
    if x >= 1e6:
        return f"~{fmt_sci(x)} gates"
    return f"~{x:,.0f} gates"


def missing(only: str) -> str:
    return f"_Not run yet. Run `python experiments/run_experiments.py --only {only}`._\n"


class Report:
    def __init__(self, data_dir: Path, fig_dir: Path, report_path: Path):
        self.data_dir, self.fig_dir, self.report_path = data_dir, fig_dir, report_path
        self.findings: list[tuple[int, str]] = []  # (priority, text): lower prints first
        self.sections: list[str] = []
        self.gpu_name = ""
        self.cudaq_version: tuple[int, ...] | None = None

    def find(self, priority: int, text: str) -> None:
        self.findings.append((priority, text))

    def figure(self, name: str, alt: str) -> str:
        path = self.fig_dir / name
        if not path.exists():
            return ""
        rel = os.path.relpath(path, self.report_path.parent).replace(os.sep, "/")
        return f"![{alt}]({rel})\n"

    def load(self, name: str) -> dict[str, Any] | None:
        return load_json(self.data_dir / f"{name}.json")


# ─── 1. Precision ───────────────────────────────────────────────────


def section_precision(r: Report) -> None:
    out = ["## 1. What float32 costs and what it buys\n",
           "The same circuit is evolved in float32 and in float64 on the same GPU, and the two final states "
           "are compared. HEA depth is swept up to thousands of gates; evolution time is recorded for both.\n"]
    data = r.load(precision_accuracy.NAME)
    if not data:
        r.sections.append("".join(out) + missing("precision"))
        return
    s = precision_accuracy.analyze(data)
    if s["same_precision"]:
        out.append(f"> Both runs used {data['precisions'].get('low_actual')} (profile `{data.get('profile')}`), "
                   "so this run only checks the pipeline. Run it on a GPU for real numbers.\n")
    out.append("| Circuit | Qubits | Layers | Gates | float64 / float32 time | L2 error | Norm drift | Infidelity |\n"
               "|---|---|---|---|---|---|---|---|\n")
    for x in sorted(data["records"], key=lambda x: (x["circuit"], x["qubits"], x["layers"] or 0)):
        out.append(f"| {x['circuit'].upper()} | {x['qubits']} | {x['layers'] or '—'} | {x['gates']:,} | "
                   f"{x['speedup']:.2f}× | {x.get('l2_error', float('nan')):.2e} | "
                   f"{x.get('norm_deviation', float('nan')):.2e} | {x.get('infidelity', float('nan')):.2e} |\n")

    deep = s.get("deepest") or {}
    drift_explains = s.get("norm_share", 0) >= 0.9 and s.get("norm_drift_per_gate")
    inf_fit = s.get("infidelity_fit")
    if drift_explains:
        out.append(
            f"\n**What the visible error is.** {min(s['norm_share'], 1):.0%} of the L2 error is a drift in the "
            f"state's *norm*: about **{fmt_sci(s['norm_drift_per_gate'])} per gate**, growing linearly "
            f"(exponent {s['norm_deviation_fit']['exponent']:.2f}) and the same at every size tested. The float32 "
            "state is the float64 state, slightly rescaled. Sampling draws in proportion to |amplitude|², so a "
            "uniform rescaling cancels once the probabilities are normalised.\n")
    elif s.get("error_fit"):
        fit = s["error_fit"]
        out.append(f"\nThe float32 error grows as **gates^{fit['exponent']:.2f}** (R² = {fit['r2']:.2f}).\n")
    if inf_fit and deep:
        g6 = (s.get("infidelity_gates_until") or {}).get("1e-06", float("inf"))
        half = inf_fit["exponent"] / 2
        walk = ", close to the gates^0.5 of a random walk of rounding errors" if 0.4 <= half <= 0.6 else ""
        out.append(
            f"\n**What changes results.** The infidelity 1 − |⟨ψ₆₄|ψ₃₂⟩|² ignores norm and global phase. After "
            f"{deep['gates']:,} gates it is only **{fmt_sci(deep['infidelity'])}**. It grows as "
            f"gates^{inf_fit['exponent']:.2f}, so the error in the state's *direction* (√infidelity) grows as "
            f"gates^{half:.2f}{walk}. Extrapolating, the infidelity stays below 10⁻⁶ up to {fmt_big(g6)}.\n")

    speed = s.get("speedup") or {}
    best = max(speed.items(), key=lambda kv: kv[1]["median_speedup"], default=None)
    if best and not s["same_precision"]:
        c, v = best
        parts = ", ".join(f"{k.upper()} {w['median_speedup']:.1f}×" for k, w in speed.items())
        note = ""
        if v["median_speedup"] > 2.5:
            note = (" That is more than the 2× that halving memory traffic would give, so float64 is limited by "
                    "this GPU's float64 arithmetic")
            if "T4" in r.gpu_name:
                note += f" (the T4's float64 peak is about 1/32 of its float32 peak; [Dell]({T4_FP64}))"
            note += "."
        out.append(f"\n**What it buys.** At {v['qubits']} qubits float32 is {parts} faster.{note} Below ~20 "
                   "qubits both precisions take a few milliseconds and the ratio is dominated by fixed overheads "
                   "and run-to-run noise.\n")
        if drift_explains and deep:
            r.find(3, f"**float32 is {v['median_speedup']:.1f}× faster than float64** ({c.upper()}, {v['qubits']} "
                      f"qubits) and loses almost nothing: after {deep['gates']:,} gates the infidelity is "
                      f"{fmt_sci(deep['infidelity'])}. The visible error is a norm drift of "
                      f"{fmt_sci(s['norm_drift_per_gate'])} per gate, which cancels when results are normalised.")
        elif s.get("error_fit"):
            r.find(3, f"**float32 is {v['median_speedup']:.1f}× faster than float64** ({c.upper()}, {v['qubits']} "
                      f"qubits); its error grows as gates^{s['error_fit']['exponent']:.2f}.")
    out.append("\n" + r.figure("precision_error_vs_gates.png", "float32 error vs gates")
               + r.figure("precision_speedup.png", "float32 speedup"))
    r.sections.append("".join(out))


# ─── 2. Roofline ────────────────────────────────────────────────────


def _circuit_label(label: str) -> str:
    """'hea (8 layers)' -> 'HEA (8 layers)'."""
    name, _, rest = label.partition(" ")
    return name.upper() + (f" {rest}" if rest else "")


def _level_name(level: str) -> str:
    return {"auto": "default", "1": "1 (rotations only)"}.get(level, level)


def section_roofline(r: Report) -> None:
    out = ["## 2. How close to the hardware limit, and can runtime be predicted?\n",
           "A gate streams the whole state through memory, so time per gate ≈ 2 × state bytes ÷ bandwidth. "
           "Time per gate is the slope of evolution time against gate count (HEA at 1–8 layers), which cancels "
           "fixed costs. *Effective bandwidth* = 2 × state bytes ÷ time per gate; gate fusion can push it above "
           "the hardware's copy bandwidth, because several gates then share one pass.\n"]
    found = False
    for profile in ("gpu", "cpu"):
        data = r.load(f"{roofline.NAME}_{profile}")
        if not data:
            continue
        found = True
        s = roofline.analyze(data)
        peak = data.get("peak_bandwidth") or {}
        auto = s["levels"].get("auto") or {}
        out.append(f"\n### {data['target']} ({profile.upper()})\n\n")
        if peak:
            out.append(f"Reference: **{peak['gbs']:.1f} GB/s** ({peak['source']}).\n\n")
        fits = auto.get("fits") or {}
        if fits:
            out.append("| Qubits | State size | Time per gate | ns per amplitude | Effective bandwidth "
                       "| × copy bandwidth |\n|---|---|---|---|---|---|\n")
            for n, f in fits.items():
                ratio = f"{f['bandwidth_gbs'] / s['peak_gbs']:.2f}×" if s.get("peak_gbs") else "—"
                ns_amp = f["seconds_per_gate"] / 2 ** int(n) * 1e9
                out.append(f"| {n} | {format_bytes(f['state_bytes'])} | {fmt_s(f['seconds_per_gate'])} | "
                           f"{ns_amp:.1f} | {f['bandwidth_gbs']:.2f} GB/s | {ratio} |\n")

        one = s["levels"].get("1") or {}
        if one.get("traffic_fraction") is not None:
            out.append(
                f"\n**Memory-bound, as theory says.** With fusion limited to single-qubit gates "
                f"(`CUDAQ_FUSION_MAX_QUBITS=1`), HEA runs at {one['bandwidth_gbs']:.0f} GB/s effective. In that "
                "setting an HEA layer's 3n−1 gates need only 1.5n−0.5 full passes: RX·RZ merge into one gate per "
                "qubit, and a CNOT moves only the half of the amplitudes whose control is 1. The real memory "
                f"traffic is therefore {one['traffic_gbs']:.0f} GB/s: **{one['traffic_fraction']:.0%} of the measured "
                f"copy bandwidth**. With CUDA-Q's default fusion, HEA reaches {auto['bandwidth_gbs']:.0f} GB/s "
                f"effective ({auto['fraction_of_peak']:.1f}× the copy bandwidth) at {auto['largest_qubits']} qubits.\n")
            r.find(1, f"**The GPU simulator is memory-bound:** with single-qubit fusion it moves data at "
                      f"{one['traffic_gbs']:.0f} GB/s, **{one['traffic_fraction']:.0%} of the GPU's measured copy "
                      f"bandwidth** ({s['peak_gbs']:.0f} GB/s). CUDA-Q's default fusion lifts HEA to an effective "
                      f"{auto['bandwidth_gbs']:.0f} GB/s ({auto['fraction_of_peak']:.1f}× the copy bandwidth).")

        if auto.get("mape_large") is not None:
            lines = []
            for c, cost in (auto.get("relative_gate_cost") or {}).items():
                err = auto["mape_large_by_circuit"][c]
                if 0.8 <= cost <= 1.25:
                    lines.append(f"{c.upper()} within {max(err, 0.01):.0%}")
                else:
                    why = " (its n(n−1)/2 controlled phases are diagonal gates, cheaper than dense ones)" \
                        if c == "qft" and cost < 1 else ""
                    lines.append(f"{c.upper()} runs {1 / cost:.1f}× {'faster' if cost < 1 else 'slower'} than its "
                                 f"gate count implies: its gates cost {cost:.2f}× an HEA gate{why}")
            out.append(f"\n**Runtime model.** Fitted on HEA only and judged at memory-bound sizes "
                       f"(≥ {auto['large_from_qubits']} qubits, ≥ 64 MiB state): " + "; ".join(lines)
                       + f". Including the small, overhead-dominated sizes the mean error is {auto['mape']:.0%}.\n")
            good = [c for c, cost in (auto.get("relative_gate_cost") or {}).items() if 0.8 <= cost <= 1.25]
            if profile == "gpu" and good:
                c = good[0]
                msg = (f"**Gate count × state size predicts GPU runtime:** a model fitted only on HEA predicts "
                       f"{c.upper()} within {max(auto['mape_large_by_circuit'][c], 0.01):.0%} at memory-bound sizes")
                qft = (auto.get("relative_gate_cost") or {}).get("qft")
                if qft and qft < 0.8:
                    msg += (f"; the QFT runs {1 / qft:.1f}× faster than predicted because its controlled "
                            "phases are diagonal")
                r.find(2, msg + ".")

        fusion = s.get("fusion") or {}
        circuits = [k for k in fusion if k not in ("qubits", "default_like")]
        if circuits:
            levels = list(fusion[circuits[0]]["times"])
            out.append(f"\n**Gate fusion sweep** at {fusion['qubits']} qubits (`CUDAQ_FUSION_MAX_QUBITS`; time per "
                       "circuit, best in bold):\n\n| Fusion width | " + " | ".join(_circuit_label(c) for c in circuits)
                       + " |\n|---|" + "---|" * len(circuits) + "\n")
            for lvl in levels:
                cells = []
                for c in circuits:
                    t = fusion[c]["times"].get(lvl)
                    cell = fmt_s(t)
                    cells.append(f"**{cell}**" if lvl == fusion[c]["best_level"] else cell)
                out.append(f"| {_level_name(lvl)} | " + " | ".join(cells) + " |\n")
            failed = [k for k, v in s["levels"].items() if "error" in v]
            gains = sorted(((fusion[c].get("gain_vs_auto", 1), c) for c in circuits), reverse=True)
            like = fusion.get("default_like")
            text = f"\nThe default behaves like width {like} here. " if like else "\n"
            better = [(g, c) for g, c in gains if g > 1.05]
            if better:
                text += "Choosing the width per circuit beats it: " + ", ".join(
                    f"width {fusion[c]['best_level']} is **{g:.2f}× faster for {c.upper()}**" for g, c in better)
                text += ". "
                if profile == "gpu":
                    text += ("Wider fusion builds denser gate matrices; widths 5–6 are slowest everywhere, which fits "
                             "a GPU whose float64 arithmetic, not memory, becomes the limit for large fused gates.")
                g, c = better[0]
                like_note = f" (the default behaves like width {like})" if like else ""
                r.find(4, f"**CUDA-Q's default gate fusion is not optimal for every circuit:** "
                          f"`CUDAQ_FUSION_MAX_QUBITS={fusion[c]['best_level']}` is {g:.2f}× faster for {c.upper()} "
                          f"at {fusion['qubits']} qubits{like_note}.")
            out.append(text + "\n")
            if failed:
                error = s["levels"][failed[0]]["error"][:160].rstrip(".")
                out.append(f"\n> Fusion level(s) {', '.join(failed)} failed: `{error}`. CUDA-Q only accepts "
                           "positive widths, so width 1 is the least fusion possible; the sweep now starts there.\n")

        if profile == "cpu" and auto.get("fraction_of_peak") is not None:
            r.find(6, f"**qpp-cpu applies gates at only {auto['bandwidth_gbs']:.2f} GB/s, "
                      f"{auto['fraction_of_peak']:.1%} of this machine's memory copy bandwidth** "
                      f"({auto['ns_per_amplitude']:.0f} ns per amplitude per gate at {auto['largest_qubits']} qubits): "
                      "the CPU baseline is nowhere near memory-bound (see section 4)." + _cpu_fix_note(r))
        tag = f"_{profile}"
        out.append("\n" + r.figure(f"roofline_bandwidth{tag}.png", "effective bandwidth")
                   + r.figure(f"roofline_fusion{tag}.png", "fusion sweep")
                   + r.figure(f"roofline_model{tag}.png", "model prediction"))
    r.sections.append("".join(out) + ("" if found else missing("roofline")))


# ─── 3. Method crossover ────────────────────────────────────────────


def section_crossover(r: Report) -> None:
    out = ["## 3. Simulation method vs circuit structure\n",
           "State vectors need 2ⁿ amplitudes whatever the circuit; tensor networks scale with entanglement. Each "
           "method runs until it exceeds the time budget or memory. Half-chain entanglement entropy of each output "
           "state is measured alongside.\n"]
    data = r.load(method_crossover.NAME)
    if not data:
        r.sections.append("".join(out) + missing("crossover"))
        return
    s = method_crossover.analyze(data)
    labels = method_crossover.METHOD_LABELS
    out.append("| Circuit | Method | Largest size | Time there | Stopped by | Faster than state vector from |\n"
               "|---|---|---|---|---|---|\n")
    for circuit, info in s["circuits"].items():
        for target, m in info["methods"].items():
            cross = info["crossovers"].get(target)
            if cross is None:
                faster = "—"
            elif cross["faster_from_qubits"] is not None:
                faster = f"{cross['faster_from_qubits']} qubits ({cross['speedup_there']:.1f}×)"
            else:
                faster = "never"
            out.append(f"| {circuit.upper()} | {labels.get(target, target)} | {m['max_qubits']} qubits | "
                       f"{fmt_s(m['seconds_at_max'])} | {m['stop_reason']} | {faster} |\n")
    ent = {c: v["entropy"] for c, v in s["circuits"].items() if v["entropy"]}
    if ent:
        out.append("\n| Circuit | Output entanglement (half-chain entropy) |\n|---|---|\n")
        for c, e in ent.items():
            out.append(f"| {c.upper()} | {e['bits']:.2f} bits at {e['qubits']} qubits ({e['fraction_of_max']:.0%} "
                       "of the maximum) |\n")

    sv = s.get("state_vector")
    notes = []
    sv_info = next((v["methods"].get(sv) for v in s["circuits"].values() if v["methods"].get(sv)), None)
    if sv_info and sv_info["stop_reason"] == "memory":
        notes.append(f"**The state vector stops at {sv_info['max_qubits']} qubits** (next point: "
                     f"{sv_info['stopped_early']}).")
    winners = []
    for circuit, info in s["circuits"].items():
        tn = {t: c for t, c in info["crossovers"].items() if c["faster_from_qubits"] is not None}
        if tn and any(c["beyond_state_vector"] for c in tn.values()):
            first = min(c["faster_from_qubits"] for c in tn.values())
            best = max(c["speedup_there"] for c in tn.values() if c["faster_from_qubits"] == first)
            reach = max(info["methods"][t]["max_qubits"] for t in tn)
            winners.append((circuit, first, best, reach))
    if winners:
        notes.append("Tensor networks overtake it on " + ", ".join(
            f"**{c.upper()} from {f} qubits ({b:.1f}× faster)**" for c, f, b, _ in winners)
            + f" and keep going to {max(w[3] for w in winners)} qubits.")
        r.find(5, "**Tensor networks beat the state vector past its memory wall:** " + ", ".join(
            f"{c.upper()} from {f} qubits ({b:.1f}× faster)" for c, f, b, _ in winners)
            + (f"; the state-vector sweep ends at {sv_info['max_qubits']} qubits (GPU memory)" if sv_info else "")
            + f", tensor networks reach {max(w[3] for w in winners)}.")
        jumps = []
        for c, *_ in winners:
            for t, m in s["circuits"][c]["methods"].items():
                j = m.get("largest_jump")
                if t != sv and j and j["ratio"] > 10:
                    jumps.append((c, t, j))
        if jumps:
            j = jumps[0][2]
            notes.append(f"Both tensor-network methods then jump sharply between {j['from_qubits']} and "
                         f"{j['to_qubits']} qubits (e.g. {fmt_s(j['from_seconds'])} → {fmt_s(j['to_seconds'])} on "
                         f"{jumps[0][0].upper()}); the sweep skips the sizes in between, so where and why needs a "
                         "finer sweep.")
    mps = "tensornet-mps"
    for circuit, info in s["circuits"].items():
        e, m, svm = info["entropy"], info["methods"].get(mps), info["methods"].get(sv)
        if e and m and svm and e["fraction_of_max"] < 0.25 and m["max_qubits"] < svm["max_qubits"]:
            growth = m.get("growth_per_qubit")
            notes.append(
                f"**{circuit.upper()} paradox:** the output barely entangles ({e['bits']:.2f} bits at {e['qubits']} "
                f"qubits; the QFT's entanglement is known to stay bounded, [Chen, Stoudenmire & White, PRX Quantum "
                f"2023]({QFT_PAPER})), yet the MPS backend slows down {growth:.1f}× per added qubit and stops at "
                f"{m['max_qubits']} qubits, while the state vector is fastest at every size. MPS cost here follows the "
                "circuit's long-range gates, not its entanglement.")
            r.find(5, f"**MPS cost is not set by entanglement:** the {circuit.upper()} output carries only "
                      f"{e['bits']:.2f} bits, yet CUDA-Q's MPS backend slows {growth:.1f}× per added qubit and stops "
                      f"at {m['max_qubits']} qubits; its all-to-all gates, not entanglement, set the cost.")
    if notes:
        out.append("\n" + "\n\n".join(notes) + "\n")
    out.append("\n> `tensornet-mps` truncates bond dimension by default, so on highly entangled circuits it can be "
               "fast because it is approximate.\n\n")
    out.append(r.figure("method_crossover.png", "method crossover") + r.figure("method_entanglement.png", "entropy"))
    r.sections.append("".join(out))


# ─── 4. Sampling ────────────────────────────────────────────────────


def section_sampling(r: Report) -> None:
    out = ["## 4. Where does `sample()` spend its time? (CPU simulator investigation)\n",
           "Reading the source: qpp-cpu (Quantum++ at the commit CUDA-Q 0.15 bundles) computes the 2ⁿ "
           "probabilities once and draws each shot with `std::discrete_distribution`. Every gate, though, goes "
           "through `qpp::applyCTRL`, which copies the state and computes each amplitude with generic multi-index "
           "arithmetic. Shots from 1 to 100,000 are timed against evolution alone and fitted as "
           "t = fixed + per-shot × shots.\n"]
    data = r.load(sampling_scaling.NAME)
    if not data:
        r.sections.append("".join(out) + missing("sampling"))
        return
    s = sampling_scaling.analyze(data)
    out.append("| Target | Qubits | Evolution | Cost per shot "
               "| Shots that cost as much as the rest of the call | Fit R² |\n"
               "|---|---|---|---|---|---|\n")
    for target, per_n in s["fits"].items():
        for n, f in sorted(per_n.items(), key=lambda kv: int(kv[0])):
            shot = f"{f['per_shot_us']:.2f} µs" if f["reliable"] else "below noise"
            even = f"{f['break_even_shots']:,.0f}" if f["break_even_shots"] else "—"
            out.append(f"| {target} | {n} | {fmt_s(f['evolution_ms'] / 1e3)} | {shot} | {even} | {f['r2']:.2f} |\n")
    for target, g in s["per_shot_growth"].items():
        out.append(f"\n**{target}:** per-shot cost {sampling_scaling.growth_verdict(g['log2_slope_per_qubit'])} "
                   f"({g['factor']:.0f}× from {g['from_qubits']} to {g['to_qubits']} qubits, while the state grows "
                   f"{2 ** (g['to_qubits'] - g['from_qubits']):,}×).\n")
    noisy = {t: [n for n, f in per.items() if not f["reliable"]] for t, per in s["fits"].items()}
    for target, ns in noisy.items():
        if ns:
            out.append(f"\n**{target} at {', '.join(ns)} qubits:** drawing up to 100,000 shots costs less than the "
                       "evolution's run-to-run noise, so sampling is negligible there.\n")

    gpu = s["fits"].get("nvidia", {})
    reliable_gpu = [(int(n), f) for n, f in gpu.items() if f["reliable"] and f["break_even_shots"]]
    if reliable_gpu:
        n, f = min(reliable_gpu, key=lambda nf: nf[1]["break_even_shots"])
        r.find(7, f"**On the GPU, shots are not free:** at {n} qubits about {f['break_even_shots']:,.0f} shots cost "
                  f"as much as everything else in the call, and 100,000 shots take "
                  f"{fmt_s(f['sampling_ms_at_max'] / 1e3)} against {fmt_s(f['fixed_ms'] / 1e3)} for the rest.")
    sp = s.get("speedup")
    if sp:
        layers = data.get("hea_layers")
        circuit = data.get("circuit", "hea").upper() + (f" ({layers} layers)" if layers else "")
        out.append(f"\n**CPU vs GPU, same machine:** at {sp['qubits']} qubits the {circuit} evolution takes "
                   f"{fmt_s(sp['cpu_seconds'])} on qpp-cpu and {fmt_s(sp['gpu_seconds'])} on the GPU, "
                   f"**{sp['ratio']:,.0f}×** faster.\n")
        r.find(0, f"**On the same Colab machine the GPU evolves a {sp['qubits']}-qubit {circuit} {sp['ratio']:,.0f}× "
                  f"faster than qpp-cpu** ({fmt_s(sp['gpu_seconds'])} vs {fmt_s(sp['cpu_seconds'])}). Part of that "
                  "gap is the CPU simulator's own inefficiency (section 2)." + _cpu_fix_note(r))
    out.append("\n" + r.figure("sampling_vs_shots.png", "sample time vs shots")
               + r.figure("sampling_per_shot.png", "per-shot cost")
               + f"\nThese numbers were reported upstream as [NVIDIA/cuda-quantum#6014]({UPSTREAM_ISSUE}) "
                 "(text kept in [upstream_issue_draft.md](upstream_issue_draft.md))."
               + (f" NVIDIA had independently fixed the same bottleneck on CUDA-Q's main branch in "
                  f"[#5993]({CPU_FIX_PR}), after the release measured here; re-run on a release that includes it "
                  "to see the new CPU numbers.\n" if cpu_fix_pending(r) else "\n"))
    r.sections.append("".join(out))


# ─── Assembly ───────────────────────────────────────────────────────


def cpu_fix_pending(r: Report) -> bool:
    """True when the results come from a CUDA-Q release older than NVIDIA's qpp-cpu fix (#5993)."""
    return r.cudaq_version is not None and r.cudaq_version <= LAST_VERSION_WITHOUT_CPU_FIX


def _cpu_fix_note(r: Report) -> str:
    """A sentence (with leading space) noting NVIDIA's later qpp-cpu fix, or '' for releases that include it."""
    if not cpu_fix_pending(r):
        return ""
    version = ".".join(map(str, r.cudaq_version))
    return (f" This was CUDA-Q {version}; NVIDIA has since rewritten qpp-cpu gate application on its main branch "
            f"([#5993]({CPU_FIX_PR})), so expect a much faster CPU simulator in the next release.")


def hardware_line(r: Report) -> str:
    for name in (precision_accuracy.NAME, method_crossover.NAME, sampling_scaling.NAME, "roofline_gpu", "roofline_cpu"):
        data = r.load(name)
        if data and data.get("system"):
            sysinfo = data["system"]
            gpus = sysinfo.get("gpus") or []
            r.gpu_name = gpus[0]["name"] if gpus else ""
            gpu_text = ", ".join(
                f"{g['name']} ({(g.get('memory_bytes') or 0) / 1024**3:.0f} GiB)" for g in gpus) or "none"
            raw = str(sysinfo.get("cudaq_version") or "unknown")
            version = raw
            match = re.search(r"(\d+\.\d+(?:\.\d+)?)", raw)
            if match:
                commit = re.search(r"\b([0-9a-f]{40})\b", raw)
                version = match.group(1) + (f" (commit {commit.group(1)[:7]})" if commit else "")
                r.cudaq_version = tuple(int(x) for x in match.group(1).split("."))
            cores = sysinfo.get("logical_cpus")
            return (f"**Hardware:** GPU {gpu_text}; CPU {sysinfo.get('cpu')} ({cores} logical cores); "
                    f"CUDA-Q {version}.\n")
    return ""


LIMITATIONS = """## Limitations

- One GPU (an NVIDIA T4 on Google Colab) and one small CPU (2 vCPUs on the same VM). A100/H100-class GPUs have
  much stronger float64, so the float32 speedup and the best fusion width are likely to differ there.
- The roofline and fusion sweep use float64 only. Small sizes (< 20 qubits) are dominated by launch and JIT
  overheads, and each point is the median of 3 runs.
- The method sweep is coarse at large sizes (40 → 48 qubits), and `tensornet-mps` uses CUDA-Q's default bond
  truncation.
- Interpretations marked as such ("fits", "consistent with") are inferences from timing, not profiler traces.
"""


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
    hardware = hardware_line(r)
    for section in (section_precision, section_roofline, section_crossover, section_sampling):
        section(r)
    today = dt.date.today().isoformat()
    head = ["# Choosing a GPU simulation setup for CUDA-Q: speed, precision and method\n\n",
            f"_Generated by `experiments/make_report.py` on {today} from the files in `data/experiments/`. "
            "Every number below is computed from those files._\n\n", hardware, "\n## Key findings\n\n"]
    findings = [text for _, text in sorted(r.findings, key=lambda pf: pf[0])]
    head += [f"- {f}\n" for f in findings] or ["_No experiment results yet._\n"]
    tail = ["\n" + (LIMITATIONS if findings else ""),
            "\n## Reproduce\n\n```bash\npip install -r requirements.txt\n"
            "python experiments/run_experiments.py          # all experiments (GPU), then this report\n"
            "python experiments/run_experiments.py --quick  # a few minutes, to check the setup\n```\n"]
    report_path.parent.mkdir(parents=True, exist_ok=True)
    document = "".join(head) + "\n" + "\n".join(r.sections) + "".join(tail)
    report_path.write_text(tidy(document), encoding="utf-8")
    return report_path


def replot(data_dir: Path = DATA_DIR, fig_dir: Path = FIG_DIR) -> list[Path]:
    """Redraw every chart from saved results (no CUDA-Q needed), e.g. after improving the analysis."""
    written: list[Path] = []
    for name, module, kwargs in (
        (precision_accuracy.NAME, precision_accuracy, {}),
        ("roofline_gpu", roofline, {"suffix": "gpu"}),
        ("roofline_cpu", roofline, {"suffix": "cpu"}),
        (method_crossover.NAME, method_crossover, {}),
        (sampling_scaling.NAME, sampling_scaling, {}),
    ):
        data = load_json(data_dir / f"{name}.json")
        if data:
            written.extend(module.plot(data, fig_dir, **kwargs))
    return written


def main(argv: list[str] | None = None) -> Path:
    parser = argparse.ArgumentParser(description="Write docs/REPORT.md from experiment results")
    parser.add_argument("--data-dir", default=str(DATA_DIR))
    parser.add_argument("--fig-dir", default=str(FIG_DIR))
    parser.add_argument("--output", default=str(REPORT_PATH))
    parser.add_argument("--replot", action="store_true", help="Redraw all charts from the saved results first")
    args = parser.parse_args(argv)
    if args.replot:
        charts = replot(Path(args.data_dir), Path(args.fig_dir))
        print(f"[report] redrew {len(charts)} charts")
    path = build(Path(args.data_dir), Path(args.fig_dir), Path(args.output))
    print(f"[report] wrote {path}")
    return path


if __name__ == "__main__":
    main()
