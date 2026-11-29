"""
Interactive dashboard for benchmark results.

    streamlit run dashboard/app.py
"""

import glob
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

# Make the project root and benchmarks/ importable no matter where streamlit is started from.
PROJECT_ROOT = Path(__file__).resolve().parent.parent
for _path in (PROJECT_ROOT, PROJECT_ROOT / "benchmarks"):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

from bench_core import format_bytes  # noqa: E402

from utils import (  # noqa: E402
    STATISTICS,
    circuit_title,
    color_for,
    extract_std,
    extract_value,
    gates_per_second,
    is_legacy,
    mode_label,
    parse_result_keys,
    pick_baseline,
    speedup_series,
    target_label,
    target_series,
)


def hex_to_rgba(hex_color: str, alpha: float = 0.15) -> str:
    """Convert ``#RRGGBB`` to an ``rgba()`` string with the given alpha."""
    hex_color = hex_color.lstrip("#")
    r, g, b = int(hex_color[0:2], 16), int(hex_color[2:4], 16), int(hex_color[4:6], 16)
    return f"rgba({r},{g},{b},{alpha})"


st.set_page_config(page_title="Quantum Benchmark Dashboard", layout="wide", page_icon="⚛️")
st.title("⚛️ Quantum Emulation Performance Dashboard")
st.markdown("CPU vs GPU scaling of CUDA-Q simulators across circuits, precisions and run modes.")

# ─── Load result files ──────────────────────────────────────────────
DATA_DIR = PROJECT_ROOT / "data"
json_files = sorted(glob.glob(str(DATA_DIR / "*.json")))

if not json_files:
    st.error(f"No JSON benchmark data found in {DATA_DIR}. Run `python benchmarks/hybrid_scaling_test.py` first.")
    st.stop()

datasets = {}
for file in json_files:
    try:
        with open(file, encoding="utf-8") as fh:
            datasets[Path(file).name] = json.load(fh)
    except (OSError, json.JSONDecodeError) as exc:
        st.warning(f"Failed to load {file}: {exc}")

if not datasets:
    st.error("No valid data loaded.")
    st.stop()

# ─── Sidebar ────────────────────────────────────────────────────────
st.sidebar.header("Filter Settings")
selected_file = st.sidebar.selectbox("Result file", list(datasets))
active = datasets[selected_file]
results = active.get("results", {})
metadata = active.get("metadata", {})

circuits, targets = parse_result_keys(results)
circuits, targets = sorted(circuits), sorted(targets)
selected_circuits = st.sidebar.multiselect("Circuits", circuits, default=circuits)
selected_targets = st.sidebar.multiselect("Targets", targets, default=targets)
stat = st.sidebar.radio(
    "Statistic", STATISTICS, horizontal=True,
    help="Median is robust to the occasional slow trial; min approximates best-case latency.",
)

st.sidebar.markdown("---")
st.sidebar.subheader("Run")
st.sidebar.text(f"Mode: {mode_label(metadata)}")
st.sidebar.text(f"Precision requested: {metadata.get('precision', 'N/A')}")
st.sidebar.text(f"Trials: {metadata.get('num_trials', 'N/A')}")
if metadata.get("timestamp"):
    when = datetime.fromtimestamp(metadata["timestamp"], tz=timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    st.sidebar.text(f"Recorded: {when}")

filtered_payload = {
    "metadata": metadata,
    "results": {
        f"{t}_{c}": results[f"{t}_{c}"]
        for c in selected_circuits for t in selected_targets if f"{t}_{c}" in results
    },
}
st.sidebar.download_button(
    label="📥 Download filtered JSON",
    data=json.dumps(filtered_payload, indent=2),
    file_name=f"{Path(selected_file).stem}_filtered.json",
    mime="application/json",
)

if is_legacy(metadata):
    st.warning(
        "This file was recorded before precision tracking was added. Older versions of this suite never "
        "passed a precision option to the `nvidia` target, so GPU runs used CUDA-Q's default **float32** "
        "whatever the label says, while `qpp-cpu` is always float64. Re-run the benchmark for a fair comparison."
    )

if not selected_circuits or not selected_targets:
    st.info("Select at least one circuit and one target.")
    st.stop()

trials_str = f", {stat} of {metadata.get('num_trials')} trials" if metadata.get("num_trials") else ""
tab_charts, tab_speedup, tab_data, tab_run = st.tabs(
    ["📈 Scaling Charts", "🚀 Speedup Comparison", "📋 Data Table", "🖥️ Run Details"]
)

# ─── Tab 1: Scaling charts ──────────────────────────────────────────
with tab_charts:
    for circuit in selected_circuits:
        st.subheader(f"Circuit Analysis: {circuit_title(circuit, metadata)}")
        keys = [f"{t}_{circuit}" for t in selected_targets if f"{t}_{circuit}" in results]
        if not keys:
            st.warning(f"No data for circuit {circuit} with the selected targets.")
            continue

        fig = go.Figure()
        for idx, key in enumerate(keys):
            target = key.rsplit("_", 1)[0]
            qubits, centers, lows, highs = target_series(results[key], stat)
            color = color_for(target, idx)
            fig.add_trace(go.Scatter(
                x=qubits, y=centers, mode="lines+markers", name=target_label(metadata, key),
                line={"color": color, "width": 2}, marker={"size": 8},
                hovertemplate="<b>%{x} qubits</b><br>Latency: %{y:.6f}s<extra></extra>",
            ))
            if any(h > lo for lo, h in zip(lows, highs, strict=True)):
                fig.add_trace(go.Scatter(
                    x=qubits + qubits[::-1], y=highs + lows[::-1], fill="toself",
                    fillcolor=hex_to_rgba(color, 0.15), line={"color": "rgba(0,0,0,0)"},
                    showlegend=False, hoverinfo="skip",
                ))

        fig.update_layout(
            yaxis_type="log", xaxis_title="Qubits", yaxis_title="Latency per circuit (s)",
            title=f"Scaling ({mode_label(metadata)}{trials_str})", template="plotly_dark",
            hovermode="x unified",
            legend={"orientation": "h", "yanchor": "bottom", "y": 1.02, "xanchor": "right", "x": 1},
        )
        st.plotly_chart(fig, key=f"chart_{circuit}")

# ─── Tab 2: Speedup ─────────────────────────────────────────────────
with tab_speedup:
    st.subheader("GPU Speedup over CPU Baseline")
    baseline = pick_baseline(selected_targets)
    gpu_targets = [t for t in selected_targets if "cpu" not in t.lower()]

    if baseline is None:
        st.info("Select a CPU target (e.g. `qpp-cpu`) to use as the baseline.")
    elif not gpu_targets:
        st.info("Select at least one GPU target to compare against the CPU baseline.")
    else:
        for circuit in selected_circuits:
            baseline_key = f"{baseline}_{circuit}"
            if baseline_key not in results:
                continue
            fig = go.Figure()
            for idx, gpu in enumerate(gpu_targets):
                gpu_key = f"{gpu}_{circuit}"
                if gpu_key not in results:
                    continue
                qubits, ratios = speedup_series(results[baseline_key], results[gpu_key], stat)
                if not qubits:
                    continue
                fig.add_trace(go.Bar(
                    x=[str(q) for q in qubits], y=ratios, name=target_label(metadata, gpu_key),
                    marker_color=color_for(gpu, idx + 1),
                    text=[f"{r:,.0f}×" if r >= 10 else f"{r:.1f}×" for r in ratios], textposition="outside",
                    hovertemplate="<b>%{x} qubits</b><br>Speedup: %{y:.2f}×<extra></extra>",
                ))
            fig.add_hline(y=1.0, line_dash="dash", line_color="gray", annotation_text="Break-even (1×)")
            fig.update_layout(
                xaxis_title="Qubits", yaxis_title=f"Speedup vs {baseline} (×)", yaxis_type="log",
                title=f"Speedup: {circuit_title(circuit, metadata)} ({mode_label(metadata)}{trials_str})",
                template="plotly_dark", barmode="group",
                legend={"orientation": "h", "yanchor": "bottom", "y": 1.02, "xanchor": "right", "x": 1},
            )
            st.plotly_chart(fig, key=f"speedup_{circuit}")

# ─── Tab 3: Data table ──────────────────────────────────────────────
with tab_data:
    st.subheader("Raw Benchmark Data")
    rows = []
    for circuit in selected_circuits:
        for target in selected_targets:
            key = f"{target}_{circuit}"
            for qubit_str, val in results.get(key, {}).items():
                row = {
                    "Circuit": circuit_title(circuit, metadata),
                    "Target": target_label(metadata, key),
                    "Qubits": int(qubit_str),
                    f"{stat.capitalize()} (s)": extract_value(val, stat),
                    "Std (s)": extract_std(val),
                }
                if isinstance(val, dict):
                    row["Mean (s)"] = val.get("mean")
                    row["Min (s)"] = val.get("min")
                    row["Max (s)"] = val.get("max")
                    row["Trials"] = len(val.get("raw", []))
                    if "state_bytes" in val:
                        row["State size"] = format_bytes(val["state_bytes"])
                    if "gates" in val:
                        row["Gates"] = val["gates"]["total"]
                        row["Gates/s"] = gates_per_second(val, stat)
                rows.append(row)

    if rows:
        df = pd.DataFrame(rows).sort_values(["Circuit", "Target", "Qubits"])
        st.dataframe(df, hide_index=True)
        st.download_button(
            label="📥 Download table as CSV",
            data=df.to_csv(index=False),
            file_name=f"{Path(selected_file).stem}_table.csv",
            mime="text/csv",
        )
    else:
        st.info("No data for the current selection.")

# ─── Tab 4: Run details ─────────────────────────────────────────────
with tab_run:
    st.subheader("Run Details")
    system = metadata.get("system") or {}
    if system:
        st.json(system)
    else:
        st.info("This file does not record system information.")

    target_info = metadata.get("targets") or {}
    if target_info:
        st.markdown("**What actually ran per target**")
        st.dataframe(
            pd.DataFrame([{"Key": k, **v} for k, v in sorted(target_info.items())]),
            hide_index=True,
        )
    for item in metadata.get("skipped") or []:
        where = item.get("target", "?") + (f" / {item['circuit']}" if item.get("circuit") else "")
        st.warning(f"Skipped {where}: {item.get('reason')}")
