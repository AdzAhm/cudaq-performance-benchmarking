import glob
import json
import sys
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

# Ensure project root is importable (handles running from any cwd)
PROJECT_ROOT = str(Path(__file__).resolve().parent.parent)
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from utils import (
    COLORS,
    extract_std,
    extract_value,
    extract_values,
    parse_result_keys,
)


def hex_to_rgba(hex_color: str, alpha: float = 0.15) -> str:
    """Convert a hex color string to an rgba() string with the given alpha."""
    hex_color = hex_color.lstrip('#')
    r, g, b = int(hex_color[0:2], 16), int(hex_color[2:4], 16), int(hex_color[4:6], 16)
    return f"rgba({r},{g},{b},{alpha})"

# Page config
st.set_page_config(page_title="Quantum Benchmark Dashboard", layout="wide", page_icon="⚛️")

st.title("⚛️ Quantum Emulation Performance Dashboard")
st.markdown("Analyze CPU vs GPU vs Multi-GPU scaling across different quantum circuits and precisions.")

# Load datasets using robust path resolution
DATA_DIR = str(Path(__file__).resolve().parent.parent / "data")
json_files = glob.glob(str(Path(DATA_DIR) / "*.json"))

if not json_files:
    st.error(f"No JSON benchmark data found in {DATA_DIR}/ directory. Please run the benchmarks first.")
    st.stop()

# Parse data
all_data = []
for file in json_files:
    try:
        with open(file, 'r') as f:
            data = json.load(f)
            precision = data.get("metadata", {}).get("precision", "Unknown")
            all_data.append({"file": file, "data": data, "precision": precision})
    except Exception as e:  # noqa: BLE001
        st.warning(f"Failed to load {file}: {e}")

if not all_data:
    st.error("No valid data loaded.")
    st.stop()

# Sidebar controls
st.sidebar.header("Filter Settings")
selected_precision = st.sidebar.selectbox("Select Precision", [d["precision"] for d in all_data])

# Extract active dataset
active_dataset = next(d["data"] for d in all_data if d["precision"] == selected_precision)
results = active_dataset.get("results", {})
metadata = active_dataset.get("metadata", {})

# Parse circuits and targets using shared utility
circuits, targets = parse_result_keys(results)
circuits = sorted(circuits)
targets = sorted(targets)

selected_circuits = st.sidebar.multiselect("Select Circuits", circuits, default=circuits)
selected_targets = st.sidebar.multiselect("Select Targets", targets, default=targets)

# Metadata display
st.sidebar.markdown("---")
st.sidebar.subheader("Metadata")
st.sidebar.text(f"Shots: {metadata.get('shots')}")
st.sidebar.text(f"Trials: {metadata.get('num_trials', 'N/A')}")
st.sidebar.text(f"Evolution Only: {metadata.get('evolution_only')}")
st.sidebar.text(f"Noise Probability: {metadata.get('noise_probability')}")

# Download filtered JSON
st.sidebar.markdown("---")
filtered_payload = {"metadata": metadata, "results": {}}
for circuit in selected_circuits:
    for target in selected_targets:
        key = f"{target}_{circuit}"
        if key in results:
            filtered_payload["results"][key] = results[key]

st.sidebar.download_button(
    label="📥 Download Filtered JSON",
    data=json.dumps(filtered_payload, indent=2),
    file_name=f"benchmark_{selected_precision}_filtered.json",
    mime="application/json",
)

if not selected_circuits or not selected_targets:
    st.info("Please select at least one circuit and one target.")
    st.stop()

# ─── Tabs ───────────────────────────────────────────────────────────
tab_charts, tab_speedup, tab_data = st.tabs(["📈 Scaling Charts", "🚀 Speedup Comparison", "📋 Data Table"])

trials_str = f", {metadata.get('num_trials')} trials" if metadata.get('num_trials') else ""

# ─── Tab 1: Scaling Charts (Plotly) ─────────────────────────────────
with tab_charts:
    for circuit in selected_circuits:
        st.subheader(f"Circuit Analysis: {circuit.upper()}")

        # Extract data for this circuit
        circuit_data = {}
        for target in selected_targets:
            key = f"{target}_{circuit}"
            if key in results:
                circuit_data[target] = results[key]

        if not circuit_data:
            st.warning(f"No data available for circuit {circuit} with selected targets.")
            continue

        # Find common qubits
        qubit_sets = [{int(k) for k in data} for data in circuit_data.values()]
        common_qubits = sorted(set.intersection(*qubit_sets))

        if not common_qubits:
            st.warning(f"No overlapping qubit counts for circuit {circuit}.")
            continue

        fig = go.Figure()

        for idx, target in enumerate(selected_targets):
            if target in circuit_data:
                means, stds = extract_values(circuit_data[target], common_qubits)
                color = COLORS[idx % len(COLORS)]

                fig.add_trace(go.Scatter(
                    x=common_qubits, y=means,
                    mode='lines+markers',
                    name=target,
                    line={'color': color, 'width': 2},
                    marker={'size': 8},
                    hovertemplate="<b>%{x} qubits</b><br>Latency: %{y:.6f}s<extra></extra>",
                ))

                # Add shaded confidence band if std data is present
                if any(s > 0 for s in stds):
                    upper = [m + s for m, s in zip(means, stds)]
                    lower = [m - s for m, s in zip(means, stds)]
                    fig.add_trace(go.Scatter(
                        x=common_qubits + common_qubits[::-1],
                        y=upper + lower[::-1],
                        fill='toself',
                        fillcolor=hex_to_rgba(color, 0.15),
                        line={'color': 'rgba(0,0,0,0)'},
                        showlegend=False,
                        hoverinfo='skip',
                    ))

        fig.update_layout(
            yaxis_type="log",
            xaxis_title="Qubits",
            yaxis_title="Execution Latency (Seconds)",
            title=f"Scaling Performance ({selected_precision}{trials_str})",
            template="plotly_dark",
            hovermode="x unified",
            legend={'orientation': "h", 'yanchor': "bottom", 'y': 1.02, 'xanchor': "right", 'x': 1},
        )

        st.plotly_chart(fig, use_container_width=True, key=f"chart_{circuit}")

# ─── Tab 2: Speedup Comparison ──────────────────────────────────────
with tab_speedup:
    st.subheader("GPU Speedup over CPU Baseline")

    # Identify the CPU baseline target
    cpu_targets = [t for t in selected_targets if "cpu" in t.lower()]
    gpu_targets = [t for t in selected_targets if t not in cpu_targets]

    if not cpu_targets:
        st.info("No CPU target selected — speedup requires a CPU baseline (e.g. `qpp-cpu`).")
    elif not gpu_targets:
        st.info("No GPU target selected — speedup requires at least one non-CPU target.")
    else:
        baseline = cpu_targets[0]

        for circuit in selected_circuits:
            baseline_key = f"{baseline}_{circuit}"
            if baseline_key not in results:
                continue

            baseline_data = results[baseline_key]

            fig = go.Figure()
            for idx, gpu in enumerate(gpu_targets):
                gpu_key = f"{gpu}_{circuit}"
                if gpu_key not in results:
                    continue

                gpu_data = results[gpu_key]
                qubit_sets = [
                    {int(k) for k in baseline_data},
                    {int(k) for k in gpu_data},
                ]
                common_qubits = sorted(set.intersection(*qubit_sets))

                if not common_qubits:
                    continue

                cpu_means = [extract_value(baseline_data[str(q)]) for q in common_qubits]
                gpu_means = [extract_value(gpu_data[str(q)]) for q in common_qubits]
                speedups = [c / g if g > 0 else 0 for c, g in zip(cpu_means, gpu_means)]

                color = COLORS[(idx + 1) % len(COLORS)]
                fig.add_trace(go.Bar(
                    x=[str(q) for q in common_qubits],
                    y=speedups,
                    name=f"{gpu} vs {baseline}",
                    marker_color=color,
                    hovertemplate="<b>%{x} qubits</b><br>Speedup: %{y:.2f}×<extra></extra>",
                ))

            fig.add_hline(y=1.0, line_dash="dash", line_color="gray",
                          annotation_text="Break-even (1×)")

            fig.update_layout(
                xaxis_title="Qubits",
                yaxis_title=f"Speedup vs {baseline} (×)",
                title=f"Speedup — {circuit.upper()} ({selected_precision}{trials_str})",
                template="plotly_dark",
                barmode="group",
                legend={'orientation': "h", 'yanchor': "bottom", 'y': 1.02, 'xanchor': "right", 'x': 1},
            )

            st.plotly_chart(fig, use_container_width=True, key=f"speedup_{circuit}")

# ─── Tab 3: Data Table ──────────────────────────────────────────────
with tab_data:
    st.subheader("Raw Benchmark Data")

    rows = []
    for circuit in selected_circuits:
        for target in selected_targets:
            key = f"{target}_{circuit}"
            if key not in results:
                continue
            for qubit_str, val in results[key].items():
                row = {
                    "Circuit": circuit.upper(),
                    "Target": target,
                    "Qubits": int(qubit_str),
                    "Mean (s)": extract_value(val),
                    "Std (s)": extract_std(val),
                }
                if isinstance(val, dict):
                    row["Median (s)"] = val.get("median", "—")
                    row["Min (s)"] = val.get("min", "—")
                    row["Trials"] = len(val.get("raw", []))
                rows.append(row)

    if rows:
        df = pd.DataFrame(rows).sort_values(["Circuit", "Target", "Qubits"])
        st.dataframe(df, use_container_width=True, hide_index=True)

        # Download as CSV
        csv = df.to_csv(index=False)
        st.download_button(
            label="📥 Download Table as CSV",
            data=csv,
            file_name=f"benchmark_{selected_precision}_table.csv",
            mime="text/csv",
        )
    else:
        st.info("No data to display for the current selection.")
