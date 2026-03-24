"""
Visualize Intel HEX Pipeline results for a single asset.
Produces a multi-panel figure with:
  - Sensor time series with anomaly window highlighted
  - Decision tree explanation plots (decoded from base64)
  - FMEA agent verdicts
"""

import os
import sys
import json
import warnings
import base64
import io
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import matplotlib.image as mpimg
from matplotlib.patches import FancyBboxPatch
from datetime import datetime, timedelta
from dotenv import load_dotenv

load_dotenv(os.path.join(os.path.dirname(__file__), ".env"))
warnings.filterwarnings("ignore")

sys.path.insert(0, r"C:\Users\CaioBorges\_pgms\_Notebooks\Intel\Agents\agentic_feng")

from lighthouse_ml.master.config import config
from lighthouse_ml.master.config.default import default_timezone
from lighthouse_ml.feature_eng.pandas_transformer import pandas_transformer
from sklearn.tree import DecisionTreeClassifier
from intel.data import IntelInputData
from intel.models import IntelMLAnalysis
from intel.models.explainer.trees import DecisionTreeExplainerWSAPI
from intel.agents import AgentsGraph
from intel.agents.base.data_models import AgentSpec, PromptLocation
from intel.agents.failure_mode import (
    FailureModeClassificationResult,
    FMEAAgent,
    should_stop_fmea,
)
from intel.utils.agents.helpers import get_langfuse_client
from agentic_feature_engineering import AgenticFeatureStep, FeatureProposal


# ── Preprocessing ──────────────────────────────────────────────────────────

@pandas_transformer
def replace_inf_with_nan(df):
    return df.replace([np.inf, -np.inf], np.nan)


@pandas_transformer
def select_running_data(df):
    status_cols = [col for col in df.columns if "Status - Changes" in col]
    if not status_cols:
        raise ValueError("No Status")
    status = status_cols[0]
    X = df.copy()
    valid_status = X[X[status].notnull()][status]
    first_value = valid_status.iloc[0]
    first_value_index = valid_status.index[0]
    prev_value = 1 if first_value == 0 else 0
    X["equip_status"] = X[status]
    X.loc[:first_value_index, "equip_status"] = prev_value
    df_on = X[X["equip_status"] == 1].copy()
    return df_on.drop(columns=["equip_status"])


# ── Helper functions ───────────────────────────────────────────────────────

def decode_base64_image(b64_string):
    """Decode a base64 string to a matplotlib-compatible image array."""
    if not b64_string:
        return None
    if b64_string.startswith("data:image"):
        b64_string = b64_string.split(",", 1)[1]
    img_bytes = base64.b64decode(b64_string)
    return mpimg.imread(io.BytesIO(img_bytes), format="png")


def short_col_name(col):
    """Shorten column name: 'Temperature - Cold Side Inlet [MV27_TI-1110-09]' -> 'Cold Side Inlet Temp'"""
    # Remove tag in brackets
    name = col.split("[")[0].strip()
    # Remove 'Equipment Status - Changes' prefix
    if "Status" in name:
        return None
    return name


# ── Run pipeline ───────────────────────────────────────────────────────────

def run_pipeline():
    """Run the full pipeline and return (sensor_data, results)."""
    root_url = config["context_loader"]["jarvis_url"]
    api_key = config["context_loader"]["jarvis_api_key"]
    end_date = datetime.now(tz=default_timezone)
    start_date = end_date - timedelta(days=315)
    asset = "MV27-HZZ-1110A (CRUDE x CRUDE)"

    with open(
        r"C:\Users\CaioBorges\_pgms\_Notebooks\Intel\Agents\agentic_feng\approved_hx_features.json"
    ) as f:
        cfg = json.load(f)
    features = [FeatureProposal(**feat) for feat in cfg[asset]]
    feat_step = AgenticFeatureStep(features)

    steps = [
        ("only_running", select_running_data()),
        ("agentic_features", feat_step),
        ("remove_infinity", replace_inf_with_nan()),
    ]
    iid = IntelInputData(
        assets_list=[asset],
        start_date=start_date,
        end_date=end_date,
        window="6h",
        pipeline_steps=steps,
        loader="workspace_api",
        workspace_api_key=api_key,
        workspace_api_url=root_url,
    )

    sensor_data = iid.sensor_data.copy()

    models = {"dtree": DecisionTreeClassifier()}
    explainers = {"dtree": DecisionTreeExplainerWSAPI()}
    hyperparams = {
        "dtree": {"max_depth": 2, "min_impurity_decrease": 0.015, "random_state": 42}
    }
    ml = IntelMLAnalysis(
        input_data=iid,
        models=models,
        explainers=explainers,
        is_online={"dtree": True},
        hyperparams=hyperparams,
    )
    ac = ml.run()

    # Agent
    langfuse_client = get_langfuse_client()
    fmea_agent_spec = AgentSpec(
        agent_name="fmea_agent",
        agent_description="FMEA classifier",
        agent_version="0.1.0",
        prompt_location=PromptLocation.LANGFUSE,
        prompt_name="hex_fm_identification",
        prompt_path="oil_system/hex_fm_identification",
        prompt_label="production",
        tools=[],
        model_name="gpt-4.1-mini",
        output_format=FailureModeClassificationResult,
        stopping_condition=should_stop_fmea,
    )
    fmea_agent = FMEAAgent(
        agent_spec=fmea_agent_spec, langfuse_client=langfuse_client
    )
    graph = AgentsGraph.build(
        name="HEX_Analysis_Graph",
        agents=[fmea_agent],
        langfuse_client=langfuse_client,
    )

    results = []
    for ctx in ac:
        if ctx.model_results[0].scores["precision"] > 0.8:
            result = graph.run(ctx)
            results.append(result)

    return sensor_data, results, asset


# ── Visualization ──────────────────────────────────────────────────────────

def visualize(sensor_data, results, asset_name):
    """Create a comprehensive visualization dashboard."""

    n_results = len(results)
    if n_results == 0:
        print("No anomalies to visualize.")
        return

    # ── Color scheme ───────────────────────────────────────────────────
    BG = "#0e1117"
    PANEL_BG = "#1a1d23"
    TEXT = "#e0e0e0"
    ACCENT = "#5b9bd5"
    RED = "#e74c3c"
    GREEN = "#2ecc71"
    ORANGE = "#f39c12"
    GRID = "#2a2d35"

    # ── Prepare data ───────────────────────────────────────────────────
    # Get anomaly start (same for all results in this run)
    anomaly_start = pd.Timestamp(results[0].anomaly_start)

    # Separate raw sensors from engineered features
    raw_cols = [c for c in sensor_data.columns if "[" in c and short_col_name(c)]
    eng_cols = [c for c in sensor_data.columns if "[" not in c and "Status" not in c]

    # ── Figure layout ──────────────────────────────────────────────────
    # Row 0: Raw sensor time series
    # Row 1: Engineered features time series
    # Rows 2+: One row per anomaly result (explanation plot + FMEA card)
    n_rows = 2 + n_results
    fig = plt.figure(figsize=(22, 5 * n_rows), facecolor=BG)
    fig.suptitle(
        f"Intel HEX Pipeline Results — {asset_name}",
        fontsize=22,
        fontweight="bold",
        color=TEXT,
        y=0.995,
    )

    gs = gridspec.GridSpec(
        n_rows, 2,
        figure=fig,
        height_ratios=[1.2, 1.2] + [1.0] * n_results,
        width_ratios=[3, 1],
        hspace=0.35,
        wspace=0.15,
    )

    # ── Row 0: Raw sensor time series ──────────────────────────────────
    ax_raw = fig.add_subplot(gs[0, :])
    ax_raw.set_facecolor(PANEL_BG)

    colors_raw = plt.cm.Set2(np.linspace(0, 1, len(raw_cols)))
    for i, col in enumerate(raw_cols):
        label = short_col_name(col)
        # Normalize each sensor to 0-1 range for overlay
        s = sensor_data[col].dropna()
        if s.max() != s.min():
            s_norm = (s - s.min()) / (s.max() - s.min())
        else:
            s_norm = s * 0
        ax_raw.plot(s_norm.index, s_norm.values, label=label, color=colors_raw[i],
                    alpha=0.8, linewidth=1.2)

    ax_raw.axvline(anomaly_start, color=RED, linestyle="--", linewidth=2, label="Anomaly Start")
    ax_raw.axvspan(anomaly_start, sensor_data.index[-1], alpha=0.08, color=RED)
    ax_raw.set_title("Raw Sensors (normalized 0–1)", fontsize=14, color=TEXT, fontweight="bold", loc="left")
    ax_raw.legend(loc="upper left", fontsize=8, ncol=3, framealpha=0.3,
                  facecolor=PANEL_BG, edgecolor=GRID, labelcolor=TEXT)
    ax_raw.tick_params(colors=TEXT)
    ax_raw.set_ylabel("Normalized Value", color=TEXT)
    ax_raw.grid(True, color=GRID, alpha=0.3)
    for spine in ax_raw.spines.values():
        spine.set_color(GRID)

    # ── Row 1: Engineered features time series ─────────────────────────
    if eng_cols:
        ax_eng = fig.add_subplot(gs[1, :])
        ax_eng.set_facecolor(PANEL_BG)

        colors_eng = plt.cm.tab10(np.linspace(0, 1, len(eng_cols)))
        for i, col in enumerate(eng_cols):
            s = sensor_data[col].dropna()
            if s.max() != s.min():
                s_norm = (s - s.min()) / (s.max() - s.min())
            else:
                s_norm = s * 0
            ax_eng.plot(s_norm.index, s_norm.values, label=col, color=colors_eng[i],
                        alpha=0.9, linewidth=1.5)

        ax_eng.axvline(anomaly_start, color=RED, linestyle="--", linewidth=2)
        ax_eng.axvspan(anomaly_start, sensor_data.index[-1], alpha=0.08, color=RED)
        ax_eng.set_title("Engineered Features (normalized 0–1)", fontsize=14, color=TEXT,
                         fontweight="bold", loc="left")
        ax_eng.legend(loc="upper left", fontsize=9, framealpha=0.3,
                      facecolor=PANEL_BG, edgecolor=GRID, labelcolor=TEXT)
        ax_eng.tick_params(colors=TEXT)
        ax_eng.set_ylabel("Normalized Value", color=TEXT)
        ax_eng.grid(True, color=GRID, alpha=0.3)
        for spine in ax_eng.spines.values():
            spine.set_color(GRID)

    # ── Rows 2+: Anomaly results ──────────────────────────────────────
    for idx, res in enumerate(results):
        row = 2 + idx
        exp = res.model_results[0].model_explanation
        scores = res.model_results[0].scores
        fmea = next(
            (a["result"]["response"] for a in res.agents_execution if a.get("agent") == "fmea_agent"),
            {},
        )

        # Left: explanation plot from base64
        ax_plot = fig.add_subplot(gs[row, 0])
        ax_plot.set_facecolor(PANEL_BG)

        img = decode_base64_image(exp.explanation_plots_base64)
        if img is not None:
            ax_plot.imshow(img, aspect="auto")
            ax_plot.set_title(
                f"Category: {res.category_name}",
                fontsize=13, color=ACCENT, fontweight="bold", loc="left",
            )
        else:
            ax_plot.text(0.5, 0.5, "No explanation plot available",
                         ha="center", va="center", color=TEXT, fontsize=14,
                         transform=ax_plot.transAxes)
        ax_plot.axis("off")

        # Right: FMEA verdict card
        ax_card = fig.add_subplot(gs[row, 1])
        ax_card.set_facecolor(PANEL_BG)
        ax_card.axis("off")

        is_failure = fmea.get("is_failure_mode", False)
        status_color = GREEN if is_failure else RED
        status_label = "FAILURE CONFIRMED" if is_failure else "DROPPED"
        fm_name = fmea.get("failure_mode", "N/A")
        reasoning = fmea.get("reasoning", "")
        drop_reason = fmea.get("drop_reason", "")
        precision = scores.get("precision", 0)
        recall = scores.get("recall", 0)

        # Main attribute and causal
        main_attr = ", ".join(exp.main_attributes) if exp.main_attributes else "N/A"
        causal = exp.causal_analysis[0] if exp.causal_analysis else "N/A"

        # Build text block
        card_text = (
            f"Status: {status_label}\n"
            f"{'─' * 30}\n"
            f"Failure Mode:\n  {fm_name}\n\n"
            f"Key Sensor:\n  {main_attr}\n\n"
            f"Precision: {precision:.1%}  |  Recall: {recall:.1%}\n"
            f"{'─' * 30}\n"
            f"Reasoning:\n"
        )
        # Word-wrap reasoning to ~40 chars
        words = (reasoning or drop_reason).split()
        line = ""
        for w in words:
            if len(line) + len(w) > 38:
                card_text += f"  {line}\n"
                line = w
            else:
                line = f"{line} {w}" if line else w
        if line:
            card_text += f"  {line}\n"

        # Draw card background
        card_bg = FancyBboxPatch(
            (0.02, 0.02), 0.96, 0.96,
            boxstyle="round,pad=0.02",
            facecolor="#1e2530",
            edgecolor=status_color,
            linewidth=2,
            transform=ax_card.transAxes,
        )
        ax_card.add_patch(card_bg)

        # Status indicator dot
        ax_card.plot(
            0.08, 0.93, "o", color=status_color, markersize=10,
            transform=ax_card.transAxes,
        )
        ax_card.text(
            0.14, 0.93, status_label, color=status_color, fontsize=11,
            fontweight="bold", va="center", transform=ax_card.transAxes,
        )

        # Card body text
        ax_card.text(
            0.06, 0.82, card_text, color=TEXT, fontsize=8.5,
            va="top", ha="left", transform=ax_card.transAxes,
            fontfamily="monospace", linespacing=1.4,
        )

    # ── Save and show ──────────────────────────────────────────────────
    output_path = os.path.join(os.path.dirname(__file__), "pipeline_results.png")
    fig.savefig(output_path, dpi=150, bbox_inches="tight", facecolor=BG)
    print(f"\nDashboard saved to: {output_path}")
    plt.show()


# ── Main ───────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    print("Running pipeline...")
    sensor_data, results, asset_name = run_pipeline()
    print(f"\nGenerating visualization for {len(results)} anomalies...")
    visualize(sensor_data, results, asset_name)
