"""
Intel HEX Pipeline - Single Asset Test Run
Runs the full pipeline for one heat exchanger asset:
  Data Loading → Preprocessing → Anomaly Detection → FMEA Agent
"""

import os
import sys
import json
import warnings
import time
import numpy as np
import pandas as pd
from datetime import datetime, timedelta
from pydantic import BaseModel, Field
from typing import List, Any, Optional, Dict, Union
from dotenv import load_dotenv

warnings.filterwarnings("ignore")

# Load environment variables from .env
load_dotenv(os.path.join(os.path.dirname(__file__), ".env"))

# Add agentic feature engineering path
agentic_feng_path = r'C:\Users\CaioBorges\_pgms\_Notebooks\Intel\Agents\agentic_feng'
if agentic_feng_path not in sys.path:
    sys.path.insert(0, agentic_feng_path)

# --- Framework imports ---
from lighthouse_ml.master.config import config
from lighthouse_ml.master.config.default import default_timezone
from lighthouse_ml.feature_eng.pandas_transformer import PandasTransformer, pandas_transformer
from sklearn.tree import DecisionTreeClassifier

from intel.data import IntelInputData
from intel.models import IntelMLAnalysis
from intel.models.explainer.trees import DecisionTreeExplainerWSAPI
from intel.agents import AgentsGraph
from intel.agents.base.data_models import AgentSpec, PromptLocation, AnalysisResult
from intel.agents.failure_mode import (
    FailureModeClassificationResult,
    FMEAAgent,
    should_stop_fmea,
)
from intel.utils.agents.helpers import get_langfuse_client
from workspace_api import Lighthouse

from agentic_feature_engineering import AgenticFeatureStep, FeatureProposal


# ============================================================================
# PREPROCESSING STEPS (from intel_pipeline_utils.py)
# ============================================================================

@pandas_transformer
def replace_inf_with_nan(df: pd.DataFrame) -> pd.DataFrame:
    return df.replace([np.inf, -np.inf], np.nan)


@pandas_transformer
def select_running_data(df: pd.DataFrame) -> pd.DataFrame:
    status_cols = [col for col in df.columns if "Status - Changes" in col]
    if not status_cols:
        raise ValueError("No Equipment Status attribute found in the dataframe")

    status = status_cols[0]
    X = df.copy()

    valid_status = X[X[status].notnull()][status]
    if valid_status.empty:
        raise ValueError("Status column is entirely null")

    first_value = valid_status.iloc[0]
    first_value_index = valid_status.index[0]
    prev_value = 1 if first_value == 0 else 0
    X["equip_status"] = X[status]
    X.loc[:first_value_index, "equip_status"] = prev_value

    df_on = X[X["equip_status"] == 1].copy()
    percent_off = 100 * (1 - len(df_on) / len(df))
    print(f"  |-- Status tag identified! {percent_off:.1f}% of the period is OFF")

    if df_on.empty or df_on.isna().all().all():
        raise ValueError("Found array with zero samples after filtering running data.")

    return df_on.drop(columns=["equip_status"])


# ============================================================================
# PIPELINE RUNNER
# ============================================================================

def run_single_asset(
    asset_name: str,
    start_date: datetime,
    end_date: datetime,
    past_data_window: str,
    present_days_delta: int,
    api_key: str,
    root_url: str,
    decision_tree_max_depth: int,
    min_impurity_decrease: float,
    graph: AgentsGraph,
    feature_step: Optional[AgenticFeatureStep] = None,
):
    """Run the full Intel pipeline for a single asset and return results."""

    # --- 1. Build preprocessing steps ---
    steps = [("only_running", select_running_data())]
    if feature_step is not None:
        steps.append(("agentic_features", feature_step))
        steps.append(("remove_infinity", replace_inf_with_nan()))

    # --- 2. Load data via IntelInputData ---
    print(f"\n[1/4] Loading sensor data for {asset_name} ...")
    intel_input_data = IntelInputData(
        assets_list=[asset_name],
        start_date=start_date,
        end_date=end_date,
        window=past_data_window,
        pipeline_steps=steps,
        loader="workspace_api",
        workspace_api_key=api_key,
        workspace_api_url=root_url,
    )

    sensor_data = intel_input_data.sensor_data
    recent_start = pd.Timestamp(end_date - timedelta(days=present_days_delta)).tz_localize(None)
    sensor_data_index = pd.to_datetime(sensor_data.index).tz_localize(None)
    recent_data = sensor_data[sensor_data_index >= recent_start]

    if recent_data.empty:
        raise ValueError(f"No data available in the past {present_days_delta} days")

    print(f"  |-- Sensor data shape: {sensor_data.shape}")
    print(f"  |-- Recent window rows: {len(recent_data)}")

    # --- 3. Anomaly detection ---
    print(f"\n[2/4] Running anomaly detection (Decision Tree depth={decision_tree_max_depth}) ...")
    models = {"dtree": DecisionTreeClassifier()}
    explainers = {"dtree": DecisionTreeExplainerWSAPI()}
    hyperparams = {
        "dtree": {
            "max_depth": decision_tree_max_depth,
            "min_impurity_decrease": min_impurity_decrease,
            "random_state": 42,
        }
    }

    intel_ml = IntelMLAnalysis(
        input_data=intel_input_data,
        models=models,
        explainers=explainers,
        is_online={"dtree": True},
        hyperparams=hyperparams,
    )

    analysis_contexts = intel_ml.run()

    # --- 4. Print detection summary ---
    print(f"\n[3/4] Detection results ({len(analysis_contexts)} categories):")
    anomaly_contexts = []
    for ctx in analysis_contexts:
        scores = ctx.model_results[0].scores
        p, r = scores["precision"], scores["recall"]
        is_anomaly = p > 0.8
        marker = ">> ANOMALY" if is_anomaly else "   ok"
        print(f"  {marker}  {ctx.category_name:<35} P={p:.3f}  R={r:.3f}")
        if is_anomaly:
            anomaly_contexts.append(ctx)

    if not anomaly_contexts:
        print("\n  No anomalies above threshold. Pipeline complete (no agent calls needed).")
        return []

    # --- 5. Run FMEA agent on anomalies ---
    print(f"\n[4/4] Running FMEA agent on {len(anomaly_contexts)} anomalies ...")
    results = []
    for ctx in anomaly_contexts:
        print(f"\n  -- Agent analysing: {ctx.category_name}")
        result = graph.run(ctx)
        results.append(result)

        # Extract and display FMEA verdict
        fmea_data = next(
            (
                item["result"]["response"]
                for item in result.agents_execution
                if item.get("agent") == "fmea_agent"
            ),
            {},
        )
        if fmea_data.get("is_failure_mode"):
            print(f"     FAILURE MODE: {fmea_data.get('failure_mode')}")
            print(f"     Reasoning:    {fmea_data.get('reasoning', '')[:200]}")
        else:
            print(f"     DROPPED: {fmea_data.get('drop_reason', 'unknown')[:200]}")

    return results


# ============================================================================
# MAIN
# ============================================================================

def main():
    # --- Configuration ---
    root_url = config["context_loader"]["jarvis_url"]
    api_key = config["context_loader"]["jarvis_api_key"]

    past_day_start_delta = 300
    present_days_delta = 15
    past_data_window = "6h"
    decision_tree_max_depth = 2
    min_impurity_decrease = 0.015

    end_date = datetime.now(tz=default_timezone)
    start_date = end_date - timedelta(days=past_day_start_delta + present_days_delta)

    # --- Test asset (has approved features) ---
    test_asset = "MV27-HZZ-1110A (CRUDE x CRUDE)"

    # --- Load features ---
    feature_config_path = r"C:\Users\CaioBorges\_pgms\_Notebooks\Intel\Agents\agentic_feng\approved_hx_features.json"
    feature_step = None
    if os.path.exists(feature_config_path):
        with open(feature_config_path, "r") as f:
            loaded_config = json.load(f)
        if test_asset in loaded_config and len(loaded_config[test_asset]) > 0:
            approved_features = [FeatureProposal(**feat) for feat in loaded_config[test_asset]]
            feature_step = AgenticFeatureStep(approved_features)
            print(f"Loaded {len(approved_features)} approved features for {test_asset}")
        else:
            print(f"No approved features for {test_asset}")
    else:
        print(f"Feature config not found at {feature_config_path}")

    # --- Build agent graph ---
    print("Initializing FMEA agent ...")
    langfuse_client = get_langfuse_client()

    fmea_agent_spec = AgentSpec(
        agent_name="fmea_agent",
        agent_description="Agent responsible for classifying failure modes.",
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

    fmea_agent = FMEAAgent(agent_spec=fmea_agent_spec, langfuse_client=langfuse_client)
    graph = AgentsGraph.build(
        name="HEX_Analysis_Graph",
        agents=[fmea_agent],
        langfuse_client=langfuse_client,
    )

    # --- Run ---
    print(f"\n{'='*60}")
    print(f"  INTEL HEX PIPELINE - SINGLE ASSET TEST")
    print(f"  Asset:  {test_asset}")
    print(f"  Period: {start_date.strftime('%Y-%m-%d')} to {end_date.strftime('%Y-%m-%d')}")
    print(f"{'='*60}")

    results = run_single_asset(
        asset_name=test_asset,
        start_date=start_date,
        end_date=end_date,
        past_data_window=past_data_window,
        present_days_delta=present_days_delta,
        api_key=api_key,
        root_url=root_url,
        decision_tree_max_depth=decision_tree_max_depth,
        min_impurity_decrease=min_impurity_decrease,
        graph=graph,
        feature_step=feature_step,
    )

    # --- Summary ---
    print(f"\n{'='*60}")
    print(f"  SUMMARY")
    print(f"{'='*60}")
    print(f"  Total anomalies sent to agent: {len(results)}")

    for i, res in enumerate(results):
        fmea_data = next(
            (
                item["result"]["response"]
                for item in res.agents_execution
                if item.get("agent") == "fmea_agent"
            ),
            {},
        )
        status = "FAILURE" if fmea_data.get("is_failure_mode") else "DROPPED"
        fm = fmea_data.get("failure_mode", fmea_data.get("drop_reason", "N/A"))
        print(f"  [{i+1}] {res.category_name:<35} {status:<10} {fm}")

    print(f"\nDone.")


if __name__ == "__main__":
    main()
