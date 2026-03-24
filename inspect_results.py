"""Inspect the structure of pipeline results to design visualizations."""
import os, sys, json, warnings, numpy as np, pandas as pd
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
from intel.agents.failure_mode import FailureModeClassificationResult, FMEAAgent, should_stop_fmea
from intel.utils.agents.helpers import get_langfuse_client
from agentic_feature_engineering import AgenticFeatureStep, FeatureProposal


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


root_url = config["context_loader"]["jarvis_url"]
api_key = config["context_loader"]["jarvis_api_key"]
end_date = datetime.now(tz=default_timezone)
start_date = end_date - timedelta(days=315)
asset = "MV27-HZZ-1110A (CRUDE x CRUDE)"

with open(r"C:\Users\CaioBorges\_pgms\_Notebooks\Intel\Agents\agentic_feng\approved_hx_features.json") as f:
    cfg = json.load(f)
features = [FeatureProposal(**feat) for feat in cfg[asset]]
feat_step = AgenticFeatureStep(features)

steps = [
    ("only_running", select_running_data()),
    ("agentic_features", feat_step),
    ("remove_infinity", replace_inf_with_nan()),
]
iid = IntelInputData(
    assets_list=[asset], start_date=start_date, end_date=end_date,
    window="6h", pipeline_steps=steps, loader="workspace_api",
    workspace_api_key=api_key, workspace_api_url=root_url,
)

print("=== SENSOR DATA ===")
print("Shape:", iid.sensor_data.shape)
print("Columns:", list(iid.sensor_data.columns))
print("Index range:", iid.sensor_data.index[0], "to", iid.sensor_data.index[-1])
print()

# Save sensor data for visualization
iid.sensor_data.to_parquet("sensor_data_cache.parquet")
print("Saved sensor_data_cache.parquet")

# Run ML
models = {"dtree": DecisionTreeClassifier()}
explainers = {"dtree": DecisionTreeExplainerWSAPI()}
hyperparams = {"dtree": {"max_depth": 2, "min_impurity_decrease": 0.015, "random_state": 42}}
ml = IntelMLAnalysis(
    input_data=iid, models=models, explainers=explainers,
    is_online={"dtree": True}, hyperparams=hyperparams,
)
ac = ml.run()

# Run agents
langfuse_client = get_langfuse_client()
fmea_agent_spec = AgentSpec(
    agent_name="fmea_agent", agent_description="FMEA classifier",
    agent_version="0.1.0", prompt_location=PromptLocation.LANGFUSE,
    prompt_name="hex_fm_identification", prompt_path="oil_system/hex_fm_identification",
    prompt_label="production", tools=[], model_name="gpt-4.1-mini",
    output_format=FailureModeClassificationResult, stopping_condition=should_stop_fmea,
)
fmea_agent = FMEAAgent(agent_spec=fmea_agent_spec, langfuse_client=langfuse_client)
graph = AgentsGraph.build(name="HEX_Analysis_Graph", agents=[fmea_agent], langfuse_client=langfuse_client)

results = []
for ctx in ac:
    if ctx.model_results[0].scores["precision"] > 0.8:
        result = graph.run(ctx)
        results.append(result)

# Inspect structure
for i, res in enumerate(results):
    print(f"\n=== RESULT {i} ===")
    print("Type:", type(res).__name__)
    print("Fields:", [a for a in dir(res) if not a.startswith("_")])
    print("asset:", res.asset)
    print("category_name:", res.category_name)
    print("anomaly_start:", res.anomaly_start)

    mr = res.model_results[0]
    print("\n  MODEL RESULT fields:", [a for a in dir(mr) if not a.startswith("_")])
    print("  scores:", mr.scores)

    exp = mr.model_explanation
    print("\n  EXPLANATION fields:", [a for a in dir(exp) if not a.startswith("_")])
    print("  main_attributes:", exp.main_attributes)
    print("  causal_analysis:", exp.causal_analysis)
    print("  explanation:", (exp.explanation[:300] if exp.explanation else None))
    has_b64 = bool(exp.explanation_plots_base64)
    print("  has base64 plot:", has_b64)
    if has_b64:
        print("  base64 length:", len(str(exp.explanation_plots_base64)))

    print("\n  AGENTS EXECUTION:")
    for ae in res.agents_execution:
        print("    agent:", ae.get("agent"))
        print("    result keys:", list(ae.get("result", {}).keys()))
        resp = ae.get("result", {}).get("response", {})
        print("    response:", json.dumps(resp, indent=2, default=str)[:500])

    if res.features_metadata:
        fm0 = res.features_metadata[0]
        print("\n  FEATURES METADATA fields:", [a for a in dir(fm0) if not a.startswith("_")])

    # Only inspect first result in detail
    if i == 0:
        print("\n  --- Full first result dict ---")
        if hasattr(res, "model_dump"):
            print(json.dumps(res.model_dump(), indent=2, default=str)[:2000])
        elif hasattr(res, "dict"):
            print(json.dumps(res.dict(), indent=2, default=str)[:2000])
