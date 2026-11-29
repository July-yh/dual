import os
from pathlib import Path

from dotenv import load_dotenv

# =========================
# 基础路径
# =========================
BASE_DIR = Path(__file__).resolve().parents[1]
load_dotenv(BASE_DIR / ".env")

FILES_DIR = BASE_DIR / "files"
DATA_DIR = FILES_DIR / "DATA"
OUTPUT_DATA_DIR = DATA_DIR / "OUTPUT"
SHAP_RESULTS_DIR = OUTPUT_DATA_DIR / "shap_results"
KNOWLEDGE_DIR = FILES_DIR / "KNOWLEDGE"
GEOSION_DIR = DATA_DIR / "GEOSION"
TOPOLOGY_DIR = GEOSION_DIR / "topology_output"

# 兼容 geo_visualizer.py 等模块中的旧变量名
GEO_DIR = GEOSION_DIR

OUTPUT_DIR = BASE_DIR / "outputs"
REPORT_DIR = OUTPUT_DIR / "agent_reports"
MAP_DIR = OUTPUT_DIR / "maps"

# =========================
# 数据文件路径
# =========================
BEIJING_DATA_PATH = DATA_DIR / "Beijing.csv"
MSABGWRF_PREDICTION_PATH = OUTPUT_DATA_DIR / "msabgwrf_predictions.csv"
LOCAL_SHAP_EXPLANATION_PATH = SHAP_RESULTS_DIR / "local_shap_explanation.csv"
RISK_FACTOR_KNOWLEDGE_PATH = KNOWLEDGE_DIR / "risk_factor_knowledge.json"
ALL_STREETS_GEOJSON_PATH = TOPOLOGY_DIR / "all_streets_merged.geojson"
ADJACENCY_EDGES_PATH = TOPOLOGY_DIR / "street_adjacency_edges.csv"

_portable_model_dir = BASE_DIR / "model_assets"
_legacy_model_dir = BASE_DIR.parent / "Beijing" / "patent_msab_local_rf"
_model_results_value = os.getenv(
    "MODEL_RESULTS_DIR",
    str(_portable_model_dir if _portable_model_dir.exists() else _legacy_model_dir),
).strip()
MODEL_RESULTS_DIR = Path(_model_results_value)
if not MODEL_RESULTS_DIR.is_absolute():
    MODEL_RESULTS_DIR = (BASE_DIR / MODEL_RESULTS_DIR).resolve()

# 兼容旧模块导入
CLEAN_DATA_PATH = BEIJING_DATA_PATH
PREDICTION_PATH = MSABGWRF_PREDICTION_PATH
LOCAL_SHAP_PATH = LOCAL_SHAP_EXPLANATION_PATH
KNOWLEDGE_PATH = RISK_FACTOR_KNOWLEDGE_PATH

# =========================
# 大模型配置：仅从环境变量读取
# =========================
LLM_API_KEY = os.getenv("LLM_API_KEY", "").strip()
LLM_BASE_URL = os.getenv("LLM_BASE_URL", "http://127.0.0.1:8000/v1").strip()
LLM_MODEL = os.getenv("LLM_MODEL", "local-model").strip()
TEMPERATURE = float(os.getenv("LLM_TEMPERATURE", "0.2"))

# =========================
# 运行参数
# =========================
TOP_K_SHAP = 5

# 风险等级阈值，可按 Area_risk 分布调整
RISK_LOW = float(os.getenv("RISK_LOW", "1.0"))
RISK_MEDIUM = float(os.getenv("RISK_MEDIUM", "2.0"))
RISK_HIGH = float(os.getenv("RISK_HIGH", "3.0"))

RISK_THRESHOLDS = {
    "low": RISK_LOW,
    "medium": RISK_MEDIUM,
    "high": RISK_HIGH,
    "低风险": RISK_LOW,
    "中风险": RISK_MEDIUM,
    "高风险": RISK_HIGH,
}

# =========================
# 创建输出目录
# =========================
REPORT_DIR.mkdir(parents=True, exist_ok=True)
MAP_DIR.mkdir(parents=True, exist_ok=True)
