from pathlib import Path
from typing import Dict, List, Optional

import pandas as pd

from .config import MODEL_RESULTS_DIR
from .entity_utils import make_entity_id, normalize_street_name, parse_entity_selector


class ModelAssetLoader:
    """只读加载最新MSAB-GWRF离线产物；不会训练或加载街道模型。"""

    FILES = {
        "forecast": "next_period_forecasts.xlsx",
        "holdout": "rolling_holdout_predictions.xlsx",
        "shap": "spatial_weighted_shap.xlsx",
        "street_metrics": "street_results.xlsx",
        "overall_metrics": "overall_metrics.xlsx",
    }

    def __init__(self, results_dir: Optional[Path] = None):
        self.results_dir = Path(results_dir or MODEL_RESULTS_DIR).resolve()
        self.tables: Dict[str, pd.DataFrame] = {}
        self.errors: Dict[str, str] = {}
        self._load_all()

    def _load_all(self) -> None:
        for key, filename in self.FILES.items():
            path = self.results_dir / filename
            if not path.exists():
                self.errors[key] = f"文件不存在：{path}"
                self.tables[key] = pd.DataFrame()
                continue
            try:
                df = pd.read_excel(path)
                self.tables[key] = self._normalize_entities(df)
            except Exception as exc:
                self.errors[key] = str(exc)
                self.tables[key] = pd.DataFrame()

        forecast = self.tables.get("forecast", pd.DataFrame())
        if not forecast.empty and {"Name", "district"}.issubset(forecast.columns):
            district_lookup = dict(zip(forecast["Name"].astype(str), forecast["district"]))
            for key, df in self.tables.items():
                if df.empty or "entity_id" in df.columns or "Name" not in df.columns:
                    continue
                enriched = df.copy()
                enriched["district"] = enriched["Name"].astype(str).map(district_lookup)
                enriched["street_name"] = [
                    normalize_street_name(street, district)
                    for street, district in zip(enriched["Name"], enriched["district"])
                ]
                enriched["entity_id"] = [
                    make_entity_id(district, street)
                    for district, street in zip(enriched["district"], enriched["street_name"])
                ]
                self.tables[key] = enriched

    @staticmethod
    def _normalize_entities(df: pd.DataFrame) -> pd.DataFrame:
        result = df.copy()
        if "Name" in result.columns and "Name_1" in result.columns:
            result["street_name"] = [
                normalize_street_name(street, district)
                for street, district in zip(result["Name"], result["Name_1"])
            ]
            result["district"] = result["Name_1"].astype(str).str.strip()
            result["entity_id"] = [
                make_entity_id(district, street)
                for district, street in zip(result["district"], result["street_name"])
            ]
        return result

    @property
    def available(self) -> bool:
        return all(not self.tables.get(key, pd.DataFrame()).empty for key in self.FILES)

    def summary(self) -> Dict:
        return {
            "available": self.available,
            "results_dir": str(self.results_dir),
            "tables": {key: list(df.shape) for key, df in self.tables.items()},
            "errors": self.errors,
        }

    def _entity_id(self, street: str, district: Optional[str] = None) -> str:
        street_name, parsed_district = parse_entity_selector(street)
        district_name = district or parsed_district
        if not district_name:
            matches = set()
            for table in self.tables.values():
                if "street_name" in table.columns:
                    matches.update(table.loc[table["street_name"] == street_name, "district"].tolist())
            if len(matches) != 1:
                options = "、".join(sorted(matches)) or "无匹配"
                raise ValueError(f"{street_name}需要指定行政区，可选：{options}")
            district_name = next(iter(matches))
        return make_entity_id(district_name, street_name)

    def get_forecast(self, street: str, district: Optional[str] = None) -> Optional[Dict]:
        entity_id = self._entity_id(street, district)
        df = self.tables["forecast"]
        row = df[df["entity_id"] == entity_id]
        if row.empty:
            return None
        item = row.iloc[0]
        return {
            "entity_id": entity_id,
            "district": item.get("district"),
            "street_name": item.get("street_name"),
            "feature_period": item.get("feature_period"),
            "forecast_period": item.get("forecast_period"),
            "predicted_risk": _to_float(item.get("predicted_Area_risk")),
            "prediction_lower": _to_float(item.get("prediction_lower_05")),
            "prediction_upper": _to_float(item.get("prediction_upper_95")),
            "best_k": _to_int(item.get("best_k")),
            "best_sigma": _to_float(item.get("best_sigma")),
            "bandwidth_km": _to_float(item.get("bandwidth_km")),
            "top_risk_factors": str(item.get("top_risk_factors", "")),
            "source_file": str(self.results_dir / self.FILES["forecast"]),
        }

    def get_holdout(self, street: str, district: Optional[str] = None) -> List[Dict]:
        entity_id = self._entity_id(street, district)
        df = self.tables["holdout"]
        rows = df[df["entity_id"] == entity_id].sort_values("target_period")
        result = []
        for _, item in rows.iterrows():
            result.append({
                "target_period": item.get("target_period"),
                "observed_risk": _to_float(item.get("true")),
                "predicted_risk": _to_float(item.get("pred")),
                "prediction_lower": _to_float(item.get("pred_lower_05")),
                "prediction_upper": _to_float(item.get("pred_upper_95")),
            })
        return result

    def get_street_metrics(self, street: str, district: Optional[str] = None) -> Optional[Dict]:
        entity_id = self._entity_id(street, district)
        df = self.tables["street_metrics"]
        row = df[df["entity_id"] == entity_id]
        if row.empty:
            return None
        item = row.iloc[0]
        keys = [
            "Validation_RMSE", "Validation_MAE", "Validation_R2",
            "Holdout_RMSE", "Holdout_MAE", "Holdout_R2",
            "Holdout_Baseline_RMSE", "Holdout_Skill_vs_Baseline",
            "training_rows", "best_k", "best_sigma", "bandwidth_km",
        ]
        result = {"entity_id": entity_id}
        for key in keys:
            result[key] = _to_float(item.get(key))
        return result

    def get_shap(self, street: str, district: Optional[str] = None, top_k: int = 8) -> List[Dict]:
        entity_id = self._entity_id(street, district)
        df = self.tables["shap"]
        rows = df[df["entity_id"] == entity_id].copy()
        if rows.empty:
            return []
        rows["spatial_weighted_abs_shap"] = pd.to_numeric(
            rows["spatial_weighted_abs_shap"], errors="coerce"
        )
        rows = rows.sort_values("spatial_weighted_abs_shap", ascending=False).head(top_k)
        result = []
        for _, item in rows.iterrows():
            signed = _to_float(item.get("spatial_weighted_signed_shap"))
            result.append({
                "feature": item.get("feature"),
                "signed_shap": signed,
                "abs_shap": _to_float(item.get("spatial_weighted_abs_shap")),
                "direction": item.get("direction") or ("提高风险" if signed and signed > 0 else "降低风险"),
                "local_rank": _to_int(item.get("local_rank")),
                "interpretation_scope": "街道模型的长期局部空间加权解释，不代表某一周的因果效应",
                "source_file": str(self.results_dir / self.FILES["shap"]),
            })
        return result

    def get_overall_metrics(self) -> List[Dict]:
        return self.tables["overall_metrics"].where(
            pd.notna(self.tables["overall_metrics"]), None
        ).to_dict(orient="records")


def _to_float(value):
    try:
        if pd.isna(value):
            return None
        return float(value)
    except Exception:
        return None


def _to_int(value):
    number = _to_float(value)
    return int(number) if number is not None else None
