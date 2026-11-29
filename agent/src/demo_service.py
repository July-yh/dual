from datetime import datetime
from pathlib import Path
from typing import Dict, Optional

import pandas as pd

from .config import REPORT_DIR
from .data_loader import DataLoader
from .entity_utils import display_entity, make_entity_id, parse_entity_selector
from .evidence_report import EvidenceReportBuilder
from .knowledge_retriever import KnowledgeRetriever
from .llm_client import LLMClient
from .model_asset_loader import ModelAssetLoader
from .spatial_analysis import SpatialAnalysisService


class DecisionDemoService:
    """Streamlit与后续API共用的端到端决策服务。"""

    def __init__(self):
        self.data = DataLoader()
        self.models = ModelAssetLoader()
        self.spatial = SpatialAnalysisService(self.data)
        self.knowledge = KnowledgeRetriever()
        self.llm = LLMClient()
        self.report_builder = EvidenceReportBuilder(self.llm)

    def status(self) -> Dict:
        llm_configured = bool(
            self.llm.api_key and self.llm.base_url and self.llm.model
        )
        endpoint = str(self.llm.base_url or "").lower()
        endpoint_type = (
            "local"
            if any(host in endpoint for host in ("127.0.0.1", "localhost", "0.0.0.0"))
            else "remote"
            if endpoint
            else "unconfigured"
        )
        return {
            "history": self.data.summary(),
            "models": self.models.summary(),
            "spatial": self.spatial.summary(),
            "knowledge": self.knowledge.summary(),
            "llm_available": self.llm.available,
            "llm": {
                "configured": llm_configured,
                "client_ready": self.llm.available,
                "unavailable_reason": self.llm.unavailable_reason,
                "endpoint_type": endpoint_type,
                "model": self.llm.model or None,
                "note": "client_ready仅表示客户端可创建；实际服务连通性在生成请求时验证",
            },
        }

    def entity_catalog(self):
        return self.data.entity_catalog()

    def periods(self):
        return self.data.available_dates()

    def analyze(self, street: str, date_range: str, district: Optional[str] = None) -> Dict:
        street_name, parsed_district = parse_entity_selector(street)
        district_name = district or parsed_district
        selector = display_entity(district_name, street_name) if district_name else street_name
        raw = self.data.get_raw_record(selector, date_range)
        district_name = raw["行政区"]
        street_name = raw["街道"]
        entity_id = make_entity_id(district_name, street_name)
        selector = display_entity(district_name, street_name)

        history_df = self.data.find_records_by_street(selector).copy()
        history_df["Area_risk"] = pd.to_numeric(history_df["Area_risk"], errors="coerce")
        history_summary = self.data.summarize_dataframe(history_df, group_name=selector)
        forecast = self.models.get_forecast(selector)
        holdout = self.models.get_holdout(selector)
        metrics = self.models.get_street_metrics(selector)
        shap = self.models.get_shap(selector, top_k=8)
        spatial = self.spatial.analyze(selector, date_range)

        shap_factors = [
            {
                "feature": item["feature"],
                "feature_value": None,
                "shap_value": item["signed_shap"],
                "effect": item["direction"],
                "rank": index,
            }
            for index, item in enumerate(shap, 1)
        ]
        knowledge = self.knowledge.retrieve_by_features(shap_factors)

        historical_evidence = [
            _evidence("H-001", "所选周期Area_risk", float(raw["Area_risk"]), "files/DATA/Beijing.csv"),
            _evidence("H-002", "所选周期事故数", float(raw["accident_count"]), "files/DATA/Beijing.csv"),
            _evidence("H-003", "街道历史平均Area_risk", history_summary.get("mean_area_risk"), "files/DATA/Beijing.csv"),
            _evidence("H-004", "街道历史最高Area_risk", history_summary.get("max_area_risk"), "files/DATA/Beijing.csv"),
        ]
        model_evidence = []
        if forecast:
            model_evidence.extend([
                _evidence("M-001", "下一周期预测Area_risk", forecast["predicted_risk"], forecast["source_file"]),
                _evidence("M-002", "下一周期预测区间", [forecast["prediction_lower"], forecast["prediction_upper"]], forecast["source_file"]),
                _evidence("M-003", "街道留出R2与基线技能", {
                    "Holdout_R2": metrics.get("Holdout_R2") if metrics else None,
                    "Holdout_Skill_vs_Baseline": metrics.get("Holdout_Skill_vs_Baseline") if metrics else None,
                }, str(self.models.results_dir / self.models.FILES["street_metrics"])),
            ])
        shap_evidence = [
            _evidence(f"X-{index:03d}", item["feature"], {
                "signed_shap": item["signed_shap"],
                "abs_shap": item["abs_shap"],
                "scope": item["interpretation_scope"],
            }, item["source_file"])
            for index, item in enumerate(shap, 1)
        ]
        knowledge_evidence = [
            _evidence(f"K-{index:03d}", item.get("feature"), {
                "mechanism": item.get("mechanism"),
                "review_status": item.get("review_status", "draft"),
            }, "files/KNOWLEDGE/risk_factor_knowledge.json")
            for index, item in enumerate(knowledge, 1)
        ]

        return {
            "entity": {
                "entity_id": entity_id,
                "street_name": street_name,
                "district": district_name,
                "display_name": selector,
            },
            "period": date_range,
            "raw_record": _native_dict(raw),
            "history_records": _native_records(history_df),
            "history_summary": history_summary,
            "forecast": forecast,
            "holdout": holdout,
            "street_metrics": metrics,
            "overall_metrics": self.models.get_overall_metrics(),
            "shap": shap,
            "spatial": spatial,
            "spatial_digest": self.spatial.llm_digest(spatial),
            "knowledge": knowledge,
            "historical_evidence": historical_evidence,
            "model_evidence": model_evidence,
            "shap_evidence": shap_evidence,
            "knowledge_evidence": knowledge_evidence,
            "model_scope": "历史研究演示；模型产物离线生成；SHAP为街道长期局部解释",
        }

    def generate_report(self, bundle: Dict, save: bool = True) -> Dict:
        result = self.report_builder.generate(bundle)
        if save:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            filename = f"{bundle['entity']['district']}_{bundle['entity']['street_name']}_{timestamp}.md"
            path = REPORT_DIR / filename
            path.write_text(result["report"], encoding="utf-8")
            result["report_path"] = str(path)
        return result

    def create_map(self, bundle: Dict) -> str:
        return self.spatial.create_evidence_map(bundle["spatial"])

    def build_map_figure(self, bundle: Dict):
        return self.spatial.build_evidence_map_figure(bundle["spatial"])

    def answer_question(self, bundle: Dict, question: str) -> str:
        """Demo阶段的证据路由问答；避免LLM在未提供证据时自由发挥。"""
        text = str(question).strip()
        spatial = bundle["spatial"]
        forecast = bundle.get("forecast") or {}
        shap = bundle.get("shap", [])
        raw = bundle["raw_record"]

        if any(key in text for key in ["邻居", "邻接", "周边", "空间", "外溢", "中心性"]):
            neighbors = "、".join(item["display_name"] for item in spatial["top_contributing_neighbors"][:5])
            return (
                f"{bundle['entity']['display_name']}共有{spatial['degree']}个直接邻居 [S-001]。"
                f"按共享边界加权的邻域风险为{spatial['neighbor_weighted_risk']:.4f} [S-005]，"
                f"空间类型为“{spatial['quadrant']}” [S-007]。邻域压力贡献前列包括：{neighbors}。"
            )
        if any(key in text for key in ["预测", "未来", "下一期", "区间"]):
            if not forecast:
                return "当前实体没有可用的离线预测证据。"
            return (
                f"模型预测{forecast['forecast_period']}的Area_risk为{forecast['predicted_risk']:.4f}，"
                f"区间为{forecast['prediction_lower']:.4f}至{forecast['prediction_upper']:.4f} [M-001][M-002]。"
                "这是历史研究演示中的离线预测，不是实时预警。"
            )
        if any(key in text for key in ["SHAP", "因素", "因子", "原因", "为什么"]):
            if not shap:
                return "当前实体没有可用SHAP证据。"
            factors = "；".join(
                f"{item['feature']}（{item['direction']}，{item['signed_shap']:.4f}）[X-{index:03d}]"
                for index, item in enumerate(shap[:5], 1)
            )
            return f"街道模型的长期局部SHAP因素为：{factors}。这些结果不代表所选周的因果效应。"
        if any(key in text for key in ["风险", "事故", "当前"]):
            return (
                f"{bundle['period']}记录事故数为{raw.get('accident_count')} [H-002]，"
                f"Area_risk为{float(raw.get('Area_risk')):.4f} [H-001]；"
                f"空间角色为“{spatial['spatial_role']}” [S-008]。"
            )
        return (
            "我目前可以基于证据回答：当前风险、下一期预测、SHAP关键因素、直接邻居、"
            "中心性与空间外溢。请在问题中明确想查看的内容。"
        )


def _evidence(evidence_id: str, claim: str, value, source: str) -> Dict:
    return {
        "evidence_id": evidence_id,
        "claim": claim,
        "value": value,
        "source": source,
    }


def _native_dict(data: Dict) -> Dict:
    return pd.Series(data).where(pd.notna(pd.Series(data)), None).to_dict()


def _native_records(df: pd.DataFrame):
    safe = df.where(pd.notna(df), None)
    return safe.to_dict(orient="records")
