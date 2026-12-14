import json
from .config import KNOWLEDGE_PATH


class KnowledgeRetriever:
    """按 feature 精确匹配可选知识库。知识库不存在时自动降级。"""

    def __init__(self):
        self.knowledge = []
        self.knowledge_map = {}
        self.available = False

        if not KNOWLEDGE_PATH.exists():
            return

        try:
            with open(KNOWLEDGE_PATH, "r", encoding="utf-8") as f:
                data = json.load(f)
            if isinstance(data, list):
                self.knowledge = data
                self.available = True
                for item in self.knowledge:
                    feature = item.get("feature")
                    if feature:
                        self.knowledge_map[str(feature)] = item
        except Exception:
            self.knowledge = []
            self.knowledge_map = {}
            self.available = False

    def retrieve_by_features(self, shap_factors):
        results = []
        for factor in shap_factors:
            feature = str(factor["feature"])
            item = self.knowledge_map.get(feature)

            if item is None:
                item = {
                    "feature": feature,
                    "risk_factor": f"{feature} 暂无匹配的知识条目",
                    "dimension": "未分类",
                    "mechanism": "知识库中暂未收录该因素的详细风险机制，建议结合业务经验进一步核验。",
                    "before_suggestion": "结合该指标变化开展重点排查。",
                    "during_suggestion": "先核对当前指标的取值及模型贡献方向。",
                    "after_suggestion": "复盘该因素与事故风险之间的关系，补充治理知识。",
                    "monitoring_indicators": [feature]
                }

            merged = {**item, **factor}
            merged["feature"] = feature
            merged["shap_value"] = factor.get("shap_value")
            merged["feature_value"] = factor.get("feature_value")
            merged["effect"] = factor.get("effect") or "方向待核实"
            merged["rank"] = factor.get("rank")
            results.append(merged)
        return results

    def summary(self):
        return {
            "knowledge_count": len(self.knowledge),
            "features": sorted(list(self.knowledge_map.keys())),
            "available": self.available,
        }
