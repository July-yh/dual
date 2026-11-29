import json
import re
from datetime import datetime
from typing import Dict, List


class EvidenceReportBuilder:
    """基于证据包生成报告，并阻止无证据的空间陈述进入正式输出。"""

    FORBIDDEN = [
        "现场监控显示", "警方认定", "事故责任人", "肇事司机",
        "经现场勘查确认", "具体路口发生",
    ]

    def __init__(self, llm_client=None):
        self.llm_client = llm_client

    def generate(self, bundle: Dict) -> Dict:
        fallback = self.build_rule_report(bundle)
        if not self.llm_client or not getattr(self.llm_client, "available", False):
            return {
                "report": fallback,
                "generation_mode": "deterministic",
                "check": self.validate(fallback, bundle),
            }

        try:
            candidate = self.llm_client.generate(
                self.build_prompt(bundle),
                system_prompt=(
                    "你是交通安全决策报告编辑器。你只能解释输入的结构化证据，"
                    "不得计算新数字、补充邻居、推断具体路口或把关联写成因果。"
                ),
            )
            check = self.validate(candidate, bundle)
            if check["passed"]:
                return {"report": candidate, "generation_mode": "llm_evidence_grounded", "check": check}
            return {
                "report": fallback,
                "generation_mode": "deterministic_after_llm_rejection",
                "check": check,
            }
        except Exception as exc:
            check = self.validate(fallback, bundle)
            check["llm_error"] = str(exc)
            return {"report": fallback, "generation_mode": "deterministic_after_llm_error", "check": check}

    def build_prompt(self, bundle: Dict) -> str:
        compact = {
            "entity": bundle["entity"],
            "period": bundle["period"],
            "historical_evidence": bundle["historical_evidence"],
            "model_evidence": bundle["model_evidence"],
            "shap_evidence": bundle["shap_evidence"],
            "knowledge_evidence": bundle["knowledge_evidence"],
            "model_scope": bundle["model_scope"],
        }
        return f"""
请生成中文Markdown交通事故风险决策报告。

【强制推理顺序】
1. 先区分历史观测、回测、下一期预测和长期街道SHAP，禁止混淆时间尺度。
2. 必须使用空间事实判断该街道属于本地风险源、外溢承压区、协同治理区或相对低风险区。
3. 治理建议必须同时对应SHAP证据[X-*]、空间证据[S-*]或知识证据[K-*]。
4. 每个包含数字、邻接、空间类型或模型判断的句子都要保留证据编号。
5. 只能使用提供的邻居；不能编造路口、交通流、传播方向、事故责任或因果关系。
6. 如果模型质量较弱，必须降低结论语气。

【空间证据摘要】
{bundle['spatial_digest']}

【其他结构化证据】
{json.dumps(compact, ensure_ascii=False, indent=2, default=str)}

报告结构：基本情况、历史与预测、关键因素、空间联系、综合研判、治理建议、不确定性。
只输出报告正文。
""".strip()

    def build_rule_report(self, bundle: Dict) -> str:
        entity = bundle["entity"]
        raw = bundle["raw_record"]
        forecast = bundle.get("forecast") or {}
        metrics = bundle.get("street_metrics") or {}
        spatial = bundle["spatial"]
        shap = bundle.get("shap", [])
        knowledge = bundle.get("knowledge", [])

        lines = [
            f"# {entity['display_name']}交通事故风险决策报告",
            "",
            f"- 分析周期：{bundle['period']}",
            f"- 生成时间：{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
            "- 报告类型：历史研究演示；模型在智能体外离线运行",
            "",
            "## 1. 历史风险事实",
            f"该周期记录事故数为{raw.get('accident_count')}，Area_risk为{float(raw.get('Area_risk')):.4f} [H-001][H-002]。",
            f"按当前数值阈值划分为{spatial['local_risk_level']} [H-001]。",
            "",
            "## 2. 模型预测与可靠性",
        ]
        if forecast:
            lines.extend([
                f"最新离线模型使用{forecast.get('feature_period')}特征，预测{forecast.get('forecast_period')}的Area_risk为"
                f"{forecast.get('predicted_risk'):.4f}，区间为{forecast.get('prediction_lower'):.4f}–"
                f"{forecast.get('prediction_upper'):.4f} [M-001][M-002]。".replace("–", "至"),
                f"该街道滚动留出R2为{_fmt(metrics.get('Holdout_R2'))}，相对历史均值基线技能值为"
                f"{_fmt(metrics.get('Holdout_Skill_vs_Baseline'))} [M-003]。模型结果用于研究演示，不代表实时预警。",
            ])
        else:
            lines.append("没有找到该实体的最新预测产物，当前仅展示历史证据。")

        lines.extend(["", "## 3. 街道级SHAP解释"])
        if shap:
            for index, item in enumerate(shap[:5], 1):
                lines.append(
                    f"{index}. {item['feature']}：长期空间加权SHAP={item['signed_shap']:.4f}，"
                    f"方向为{item['direction']} [X-{index:03d}]。"
                )
            lines.append("这些是街道模型的长期局部解释，不是所选周的因果贡献。")
        else:
            lines.append("没有可用SHAP证据。")

        lines.extend([
            "",
            "## 4. 空间联系与外溢研判",
            f"该街道有{spatial['degree']}个直接邻居，其中{spatial['cross_district_neighbor_count']}个跨行政区 [S-001]。",
            f"本地风险为{spatial['local_risk']:.4f}，共享边界加权邻域风险为"
            f"{spatial['neighbor_weighted_risk']:.4f} [S-004][S-005]。",
            f"空间类型为“{spatial['quadrant']}”，对应角色为“{spatial['spatial_role']}” [S-007][S-008]。",
            "邻域压力贡献较高的街道包括：",
        ])
        for item in spatial["top_contributing_neighbors"][:5]:
            lines.append(
                f"- {item['display_name']}：风险{item['risk']:.4f}，共享边界"
                f"{item['shared_boundary_length_m']:.1f}米，压力贡献{item['pressure_contribution']:.1%} [S-005]。"
            )

        lines.extend(["", "## 5. 综合研判与行动建议"])
        if spatial["spatial_role"] == "本地风险源":
            lines.append("空间证据表明应优先治理本街道内部风险因素，同时监测其对邻接街道的潜在压力 [S-006][S-008]。")
        elif spatial["spatial_role"] == "潜在外溢承压区":
            lines.append("空间证据表明邻域压力高于本地相对水平，应加强跨街道信息共享和联动监测 [S-006][S-008]。")
        elif spatial["spatial_role"] == "协同治理区":
            lines.append("本地与邻域风险均处于当期相对高位，适合开展相邻街道协同治理 [S-007][S-008]。")
        else:
            lines.append("当前本地和邻域风险相对较低，建议保持常态监测并关注指标变化 [S-007][S-008]。")

        for index, item in enumerate(knowledge[:3], 1):
            lines.append(
                f"- 围绕“{item.get('feature')}”：{item.get('before_suggestion')}；"
                f"风险时段可采取“{item.get('during_suggestion')}” [X-{index:03d}][K-{index:03d}]。"
            )

        lines.extend([
            "",
            "## 6. 不确定性",
            "- 四象限采用所选周期170个空间实体的中位数，表示相对空间类型，不是法定风险分级 [S-007]。",
            "- 邻域权重来自共享边界长度，尚未纳入交通流方向，因此不能声称存在确定传播路径 [S-005]。",
            "- SHAP和知识库机制用于解释模型关联，不构成因果证明。",
            "- 本报告不能替代路口踏勘、事故责任认定或专业交通工程诊断。",
        ])
        return "\n".join(lines)

    def validate(self, report: str, bundle: Dict) -> Dict:
        allowed_ids = {
            item["evidence_id"]
            for key in ("historical_evidence", "model_evidence", "shap_evidence", "knowledge_evidence")
            for item in bundle.get(key, [])
        }
        allowed_ids.update(item["evidence_id"] for item in bundle["spatial"].get("evidence", []))
        referenced = set(re.findall(r"\[([HMXSK]-\d{3})\]", report))
        invalid = sorted(referenced - allowed_ids)
        issues: List[str] = []
        if invalid:
            issues.append(f"出现未知证据编号：{invalid}")
        if not any(item.startswith("S-") for item in referenced):
            issues.append("报告未引用空间证据")
        if "空间" not in report or "邻" not in report:
            issues.append("报告没有实质使用空间关系")
        for phrase in self.FORBIDDEN:
            if phrase in report:
                issues.append(f"包含无依据表述：{phrase}")
        return {
            "passed": not issues,
            "issues": issues,
            "referenced_evidence_ids": sorted(referenced),
            "allowed_evidence_count": len(allowed_ids),
        }


def _fmt(value) -> str:
    try:
        return f"{float(value):.4f}"
    except Exception:
        return "不可用"
