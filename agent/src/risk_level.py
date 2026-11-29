from .config import RISK_THRESHOLDS


def assign_risk_level(area_risk):
    """根据 Area_risk 数值给出风险等级。阈值可在 .env 修改。"""
    try:
        value = float(area_risk)
    except Exception:
        return "未知风险"

    if value < RISK_THRESHOLDS["low"]:
        return "低风险"
    if value < RISK_THRESHOLDS["medium"]:
        return "中风险"
    if value < RISK_THRESHOLDS["high"]:
        return "高风险"
    return "极高风险"
