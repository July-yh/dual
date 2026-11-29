import re
from typing import Optional, Tuple


MODEL_STREET_ALIASES = {
    ("朝阳区", "八里庄街道1"): "八里庄街道",
    ("海淀区", "八里庄街道2"): "八里庄街道",
}


# 仅把明确的北京市行政区前缀当作“行政区+街道”选择器。
# 不能使用“任意以区结尾的前缀”：例如“三间房地区办事处”中的
# “三间房地区”并不是行政区，旧规则会把街道错误解析成“办事处”。
BEIJING_DISTRICTS = (
    "东城区",
    "西城区",
    "朝阳区",
    "丰台区",
    "石景山区",
    "海淀区",
    "门头沟区",
    "房山区",
    "通州区",
    "顺义区",
    "昌平区",
    "大兴区",
    "怀柔区",
    "平谷区",
    "密云区",
    "延庆区",
)


def normalize_street_name(street: str, district: Optional[str] = None) -> str:
    name = str(street).strip()
    district_name = str(district).strip() if district is not None else ""
    alias = MODEL_STREET_ALIASES.get((district_name, name))
    if alias:
        return alias
    if name in {"八里庄街道1", "八里庄街道2"}:
        return "八里庄街道"
    return name


def make_entity_id(district: str, street: str) -> str:
    district_name = str(district).strip()
    street_name = normalize_street_name(street, district_name)
    return f"{district_name}_{street_name}"


def display_entity(district: str, street: str) -> str:
    return f"{normalize_street_name(street, district)}（{str(district).strip()}）"


def parse_entity_selector(selector: str) -> Tuple[str, Optional[str]]:
    """解析普通街道、街道（行政区）、行政区::街道和行政区_街道。"""
    text = str(selector).strip()
    match = re.fullmatch(r"(.+?)[（(]([^（）()]+区)[）)]", text)
    if match:
        return match.group(1).strip(), match.group(2).strip()

    for sep in ("::", "_"):
        if sep in text:
            district, street = text.split(sep, 1)
            if district.endswith("区"):
                return normalize_street_name(street, district), district.strip()

    for district in BEIJING_DISTRICTS:
        if text.startswith(district) and len(text) > len(district):
            street = text[len(district) :].strip()
            return normalize_street_name(street, district), district

    return normalize_street_name(text), None
