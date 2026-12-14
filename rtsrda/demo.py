"""Deterministic fictional areas. No real crashes, literature or recommendations."""

from datetime import datetime, timedelta
from random import Random


def sample():
    issued = datetime.fromisoformat("2025-07-01T00:00:00+08:00")
    t = 24
    rand = Random(103)
    data = dict(
        synthetic=True,
        settings=dict(
            issued_at=issued.isoformat(),
            origin=t,
            k=3,
            threshold_end=12,
            period_days=7,
            power=1.5,
            trees=10,
            tree_params={"min_child_samples": 18, "max_depth": 2},
            rhos=[0, 0.6, 0.9],
            qs=[0.02, 0.25],
            input_version="fictional-v1",
        ),
        feature_groups=dict(
            static=["路网密度"], lagged=["拥堵指数"], settled=["月出行量"], forecast=["降雨预报"]
        ),
        areas=[],
        observations=[],
        edges=[],
        forecasts=[],
        settlements=[],
        events=[],
        sites=[],
        geojson={"type": "FeatureCollection", "features": []},
    )
    start = issued - timedelta(days=7 * t)
    for i in range(9):
        area = f"R{i+1:02d}"
        x, y = i % 3, i // 3
        data["areas"].append({"area_id": area, "area": 1 + i % 3 * 0.25, "路网密度": i + 1})
        polygon = [[x, y], [x + 1, y], [x + 1, y + 1], [x, y + 1], [x, y]]
        data["geojson"]["features"].append(
            dict(
                type="Feature",
                properties={"area_id": area},
                geometry=dict(type="Polygon", coordinates=[polygon]),
            )
        )
        for neighbor in ([i - 1] if x else []) + ([i - 3] if y else []):
            data["edges"].append({"a": area, "b": f"R{neighbor+1:02d}", "length": 1.0})
        for u in range(1, t + 2):
            cut = start + timedelta(days=7 * (u - 1))
            data["forecasts"].append(
                dict(
                    area_id=area,
                    period=u,
                    available_at=(cut - timedelta(hours=3)).isoformat(),
                    降雨预报=rand.randint(0, 9),
                )
            )
            if u % 4 == 1:
                data["settlements"].append(
                    dict(area_id=area, available_at=cut.isoformat(), 月出行量=20 + i * 6 + u)
                )
            if u > t:
                continue
            count = rand.randint(0, 2) + i // 3
            if u > 20 and i in (3, 6):
                count += 4
            data["observations"].append(
                dict(
                    area_id=area,
                    period=u,
                    available_at=(cut + timedelta(days=7)).isoformat(),
                    count=count,
                    拥堵指数=rand.randint(1, 6),
                )
            )
        if i < 3:
            continue
        kind = "追尾" if i % 2 else "人车碰撞"
        site = f"{area}-J"
        for j, days in enumerate([10, 3]):
            occurred = issued - timedelta(days=days, hours=6)
            data["events"].append(
                dict(
                    area_id=area,
                    event_id=f"E{i}-{j}",
                    site_id=site,
                    occurred_at=occurred.isoformat(),
                    available_at=(occurred + timedelta(hours=1)).isoformat(),
                    crash_type=kind,
                    time_band="晚高峰",
                    participant="机动车" if i % 2 else "行人",
                    narrative=(
                        "示例记录：后车接近排队车尾时发生追尾。"
                        if i % 2
                        else "示例记录：行人过街时与转向车辆碰撞。"
                    ),
                )
            )
        facts = {"signal": True}
        if i % 3 != 1:
            facts["conflict_verified"] = i % 3 == 0
        data["sites"].append(
            dict(
                area_id=area,
                site_id=site,
                facts=facts,
                available_at=(issued - timedelta(days=1)).isoformat(),
            )
        )
    data["knowledge"] = []
    for i, (kind, action, title) in enumerate(
        [
            ("追尾", "比对排队末端与追尾点位及时间", "排队提示方案"),
            ("人车碰撞", "比对过街放行时段与转向轨迹", "行人相位方案"),
        ]
    ):
        for typ in ("factor", "measure"):
            measure = typ == "measure"
            data["knowledge"].append(
                dict(
                    id=f"SIM-{typ}-{i}",
                    kind=typ,
                    crash_type=kind,
                    available_at=start.isoformat(),
                    title=title if measure else action,
                    source="synthetic://demo/仅演示匹配规则",
                    check=action,
                    feature="拥堵指数",
                    requires=(
                        {"signal": True, "conflict_verified": True} if measure else {"signal": True}
                    ),
                    finding="合成诊断示例，无真实工程效应估计",
                )
            )
    return data
