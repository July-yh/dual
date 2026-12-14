"""Offline viewer for published RTSRDA-LLM reports. No raw panel or network required."""

from datetime import datetime, timezone
from html import escape
import json
import math
from pathlib import Path

import plotly.graph_objects as go
import streamlit as st


DEMO = Path(__file__).resolve().parents[2] / "runs" / "demo" / "report.json"
BLUE, TEAL, ORANGE = "#254467", "#08807c", "#cf6229"
COLORS = ["#e1f2f0", "#a3d3d6", "#4dabb4", "#086f86", "#163958"]
DISPOSITIONS = ["暂缓", "采纳", "排除"]


def read_report(data):
    report = json.loads(data)
    if report.get("schema_version") != "rtsrda.1":
        raise ValueError("发布包版本应为 rtsrda.1")
    rows = report["areas"]
    if not report["run_id"] or report["target_period"] != report["origin"] + 1:
        raise ValueError("请核对运行编号及目标期")
    if not 1 <= report["k"] <= len(rows) or len({r["area_id"] for r in rows}) != len(rows):
        raise ValueError("核查名额无效或区域编号重复")
    for rank, prob in [("rank", "probability"), ("neutral_rank", "neutral_probability")]:
        previous = 1
        for i, r in enumerate(sorted(rows, key=lambda x: x[rank]), start=1):
            if r[rank] != i or not 0 <= r[prob] <= previous:
                raise ValueError("超阈概率或排序不一致")
            previous = r[prob]
    for r in rows:
        if r["selected"] != (r["rank"] <= report["k"]):
            raise ValueError("核查名单与排名不一致")
        if not math.isclose(
            r["probability"] - r["neutral_probability"], r["delta_probability"], abs_tol=1e-8
        ):
            raise ValueError("请核对状态均值修正引起的概率差")
        if any(h["period"] > report["origin"] for h in r["history"]):
            raise ValueError("历史记录包含预测时点之后的信息")
    rows.sort(key=lambda r: r["rank"])
    return report


def _plot(fig, height):
    fig.update_layout(
        height=height, margin=dict(l=8, r=8, t=12, b=12), legend=dict(orientation="h", y=-0.18)
    )
    st.plotly_chart(fig, use_container_width=True, theme=None, config={"displayModeBar": False})


def _map_figure(geojson, rows, focus, grid_labels=False):
    """Draw supplied local polygons on Cartesian axes, without external basemap tiles."""
    lookup = {r["area_id"]: r for r in rows}
    fig, seen = go.Figure(), set()
    for feature in geojson["features"]:
        key = str(feature["properties"]["area_id"])
        if key not in lookup:
            continue
        r = lookup[key]
        geom = feature["geometry"]
        if geom["type"] not in ("Polygon", "MultiPolygon"):
            raise ValueError("边界应采用 Polygon 或 MultiPolygon")
        polygons = [geom["coordinates"]] if geom["type"] == "Polygon" else geom["coordinates"]
        p = r["probability"]
        level = min(int(p * len(COLORS)), len(COLORS) - 1)
        label = f"{escape(key)} · 第 {r['rank']} 名 · {p:.1%}"
        # Plotly fills individual polygons. Separate rings by None to preserve holes.
        for polygon in polygons:
            x, y = [], []
            for ring in polygon:
                if x:
                    x.append(None)
                    y.append(None)
                for pt in ring:
                    x.append(float(pt[0]))
                    y.append(float(pt[1]))
            fig.add_trace(
                go.Scatter(
                    x=x,
                    y=y,
                    mode="lines",
                    fill="toself",
                    hoveron="fills",
                    name=label,
                    hoverinfo="name",
                    showlegend=False,
                    fillcolor=COLORS[level],
                    line=dict(
                        color=ORANGE if key == focus else BLUE if r["selected"] else "#aabcc9",
                        width=4 if key == focus else 2 if r["selected"] else 0.8,
                    ),
                )
            )
            if grid_labels and len(polygon) == 1 and len(rows) <= 16:
                fig.add_annotation(
                    x=(min(x) + max(x)) / 2,
                    y=(min(y) + max(y)) / 2,
                    showarrow=False,
                    text=f"<b>{escape(key)}</b><br>{p:.1%}",
                    font=dict(color="white" if level >= 3 else "#112937", size=13),
                )
        seen.add(key)
    if seen != lookup.keys():
        raise ValueError("边界文件需为每个发布区域提供 properties.area_id")
    fig.update_xaxes(visible=False, constrain="domain")
    fig.update_yaxes(visible=False, scaleanchor="x")
    return fig


def _pct_change(v):
    return f"{v * 100:+.2f} 个百分点"


def _comparison_rows(report):
    areas = {r["area_id"]: r for r in report["areas"]}
    for i, pair in enumerate(report.get("comparisons", []), 1):
        warning = pair["kind"] == "similar_warning"
        if not warning and pair["kind"] != "similar_baseline":
            raise ValueError("未知情境类型")
        gap = f'{pair["gap"]*100:.2f} 个百分点' if warning else f'{pair["gap"]:.4g} 起/单位面积'
        for side in ("left", "right"):
            r = areas[pair[side]]
            patterns = r["evidence"]["patterns"]
            yield {
                "分组": f'{i} · {"预警概率对照" if warning else "基准密度对照"}',
                "组内差值": gap,
                "区域": r["area_id"],
                "基础密度": round(r["base_density"], 4),
                "超阈概率": f'{r["probability"]:.2%}',
                "均值修正": _pct_change(r["delta_probability"]),
                "重复模式": "、".join(
                    f'{p["site_id"]} {p["time_band"]}{p["crash_type"]}' for p in patterns
                )
                or "未确认",
                "首查": next((t["action"] for t in r["decision"]["checks"]), "待核查"),
            }


def _overview(report, row, uploaded_map):
    rows = report["areas"]
    left, right = st.columns([1.1, 1])
    with left:
        st.markdown("#### 高风险概率分布")
        try:
            geo = json.loads(uploaded_map.getvalue()) if uploaded_map else report.get("geojson")
            if geo:
                grid = report["synthetic"] and not uploaded_map
                _plot(_map_figure(geo, rows, row["area_id"], grid), 340)
                scale = "　".join(
                    f'<span style="color:{c}">■</span> {i*20}–{(i+1)*20}%'
                    for i, c in enumerate(COLORS)
                )
                st.markdown(scale, unsafe_allow_html=True)
                st.caption("橙色轮廓为当前区域，深色轮廓为优先调查区域。")
            else:
                top = rows[:15][::-1]
                _plot(
                    go.Figure(
                        go.Bar(
                            x=[r["probability"] for r in top],
                            y=[str(r["area_id"]) for r in top],
                            marker_color=[TEAL if r["selected"] else "#98b6bc" for r in top],
                            orientation="h",
                        )
                    )
                    .update_xaxes(range=[0, 1], tickformat=".0%")
                    .update_yaxes(type="category"),
                    340,
                )
                st.caption("未提供边界，显示概率最高的前 15 个区域。")
        except (KeyError, TypeError, ValueError, IndexError, AttributeError):
            st.warning("无法绘制区域图。请上传含所有区域 properties.area_id 的多边形 GeoJSON。")
    with right:
        st.markdown("#### 调查顺序")
        st.dataframe(
            [
                {
                    "名次": r["rank"],
                    "区域": r["area_id"],
                    "优先": "是" if r["selected"] else "—",
                    "超阈概率": f'{r["probability"]:.2%}',
                    "均值修正": _pct_change(r["delta_probability"]),
                    "归零名次": r["neutral_rank"],
                    "名单变化": {"entered": "调入", "exited": "调出"}.get(r.get("change"), "—"),
                }
                for r in rows
            ],
            height=340,
            use_container_width=True,
            hide_index=True,
        )
        st.caption("优先名单取自发布包，查看其他区域不会改变排名。")
    if report.get("scenarios"):
        with st.expander("组合情境比较"):
            st.dataframe(
                [
                    {
                        "基础风险": s["baseline"],
                        "状态调整": s["adjustment"],
                        "邻域水平": s["neighborhood"],
                        "样本数": s["n"],
                        "入选数": s["selected"],
                        "平均超阈概率": f'{s["mean_probability"]:.2%}',
                        "平均概率变化": _pct_change(s["mean_delta"]),
                    }
                    for s in report["scenarios"]
                ],
                hide_index=True,
                use_container_width=True,
            )
            st.caption("各组为发布时预测结果，不表示事后命中率或措施效果。")
    if report.get("comparisons"):
        with st.expander("典型区域对照", expanded=True):
            st.caption(
                "分别选择状态修正方向相反且基准密度差最小的区域，以及重复模式不同且预警概率差最小的入选区域。请结合实际差值判断可比性。"
            )
            st.dataframe(list(_comparison_rows(report)), hide_index=True, use_container_width=True)


def _forecast(row):
    left, right = st.columns(2)
    with left:
        st.markdown("#### 本地历史事故与基础预期")
        history = row["history"]
        line = go.Figure()
        for key, name, color in [("count", "观测次数", TEAL), ("base_count", "基准次数", BLUE)]:
            line.add_trace(
                go.Scatter(
                    x=[h["period"] for h in history],
                    y=[h[key] for h in history],
                    name=name,
                    line=dict(color=color, dash="dash" if key == "base_count" else "solid"),
                    mode="lines+markers",
                )
            )
        _plot(line.update_yaxes(rangemode="tozero", title="事故次数"), 300)
        st.caption("横轴为历史时段。基准次数取自本次拟合，用于解释本地状态更新。")
    with right:
        st.markdown("#### 基础风险的主要特征贡献")
        pairs = sorted(row["shap"].items(), key=lambda x: abs(x[1]), reverse=True)[:10][::-1]
        bars = go.Bar(
            x=[v for _, v in pairs],
            y=[k for k, _ in pairs],
            orientation="h",
            marker_color=[ORANGE if v > 0 else TEAL for _, v in pairs],
        )
        _plot(go.Figure(bars).update_yaxes(automargin=True), 300)
        st.caption("TreeSHAP 解释基础树的对数密度输出。贡献值不能解释为概率变化或事故成因。")
    cols = st.columns(4)
    cols[0].metric("校准基准次数", f'{row["base_count"]:.2f}')
    cols[1].metric("预测事故密度", f'{row["expected_density"]:.3f}')
    cols[2].metric("零事故概率", f'{row["zero_probability"]:.2%}')
    cols[3].metric("95% 计数预测区间", f'{row["interval"][0]} – {row["interval"][1]}')
    st.caption(
        f'下一期状态先验均值 {row["state_mean"]:.4f}，方差 {row["state_variance"]:.4f}。'
        f'均值置零时超阈概率 {row["neutral_probability"]:.2%}，排名第 {row["neutral_rank"]}。'
        "仅改变状态均值，保留基准与状态方差，不能代表移除全部历史。"
    )
    with st.expander("邻域依据与完整特征"):
        st.dataframe(
            [
                {"邻区": n["area_id"], "共享边界权重": n["weight"], "上一期事故密度": n["density"]}
                for n in row["neighbors"]
            ],
            hide_index=True,
            use_container_width=True,
        )
        st.caption(f'共享边界仅说明地理邻近。树的参考输出为 {row["shap_base"]:.4f}。')
        st.dataframe(
            [
                {"特征": k, "输入值": str(row["features"].get(k)), "贡献": v}
                for k, v in row["shap"].items()
            ],
            hide_index=True,
            use_container_width=True,
        )


def _evidence(row):
    evidence, decision = row.get("evidence") or {}, row.get("decision") or {}
    if not decision:
        st.info("本区域尚无随预测发布的核查建议。")
        return
    st.markdown("#### 重复事故模式")
    quality = evidence.get("quality")
    if quality:
        st.caption(
            f'回溯窗口内共有 {quality["events_in_window"]} 起事件，'
            f'{quality["valid_events"]} 起具备模式统计所需的类型、时段及点位。'
        )
    patterns = evidence.get("patterns", [])
    if patterns:
        st.dataframe(
            [
                {
                    "点位": p["site_id"],
                    "事故类型": p["crash_type"],
                    "时段": p["time_band"],
                    "参与者": "、".join(p["participants"]),
                    "事故数": p["count"],
                    "不同日期数": len(p["dates"]),
                    "记录编号": "、".join(p["event_ids"]),
                }
                for p in patterns
            ],
            hide_index=True,
            use_container_width=True,
        )
    else:
        st.caption("可用记录未能支持重复模式。请核对明细覆盖和缺失字段。")
    st.markdown("#### 核查建议")
    st.caption(
        {
            "llm": "LLM 辅助解释，叙述需复核",
            "rules_fallback": "模型未返回可用结果，已回退至本地规则",
            "rules": "基于本地证据与规则生成",
        }[decision["mode"]]
    )
    st.text(decision["summary"])
    for i, task in enumerate(decision["checks"], 1):
        with st.container(border=True):
            st.text(f'{i}. {task["site_id"] or row["area_id"]}　{task["action"]}')
            st.text(task["reason"])
            if task["evidence_ids"]:
                st.text("依据　" + "、".join(task["evidence_ids"]))
    if decision["candidates"]:
        st.markdown("#### 待工程评估的候选措施")
        st.dataframe(
            [
                {"点位": c["site_id"], "措施": c["title"], "编号": c["id"], "出处": c["source"]}
                for c in decision["candidates"]
            ],
            hide_index=True,
            use_container_width=True,
        )
    else:
        st.caption("未列出候选措施。")
    for card in decision.get("excluded", []):
        if card.get("status") == "review":
            st.text(f'暂缓 · {card["site_id"]} · {card["title"]} · {card["reason"]}')
    if decision.get("mode") == "llm" and decision.get("matches"):
        with st.expander("模型摘录与引用（待复核）"):
            for m in decision["matches"]:
                st.text(f'{m["card_id"]} · {m["event_id"]} · {m["relation"]}　{m["quote"]}')
    with st.expander("核对知识来源、适用性及排除依据"):
        states = {"supported": "满足条件", "missing": "待补证", "conflict": "条件冲突"}
        for key, title in [("factors", "研究线索"), ("measures", "措施证据")]:
            st.markdown("**" + title + "**")
            cards = evidence.get(key, [])
            if not cards:
                st.caption("无匹配证据")
            else:
                st.dataframe(
                    [
                        {
                            "编号": c["id"],
                            "点位": c["site_id"],
                            "标题": c["title"],
                            "适用性": states[c["status"]],
                            "待补": "、".join(map(str, c["missing"])),
                            "冲突": "、".join(map(str, c["conflicts"])),
                            "要求": json.dumps(c.get("requires", {}), ensure_ascii=False),
                            "已核": json.dumps(c.get("facts", {}), ensure_ascii=False),
                            "对应特征": c.get("feature"),
                            "对数密度贡献": c.get("shap_value"),
                            "研究发现": c.get("finding"),
                            "核查事项": c["check"],
                            "出处": c["source"],
                        }
                        for c in cards
                    ],
                    hide_index=True,
                    use_container_width=True,
                )
        reviewed = [c for c in evidence.get("measures", []) if c.get("review")]
        if reviewed:
            st.markdown("**已归档的工程意见**")
            st.dataframe(
                [
                    {
                        "点位": c["site_id"],
                        "措施编号": c["id"],
                        "结论": c["review"]["disposition"],
                        "复核人": c["review"]["reviewer"],
                        "依据": c["review"]["reason"],
                        "可用时间": c["review"]["available_at"],
                        "来源批次": c["review"]["run_id"],
                    }
                    for c in reviewed
                ],
                hide_index=True,
                use_container_width=True,
            )


def feedback(run_id, area_id, site_id, reviewer, disposition, reason, facts_text, card=None):
    if not all(v.strip() for v in (site_id, reviewer, reason)):
        raise ValueError("请填写点位、复核人和判断依据")
    if disposition not in DISPOSITIONS:
        raise ValueError("无效的复核结论")
    facts = json.loads(facts_text)
    if not isinstance(facts, dict) or any(
        not k.strip()
        or not isinstance(v, (str, int, float, bool))
        or isinstance(v, float)
        and not math.isfinite(v)
        for k, v in facts.items()
    ):
        raise ValueError("事实应为键值对象，值仅限文本、数值或布尔值")
    record = {
        "run_id": run_id,
        "area_id": area_id,
        "site_id": site_id.strip(),
        "reviewer": reviewer.strip(),
        "disposition": disposition,
        "reason": reason.strip(),
        "facts": facts,
        "available_at": datetime.now(timezone.utc).isoformat(),
    }
    if card:
        if card["site_id"] != record["site_id"] or card["kind"] != "measure":
            raise ValueError("复核点位与措施卡片不符")
        record["card_id"] = card["id"]
    return record


def _review(report, row):
    st.markdown("#### 工程复核记录")
    st.caption("导出时间作为资料可用时间，仅供后续运行使用。当前预测保持不变。")
    key = f'review:{report["run_id"]}:{row["area_id"]}'
    cards = {(c["site_id"], c["id"]): c for c in row["evidence"]["measures"]}
    options = {"仅记录现场事实": None}
    for i, ((site, code), item) in enumerate(cards.items(), 1):
        options[f"{i}. {site} · {code} · {item['title']}"] = item
    choice = st.selectbox("关联措施卡片", list(options), key=key)
    card = options[choice]
    with st.form(f"{key}:{choice}"):
        st.text("当前区域　" + row["area_id"])
        a, b, c = st.columns(3)
        site = a.text_input("点位编号", value=card["site_id"] if card else "", disabled=bool(card))
        reviewer = b.text_input("复核人")
        disposition = c.selectbox("复核结论", DISPOSITIONS)
        reason = st.text_input("判断依据")
        facts = st.text_area("新增现场事实（与知识条目的条件字段一致，JSON 对象）", "{}")
        submitted = st.form_submit_button("生成复核记录")
    if submitted:
        try:
            record = feedback(
                report["run_id"], row["area_id"], site, reviewer, disposition, reason, facts, card
            )
        except ValueError as exc:
            st.error(str(exc))
            return
        st.download_button(
            "下载复核 JSON",
            json.dumps([record], ensure_ascii=False, indent=2),
            file_name="review.json",
            mime="application/json",
        )


def render_dashboard():
    st.title("区域交通安全研判")
    st.sidebar.header("本地发布包")
    uploaded = st.sidebar.file_uploader("预测及诊断报告", type=["json"])
    geometry = st.sidebar.file_uploader("区域边界（可选）", type=["geojson", "json"])
    if not uploaded and not DEMO.is_file():
        st.info("从侧栏载入 report.json，或在仓库根目录运行下方命令生成合成案例后刷新。")
        st.code("python -m rtsrda demo", language="bash")
        return
    try:
        report = read_report(uploaded.getvalue() if uploaded else DEMO.read_bytes())
        if report["synthetic"]:
            st.info("合成示例 · 仅供验证分析流程，不能用于实际防控。")
        st.sidebar.text(f'发布　{report["issued_at"]}\n运行　{report["run_id"]}')
        rows = report["areas"]
        st.caption(
            f'第 {report["origin"]} 期发布　 /　预测第 {report["target_period"]} 期　 /　'
            f'密度阈值 {report["threshold"]:.4g}　 /　优先核查 {report["k"]} 个区域，共 {len(rows)} 个'
        )
        lookup = {r["area_id"]: r for r in rows}
        area = st.sidebar.selectbox("查看区域", list(lookup), key="area:" + report["run_id"])
        row = lookup[area]
        first, second, third, fourth = st.columns(4)
        first.metric("当前区域", area)
        second.metric("优先调查" if row["selected"] else "未入选", f'第 {row["rank"]} 名')
        third.metric(
            "高风险概率",
            f'{row["probability"]:.2%}',
            _pct_change(row["delta_probability"]),
            delta_color="off",
        )
        fourth.metric("预测事故次数", f'{row["expected_count"]:.2f}')
        st.caption("概率变化相对于状态均值置零的同次预测。")
        overview, forecast, evidence, review = st.tabs(
            ["区域预警", "预警依据", "循证诊断与决策", "现场复核"]
        )
        with overview:
            _overview(report, row, geometry)
        with forecast:
            _forecast(row)
        with evidence:
            _evidence(row)
        with review:
            _review(report, row)
    except (ValueError, TypeError, KeyError, IndexError, AttributeError, OSError):
        st.error("无法读取发布包，请核对 rtsrda.1 格式、预测期、概率、核查名额与排名。")
