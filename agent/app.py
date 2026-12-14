import streamlit as st

st.set_page_config(page_title="区域交通安全研判", page_icon="🚦", layout="wide")

if st.sidebar.radio("分析系统", ["RTSRDA-LLM", "MSAB-GWRF 历史基线"]) == "RTSRDA-LLM":
    from src.strp_dashboard import render_dashboard

    render_dashboard()
    st.stop()

# 旧系统仅读取其原有数据，不作为 STRP 预警的回退来源。
import html
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit.components.v1 as components

from src.demo_service import DecisionDemoService
from src.entity_utils import display_entity


st.markdown(
    """
    <style>
    .block-container {max-width: 1680px; padding-top: 1rem; padding-bottom: 2rem;}
    div[data-testid="stMetric"] {
        background: #edf5fc;
        border: 1px solid #b7d2e8;
        border-left: 5px solid #0b6f9c;
        padding: .65rem .8rem;
        min-height: 6.4rem;
    }
    div[data-testid="stMetricLabel"] {color: #075a82; font-weight: 700;}
    div[data-testid="stMetricValue"] {
        font-size: clamp(1.15rem, 1.55vw, 1.75rem);
        line-height: 1.22;
        white-space: normal;
        overflow: visible;
        text-overflow: clip;
        word-break: break-word;
    }
    div[data-testid="stMetricDelta"] {white-space: normal;}
    .dashboard-card {
        background: #edf5fc;
        border: 1px solid #b7d2e8;
        border-left: 5px solid #0b6f9c;
        min-height: 6.4rem;
        margin-bottom: 1rem;
        padding: .65rem .8rem;
    }
    .dashboard-card-label {
        color: #075a82;
        font-size: .88rem;
        font-weight: 700;
        line-height: 1.2;
        margin-bottom: .35rem;
    }
    .dashboard-card-value {
        color: #172b3a;
        font-size: clamp(1rem, 1.35vw, 1.45rem);
        font-weight: 650;
        line-height: 1.25;
        overflow-wrap: anywhere;
        word-break: break-word;
    }
    .dashboard-card-detail {color: #506979; font-size: .78rem; margin-top: .3rem;}
    [data-baseweb="tab-list"] {gap: .5rem;}
    [data-baseweb="tab"] {font-size: 1.05rem; font-weight: 650;}
    h2, h3 {color: #123d57;}
    </style>
    """,
    unsafe_allow_html=True,
)


# 后端源码发生变化时自动重建服务，避免Streamlit复用旧类实例。
SERVICE_CACHE_VERSION = tuple(
    sorted(
        (path.name, path.stat().st_mtime_ns)
        for path in Path(__file__).parent.joinpath("src").glob("*.py")
    )
)


@st.cache_resource(show_spinner="正在加载历史数据、模型产物和空间图……")
def get_service(cache_version):
    del cache_version
    return DecisionDemoService()


def metric_text(value, digits=4):
    try:
        return f"{float(value):.{digits}f}"
    except (TypeError, ValueError):
        return "不可用"


def _map_bounds(figure):
    """从绘图副本读取原始经纬度范围，不更改街道边界。"""
    points = []

    def collect(values):
        if (
            isinstance(values, (list, tuple)) and len(values) >= 2
            and isinstance(values[0], (int, float))
            and isinstance(values[1], (int, float))
        ):
            points.append([values[0], _mercator_y(values[1])])
        elif isinstance(values, (list, tuple)):
            for value in values:
                collect(value)

    for feature in figure.data[0].geojson["features"]:
        collect(feature["geometry"]["coordinates"])
    if not points:
        raise ValueError("地图边界没有可用坐标")
    lons, lats = zip(*points)
    return [min(lons), max(lons), min(lats), max(lats)]


def _mercator_y(latitude):
    """只生成屏幕绘制坐标，不更改GeoJSON中的经纬度。"""
    radians = math.radians(latitude)
    return math.degrees(math.log(math.tan(math.pi / 4 + radians / 2)))


def render_map_in_viewport(figure):
    """保持外层图表高度，以等比例投影尽量填满内部地图视野。"""
    map_figure = go.Figure()
    legend_colors = {
        trace.name: trace.marker.color
        for trace in figure.data if trace.type == "scattergeo"
    }
    features = figure.data[0].geojson["features"]
    features = sorted(
        features,
        key=lambda feature: {
            "其他街道": 0, "直接邻居": 1, "当前街道": 2
        }[feature["properties"]["spatial_relation"]],
    )
    for feature in features:
        props = feature["properties"]
        relation = props["spatial_relation"]
        category = relation if relation != "其他街道" else props["risk_level"]
        color = legend_colors.get(category, "#bdbdbd")
        geometry = feature["geometry"]
        polygons = (
            [geometry["coordinates"]]
            if geometry["type"] == "Polygon" else geometry["coordinates"]
        )
        for polygon in polygons:
            if not polygon or not polygon[0]:
                continue
            exterior = polygon[0]
            map_figure.add_trace(go.Scatter(
                x=[point[0] for point in exterior],
                y=[_mercator_y(point[1]) for point in exterior],
                mode="lines",
                fill="toself",
                fillcolor=color,
                line={
                    "color": (
                        "#1e3a8a" if relation == "当前街道"
                        else "#b45309" if relation == "直接邻居"
                        else "#6b7280"
                    ),
                    "width": (
                        2.5 if relation == "当前街道"
                        else 1.3 if relation == "直接邻居"
                        else 0.45
                    ),
                },
                name=props["display_name"],
                showlegend=False,
                hoveron="fills",
                text=(
                    f"{props['display_name']}<br>Area_risk={props['risk']}"
                    f"<br>风险等级={props['risk_level']}<br>空间关系={relation}"
                ),
                hoverinfo="text",
            ))
    for trace in figure.data:
        if trace.type == "scattergeo":
            map_figure.add_trace(go.Scatter(
                x=[None], y=[None], mode="markers",
                marker={
                    "size": trace.marker.size,
                    "color": trace.marker.color,
                    "symbol": "square",
                },
                name=trace.name,
                legendrank=trace.legendrank,
                showlegend=True,
                hoverinfo="skip",
            ))
    layout = figure.layout.to_plotly_json()
    layout.pop("geo", None)
    map_figure.update_layout(layout)
    map_figure.update_layout(
        margin_autoexpand=False,
        legend={"xref": "container", "x": 0.70, "xanchor": "left"},
        xaxis={"visible": False, "showgrid": False, "zeroline": False},
        yaxis={
            "visible": False, "showgrid": False, "zeroline": False,
            "scaleanchor": "x", "scaleratio": 1,
        },
        dragmode="pan",
    )
    script = r"""
    (function () {
      const gd = document.getElementById('{plot_id}');
      const bounds = __BOUNDS__;
      const middleX = (bounds[0] + bounds[1]) / 2;
      const middleY = (bounds[2] + bounds[3]) / 2;
      let lastWidth = -1;
      function keepLegendVisible() {
        const legend = gd.querySelector('g.legend');
        const legendClip = gd.querySelector('clipPath[id^="legend"] rect');
        if (!legend || !legendClip) return;
        // Plotly在窄列和重设坐标轴domain后会把图例裁成45px；保持原条目可见。
        const title = legend.querySelector('text.legendtitletext');
        const needed = Math.max(150, Math.ceil(title?.getComputedTextLength() || 0) + 4);
        legend.querySelector('rect.bg')?.setAttribute('width', needed);
        legendClip.setAttribute('width', needed);
        legend.querySelectorAll('rect.legendtoggle').forEach(
          rect => rect.setAttribute('width', needed)
        );
      }
      gd.on('plotly_afterplot', keepLegendVisible);
      function fitViewport() {
        if (!gd || !gd._fullLayout) return;
        const width = gd.clientWidth;
        if (width < 100 || Math.abs(width - lastWidth) < 1) return;
        lastWidth = width;
        const margin = gd._fullLayout.margin;
        const plotWidth = Math.max(100, width - margin.l - margin.r);
        const plotHeight = Math.max(100, gd.clientHeight - margin.t - margin.b);
        // 绘图区用满可用宽高；图例叠在右上方，不再占用整条右侧地图带。
        const xSpan = (bounds[1] - bounds[0]) * 1.018;
        const ySpan = xSpan * plotHeight / plotWidth;
        Plotly.relayout(gd, {
          'xaxis.domain': [0, 1],
          'yaxis.domain': [0, 1],
          'xaxis.range': [middleX - xSpan / 2, middleX + xSpan / 2],
          'yaxis.range': [middleY - ySpan / 2, middleY + ySpan / 2],
          'yaxis.scaleanchor': 'x',
          'yaxis.scaleratio': 1,
          // 图例内容和配色不变，只将其保留在两种列宽的可见范围内。
          'legend.x': Math.max(0, 1 - 160 / width),
          'legend.xanchor': 'left'
        }).then(keepLegendVisible);
      }
      new ResizeObserver(fitViewport).observe(gd);
      fitViewport();
    })();
    """.replace("__BOUNDS__", json.dumps(_map_bounds(figure)))
    figure_html = map_figure.to_html(
        full_html=False,
        include_plotlyjs=True,
        post_script=script,
        config={"responsive": True, "scrollZoom": True, "displayModeBar": True},
    )
    components.html(
        "<html><head><meta charset='utf-8'>"
        "<style>html,body{margin:0;background:#fff;overflow:hidden}"
        ".plotly-graph-div{width:100%!important}</style></head><body>"
        + figure_html + "</body></html>",
        height=int(map_figure.layout.height),
        scrolling=False,
    )


def dashboard_card(label, value, detail=None):
    detail_html = (
        f'<div class="dashboard-card-detail">{html.escape(str(detail))}</div>'
        if detail
        else ""
    )
    st.markdown(
        '<div class="dashboard-card">'
        f'<div class="dashboard-card-label">{html.escape(str(label))}</div>'
        f'<div class="dashboard-card-value">{html.escape(str(value))}</div>'
        f'{detail_html}</div>',
        unsafe_allow_html=True,
    )


def entity_name(row):
    return display_entity(row["行政区"], row["街道"])


def build_history_bar(history, selected_period, all_periods):
    """以所选周期为起点，动态展示随后最多12个已有历史周期。"""
    start = all_periods.index(selected_period)
    visible_periods = all_periods[start : start + 12]
    frame = history[history["日期区间"].isin(visible_periods)].copy()
    frame["日期区间"] = pd.Categorical(
        frame["日期区间"], categories=visible_periods, ordered=True
    )
    frame = frame.sort_values("日期区间")
    colors = [
        "#0b6f9c" if str(value) == selected_period else "#88bdd4"
        for value in frame["日期区间"]
    ]
    fig = go.Figure(go.Bar(
        x=frame["日期区间"].astype(str),
        y=frame["Area_risk"],
        marker_color=colors,
        customdata=frame[["accident_count"]],
        hovertemplate="周期=%{x}<br>Area_risk=%{y:.4f}<br>事故数=%{customdata[0]}<extra></extra>",
    ))
    fig.update_layout(
        title=f"历史风险柱形图｜从 {selected_period} 开始",
        xaxis_title="历史周期",
        yaxis_title="Area_risk",
        height=330,
        margin={"l": 45, "r": 15, "t": 55, "b": 85},
        paper_bgcolor="#ffffff",
        plot_bgcolor="#ffffff",
    )
    fig.update_xaxes(tickangle=-45, gridcolor="#edf2f7")
    fig.update_yaxes(gridcolor="#e2e8f0")
    return fig


def build_feature_violin(period_frame, raw, shap_rows):
    features = [
        row["feature"] for row in shap_rows[:8]
        if row["feature"] in period_frame.columns
    ]
    long_rows = []
    selected_points = []
    for feature in features:
        values = pd.to_numeric(period_frame[feature], errors="coerce")
        mean = values.mean()
        std = values.std(ddof=0)
        std = std if pd.notna(std) and std > 0 else 1.0
        normalized = (values - mean) / std
        long_rows.extend(
            {"特征": feature, "标准化值": value}
            for value in normalized.dropna().tolist()
        )
        selected_value = pd.to_numeric(
            pd.Series([raw.get(feature)]), errors="coerce"
        ).iloc[0]
        if pd.notna(selected_value):
            selected_points.append({
                "特征": feature,
                "标准化值": (selected_value - mean) / std,
                "原始值": selected_value,
            })

    frame = pd.DataFrame(long_rows)
    fig = px.violin(
        frame,
        x="特征",
        y="标准化值",
        box=True,
        points=False,
        color="特征",
        color_discrete_sequence=["#83b9d3"] * max(len(features), 1),
    )
    if selected_points:
        selected = pd.DataFrame(selected_points)
        fig.add_trace(go.Scatter(
            x=selected["特征"],
            y=selected["标准化值"],
            mode="markers",
            marker={
                "color": "#d7191c",
                "size": 9,
                "line": {"color": "#ffffff", "width": 1},
            },
            customdata=selected[["原始值"]],
            hovertemplate=(
                "当前街道<br>%{x}<br>标准化值=%{y:.3f}"
                "<br>原始值=%{customdata[0]:.4f}<extra></extra>"
            ),
            name="当前街道",
        ))
    fig.update_layout(
        title="特征值Violin图｜当前周期170实体",
        height=700,
        showlegend=False,
        margin={"l": 45, "r": 10, "t": 55, "b": 130},
        paper_bgcolor="#ffffff",
        plot_bgcolor="#ffffff",
    )
    fig.update_xaxes(tickangle=-55, gridcolor="#edf2f7")
    fig.update_yaxes(title="周期内标准化特征值", gridcolor="#e2e8f0")
    return fig


def build_holdout_line(holdout):
    frame = holdout[["target_period", "observed_risk", "predicted_risk"]].copy()
    frame = frame.rename(columns={
        "target_period": "周期",
        "observed_risk": "真实值",
        "predicted_risk": "预测值",
    }).melt(id_vars="周期", var_name="序列", value_name="Area_risk")
    fig = px.line(
        frame,
        x="周期",
        y="Area_risk",
        color="序列",
        markers=True,
        color_discrete_map={"真实值": "#0b6f9c", "预测值": "#e76f51"},
    )
    fig.update_layout(
        title="真实值 vs 预测值风险折线图｜最近8期滚动回测",
        height=330,
        margin={"l": 45, "r": 15, "t": 55, "b": 85},
        legend_title_text="",
        paper_bgcolor="#ffffff",
        plot_bgcolor="#ffffff",
    )
    fig.update_xaxes(tickangle=-35, gridcolor="#edf2f7")
    fig.update_yaxes(gridcolor="#e2e8f0")
    return fig


try:
    service = get_service(SERVICE_CACHE_VERSION)
except FileNotFoundError:
    st.info("历史基线需要本地面板与 MSAB-GWRF 产物。可切换到 RTSRDA-LLM 查看独立发布的预警。")
    st.stop()
status = service.status()
catalog = pd.DataFrame(service.entity_catalog())
all_periods = service.periods()

st.title("北京市城六区交通事故风险决策智能体")
st.caption("To bridge the gap between spatial risk modeling and actionable urban traffic safety decisions.")

with st.sidebar:
    st.header("分析对象")
    districts = sorted(catalog["district"].unique().tolist())
    default_district = districts.index("东城区") if "东城区" in districts else 0
    district = st.selectbox("行政区", districts, index=default_district)
    district_catalog = catalog[catalog["district"] == district]
    display_name = st.selectbox("街道实体", district_catalog["display_name"].tolist())
    selected = district_catalog[district_catalog["display_name"] == display_name].iloc[0]
    period = st.selectbox("历史周期", all_periods, index=0)

    st.divider()
    st.subheader("系统状态")
    st.write(f"历史数据：{status['history']['raw_shape'][0]}行 / {len(all_periods)}周期")
    st.write(f"空间图：{status['spatial']['node_count']}节点 / {status['spatial']['edge_count']}边")
    st.write(f"模型产物：{'已接入' if status['models']['available'] else '缺失'}")
    llm_status = status["llm"]
    if llm_status["client_ready"]:
        st.write(
            f"LLM客户端：已配置（{llm_status['endpoint_type']} / "
            f"{llm_status['model']}）"
        )
        st.caption("实际连通性在生成报告时验证")
    else:
        reason = llm_status["unavailable_reason"] or "连接参数未配置完整"
        st.write(f"LLM：未启用（{reason}）")
        st.caption("报告和问答使用证据约束的确定性模式")

try:
    bundle = service.analyze(selected["street_name"], period, selected["district"])
except Exception as exc:
    st.error(f"分析失败：{exc}")
    st.stop()

raw = bundle["raw_record"]
forecast = bundle.get("forecast") or {}
spatial = bundle["spatial"]
history = pd.DataFrame(bundle["history_records"])
history["Area_risk"] = pd.to_numeric(history["Area_risk"], errors="coerce")
period_frame = service.data.find_records_by_date(period).copy()
period_frame["Area_risk"] = pd.to_numeric(period_frame["Area_risk"], errors="coerce")
period_frame["display_name"] = period_frame.apply(entity_name, axis=1)
highest = period_frame.loc[period_frame["Area_risk"].idxmax()]
lowest = period_frame.loc[period_frame["Area_risk"].idxmin()]
priority = highest

analysis_tab, governance_tab = st.tabs(["一、数据分析", "二、治理建议"])

with analysis_tab:
    left, center, right = st.columns([1.05, 4.5, 1.15])
    with left:
        dashboard_card("时间", period)
        dashboard_card(
            "最高风险街道",
            highest["display_name"],
            f"风险值 {metric_text(highest['Area_risk'])}",
        )
        dashboard_card(
            "最低风险街道",
            lowest["display_name"],
            f"风险值 {metric_text(lowest['Area_risk'])}",
        )
        dashboard_card("优先治理", priority["display_name"], "按当前风险排序")
    with center:
        risk_figure = service.build_map_figure(bundle)
        risk_figure.update_layout(
            title=f"城六区风险热力图｜{period}",
            height=570,
            margin={"l": 0, "r": 0, "t": 70, "b": 0},
        )
        render_map_in_viewport(risk_figure)
    with right:
        dashboard_card("当前街道", bundle["entity"]["display_name"])
        dashboard_card("当前事故风险", metric_text(raw.get("Area_risk")))
        dashboard_card("当前事故数", metric_text(raw.get("accident_count"), 0))
        dashboard_card("历史平均风险", metric_text(bundle["history_summary"]["mean_area_risk"]))
        dashboard_card("历史最高风险", metric_text(bundle["history_summary"]["max_area_risk"]))

    st.divider()
    feature_col, trend_col, model_col = st.columns([1.45, 2.15, 1.25])
    with feature_col:
        st.plotly_chart(
            build_feature_violin(period_frame, raw, bundle["shap"]),
            use_container_width=True,
            key=f"violin-{period}-{bundle['entity']['entity_id']}",
        )
        st.caption("各特征单位不同，因此按所选周期170个实体分别标准化；红点为当前街道。")
    with trend_col:
        st.plotly_chart(
            build_history_bar(history, period, all_periods),
            use_container_width=True,
            key=f"history-bar-{period}-{bundle['entity']['entity_id']}",
        )
        holdout = pd.DataFrame(bundle["holdout"])
        if not holdout.empty:
            st.plotly_chart(
                build_holdout_line(holdout),
                use_container_width=True,
                key=f"holdout-{bundle['entity']['entity_id']}",
            )
        else:
            st.warning("当前实体没有可用滚动回测数据。")
    with model_col:
        st.subheader("预测与SHAP")
        if forecast:
            st.metric("预测周期", forecast["forecast_period"])
            st.metric("预测Area_risk", metric_text(forecast["predicted_risk"]))
            st.metric(
                "90%经验区间",
                f"{metric_text(forecast['prediction_lower'])}–"
                f"{metric_text(forecast['prediction_upper'])}",
            )
        shap_frame = pd.DataFrame(bundle["shap"][:8])
        if not shap_frame.empty:
            shap_colors = np.where(
                shap_frame["signed_shap"] >= 0, "#d95f0e", "#3182bd"
            )
            shap_figure = go.Figure(go.Bar(
                x=shap_frame["signed_shap"],
                y=shap_frame["feature"],
                orientation="h",
                marker_color=shap_colors,
                customdata=shap_frame[["abs_shap", "direction"]],
                hovertemplate=(
                    "%{y}<br>signed SHAP=%{x:.4f}<br>"
                    "abs SHAP=%{customdata[0]:.4f}<br>"
                    "%{customdata[1]}<extra></extra>"
                ),
            ))
            shap_figure.update_layout(
                title="街道长期空间加权SHAP",
                height=390,
                margin={"l": 10, "r": 10, "t": 50, "b": 35},
                paper_bgcolor="#ffffff",
                plot_bgcolor="#ffffff",
                yaxis={"autorange": "reversed"},
            )
            st.plotly_chart(
                shap_figure,
                use_container_width=True,
                key=f"shap-{bundle['entity']['entity_id']}",
            )
        st.caption("预测和SHAP来自智能体外部离线模型；SHAP不是所选周的因果解释。")
        with st.expander("查看所选周期33个原始字段"):
            st.dataframe(
                pd.DataFrame([raw]).T.rename(columns={0: "值"}),
                use_container_width=True,
            )

with governance_tab:
    meta_col, spatial_col = st.columns([1.05, 4.75])
    with meta_col:
        dashboard_card("时间", period)
        dashboard_card("当前街道", bundle["entity"]["display_name"])
        dashboard_card("治理类型", spatial["quadrant"])
        dashboard_card("决策角色", spatial["spatial_role"])
    with spatial_col:
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("度中心性", metric_text(spatial["degree_centrality"]))
        c2.metric("介数中心性", metric_text(spatial["betweenness_centrality"]))
        c3.metric("邻居数", spatial["degree"])
        c4.metric("邻居加权风险", metric_text(spatial["neighbor_weighted_risk"]))
        spatial_figure = service.build_map_figure(bundle)
        spatial_figure.update_layout(
            title=f"空间证据地图｜{period}｜当前街道及其邻域",
            height=585,
            margin={"l": 0, "r": 0, "t": 78, "b": 0},
        )
        render_map_in_viewport(spatial_figure)
        st.caption("白色底图；蓝色为当前街道，橙色为直接邻居，其余170实体按风险等级着色。")

    st.divider()
    report_col, advice_col, evidence_col = st.columns([1.5, 2.15, 1.0])
    current_report_key = f"{period}|{bundle['entity']['entity_id']}"
    with report_col:
        st.subheader("证据报告")
        if st.button("生成当前对象证据报告", type="primary", key="generate-report"):
            st.session_state["report_result"] = {
                "key": current_report_key,
                "result": service.generate_report(bundle, save=True),
            }
        saved_report = st.session_state.get("report_result") or {}
        report_result = (
            saved_report.get("result")
            if saved_report.get("key") == current_report_key
            else None
        )
        if report_result:
            st.success(
                f"生成方式：{report_result['generation_mode']}；"
                f"证据检查：{'通过' if report_result['check']['passed'] else '未通过'}"
            )
            st.markdown(report_result["report"])
            st.download_button(
                "下载Markdown报告",
                data=report_result["report"].encode("utf-8"),
                file_name=Path(report_result.get("report_path", "report.md")).name,
                mime="text/markdown",
            )
        elif saved_report:
            st.caption("街道或周期已改变，请为当前对象重新生成报告。")
        else:
            st.info("点击按钮生成包含历史、模型、SHAP和空间证据编号的报告。")

    with advice_col:
        st.subheader("治理建议")
        if spatial["spatial_role"] == "本地风险源":
            st.warning("优先治理本街道内部风险因素，并持续监测对邻接街道的潜在压力。")
        elif spatial["spatial_role"] == "潜在外溢承压区":
            st.warning("邻域压力相对较高，建议加强跨街道联动监测和信息共享。")
        elif spatial["spatial_role"] == "协同治理区":
            st.warning("本地与邻域风险均处于相对高位，建议实施相邻街道协同治理。")
        else:
            st.info("当前本地和邻域风险相对较低，保持常态监测。")

        for index, item in enumerate(bundle["knowledge"][:3], 1):
            st.markdown(
                f"**{index}. 围绕“{item.get('feature')}”**  "
                f"事前：{item.get('before_suggestion')}  "
                f"风险时段：{item.get('during_suggestion')}  "
                f"事后：{item.get('after_suggestion')}"
            )
        st.caption("网页只展示与当前证据匹配后的治理建议；后台知识库原文、机制和审核字段不对外展示。")

        st.subheader("模型问答助手")
        question = st.text_input(
            "问题",
            placeholder="例如：当前街道有哪些邻居？下一期预测怎样？为什么提出这些建议？",
            key=f"governance-question-{current_report_key}",
        )
        if question:
            st.markdown(service.answer_question(bundle, question))
        else:
            st.caption("当前使用确定性证据路由；本地LLM接入后仍将只允许解释结构化证据。")

    with evidence_col:
        st.subheader("证据核查")
        st.metric("空间证据条数", len(spatial.get("evidence", [])))
        st.metric("原始字段", len(raw))
        st.metric("SHAP因素", len(bundle.get("shap", [])))
        with st.expander("查看空间证据对象"):
            st.json(spatial)
        with st.expander("查看原始字段"):
            st.dataframe(
                pd.DataFrame([raw]).T.rename(columns={0: "值"}),
                use_container_width=True,
            )
        with st.expander("查看特征分析摘要"):
            st.dataframe(
                pd.DataFrame(bundle["shap"])[
                    ["local_rank", "feature", "signed_shap", "abs_shap", "direction"]
                ],
                use_container_width=True,
                hide_index=True,
            )
