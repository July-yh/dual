import copy
import json
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional

import networkx as nx
import pandas as pd

from .config import ADJACENCY_EDGES_PATH, ALL_STREETS_GEOJSON_PATH, MAP_DIR
from .entity_utils import display_entity, make_entity_id, parse_entity_selector
from .risk_level import assign_risk_level


class SpatialAnalysisService:
    """确定性计算空间关系；LLM只消费本服务产生的证据包。"""

    CALCULATION_VERSION = "spatial-evidence-v1"

    def __init__(self, data_loader, edges_path: Optional[Path] = None, geojson_path: Optional[Path] = None):
        self.data_loader = data_loader
        self.edges_path = Path(edges_path or ADJACENCY_EDGES_PATH)
        self.geojson_path = Path(geojson_path or ALL_STREETS_GEOJSON_PATH)
        self.edges_df = pd.read_csv(self.edges_path, encoding="utf-8-sig")
        self.geojson = json.loads(self.geojson_path.read_text(encoding="utf-8"))
        self.graph = self._build_graph()
        self.degree_centrality = nx.degree_centrality(self.graph)
        self.betweenness_centrality = nx.betweenness_centrality(
            self.graph, weight="distance", normalized=True
        )

    def _build_graph(self) -> nx.Graph:
        graph = nx.Graph()
        for feature in self.geojson.get("features", []):
            props = feature.get("properties", {})
            entity_id = props.get("street_id")
            if entity_id:
                graph.add_node(
                    entity_id,
                    street_name=props.get("street_name"),
                    district=props.get("district_name"),
                )

        for _, row in self.edges_df.iterrows():
            boundary = max(float(row.get("shared_boundary_length_m", 0.0)), 0.001)
            graph.add_edge(
                row["street_id_a"],
                row["street_id_b"],
                shared_boundary_length_m=boundary,
                distance=1.0 / boundary,
            )
        return graph

    def summary(self) -> Dict:
        return {
            "available": True,
            "node_count": self.graph.number_of_nodes(),
            "edge_count": self.graph.number_of_edges(),
            "geojson_feature_count": len(self.geojson.get("features", [])),
            "edges_path": str(self.edges_path),
            "geojson_path": str(self.geojson_path),
            "calculation_version": self.CALCULATION_VERSION,
        }

    def _resolve_entity(self, street: str, district: Optional[str] = None) -> Dict:
        street_name, parsed_district = parse_entity_selector(street)
        district_name = district or parsed_district
        if not district_name:
            options = self.data_loader.street_options(street_name)
            if len(options) != 1:
                raise ValueError(f"{street_name}需要指定行政区：{'、'.join(options)}")
            _, district_name = parse_entity_selector(options[0])
        entity_id = make_entity_id(district_name, street_name)
        if entity_id not in self.graph:
            raise ValueError(f"空间图中不存在实体：{entity_id}")
        return {"entity_id": entity_id, "street_name": street_name, "district": district_name}

    def _period_risk_map(self, date_range: str) -> Dict[str, float]:
        df = self.data_loader.find_records_by_date(date_range).copy()
        if df.empty:
            raise ValueError(f"没有日期区间：{date_range}")
        df["Area_risk"] = pd.to_numeric(df["Area_risk"], errors="coerce")
        return {
            make_entity_id(row["行政区"], row["街道"]): float(row["Area_risk"])
            for _, row in df.dropna(subset=["Area_risk"]).iterrows()
        }

    def _neighbor_risk(self, entity_id: str, risk_map: Dict[str, float]) -> Optional[float]:
        weighted_sum = 0.0
        total_weight = 0.0
        for neighbor in self.graph.neighbors(entity_id):
            if neighbor not in risk_map:
                continue
            weight = self.graph[entity_id][neighbor]["shared_boundary_length_m"]
            weighted_sum += weight * risk_map[neighbor]
            total_weight += weight
        return weighted_sum / total_weight if total_weight else None

    def analyze(self, street: str, date_range: str, district: Optional[str] = None) -> Dict:
        entity = self._resolve_entity(street, district)
        entity_id = entity["entity_id"]
        risk_map = self._period_risk_map(date_range)
        local_risk = risk_map.get(entity_id)
        if local_risk is None:
            raise ValueError(f"{display_entity(entity['district'], entity['street_name'])}在{date_range}没有风险值")

        neighbor_rows: List[Dict] = []
        raw_contributions = []
        for neighbor_id in self.graph.neighbors(entity_id):
            attrs = self.graph.nodes[neighbor_id]
            edge = self.graph[entity_id][neighbor_id]
            risk = risk_map.get(neighbor_id)
            raw = edge["shared_boundary_length_m"] * risk if risk is not None else 0.0
            raw_contributions.append(raw)
            neighbor_rows.append({
                "entity_id": neighbor_id,
                "street_name": attrs.get("street_name"),
                "district": attrs.get("district"),
                "display_name": display_entity(attrs.get("district"), attrs.get("street_name")),
                "risk": risk,
                "risk_level": assign_risk_level(risk),
                "shared_boundary_length_m": edge["shared_boundary_length_m"],
                "cross_district": attrs.get("district") != entity["district"],
            })

        contribution_total = sum(raw_contributions)
        for item, raw in zip(neighbor_rows, raw_contributions):
            item["pressure_contribution"] = raw / contribution_total if contribution_total else 0.0
        neighbor_rows.sort(key=lambda item: item["pressure_contribution"], reverse=True)

        neighbor_risk = self._neighbor_risk(entity_id, risk_map)
        all_neighbor_risks = {
            node: self._neighbor_risk(node, risk_map)
            for node in self.graph.nodes if node in risk_map
        }
        local_threshold = float(pd.Series(list(risk_map.values())).median())
        neighbor_values = [value for value in all_neighbor_risks.values() if value is not None]
        neighbor_threshold = float(pd.Series(neighbor_values).median()) if neighbor_values else 0.0

        local_high = local_risk >= local_threshold
        neighbor_high = neighbor_risk is not None and neighbor_risk >= neighbor_threshold
        if local_high and neighbor_high:
            quadrant = "高本地风险—高邻域压力"
            spatial_role = "协同治理区"
        elif local_high:
            quadrant = "高本地风险—低邻域压力"
            spatial_role = "本地风险源"
        elif neighbor_high:
            quadrant = "低本地风险—高邻域压力"
            spatial_role = "潜在外溢承压区"
        else:
            quadrant = "低本地风险—低邻域压力"
            spatial_role = "相对低风险区"

        spillover_pressure = neighbor_risk - local_risk if neighbor_risk is not None else None
        evidence = [
            _evidence("S-001", "直接邻接", len(neighbor_rows), "个", self.edges_path),
            _evidence("S-002", "度中心性", self.degree_centrality.get(entity_id), None, self.edges_path),
            _evidence("S-003", "介数中心性", self.betweenness_centrality.get(entity_id), None, self.edges_path),
            _evidence("S-004", "本地Area_risk", local_risk, None, "files/DATA/Beijing.csv"),
            _evidence("S-005", "共享边界加权邻域风险", neighbor_risk, None, self.edges_path),
            _evidence("S-006", "邻域风险减本地风险", spillover_pressure, None, self.edges_path),
            _evidence("S-007", "空间四象限", quadrant, None, self.edges_path),
            _evidence("S-008", "空间角色", spatial_role, None, self.edges_path),
        ]

        return {
            **entity,
            "display_name": display_entity(entity["district"], entity["street_name"]),
            "period": date_range,
            "local_risk": local_risk,
            "local_risk_level": assign_risk_level(local_risk),
            "neighbor_weighted_risk": neighbor_risk,
            "spillover_pressure": spillover_pressure,
            "degree": int(self.graph.degree(entity_id)),
            "degree_centrality": self.degree_centrality.get(entity_id),
            "betweenness_centrality": self.betweenness_centrality.get(entity_id),
            "cross_district_neighbor_count": sum(item["cross_district"] for item in neighbor_rows),
            "quadrant": quadrant,
            "spatial_role": spatial_role,
            "thresholds": {
                "period_local_risk_median": local_threshold,
                "period_neighbor_risk_median": neighbor_threshold,
                "note": "四象限阈值采用当前周期170实体的中位数，仅用于相对空间类型识别",
            },
            "neighbors": neighbor_rows,
            "top_contributing_neighbors": neighbor_rows[:5],
            "evidence": evidence,
            "source_files": [str(self.edges_path), str(self.geojson_path), "files/DATA/Beijing.csv"],
            "calculation_version": self.CALCULATION_VERSION,
            "generated_at": datetime.now().isoformat(timespec="seconds"),
        }

    def llm_digest(self, packet: Dict) -> str:
        """把空间图压缩成LLM易理解、不可自由发挥的证据摘要。"""
        lines = [
            "【空间事实：必须使用，不得自行计算或补充邻居】",
            f"分析实体：{packet['display_name']}；周期：{packet['period']}",
            f"空间类型：{packet['quadrant']}；角色：{packet['spatial_role']} [S-007][S-008]",
            f"本地风险：{packet['local_risk']:.4f} [S-004]",
            f"邻域加权风险：{packet['neighbor_weighted_risk']:.4f} [S-005]",
            f"外溢压力（邻域-本地）：{packet['spillover_pressure']:.4f} [S-006]",
            f"直接邻居：{packet['degree']}个；跨区邻居：{packet['cross_district_neighbor_count']}个 [S-001]",
            f"度中心性：{packet['degree_centrality']:.4f} [S-002]；介数中心性：{packet['betweenness_centrality']:.4f} [S-003]",
            "邻域压力贡献前列：",
        ]
        for item in packet["top_contributing_neighbors"]:
            lines.append(
                f"- {item['display_name']}：风险={item['risk']:.4f}，"
                f"共享边界={item['shared_boundary_length_m']:.1f}米，"
                f"压力贡献={item['pressure_contribution']:.1%}"
            )
        lines.extend([
            "解释规则：",
            "- 高本地—低邻域表示优先治理本地因素；低本地—高邻域表示关注外部压力；高—高表示跨街道协同。",
            "- 只能把上述邻居称为相邻街道。不得编造路口、传播路径、交通流或因果关系。",
            "- 每个空间结论必须保留对应的[S-*]证据编号。",
        ])
        return "\n".join(lines)

    def build_evidence_map_figure(self, packet: Dict):
        """构建原始街道边界的城六区地图，供网页和导出共用。"""
        try:
            import plotly.graph_objects as go
        except ImportError as exc:
            raise ImportError("地图功能需要 plotly，请运行：python -m pip install plotly") from exc

        geojson = copy.deepcopy(self.geojson)
        risk_map = self._period_risk_map(packet["period"])
        neighbor_ids = {item["entity_id"] for item in packet["neighbors"]}

        for feature in geojson.get("features", []):
            feature["geometry"] = _normalize_geojson_winding(feature.get("geometry", {}))
            props = feature.setdefault("properties", {})
            entity_id = props.get("street_id")
            risk = risk_map.get(entity_id)
            props["risk"] = round(risk, 4) if risk is not None else None
            props["risk_level"] = assign_risk_level(risk)
            props["display_name"] = display_entity(props.get("district_name"), props.get("street_name"))
            props["spatial_relation"] = (
                "当前街道" if entity_id == packet["entity_id"]
                else "直接邻居" if entity_id in neighbor_ids
                else "其他街道"
            )

        rows = []
        for feature in geojson.get("features", []):
            props = feature["properties"]
            relation = props["spatial_relation"]
            category = relation if relation != "其他街道" else props["risk_level"]
            rows.append({
                "entity_id": props["street_id"],
                "街道": props["display_name"],
                "Area_risk": props["risk"],
                "风险等级": props["risk_level"],
                "空间关系": relation,
                "地图类别": category,
            })

        color_map = {
            "当前街道": "#2563eb",
            "直接邻居": "#f59e0b",
            "低风险": "#2ca25f",
            "中风险": "#fee08b",
            "高风险": "#f97316",
            "极高风险": "#d7191c",
            "未知风险": "#bdbdbd",
        }
        level_codes = {
            "低风险": 0,
            "中风险": 1,
            "高风险": 2,
            "极高风险": 3,
            "未知风险": 4,
        }
        level_colorscale = [
            [0.0, color_map["低风险"]], [0.199999, color_map["低风险"]],
            [0.2, color_map["中风险"]], [0.399999, color_map["中风险"]],
            [0.4, color_map["高风险"]], [0.599999, color_map["高风险"]],
            [0.6, color_map["极高风险"]], [0.799999, color_map["极高风险"]],
            [0.8, color_map["未知风险"]], [1.0, color_map["未知风险"]],
        ]
        fig = go.Figure()
        fig.add_trace(go.Choropleth(
            geojson=geojson,
            locations=[row["entity_id"] for row in rows],
            z=[level_codes[row["风险等级"]] for row in rows],
            zmin=-0.5,
            zmax=4.5,
            colorscale=level_colorscale,
            showscale=False,
            showlegend=False,
            featureidkey="properties.street_id",
            customdata=[
                [row["街道"], row["Area_risk"], row["风险等级"], row["空间关系"]]
                for row in rows
            ],
            hovertemplate=(
                "%{customdata[0]}<br>Area_risk=%{customdata[1]}"
                "<br>风险等级=%{customdata[2]}<br>空间关系=%{customdata[3]}"
                "<extra></extra>"
            ),
            marker={"line": {"color": "#6b7280", "width": 0.45}},
            name="周期风险",
        ))

        row_lookup = {row["entity_id"]: row for row in rows}

        def add_relation_overlay(entity_ids, name, fill_color, line_color, line_width):
            overlay_ids = [entity_id for entity_id in entity_ids if entity_id in row_lookup]
            if not overlay_ids:
                return
            overlay_geojson = {
                "type": "FeatureCollection",
                "features": [
                    feature for feature in geojson["features"]
                    if feature["properties"]["street_id"] in overlay_ids
                ],
            }
            overlay_rows = [row_lookup[entity_id] for entity_id in overlay_ids]
            fig.add_trace(go.Choropleth(
                geojson=overlay_geojson,
                locations=overlay_ids,
                z=[1] * len(overlay_ids),
                zmin=0,
                zmax=1,
                colorscale=[[0, fill_color], [1, fill_color]],
                showscale=False,
                showlegend=False,
                featureidkey="properties.street_id",
                customdata=[
                    [row["街道"], row["Area_risk"], row["风险等级"], name]
                    for row in overlay_rows
                ],
                hovertemplate=(
                    "%{customdata[0]}<br>Area_risk=%{customdata[1]}"
                    "<br>风险等级=%{customdata[2]}<br>空间关系=%{customdata[3]}"
                    "<extra></extra>"
                ),
                marker={"line": {"color": line_color, "width": line_width}},
                name=name,
            ))

        add_relation_overlay(
            sorted(neighbor_ids), "直接邻居", color_map["直接邻居"], "#b45309", 1.4
        )
        add_relation_overlay(
            [packet["entity_id"]], "当前街道", color_map["当前街道"], "#1e3a8a", 3.0
        )

        for legend_rank, legend_name in enumerate(
            ["低风险", "中风险", "高风险", "极高风险", "直接邻居", "当前街道"]
        ):
            fig.add_trace(go.Scattergeo(
                lon=[None],
                lat=[None],
                mode="markers",
                marker={"size": 11, "color": color_map[legend_name], "symbol": "square"},
                name=legend_name,
                showlegend=True,
                hoverinfo="skip",
                legendrank=legend_rank,
            ))
        fig.update_geos(
            fitbounds="locations",
            visible=False,
            projection_type="mercator",
            bgcolor="#ffffff",
            landcolor="#ffffff",
            lakecolor="#ffffff",
            oceancolor="#ffffff",
            showland=True,
            showlakes=True,
            showocean=True,
        )
        fig.update_layout(
            title=f"北京市城六区交通事故风险空间证据地图｜{packet['period']}",
            height=760,
            margin={"r": 0, "t": 92, "l": 0, "b": 0},
            paper_bgcolor="#ffffff",
            plot_bgcolor="#ffffff",
            geo_bgcolor="#ffffff",
            legend_title_text="风险等级 / 空间关系",
            legend_bgcolor="rgba(255,255,255,0.92)",
            annotations=[
                {
                    "text": (
                        f"范围：城六区全部{len(rows)}个实体；"
                        f"蓝色：当前街道 {packet['display_name']}；橙色：直接邻居"
                    ),
                    "xref": "paper",
                    "yref": "paper",
                    "x": 0,
                    "y": 1.035,
                    "showarrow": False,
                    "xanchor": "left",
                    "font": {"size": 13, "color": "#374151"},
                }
            ],
        )
        return fig

    def create_evidence_map(self, packet: Dict, output_name: Optional[str] = None) -> str:
        """导出可独立打开的周期级城六区空间证据地图。"""
        output_name = output_name or (
            f"spatial_城六区_{packet['period'].replace('~', '_')}_{packet['entity_id']}.html"
        )
        output_path = MAP_DIR / output_name
        fig = self.build_evidence_map_figure(packet)
        fig.write_html(output_path, include_plotlyjs=True, full_html=True)
        return str(output_path)


def _normalize_geojson_winding(geometry: Dict) -> Dict:
    """按Plotly/D3球面投影要求统一环方向，避免外环填满整个视窗。"""
    result = copy.deepcopy(geometry)
    geometry_type = result.get("type")
    coordinates = result.get("coordinates", [])
    if geometry_type == "Polygon":
        result["coordinates"] = _orient_polygon_rings(coordinates)
    elif geometry_type == "MultiPolygon":
        result["coordinates"] = [
            _orient_polygon_rings(polygon) for polygon in coordinates
        ]
    return result


def _orient_polygon_rings(rings):
    if not rings:
        return rings
    return [
        _orient_ring(ring, counterclockwise=(index != 0))
        for index, ring in enumerate(rings)
    ]


def _orient_ring(ring, counterclockwise: bool):
    if len(ring) < 4:
        return ring
    signed_area = sum(
        ring[index][0] * ring[index + 1][1]
        - ring[index + 1][0] * ring[index][1]
        for index in range(len(ring) - 1)
    ) / 2.0
    is_counterclockwise = signed_area > 0
    return list(reversed(ring)) if is_counterclockwise != counterclockwise else ring


def _evidence(evidence_id: str, claim: str, value, unit, source) -> Dict:
    return {
        "evidence_id": evidence_id,
        "claim": claim,
        "value": value,
        "unit": unit,
        "source": str(source),
        "calculation_version": SpatialAnalysisService.CALCULATION_VERSION,
    }
