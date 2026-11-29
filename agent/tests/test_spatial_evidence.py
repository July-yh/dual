from pathlib import Path
import copy

from src.spatial_analysis import _normalize_geojson_winding


def test_spatial_graph_contract(demo_service):
    summary = demo_service.spatial.summary()
    assert summary["node_count"] == 170
    assert summary["edge_count"] == 492
    assert summary["geojson_feature_count"] == 170


def test_spatial_packet_contains_evidence(donghuamen_bundle):
    spatial = donghuamen_bundle["spatial"]
    assert spatial["degree"] == len(spatial["neighbors"])
    assert spatial["degree"] > 0
    assert spatial["neighbor_weighted_risk"] is not None
    assert spatial["quadrant"]
    assert {item["evidence_id"] for item in spatial["evidence"]} >= {
        "S-001", "S-004", "S-005", "S-007", "S-008"
    }


def test_two_balizhuang_entities_have_different_neighborhoods(demo_service):
    period = "2020-11-01~2020-11-07"
    chaoyang = demo_service.spatial.analyze("八里庄街道", period, "朝阳区")
    haidian = demo_service.spatial.analyze("八里庄街道", period, "海淀区")
    chaoyang_neighbors = {item["entity_id"] for item in chaoyang["neighbors"]}
    haidian_neighbors = {item["entity_id"] for item in haidian["neighbors"]}
    assert chaoyang["entity_id"] != haidian["entity_id"]
    assert chaoyang_neighbors != haidian_neighbors


def test_every_catalog_entity_can_be_analyzed(demo_service):
    """防止名称解析等缺陷只在少数街道上出现而被抽样测试漏掉。"""
    period = demo_service.periods()[0]
    failures = []
    for entity in demo_service.entity_catalog():
        try:
            bundle = demo_service.analyze(
                entity["street_name"],
                period,
                entity["district"],
            )
            assert bundle["entity"]["entity_id"] == entity["entity_id"]
        except Exception as exc:  # 收集完整清单，便于一次定位所有异常实体
            failures.append((entity["entity_id"], str(exc)))
    assert not failures, failures


def test_interactive_map_can_be_generated(demo_service, donghuamen_bundle):
    path = Path(demo_service.create_map(donghuamen_bundle))
    assert path.exists()
    assert path.stat().st_size > 1_000_000
    html = path.read_text(encoding="utf-8")
    assert "\\u4e1c\\u534e\\u95e8\\u8857\\u9053" in html
    assert "\\u76f4\\u63a5\\u90bb\\u5c45" in html
    assert "\\u5317\\u4eac\\u5e02\\u57ce\\u516d\\u533a" in html
    assert "#ffffff" in html
    assert "#2563eb" in html


def test_every_period_has_a_complete_citywide_risk_layer(demo_service):
    first_period, second_period = demo_service.periods()[:2]
    first = demo_service.spatial._period_risk_map(first_period)
    second = demo_service.spatial._period_risk_map(second_period)
    assert len(first) == 170
    assert len(second) == 170
    assert first != second


def test_map_geometry_winding_is_normalized(demo_service):
    for feature in demo_service.spatial.geojson["features"]:
        geometry = _normalize_geojson_winding(feature["geometry"])
        polygons = (
            [geometry["coordinates"]]
            if geometry["type"] == "Polygon"
            else geometry["coordinates"]
        )
        for polygon in polygons:
            exterior = polygon[0]
            signed_area = sum(
                exterior[index][0] * exterior[index + 1][1]
                - exterior[index + 1][0] * exterior[index][1]
                for index in range(len(exterior) - 1)
            ) / 2.0
            assert signed_area < 0


def test_web_maps_keep_original_coordinates_and_projection(demo_service, donghuamen_bundle):
    def bounds(geojson):
        points = []

        def collect(values):
            if (
                isinstance(values, (list, tuple)) and len(values) >= 2
                and isinstance(values[0], (int, float))
                and isinstance(values[1], (int, float))
            ):
                points.append(values[:2])
            else:
                for value in values:
                    collect(value)

        for feature in geojson["features"]:
            collect(feature["geometry"]["coordinates"])
        lons, lats = zip(*points)
        return min(lons), max(lons), min(lats), max(lats)

    original = copy.deepcopy(demo_service.spatial.geojson)
    figure = demo_service.build_map_figure(donghuamen_bundle)
    rendered = figure.data[0].geojson
    assert len(rendered["features"]) == 170
    assert figure.layout.geo.projection.type == "mercator"
    assert demo_service.spatial.geojson == original
    assert bounds(rendered) == bounds(original)
    assert donghuamen_bundle["entity"]["entity_id"] in figure.data[2].locations
    assert len(figure.data[1].locations) == donghuamen_bundle["spatial"]["degree"]
