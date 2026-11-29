def test_latest_model_assets_are_loaded(demo_service):
    summary = demo_service.models.summary()
    assert summary["available"] is True
    assert summary["tables"]["forecast"][0] == 170
    assert summary["tables"]["holdout"][0] == 1360
    assert summary["tables"]["shap"][0] == 2040


def test_two_balizhuang_entities_map_to_distinct_model_rows(demo_service):
    chaoyang = demo_service.models.get_forecast("八里庄街道（朝阳区）")
    haidian = demo_service.models.get_forecast("八里庄街道（海淀区）")
    assert chaoyang["entity_id"] == "朝阳区_八里庄街道"
    assert haidian["entity_id"] == "海淀区_八里庄街道"
    assert chaoyang["predicted_risk"] != haidian["predicted_risk"]


def test_shap_scope_and_holdout_are_available(demo_service):
    shap = demo_service.models.get_shap("东华门街道", "东城区")
    holdout = demo_service.models.get_holdout("东华门街道", "东城区")
    assert len(shap) == 8
    assert len(holdout) == 8
    assert all("长期局部" in item["interpretation_scope"] for item in shap)
