from src.entity_utils import parse_entity_selector


def test_region_office_name_is_not_split_as_district_prefix():
    assert parse_entity_selector("三间房地区办事处") == ("三间房地区办事处", None)
    assert parse_entity_selector("方庄地区办事处") == ("方庄地区办事处", None)


def test_explicit_district_prefix_is_still_supported():
    assert parse_entity_selector("朝阳区三间房地区办事处") == (
        "三间房地区办事处",
        "朝阳区",
    )
    assert parse_entity_selector("八里庄街道（海淀区）") == (
        "八里庄街道",
        "海淀区",
    )
