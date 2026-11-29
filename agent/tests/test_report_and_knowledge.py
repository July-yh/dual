def test_knowledge_base_covers_twelve_model_features(demo_service):
    summary = demo_service.knowledge.summary()
    assert summary["available"] is True
    assert summary["knowledge_count"] == 12


def test_evidence_report_passes_checker(demo_service, donghuamen_bundle):
    result = demo_service.generate_report(donghuamen_bundle, save=False)
    assert result["check"]["passed"] is True
    assert "[S-" in result["report"]
    assert "[M-" in result["report"]
    assert "[X-" in result["report"]
    assert "[K-" in result["report"]


def test_evidence_question_routing(demo_service, donghuamen_bundle):
    answer = demo_service.answer_question(donghuamen_bundle, "有哪些邻接街道？")
    assert "[S-001]" in answer
    assert "邻域风险" in answer


def test_llm_prompt_forces_spatial_evidence(demo_service, donghuamen_bundle):
    prompt = demo_service.report_builder.build_prompt(donghuamen_bundle)
    assert "强制推理顺序" in prompt
    assert "空间类型" in prompt
    assert "[S-007]" in prompt
    assert "不能编造路口" in prompt
