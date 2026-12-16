from src.validation.benchmark_validator import (
    evaluate_field_resilience,
    validate_lanl_3story_benchmark,
)


def test_lanl_3story_physical_benchmark_localizes_story1_damage():
    res = validate_lanl_3story_benchmark()
    assert res["mean_freq_error_pct"] < 3.0
    assert res["localization_passed"] is True
    assert res["localized_damaged_story"] == 1


def test_field_resilience_under_16bit_mems_quantization():
    res = evaluate_field_resilience()
    assert res["heatwave_44c_rejected"] is True
    assert res["story3_quantized_detected"] is True
    assert res["story3_quantized_pred"] == 3
    assert res["story8_quantized_detected"] is True
    assert res["story8_quantized_pred"] == 8
