from dls_fracture_detection.model_registry import get_model_spec, list_model_specs


def test_registry_contains_two_models() -> None:
    keys = {spec.key for spec in list_model_specs()}
    assert keys == {"fast", "accurate"}


def test_unknown_model_raises() -> None:
    try:
        get_model_spec("missing")
    except ValueError as exc:
        assert "Unknown model_key" in str(exc)
    else:
        raise AssertionError("Expected ValueError")
