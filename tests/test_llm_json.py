from utils.llm_json import extract_first_json_object


def test_extract_first_json_object_plain_json():
    text = '{"a": 1, "b": {"c": 2}}'
    assert extract_first_json_object(text) == {"a": 1, "b": {"c": 2}}


def test_extract_first_json_object_with_code_fences():
    text = """```json
    {\"x\": 3}
    ```
    """
    assert extract_first_json_object(text) == {"x": 3}


def test_extract_first_json_object_embedded_in_text():
    text = "prefix... {\"ok\": true, \"n\": 2} ...suffix"
    assert extract_first_json_object(text) == {"ok": True, "n": 2}


def test_extract_first_json_object_returns_none_when_missing():
    assert extract_first_json_object("no json here") is None
