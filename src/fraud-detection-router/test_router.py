from main import header, trace_id_from


def test_header_and_trace():
    headers = [("user_id", b"user-42"), ("traceparent", b"00-abc123-def-01")]
    assert header(headers, "user_id") == "user-42"
    assert header(headers, "missing") == ""
    assert trace_id_from(headers) == "abc123"
    assert trace_id_from([]) == ""
