"""Tests for stored responses: keyed by their request, written whole, never replaced."""

import hashlib

import pytest

from evidencerag import responses as rs

REQUEST = {
    "model": "claude-opus-5-5",
    "max_tokens": 100,
    "messages": [{"role": "user", "content": "Qu'est-ce que le lexique?"}],
}
RESPONSE = {"id": "msg_01", "stop_reason": "end_turn", "content": []}


def test_the_key_is_the_sha256_of_the_request_as_canonical_json():
    canonical = '{"repeat":1,"request":{"a":"é","b":1}}'
    expected = hashlib.sha256(canonical.encode("utf-8")).hexdigest()
    assert rs.request_key({"b": 1, "a": "é"}) == expected


def test_the_key_does_not_depend_on_key_order():
    reordered = dict(reversed(list(REQUEST.items())))
    assert rs.request_key(reordered) == rs.request_key(REQUEST)


def test_the_key_changes_with_the_request_and_the_repeat():
    keys = {
        rs.request_key(REQUEST),
        rs.request_key(REQUEST, repeat=2),
        rs.request_key(REQUEST | {"max_tokens": 101}),
    }
    assert len(keys) == 3


@pytest.mark.parametrize("repeat", [0, -1, True, 1.0, "1"])
def test_the_repeat_is_a_positive_whole_number(repeat):
    with pytest.raises(ValueError):
        rs.request_key(REQUEST, repeat)


def test_a_stored_response_is_read_back(tmp_path):
    store = rs.ResponseStore(tmp_path)
    key = store.put(REQUEST, 1, RESPONSE, "direct")
    assert key in store
    assert store.path(key) == tmp_path / key[:2] / f"{key}.json"
    entry = store.get(key)
    assert entry["key"] == key
    assert entry["repeat"] == 1
    assert entry["request"] == REQUEST
    assert entry["response"] == RESPONSE
    assert entry["via"] == "direct"
    assert entry["batch_id"] is None
    assert not list(tmp_path.rglob("*.partial"))


def test_a_stored_response_is_never_replaced(tmp_path):
    store = rs.ResponseStore(tmp_path)
    key = store.put(REQUEST, 1, RESPONSE, "direct")
    with pytest.raises(FileExistsError):
        store.put(REQUEST, 1, RESPONSE | {"id": "msg_02"}, "direct")
    assert store.get(key)["response"] == RESPONSE


def test_a_repeat_is_stored_beside_the_first_response(tmp_path):
    store = rs.ResponseStore(tmp_path)
    first = store.put(REQUEST, 1, RESPONSE, "direct")
    second = store.put(REQUEST, 2, RESPONSE | {"id": "msg_02"}, "batch", "msgbatch_01")
    assert first != second
    assert [entry["key"] for entry in store.entries()] == sorted([first, second])
    assert store.get(second)["batch_id"] == "msgbatch_01"


def test_the_missing_keys_come_once_each_in_their_first_order(tmp_path):
    store = rs.ResponseStore(tmp_path)
    stored = store.put(REQUEST, 1, RESPONSE, "direct")
    first, second = rs.request_key(REQUEST, 2), rs.request_key(REQUEST, 3)
    assert store.missing([second, stored, first, second]) == [second, first]
    assert store.missing(iter([stored])) == []


def test_nothing_is_stored_under_an_unknown_key(tmp_path):
    store = rs.ResponseStore(tmp_path)
    assert "0" * 64 not in store
    assert store.get("0" * 64) is None
    assert list(store.entries()) == []


def test_a_response_comes_by_batch_or_direct_call(tmp_path):
    store = rs.ResponseStore(tmp_path)
    with pytest.raises(ValueError):
        store.put(REQUEST, 1, RESPONSE, "console")
    assert not any(tmp_path.iterdir())
