import hashlib

import pytest

from cypher_api.fetch_fixtures import FIXTURES, verify


def test_fixture_digests_cover_demo_versions():
    assert set(FIXTURES) == {("axios", "1.7.9"), ("chalk", "4.1.2"), ("debug", "4.3.7")}
    assert all(len(digest) == 64 for digest in FIXTURES.values())


def test_canonical_hash_is_independent_of_wire_whitespace():
    expected = hashlib.sha256(b'{"edges":[],"nodes":[]}').hexdigest()
    assert verify(b'{ "nodes": [],\n"edges": [] }', expected) == b'{"edges":[],"nodes":[]}'
    with pytest.raises(ValueError, match="verified version"):
        verify(b'{"edges":[1],"nodes":[]}', expected)
