"""Stable client identity mapping (unit; no Flower runtime)."""

import pytest

from flowertune_flexlora.client_identity import (
    ClientIdentityError,
    assert_unique_client_ids,
    resolve_client_id,
)


def test_partition_id_stable_across_recreated_workers():
    ids = []
    for _ in range(3):
        cid, source = resolve_client_id(
            {"partition-id": 1, "num-partitions": 3},
            num_clients=3,
        )
        ids.append(cid)
        assert source == "partition-id"
    assert ids == [1, 1, 1]


def test_explicit_client_id_override():
    """Deliberate partition override via client-id is documented and allowed."""
    cid, source = resolve_client_id({"client-id": 2, "partition-id": 0}, num_clients=3)
    assert cid == 2
    assert source == "client-id"


def test_explicit_client_id_underscore_override():
    cid, source = resolve_client_id({"client_id": 1, "partition-id": 0}, num_clients=3)
    assert cid == 1
    assert source == "client_id"


def test_out_of_range_rejected():
    with pytest.raises(ClientIdentityError):
        resolve_client_id({"partition-id": 3}, num_clients=3)


def test_num_partitions_mismatch_rejected():
    with pytest.raises(ClientIdentityError):
        resolve_client_id({"partition-id": 0, "num-partitions": 4}, num_clients=3)


def test_num_partitions_mismatch_on_explicit_identity_path():
    with pytest.raises(ClientIdentityError, match="num-partitions"):
        resolve_client_id({"client-id": 0, "num-partitions": 4}, num_clients=3)
    with pytest.raises(ClientIdentityError, match="num-partitions"):
        resolve_client_id({"client_id": 1, "num-partitions": 9}, num_clients=3)


def test_num_partitions_consistent_on_explicit_identity_path():
    cid, source = resolve_client_id(
        {"client-id": 0, "num-partitions": 3},
        num_clients=3,
    )
    assert cid == 0
    assert source == "client-id"


def test_missing_identity_not_substituted():
    with pytest.raises(ClientIdentityError, match="PID-modulo"):
        resolve_client_id({}, num_clients=3)


def test_unique_validation():
    assert_unique_client_ids([0, 1, 2], 3)
    with pytest.raises(ClientIdentityError):
        assert_unique_client_ids([0, 0, 1], 3)


def test_fractional_identity_rejected():
    with pytest.raises(ClientIdentityError, match="fractional"):
        resolve_client_id({"partition-id": 1.5}, num_clients=3)
    with pytest.raises(ClientIdentityError, match="fractional"):
        resolve_client_id({"client-id": "2.25"}, num_clients=3)


def test_boolean_identity_rejected():
    with pytest.raises(ClientIdentityError, match="bool"):
        resolve_client_id({"partition-id": True}, num_clients=3)
    with pytest.raises(ClientIdentityError, match="bool"):
        resolve_client_id({"client-id": False}, num_clients=3)


def test_conflicting_client_id_aliases_rejected():
    with pytest.raises(ClientIdentityError, match="Conflicting"):
        resolve_client_id(
            {"client-id": 0, "client_id": 1, "partition-id": 0},
            num_clients=3,
        )


def test_matching_client_id_aliases_accepted():
    cid, source = resolve_client_id(
        {"client-id": 2, "client_id": 2, "partition-id": 0},
        num_clients=3,
    )
    assert cid == 2
    assert source == "client-id"
