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
    cid, source = resolve_client_id({"client-id": 2, "partition-id": 0}, num_clients=3)
    assert cid == 2
    assert source == "client-id"


def test_out_of_range_rejected():
    with pytest.raises(ClientIdentityError):
        resolve_client_id({"partition-id": 3}, num_clients=3)


def test_num_partitions_mismatch_rejected():
    with pytest.raises(ClientIdentityError):
        resolve_client_id({"partition-id": 0, "num-partitions": 4}, num_clients=3)


def test_missing_identity_not_substituted():
    with pytest.raises(ClientIdentityError, match="PID-modulo"):
        resolve_client_id({}, num_clients=3)


def test_unique_validation():
    assert_unique_client_ids([0, 1, 2], 3)
    with pytest.raises(ClientIdentityError):
        assert_unique_client_ids([0, 0, 1], 3)
