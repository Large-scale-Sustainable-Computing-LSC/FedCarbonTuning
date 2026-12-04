"""Stable client identity mapping for Flower Context.

Uses Flower simulation ``node_config['partition-id']`` when available.
Does not fall back to PID-modulo and does not invent substitute identities.
"""

from __future__ import annotations

from typing import Any, Mapping, Optional, Tuple


class ClientIdentityError(ValueError):
    """Raised when a stable client identity cannot be resolved safely."""


def _as_int(value: Any, label: str) -> int:
    try:
        if isinstance(value, bool):
            raise TypeError
        return int(value)
    except (TypeError, ValueError) as exc:
        raise ClientIdentityError(f"{label} must be an integer, got {value!r}") from exc


def resolve_client_id(
    node_config: Optional[Mapping[str, Any]],
    num_clients: int,
    *,
    allow_explicit_client_id: bool = True,
) -> Tuple[int, str]:
    """Resolve a stable client id in ``[0, num_clients)``.

    Resolution order:
    1. Explicit ``client-id`` / ``client_id`` in node_config (deployment override)
    2. Flower simulation ``partition-id``

    Returns ``(client_id, source_label)``.
    """
    if num_clients < 1:
        raise ClientIdentityError(f"num_clients must be >= 1, got {num_clients}")

    cfg = dict(node_config or {})

    if allow_explicit_client_id:
        for key in ("client-id", "client_id"):
            if key in cfg and cfg[key] is not None:
                client_id = _as_int(cfg[key], key)
                _validate_range(client_id, num_clients, source=key)
                return client_id, key

    if "partition-id" in cfg and cfg["partition-id"] is not None:
        client_id = _as_int(cfg["partition-id"], "partition-id")
        _validate_range(client_id, num_clients, source="partition-id")
        # Optional consistency check with Flower num-partitions
        if "num-partitions" in cfg and cfg["num-partitions"] is not None:
            num_partitions = _as_int(cfg["num-partitions"], "num-partitions")
            if num_partitions != num_clients:
                raise ClientIdentityError(
                    f"num-partitions={num_partitions} does not match "
                    f"num-clients={num_clients}; refusing silent remapping"
                )
        return client_id, "partition-id"

    raise ClientIdentityError(
        "Stable client identity unavailable: node_config must provide "
        "'partition-id' (Flower simulation) or explicit 'client-id'. "
        "PID-modulo identity has been removed and will not be substituted."
    )


def _validate_range(client_id: int, num_clients: int, *, source: str) -> None:
    if client_id < 0 or client_id >= num_clients:
        raise ClientIdentityError(
            f"{source}={client_id} out of valid range [0, {num_clients})"
        )


def assert_unique_client_ids(client_ids: list[int], num_clients: int) -> None:
    """Validate a collected set of client ids for uniqueness and coverage bounds."""
    if len(client_ids) != len(set(client_ids)):
        raise ClientIdentityError(
            f"Duplicate client identities detected: {sorted(client_ids)}"
        )
    for cid in client_ids:
        _validate_range(cid, num_clients, source="client_id")
