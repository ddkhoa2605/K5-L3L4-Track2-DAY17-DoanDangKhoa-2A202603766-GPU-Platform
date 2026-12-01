"""Section 2 · stage 5b · how parcels are split across worker processes.  YOU EDIT THIS FILE.

Each worker process receives the FULL list of parcel ids and keeps only the ones where
shard_of(shard_key(parcel), n) == its rank. Run `python run.py s2 shard` and read the report:
every parcel must be processed exactly once, and no worker should carry most of the load.
There are two separate problems in the code below.
"""
from __future__ import annotations

import hashlib


def shard_key(parcel_id: str) -> str:
    # parcel ids look like "HCM-0042-0000137": depot - route - sequence.
    # The depot alone is heavily skewed (one depot holds ~45 % of parcels), so use the
    # whole id: it is unique per parcel and spreads evenly.
    return parcel_id


def shard_of(key: str, n: int) -> int:
    # Built-in hash() of str is salted per process (PYTHONHASHSEED), so each spawned worker
    # would disagree. A cryptographic digest is identical in every process and on every OS.
    digest = hashlib.sha256(key.encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "big") % n
