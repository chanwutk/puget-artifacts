# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Explicit afterok edges for the dynamic supervised validation pipeline."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class EpochJobs:
    """Accepted SLURM jobs for one train/validate/finalize transition.

    Attributes:
        epoch (int): Zero-based candidate epoch.
        train_jid (str): One-epoch multi-GPU training job.
        shard_jids (tuple[str, ...]): Disjoint one-GPU validation jobs.
        finalizer_jid (str): CPU exact-reduction job.
    """

    epoch: int
    train_jid: str
    shard_jids: tuple[str, ...]
    finalizer_jid: str

    def __post_init__(self) -> None:
        """Reject incomplete or malformed accepted-job records.

        Raises:
            ValueError: Epoch or job identities are invalid.
        """
        if self.epoch < 0 or not self.shard_jids:
            raise ValueError("epoch jobs require a nonnegative epoch and shards")
        if any(
            not jid.isdigit()
            for jid in (self.train_jid, *self.shard_jids, self.finalizer_jid)
        ):
            raise ValueError("SLURM job IDs must be numeric")


def shard_afterok(train_jid: str) -> tuple[str, ...]:
    """Return the sole dependency for every validation shard.

    Args:
        train_jid (str): Accepted training job.

    Returns:
        tuple[str, ...]: Exact dependency tuple.
    """
    if not train_jid.isdigit():
        raise ValueError("training JID must be numeric")
    return (train_jid,)


def finalizer_afterok(shard_jids: tuple[str, ...]) -> tuple[str, ...]:
    """Require every validation shard before CPU reduction.

    Args:
        shard_jids (tuple[str, ...]): Accepted shard jobs.

    Returns:
        tuple[str, ...]: All shard JIDs without collapsing the barrier.
    """
    if (
        not shard_jids
        or len(set(shard_jids)) != len(shard_jids)
        or any(not jid.isdigit() for jid in shard_jids)
    ):
        raise ValueError("finalizer requires unique numeric shard JIDs")
    return shard_jids


def next_epoch_train_afterok(previous: EpochJobs) -> tuple[str, ...]:
    """Gate the next epoch on the prior AP finalizer.

    Args:
        previous (EpochJobs): Prior completed graph registration.

    Returns:
        tuple[str, ...]: Singleton finalizer barrier.
    """
    return (previous.finalizer_jid,)


def next_stage_afterok(previous_stage: tuple[EpochJobs, ...]) -> tuple[str, ...]:
    """Gate stage promotion on every prior-stage validation finalizer.

    Args:
        previous_stage (tuple[EpochJobs, ...]): Entire prior-stage history.

    Returns:
        tuple[str, ...]: All finalizer JIDs in epoch order.

    Raises:
        ValueError: History is empty, noncontiguous, or repeats a JID.
    """
    if not previous_stage or tuple(item.epoch for item in previous_stage) != tuple(
        range(len(previous_stage))
    ):
        raise ValueError("prior-stage history must be the contiguous prefix 0..k")
    barriers: tuple[str, ...] = tuple(item.finalizer_jid for item in previous_stage)
    if len(set(barriers)) != len(barriers):
        raise ValueError("prior-stage finalizer JIDs must be unique")
    return barriers
