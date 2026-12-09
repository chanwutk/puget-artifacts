# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Exact three-way join and the fixed M6.3.2 eligibility predicate."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from .schema import (
    M62Evidence,
    M720Context,
    M721DenseEvaluation,
    MuseRoute,
    NONLOCALIZED_CATEGORIES,
    RosterRow,
    TEMPORAL_ONLY_CATEGORIES,
)


@dataclass(frozen=True)
class ReviewedDecoderExclusion:
    """One reviewed Decord-to-PyAV incompatibility.

    Attributes:
        context_id (str): Excluded context.
        media_sha256 (str): Exact affected media bytes.
        reason (str): Stable exclusion reason.
    """

    context_id: str
    media_sha256: str
    reason: str = "m721_decord_final_frame_absent_under_pyav"

    def payload(self) -> dict[str, str]:
        """Return the manifest representation.

        Returns:
            dict[str, str]: Exact exclusion fields.
        """
        return {
            "context_id": self.context_id,
            "media_sha256": self.media_sha256,
            "reason": self.reason,
        }


REVIEWED_DECODER_EXCLUSIONS: tuple[ReviewedDecoderExclusion, ...] = (
    ReviewedDecoderExclusion(
        "1_2_m_academic_v0_1-v_XnrQRuchl7E-00703-00",
        "99945b52fd423fdb23d41428b599306cdac771bef6fa410716f2a390cdc9f4e1",
    ),
    ReviewedDecoderExclusion(
        "2_3_m_academic_v0_1-v_5Q_FrGFVGNY-02314-00",
        "1926870e3236589cbe8b8a8ff13607bf538d593e099ff4ffc04d592c3ba4d793",
    ),
    ReviewedDecoderExclusion(
        "30_60_s_academic_v0_1-v_MkKUQ4MMHd8-09227-00",
        "4c9c4e1d7828a6dc1340f113c4337babae367c272137a9b10f9eb3c7e33212b7",
    ),
    ReviewedDecoderExclusion(
        "30_60_s_academic_v0_1-v_uiG7A8lEdEg-17199-00",
        "e2d93198fb522dd6d109fbe8157bb95df667e905de8a2ba250f58778afced523",
    ),
    ReviewedDecoderExclusion(
        "30_60_s_academic_v0_1-v_um2h6O3zjGM-02134-00",
        "1c945b0d65b799d000834c9aaeda29e17e1a32a067d0f732121a37213aa2912d",
    ),
    ReviewedDecoderExclusion(
        "30_60_s_academic_v0_1-v_um2h6O3zjGM-02135-00",
        "1c945b0d65b799d000834c9aaeda29e17e1a32a067d0f732121a37213aa2912d",
    ),
    ReviewedDecoderExclusion(
        "2_3_m_academic_v0_1-v1-3-train_val-v_cudeag10U7Q-02899-00",
        "84a6fb1488cfe25e35114d938df623fdf81baa7afcaa2fcffe46162c05a467d7",
    ),
    ReviewedDecoderExclusion(
        "2_3_m_academic_v0_1-v1-3-train_val-v_ufxyjYMKe7c-03295-00",
        "409bb94f913ea4ebba1b67a65919b9546de96b291709e1423b2cc07c70636854",
    ),
    ReviewedDecoderExclusion(
        "2_3_m_academic_v0_1-v_7X_wgaRaJYQ-00569-00",
        "f73482415d649ed908204233bbb57858c8c77163b0545a5d789b9b8a110d2246",
    ),
    ReviewedDecoderExclusion(
        "2_3_m_academic_v0_1-v__vUE7PhDBcA-05957-00",
        "6bc33bad51cbbb76ca9423f6b480eb9ebbf214aa60386e7f61f2d8edd984b754",
    ),
    ReviewedDecoderExclusion(
        "1_2_m_academic_v0_1-v_2-1MNxfX5Bc-02006-00",
        "28d6453a47b9be52e60686bae61c64f22b38666d1fbafca3e8c60300113246b1",
    ),
    ReviewedDecoderExclusion(
        "1_2_m_academic_v0_1-v1-3-train_val-v_l9LHfuoU8js-00366-00",
        "967083bff0779cfd495d074d423ec3a7874162579f385399f7d4f60ad30eedcf",
    ),
    ReviewedDecoderExclusion(
        "2_3_m_academic_v0_1-v1-3-train_val-v_3HUvtWSu4mA-04215-00",
        "2a5674d7d03a6edc3e81d01bb1e7eaf98ed65ea7321ad1742fb59e9633e32140",
    ),
    ReviewedDecoderExclusion(
        "1_2_m_academic_v0_1-v_2QO41PbOUJ0-02788-00",
        "b6cd20536544ab40d7c38fbfd18e0ad3ff7a0258e48d305699945236dd7bdf11",
    ),
    ReviewedDecoderExclusion(
        "1_2_m_academic_v0_1-v1-3-train_val-v_Il0IelOoXa4-02511-00",
        "4bc59e056592ba31cfa885c68296ba48e05b0cf083a350eb0ef4adf62ea8611c",
    ),
    ReviewedDecoderExclusion(
        "1_2_m_academic_v0_1-v1-3-train_val-v_gsfIHiBB6xE-04213-00",
        "4b215e2094b02409f3dbfe66e1d694a9d57b8274d73c6a3cc4b3793819df7f43",
    ),
    ReviewedDecoderExclusion(
        "2_3_m_academic_v0_1-v_0N8iIUS660o-05119-00",
        "b8b37d4613d4e945b6ed3690d898900f8d34b777546a9e4590199e82c609297e",
    ),
    ReviewedDecoderExclusion(
        "1_2_m_academic_v0_1-v_K1_g97xCqKg-04230-00",
        "14b534e5edd5620b4c0b3921d58df5a21d299c824e2616d8ab3732b323b465b2",
    ),
    ReviewedDecoderExclusion(
        "1_2_m_academic_v0_1-v_EI_6eT-0-X4-01593-00",
        "9a8fc3c23b4542ff67e9472720643eca54291e3fee0f099738cc675e6af4defa",
    ),
)


def m62_tier_is_eligible(evidence: M62Evidence) -> bool:
    """Apply the accepted/sufficient truth table.

    Args:
        evidence (M62Evidence): Producer-selected temporal evidence.

    Returns:
        bool: Whether the row passes the settled necessity policy.
    """
    return evidence.label_tier == "necessity_verified" or (
        evidence.label_tier == "authoritative_rejected"
        and evidence.question_only_answerable is False
        and evidence.selected_footage_sufficient is True
        and evidence.complement_passed_necessity is False
    )


def build_eligible_rows(
    m720_rows: Sequence[M720Context],
    m721_rows: Sequence[M721DenseEvaluation],
    route_rows: Sequence[MuseRoute],
    m62_rows: Sequence[M62Evidence],
    *,
    heldout_media_sha256: frozenset[str] = frozenset(),
) -> tuple[RosterRow, ...]:
    """Join authenticated inputs and retain dense-correct eligible rows.

    Args:
        m720_rows (Sequence[M720Context]): Projected train-L contexts.
        m721_rows (Sequence[M721DenseEvaluation]): Dense evaluations.
        route_rows (Sequence[MuseRoute]): Authoritative question categories.
        m62_rows (Sequence[M62Evidence]): Available M6.2 range evidence.
        heldout_media_sha256 (frozenset[str]): Validation video bytes excluded
            from training even if M7.2 physical-video identities differ.

    Returns:
        tuple[RosterRow, ...]: Eligible rows ordered by context ID.

    Raises:
        ValueError: Context inventories or exact identities differ.
    """
    roster: dict[str, M720Context] = {row.identity.context_id: row for row in m720_rows}
    dense: dict[str, M721DenseEvaluation] = {
        row.identity.context_id: row for row in m721_rows
    }
    routes: dict[tuple[str, str], MuseRoute] = {
        (row.source, row.source_sample_id): row for row in route_rows
    }
    temporal: dict[str, M62Evidence] = {
        row.identity.context_id: row for row in m62_rows
    }
    if (
        len(roster) != len(m720_rows)
        or len(dense) != len(m721_rows)
        or len(routes) != len(route_rows)
        or len(temporal) != len(m62_rows)
        or set(roster) != set(dense)
        or len(routes) != len(roster)
    ):
        raise ValueError("Muse/M7.2 context inventories differ or repeat")
    result: list[RosterRow] = []
    for context_id in sorted(roster):
        m720: M720Context = roster[context_id]
        m721: M721DenseEvaluation = dense[context_id]
        route: MuseRoute | None = routes.get(
            (m720.muse_source, m720.muse_source_sample_id)
        )
        if (
            m721.identity != m720.identity
            or route is None
            or route.question_sha256 != m720.muse_question_sha256
        ):
            raise ValueError(f"exact identity join mismatch for {context_id}")
        if not m721.correct or m720.identity.media_sha256 in heldout_media_sha256:
            continue
        m62: M62Evidence | None = temporal.get(context_id)
        if m62 is not None and m62.identity != m720.identity:
            raise ValueError(f"exact identity join mismatch for {context_id}")
        if route.category in TEMPORAL_ONLY_CATEGORIES:
            if m62 is not None and m62_tier_is_eligible(m62):
                result.append(
                    RosterRow(
                        m720=m720,
                        m721=m721,
                        route=route,
                        m62=m62,
                        temporal_target_policy="range_projected",
                    )
                )
        elif route.category in NONLOCALIZED_CATEGORIES:
            result.append(
                RosterRow(
                    m720=m720,
                    m721=m721,
                    route=route,
                    m62=None,
                    temporal_target_policy="all_cubes",
                )
            )
        else:
            raise ValueError(f"unsupported Muse category for {context_id}")
    return tuple(result)


def apply_reviewed_decoder_exclusions(
    rows: Sequence[RosterRow],
) -> tuple[tuple[RosterRow, ...], tuple[ReviewedDecoderExclusion, ...]]:
    """Authenticate seed pairs and remove every row sharing their media.

    The decode failure belongs to the video bytes, not only to the question
    that first exposed it. The named rows remain the audit anchors; after
    authenticating every seed, all eligible contexts on their media digests
    are excluded. Adding a reviewed failure requires one constant row above.

    Args:
        rows (Sequence[RosterRow]): Otherwise eligible rows.

    Returns:
        tuple[tuple[RosterRow, ...], tuple[ReviewedDecoderExclusion, ...]]:
        Retained rows and every context/media exclusion.

    Raises:
        ValueError: A seed media identity drifted or a reviewed row is absent.
    """
    policy: dict[str, ReviewedDecoderExclusion] = {
        item.context_id: item for item in REVIEWED_DECODER_EXCLUSIONS
    }
    by_context: dict[str, RosterRow] = {
        row.m720.identity.context_id: row for row in rows
    }
    for context_id, exclusion in policy.items():
        row: RosterRow | None = by_context.get(context_id)
        if row is None:
            raise ValueError("reviewed decoder exclusion set differs from policy")
        if row.m720.identity.media_sha256 != exclusion.media_sha256:
            raise ValueError(f"reviewed decoder exclusion media drift for {context_id}")
    incompatible_media: frozenset[str] = frozenset(
        item.media_sha256 for item in REVIEWED_DECODER_EXCLUSIONS
    )
    retained: list[RosterRow] = []
    matched: list[ReviewedDecoderExclusion] = []
    for row in rows:
        context_id: str = row.m720.identity.context_id
        media_sha256: str = row.m720.identity.media_sha256
        if media_sha256 not in incompatible_media:
            retained.append(row)
        else:
            matched.append(ReviewedDecoderExclusion(context_id, media_sha256))
    return tuple(retained), tuple(matched)
