# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Automatic source-aware canonical vocabulary and WordNet hierarchy."""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass
from hashlib import sha256
from typing import Protocol

from .records import Category

# Closed semantic overrides approved in the M4.0 design.
ALIASES: dict[str, str] = {
    "pedestrian": "person",
    "bike": "bicycle",
    "motor": "motorcycle",
}

# Deterministic display-name source priority after LVIS.
SOURCE_PRIORITY: dict[str, int] = {
    "lvis": 0,
    "coco": 1,
    "bdd100k": 2,
    "cityscapes": 3,
}


@dataclass(frozen=True, slots=True)
class NativeCategory:
    """One dataset-native category declaration.

    Attributes:
        source (str): Lower-case source name.
        native_id (str): Stable native ID.
        name (str): Published source label.
        synset (str | None): Authoritative LVIS synset when available.
        is_thing (bool | None): Official countability evidence.
    """

    source: str
    native_id: str
    name: str
    synset: str | None
    is_thing: bool | None

    @property
    def source_key(self) -> str:
        """Return the source-qualified native key.

        Returns:
            str: ``source:native_id``.
        """
        return f"{self.source}:{self.native_id}"


@dataclass(frozen=True, slots=True)
class NativeSynsetBridge:
    """One audited exception that resolves exact native IDs to a synset.

    Attributes:
        bridge_id (str): Stable policy identifier recorded with the taxonomy.
        native_keys (tuple[str, ...]): Exact source-qualified native IDs.
        expected_name (str): Required normalized native name for every key.
        target_synset (str): Existing authoritative LVIS synset destination.
        display_name (str): Prompt-facing singular name for the merged category.
        plural_name (str): Prompt-facing plural name for the merged category.
        rationale (str): Human-readable reason for the narrow exception.
    """

    bridge_id: str
    native_keys: tuple[str, ...]
    expected_name: str
    target_synset: str
    display_name: str
    plural_name: str
    rationale: str


@dataclass(frozen=True, slots=True)
class SynsetParentBridge:
    """One audited parent edge absent from the pinned WordNet hierarchy.

    Attributes:
        bridge_id (str): Stable policy identifier recorded with the taxonomy.
        child_synset (str): Existing canonical child synset.
        parent_synset (str): Existing canonical parent synset.
        rationale (str): Human-readable reason for the narrow exception.
    """

    bridge_id: str
    child_synset: str
    parent_synset: str
    rationale: str


@dataclass(frozen=True, slots=True)
class SemanticBridgeSet:
    """Versioned set of explicit mappings layered over fail-closed WordNet.

    Attributes:
        version (str): Stable semantic-policy version.
        native_synset_bridges (tuple[NativeSynsetBridge, ...]): Exact native
            category resolutions.
        parent_bridges (tuple[SynsetParentBridge, ...]): Explicit hierarchy
            edges between admitted synsets.
    """

    version: str
    native_synset_bridges: tuple[NativeSynsetBridge, ...] = ()
    parent_bridges: tuple[SynsetParentBridge, ...] = ()


# Explicit empty policy for isolated unit vocabularies and future callers.
EMPTY_SEMANTIC_BRIDGES: SemanticBridgeSet = SemanticBridgeSet(version="none")

# Only these exact source IDs bypass generic ambiguous-name resolution.  In
# particular, an unlisted category named "car" remains unresolved.
PRODUCTION_SEMANTIC_BRIDGES: SemanticBridgeSet = SemanticBridgeSet(
    version="m4.0-semantic-bridges-v1",
    native_synset_bridges=(
        NativeSynsetBridge(
            bridge_id="road-car-is-automobile-v1",
            native_keys=("coco:3", "bdd100k:13", "cityscapes:26"),
            expected_name="car",
            target_synset="car.n.01",
            display_name="car",
            plural_name="cars",
            rationale=(
                "COCO, BDD100K, and Cityscapes use car for the road automobile "
                "class, not WordNet's railcar or elevator-car senses."
            ),
        ),
    ),
    parent_bridges=(
        SynsetParentBridge(
            bridge_id="road-bus-is-motor-vehicle-v1",
            child_synset="bus.n.01",
            parent_synset="motor_vehicle.n.01",
            rationale=(
                "A road passenger bus is a motor vehicle although WordNet 3.0 "
                "places bus only below public transport."
            ),
        ),
    ),
)


@dataclass(frozen=True, slots=True)
class HierarchyEdge:
    """One child-to-parent relation among admitted categories.

    Attributes:
        child_id (str): Canonical descendant.
        parent_id (str): Canonical ancestor.
        synset_path (tuple[str, ...]): Concrete ordered synset path.
        bridge_ids (tuple[str, ...]): Explicit bridges traversed by the path;
            empty means the relationship comes entirely from WordNet.
    """

    child_id: str
    parent_id: str
    synset_path: tuple[str, ...]
    bridge_ids: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class Taxonomy:
    """Complete canonical vocabulary result.

    Attributes:
        categories (tuple[Category, ...]): Stable canonical category rows.
        native_to_canonical (dict[str, str]): Native-key mapping.
        hierarchy_edges (tuple[HierarchyEdge, ...]): Existing-vocabulary closure.
        unresolved_native_keys (tuple[str, ...]): Positive-only unresolved mappings.
        semantic_bridges (SemanticBridgeSet): Explicit semantic policy and
            provenance used for this taxonomy.
    """

    categories: tuple[Category, ...]
    native_to_canonical: dict[str, str]
    hierarchy_edges: tuple[HierarchyEdge, ...]
    unresolved_native_keys: tuple[str, ...]
    semantic_bridges: SemanticBridgeSet = EMPTY_SEMANTIC_BRIDGES


class WordNetGraph(Protocol):
    """Minimal WordNet interface needed by deterministic taxonomy construction."""

    def lemmas(self, synset: str) -> frozenset[str]:
        """Return normalized noun lemma names for one synset."""
        ...

    def hypernym_path(self, child: str, parent: str) -> tuple[str, ...] | None:
        """Return one deterministic child-to-parent path, if present."""
        ...


class NltkWordNetGraph:
    """Lazy adapter over the pinned NLTK WordNet 3.0 corpus.

    Attributes:
        _wordnet (object): Dynamically imported NLTK WordNet reader.
        _wordnet_error (type[Exception]): Reader's missing-synset exception.
        _hypernym_paths_by_child (dict[str, dict[str, tuple[str, ...]]]):
            Memoized child-to-ancestor paths.
    """

    def __init__(self) -> None:
        """Load NLTK WordNet lazily so inventory commands remain lightweight.

        Raises:
            RuntimeError: NLTK or the WordNet 3.0 corpus is unavailable.
        """
        try:
            from nltk.corpus import wordnet
            from nltk.corpus.reader.wordnet import WordNetError

            version: str = str(wordnet.get_version())
        except (ImportError, LookupError) as error:
            raise RuntimeError(
                "NLTK WordNet 3.0 is required; run the M4.0 environment setup"
            ) from error
        if version != "3.0":
            raise RuntimeError(f"expected WordNet 3.0, found {version}")
        self._wordnet = wordnet
        self._wordnet_error: type[Exception] = WordNetError
        # Taxonomy construction asks about every admitted child/parent pair.
        # Cache the complete ancestor-path map after one traversal per child,
        # rather than repeating WordNet's graph walk for every parent.
        self._hypernym_paths_by_child: dict[str, dict[str, tuple[str, ...]]] = {}

    def lemmas(self, synset: str) -> frozenset[str]:
        """Return normalized noun lemmas for one synset.

        Args:
            synset (str): NLTK synset name.

        Returns:
            frozenset[str]: Normalized full lemma strings.
        """
        try:
            node = self._wordnet.synset(synset)
        except self._wordnet_error:
            # A small number of official LVIS synset strings are absent from
            # the pinned NLTK WordNet 3.0 index.  An empty result lets the
            # taxonomy keep that category as an audited isolated node instead
            # of either guessing another sense or aborting the full build.
            return frozenset()
        return frozenset(normalize_name(lemma.name()) for lemma in node.lemmas())

    def hypernym_path(self, child: str, parent: str) -> tuple[str, ...] | None:
        """Return the lexicographically first shortest hypernym path.

        Args:
            child (str): Child synset name.
            parent (str): Candidate parent synset name.

        Returns:
            tuple[str, ...] | None: Concrete path including both endpoints.
        """
        cached: dict[str, tuple[str, ...]] | None = self._hypernym_paths_by_child.get(
            child
        )
        if cached is None:
            try:
                child_node = self._wordnet.synset(child)
            except self._wordnet_error:
                return None
            candidates: dict[str, list[tuple[str, ...]]] = {}
            for raw_path in child_node.hypernym_paths():
                names: tuple[str, ...] = tuple(
                    node.name() for node in reversed(raw_path)
                )
                for end, ancestor in enumerate(names):
                    candidates.setdefault(ancestor, []).append(names[: end + 1])
            cached = {
                ancestor: min(paths, key=lambda path: (len(path), path))
                for ancestor, paths in candidates.items()
            }
            self._hypernym_paths_by_child[child] = cached
        return cached.get(parent)


def normalize_name(name: str) -> str:
    """Apply the frozen full-label normalization rule.

    Args:
        name (str): Native label or lemma.

    Returns:
        str: Unicode-NFKC, lowercase, underscore-normalized label.
    """
    normalized: str = unicodedata.normalize("NFKC", name).lower().replace("_", " ")
    return re.sub(r"\s+", " ", normalized).strip()


def pluralize(name: str) -> str:
    """Render and freeze a deterministic plural display name.

    Args:
        name (str): Singular display name.

    Returns:
        str: Plural string.
    """
    try:
        import inflect

        engine = inflect.engine()
        rendered = engine.plural_noun(name)
        return str(rendered) if rendered else name
    except ImportError:
        irregular: dict[str, str] = {"person": "people", "mouse": "mice"}
        if name in irregular:
            return irregular[name]
        if name.endswith("s"):
            return name
        return f"{name}s"


def _category_id(group_key: str) -> str:
    """Create a compact stable ID from a semantic grouping key.

    Args:
        group_key (str): Semantic or source-qualified key.

    Returns:
        str: ``cat_``-prefixed digest.
    """
    return f"cat_{sha256(group_key.encode('utf-8')).hexdigest()[:20]}"


def _native_bridge_lookup(
    bridges: SemanticBridgeSet,
) -> dict[str, NativeSynsetBridge]:
    """Validate bridge declarations and index exact native-category keys.

    Args:
        bridges (SemanticBridgeSet): Explicit semantic policy.

    Returns:
        dict[str, NativeSynsetBridge]: Bridge indexed by source-qualified key.

    Raises:
        ValueError: The bridge policy is malformed or internally conflicting.
    """
    if not bridges.version:
        raise ValueError("semantic bridge version must be non-empty")
    bridge_ids: set[str] = set()
    lookup: dict[str, NativeSynsetBridge] = {}
    display_by_synset: dict[str, tuple[str, str]] = {}
    for bridge in bridges.native_synset_bridges:
        if not bridge.bridge_id or bridge.bridge_id in bridge_ids:
            raise ValueError(
                f"duplicate or empty semantic bridge ID: {bridge.bridge_id!r}"
            )
        bridge_ids.add(bridge.bridge_id)
        if not bridge.native_keys:
            raise ValueError(f"native bridge has no keys: {bridge.bridge_id}")
        if normalize_name(bridge.expected_name) != bridge.expected_name:
            raise ValueError(
                f"native bridge expected_name is not normalized: {bridge.bridge_id}"
            )
        if (
            not bridge.target_synset
            or not bridge.display_name
            or not bridge.plural_name
        ):
            raise ValueError(
                f"native bridge has empty semantic fields: {bridge.bridge_id}"
            )
        display: tuple[str, str] = (bridge.display_name, bridge.plural_name)
        existing_display: tuple[str, str] | None = display_by_synset.get(
            bridge.target_synset
        )
        if existing_display is not None and existing_display != display:
            raise ValueError(
                f"conflicting displays for bridged synset {bridge.target_synset}"
            )
        display_by_synset[bridge.target_synset] = display
        for native_key in bridge.native_keys:
            if ":" not in native_key or native_key in lookup:
                raise ValueError(
                    f"duplicate or invalid bridged native key: {native_key}"
                )
            lookup[native_key] = bridge
    parent_pairs: set[tuple[str, str]] = set()
    for bridge in bridges.parent_bridges:
        if not bridge.bridge_id or bridge.bridge_id in bridge_ids:
            raise ValueError(
                f"duplicate or empty semantic bridge ID: {bridge.bridge_id!r}"
            )
        bridge_ids.add(bridge.bridge_id)
        pair: tuple[str, str] = (bridge.child_synset, bridge.parent_synset)
        if not all(pair) or pair[0] == pair[1] or pair in parent_pairs:
            raise ValueError(f"duplicate or invalid semantic parent bridge: {pair}")
        parent_pairs.add(pair)
    return lookup


def _prefer_hierarchy_path(
    existing: tuple[tuple[str, ...], tuple[str, ...]] | None,
    candidate: tuple[tuple[str, ...], tuple[str, ...]],
) -> tuple[tuple[str, ...], tuple[str, ...]]:
    """Choose a deterministic path, preferring unmodified WordNet evidence.

    Args:
        existing (tuple[tuple[str, ...], tuple[str, ...]] | None): Current
            ``(synset_path, bridge_ids)`` evidence.
        candidate (tuple[tuple[str, ...], tuple[str, ...]]): New evidence.

    Returns:
        tuple[tuple[str, ...], tuple[str, ...]]: Preferred evidence.
    """
    if existing is None:
        return candidate

    def ranking_key(
        evidence: tuple[tuple[str, ...], tuple[str, ...]],
    ) -> tuple[bool, int, tuple[str, ...], tuple[str, ...]]:
        """Rank one path with native WordNet evidence first.

        Args:
            evidence (tuple[tuple[str, ...], tuple[str, ...]]): Path and bridge IDs.

        Returns:
            tuple[bool, int, tuple[str, ...], tuple[str, ...]]: Stable rank key.
        """
        synset_path: tuple[str, ...]
        bridge_ids: tuple[str, ...]
        synset_path, bridge_ids = evidence
        return bool(bridge_ids), len(synset_path), synset_path, bridge_ids

    return min(existing, candidate, key=ranking_key)


def _hierarchy_paths(
    categories: tuple[Category, ...],
    graph: WordNetGraph,
    bridges: SemanticBridgeSet,
) -> dict[tuple[str, str], tuple[tuple[str, ...], tuple[str, ...]]]:
    """Build transitive admitted-category closure with bridge provenance.

    Args:
        categories (tuple[Category, ...]): Canonical categories before ancestors.
        graph (WordNetGraph): Pinned WordNet graph.
        bridges (SemanticBridgeSet): Explicit semantic policy.

    Returns:
        dict[tuple[str, str], tuple[tuple[str, ...], tuple[str, ...]]]:
        Child/parent IDs mapped to an ordered synset path and traversed bridge IDs.

    Raises:
        ValueError: An explicit bridge creates a semantic cycle.
    """
    synset_categories: tuple[Category, ...] = tuple(
        category for category in categories if category.synset is not None
    )
    paths: dict[tuple[str, str], tuple[tuple[str, ...], tuple[str, ...]]] = {}
    for child in synset_categories:
        for parent in synset_categories:
            if child.category_id == parent.category_id:
                continue
            automatic_path: tuple[str, ...] | None = graph.hypernym_path(
                child.synset or "", parent.synset or ""
            )
            if automatic_path is not None:
                paths[(child.category_id, parent.category_id)] = (automatic_path, ())

    by_synset: dict[str, Category] = {
        category.synset: category
        for category in synset_categories
        if category.synset is not None
    }
    for bridge in bridges.parent_bridges:
        child: Category | None = by_synset.get(bridge.child_synset)
        parent: Category | None = by_synset.get(bridge.parent_synset)
        # A partial/test vocabulary cannot express an edge whose endpoint is
        # absent. Production contains both pinned LVIS anchors.
        if child is None or parent is None:
            continue
        reverse: tuple[tuple[str, ...], tuple[str, ...]] | None = paths.get(
            (parent.category_id, child.category_id)
        )
        if reverse is not None:
            raise ValueError(
                f"semantic parent bridge creates a cycle: {bridge.bridge_id}"
            )
        key: tuple[str, str] = (child.category_id, parent.category_id)
        candidate: tuple[tuple[str, ...], tuple[str, ...]] = (
            (bridge.child_synset, bridge.parent_synset),
            (bridge.bridge_id,),
        )
        paths[key] = _prefer_hierarchy_path(paths.get(key), candidate)

    changed: bool = True
    while changed:
        changed = False
        snapshot: tuple[
            tuple[tuple[str, str], tuple[tuple[str, ...], tuple[str, ...]]], ...
        ] = tuple(sorted(paths.items()))
        outgoing: dict[
            str,
            list[tuple[str, tuple[tuple[str, ...], tuple[str, ...]]]],
        ] = {}
        for (child_id, parent_id), evidence in snapshot:
            outgoing.setdefault(child_id, []).append((parent_id, evidence))
        for (child_id, middle_id), left in snapshot:
            for parent_id, right in outgoing.get(middle_id, []):
                if child_id == parent_id:
                    if left[1] or right[1]:
                        raise ValueError("semantic parent bridges create a cycle")
                    continue
                composed_path: tuple[str, ...] = left[0] + right[0][1:]
                bridge_ids: tuple[str, ...] = tuple(
                    dict.fromkeys((*left[1], *right[1]))
                )
                candidate = (composed_path, bridge_ids)
                key = (child_id, parent_id)
                preferred: tuple[tuple[str, ...], tuple[str, ...]] = (
                    _prefer_hierarchy_path(paths.get(key), candidate)
                )
                if paths.get(key) != preferred:
                    paths[key] = preferred
                    changed = True
    return paths


def build_taxonomy(
    native_categories: tuple[NativeCategory, ...],
    graph: WordNetGraph,
    bridges: SemanticBridgeSet = PRODUCTION_SEMANTIC_BRIDGES,
) -> Taxonomy:
    """Build canonical categories without guessing ambiguous meanings.

    Args:
        native_categories (tuple[NativeCategory, ...]): Source declarations.
        graph (WordNetGraph): Pinned WordNet view.
        bridges (SemanticBridgeSet): Exact, versioned semantic exceptions.

    Returns:
        Taxonomy: Canonical mappings, hierarchy, and unresolved audit.
    """
    native_bridge_by_key: dict[str, NativeSynsetBridge] = _native_bridge_lookup(bridges)
    # BDD100K and Cityscapes use overlapping road-scene vocabularies.  Their
    # exact normalized names are strong enough to share positive masks, but
    # not strong enough to infer a WordNet sense or admit the category into
    # negative sampling.  Compute the intersection before grouping so the
    # result is independent of native-category input order.
    road_scene_names_by_source: dict[str, set[str]] = {
        "bdd100k": set(),
        "cityscapes": set(),
    }
    for category in native_categories:
        names: set[str] | None = road_scene_names_by_source.get(category.source)
        if names is not None:
            names.add(normalize_name(category.name))
    shared_road_scene_names: frozenset[str] = frozenset(
        road_scene_names_by_source["bdd100k"] & road_scene_names_by_source["cityscapes"]
    )

    candidate_anchors: dict[str, list[NativeCategory]] = {}
    for category in native_categories:
        if category.source == "lvis" and category.synset is not None:
            candidate_anchors.setdefault(category.synset, []).append(category)
    invalid_anchor_synsets: set[str] = set()
    lemma_to_synsets: dict[str, set[str]] = {}
    for synset, members in sorted(candidate_anchors.items()):
        lemmas: frozenset[str] = graph.lemmas(synset)
        if not lemmas:
            invalid_anchor_synsets.add(synset)
            continue
        for lemma in lemmas:
            lemma_to_synsets.setdefault(lemma, set()).add(synset)
        for category in members:
            lemma_to_synsets.setdefault(normalize_name(category.name), set()).add(
                synset
            )
    target_name_to_synsets: dict[str, set[str]] = {
        name: values for name, values in lemma_to_synsets.items()
    }
    grouped: dict[str, list[NativeCategory]] = {}
    group_synset: dict[str, str] = {}
    applied_native_bridges_by_synset: dict[str, NativeSynsetBridge] = {}
    unresolved: list[str] = []
    for category in sorted(
        native_categories,
        key=lambda item: (item.source, item.native_id, normalize_name(item.name)),
    ):
        normalized: str = normalize_name(category.name)
        chosen_synset: str | None = None
        native_bridge: NativeSynsetBridge | None = native_bridge_by_key.get(
            category.source_key
        )
        invalid_lvis_anchor: bool = (
            category.source == "lvis"
            and category.synset is not None
            and category.synset in invalid_anchor_synsets
        )
        if native_bridge is not None:
            if normalized != native_bridge.expected_name:
                raise ValueError(
                    f"semantic bridge {native_bridge.bridge_id} expected "
                    f"{native_bridge.expected_name!r} for {category.source_key}, "
                    f"found {normalized!r}"
                )
            if (
                native_bridge.target_synset not in candidate_anchors
                or native_bridge.target_synset in invalid_anchor_synsets
            ):
                raise ValueError(
                    f"semantic bridge {native_bridge.bridge_id} targets absent or "
                    f"invalid LVIS synset {native_bridge.target_synset}"
                )
            chosen_synset = native_bridge.target_synset
            existing_bridge: NativeSynsetBridge | None = (
                applied_native_bridges_by_synset.get(chosen_synset)
            )
            if existing_bridge is not None and (
                existing_bridge.display_name != native_bridge.display_name
                or existing_bridge.plural_name != native_bridge.plural_name
            ):
                raise ValueError(
                    f"conflicting applied displays for bridged synset {chosen_synset}"
                )
            applied_native_bridges_by_synset[chosen_synset] = native_bridge
        elif (
            category.source == "lvis"
            and category.synset is not None
            and not invalid_lvis_anchor
        ):
            chosen_synset = category.synset
        elif not invalid_lvis_anchor:
            candidate_name: str = ALIASES.get(normalized, normalized)
            candidates: set[str] = target_name_to_synsets.get(candidate_name, set())
            if len(candidates) == 1:
                chosen_synset = next(iter(candidates))
        if chosen_synset is not None:
            group_key: str = f"wn:{chosen_synset}"
            group_synset[group_key] = chosen_synset
        elif invalid_lvis_anchor:
            # An official-but-missing synset remains a positive-only isolated
            # LVIS category.  Do not remap it through aliases or name matches.
            group_key = f"src:{category.source}:{category.native_id}:{normalized}"
            unresolved.append(category.source_key)
        elif normalized in ALIASES:
            group_key = f"alias:{ALIASES[normalized]}"
        elif (
            category.source in road_scene_names_by_source
            and normalized in shared_road_scene_names
        ):
            # This deliberately runs after unique anchored-synset and closed
            # alias resolution.  Exact BDD100K/Cityscapes agreement can merge
            # their positives, but the shared category remains unresolved and
            # therefore cannot silently become a negative or hierarchy node.
            group_key = f"road-scene-name:{normalized}"
            unresolved.append(category.source_key)
        else:
            group_key = f"src:{category.source}:{category.native_id}:{normalized}"
            unresolved.append(category.source_key)
        grouped.setdefault(group_key, []).append(category)
    group_to_id: dict[str, str] = {key: _category_id(key) for key in sorted(grouped)}
    native_to_canonical: dict[str, str] = {}
    preliminary: dict[str, Category] = {}
    for group_key, members in sorted(grouped.items()):
        category_id: str = group_to_id[group_key]
        for member in members:
            native_to_canonical[member.source_key] = category_id
        lvis_members: list[NativeCategory] = sorted(
            (member for member in members if member.source == "lvis"),
            key=lambda member: (
                int(member.native_id)
                if member.native_id.isdigit()
                else member.native_id
            ),
        )
        synset: str | None = group_synset.get(group_key)
        display_bridge: NativeSynsetBridge | None = (
            applied_native_bridges_by_synset.get(synset or "")
        )
        display_name: str
        plural_name: str
        if display_bridge is not None:
            display_name = display_bridge.display_name
            plural_name = display_bridge.plural_name
        elif lvis_members:
            display_name = normalize_name(lvis_members[0].name)
            plural_name = pluralize(display_name)
        else:
            display_member: NativeCategory = min(
                members,
                key=lambda member: (
                    SOURCE_PRIORITY.get(member.source, 99),
                    member.native_id,
                ),
            )
            display_name = ALIASES.get(
                normalize_name(display_member.name), normalize_name(display_member.name)
            )
            plural_name = pluralize(display_name)
        declared: tuple[bool, ...] = tuple(
            member.is_thing for member in members if member.is_thing is not None
        )
        countable: bool = bool(declared) and all(declared)
        resolved: bool = not any(member.source_key in unresolved for member in members)
        preliminary[category_id] = Category(
            category_id=category_id,
            display_name=display_name,
            plural_name=plural_name,
            countable=countable,
            resolved=resolved,
            synset=synset,
            native_mappings=tuple(sorted(member.source_key for member in members)),
        )
    hierarchy_paths: dict[tuple[str, str], tuple[tuple[str, ...], tuple[str, ...]]] = (
        _hierarchy_paths(tuple(preliminary.values()), graph, bridges)
    )
    hierarchy_edges: list[HierarchyEdge] = [
        HierarchyEdge(child_id, parent_id, path, bridge_ids)
        for (child_id, parent_id), (path, bridge_ids) in sorted(hierarchy_paths.items())
    ]
    ancestor_map: dict[str, list[str]] = {
        category_id: [] for category_id in preliminary
    }
    for child_id, parent_id in hierarchy_paths:
        ancestor_map[child_id].append(parent_id)
    categories: tuple[Category, ...] = tuple(
        Category(
            category_id=category.category_id,
            display_name=category.display_name,
            plural_name=category.plural_name,
            countable=category.countable,
            resolved=category.resolved,
            synset=category.synset,
            native_mappings=category.native_mappings,
            ancestors=tuple(sorted(ancestor_map[category.category_id])),
        )
        for category in sorted(preliminary.values(), key=lambda item: item.category_id)
    )
    return Taxonomy(
        categories=categories,
        native_to_canonical=native_to_canonical,
        hierarchy_edges=tuple(hierarchy_edges),
        unresolved_native_keys=tuple(sorted(unresolved)),
        semantic_bridges=bridges,
    )


def apply_presence_closure(
    present_category_ids: frozenset[str], taxonomy: Taxonomy
) -> frozenset[str]:
    """Propagate known foreground only upward to admitted ancestors.

    Args:
        present_category_ids (frozenset[str]): Directly present categories.
        taxonomy (Taxonomy): Canonical hierarchy.

    Returns:
        frozenset[str]: Direct and inherited present categories.
    """
    category_map: dict[str, Category] = {
        category.category_id: category for category in taxonomy.categories
    }
    closed: set[str] = set(present_category_ids)
    for category_id in present_category_ids:
        category: Category | None = category_map.get(category_id)
        if category is not None:
            closed.update(category.ancestors)
    return frozenset(closed)
