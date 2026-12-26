"""Universal Node Repository and Independently Addressable Synapse Repositories."""

from __future__ import annotations

import re
from typing import TYPE_CHECKING, Any, Iterable, Optional

from .schema import SYNAPSE_TYPES, Node, Synapse

if TYPE_CHECKING:
    from .dynamic_registry import DynamicSynapseRegistry


def _normalize_entity_name(name: str) -> str:
    cleaned = re.sub(r"[^a-zA-Z0-9]+", " ", name.strip().lower()).strip()
    return re.sub(r"\s+", " ", cleaned)


def _singularize_phrase(norm: str) -> str:
    words = norm.split()
    out: list[str] = []
    for w in words:
        if len(w) > 4 and w.endswith("ies"):
            out.append(w[:-3] + "y")
        elif len(w) > 3 and w.endswith("s") and not w.endswith(("ss", "us", "is")):
            out.append(w[:-1])
        else:
            out.append(w)
    return " ".join(out)


class UniversalNodeRepository:
    """Central repository storing all nodes without any edge/synapse references."""

    def __init__(self) -> None:
        self._nodes: dict[int, Node] = {}
        self._name_index: dict[str, int] = {}
        self._alias_index: dict[str, int] = {}
        self._name_index_dirty: bool = False
        self._next_id: int = 1

    def add_node(self, node: Node) -> None:
        self._nodes[node.node_id] = node
        if node.node_id >= self._next_id:
            self._next_id = node.node_id + 1
        self._name_index_dirty = True

    def bulk_load(self, nodes: Iterable[Node]) -> None:
        max_id = self._next_id - 1
        for node in nodes:
            self._nodes[node.node_id] = node
            if node.node_id > max_id:
                max_id = node.node_id
        self._next_id = max_id + 1
        self._name_index_dirty = True

    def _ensure_name_index(self) -> None:
        if not self._name_index_dirty:
            return
        name_idx: dict[str, int] = {}
        alias_idx: dict[str, int] = {}
        for nid, node in self._nodes.items():
            cname = _normalize_entity_name(node.canonical_name or node.core_knowledge)
            if cname:
                name_idx[cname] = nid
                sing = _singularize_phrase(cname)
                if sing and sing not in alias_idx:
                    alias_idx[sing] = nid
            for alias in node.metadata.get("aliases", ()):
                na = _normalize_entity_name(str(alias))
                if na:
                    alias_idx[na] = nid
                    sing_a = _singularize_phrase(na)
                    if sing_a:
                        alias_idx[sing_a] = nid
        self._name_index = name_idx
        self._alias_index = alias_idx
        self._name_index_dirty = False

    def get_node(self, node_id: int) -> Optional[Node]:
        return self._nodes.get(node_id)

    def get_by_name(self, name: str) -> Optional[Node]:
        self._ensure_name_index()
        norm = _normalize_entity_name(name)
        nid = self._name_index.get(norm)
        if nid is None:
            nid = self._alias_index.get(norm) or self._alias_index.get(
                _singularize_phrase(norm)
            )
        return self._nodes.get(nid) if nid is not None else None

    def find_duplicate(
        self,
        name: str,
        aliases: Iterable[str] = (),
        token_threshold: float = 0.85,
    ) -> Optional[Node]:
        """Detect an existing duplicate entity by canonical name, alias, or token overlap."""
        self._ensure_name_index()
        candidates = [name, *aliases]
        for cand in candidates:
            hit = self.get_by_name(cand)
            if hit is not None:
                return hit

        norm = _singularize_phrase(_normalize_entity_name(name))
        cand_tokens = set(norm.split())
        if len(cand_tokens) < 2:
            return None

        best_nid: Optional[int] = None
        best_sim = 0.0
        for cname, nid in self._name_index.items():
            target_tokens = set(_singularize_phrase(cname).split())
            if not target_tokens:
                continue
            sim = len(cand_tokens & target_tokens) / len(cand_tokens | target_tokens)
            if sim > best_sim:
                best_sim = sim
                best_nid = nid

        if best_nid is not None and best_sim >= token_threshold:
            return self._nodes.get(best_nid)
        return None

    def resolve_or_upsert_node(
        self,
        name: str,
        core_knowledge: str = "",
        sub_information: str = "",
        category: str = "General",
        aliases: Iterable[str] = (),
        metadata: Optional[dict[str, Any]] = None,
        provenance: Optional[dict[str, Any]] = None,
        validation_status: str = "validated",
    ) -> tuple[Node, bool]:
        """Return existing node (merged with new provenance/aliases) or create a new node.

        Returns (node, created_new_bool).
        """
        existing = self.find_duplicate(name, aliases=aliases)
        if existing is not None:
            # Merge aliases, sub_information, metadata, and provenance safely
            existing_aliases = list(existing.metadata.get("aliases", ()))
            norm_existing_set = {_normalize_entity_name(a) for a in existing_aliases}
            for cand in (name, *aliases):
                nc = _normalize_entity_name(cand)
                if nc and nc != _normalize_entity_name(existing.canonical_name) and nc not in norm_existing_set:
                    existing_aliases.append(cand)
                    norm_existing_set.add(nc)
            if existing_aliases:
                existing.metadata["aliases"] = existing_aliases

            if sub_information and sub_information not in existing.sub_information:
                existing.sub_information = (
                    f"{existing.sub_information}; {sub_information}".strip("; ")
                    if existing.sub_information
                    else sub_information
                )
            if existing.category == "General" and category != "General":
                existing.category = category
            if metadata:
                for k, v in metadata.items():
                    if k != "aliases" and k not in existing.metadata:
                        existing.metadata[k] = v
            if provenance:
                sources = list(existing.provenance.get("sources", []))
                src = provenance.get("source")
                if src and src not in sources:
                    sources.append(src)
                if sources:
                    existing.provenance["sources"] = sources
                evidences = list(existing.provenance.get("evidence", []))
                ev = provenance.get("evidence")
                if ev and ev not in evidences:
                    evidences.append(ev)
                if evidences:
                    existing.provenance["evidence"] = evidences
            self._name_index_dirty = True
            return existing, False

        nid = self._next_id
        self._next_id += 1
        node_meta = dict(metadata or {})
        clean_aliases = [a for a in aliases if _normalize_entity_name(a) != _normalize_entity_name(name)]
        if clean_aliases:
            node_meta["aliases"] = list(dict.fromkeys(clean_aliases))
        prov = dict(provenance or {})
        if "source" in prov and "sources" not in prov:
            prov["sources"] = [prov["source"]]
        if "evidence" in prov and isinstance(prov["evidence"], str):
            prov["evidence"] = [prov["evidence"]]

        node = Node(
            node_id=nid,
            core_knowledge=core_knowledge or name,
            sub_information=sub_information,
            metadata=node_meta,
            canonical_name=name,
            category=category,
            provenance=prov,
            validation_status=validation_status,
        )
        self._nodes[nid] = node
        self._name_index_dirty = True
        return node, True

    def update_node(self, node_id: int, **updates: Any) -> Node:
        node = self._nodes.get(node_id)
        if node is None:
            raise KeyError(f"Node {node_id} not found")
        for key, val in updates.items():
            if hasattr(node, key) and key != "node_id":
                setattr(node, key, val)
        self._name_index_dirty = True
        return node

    def delete_node(self, node_id: int) -> bool:
        if node_id not in self._nodes:
            return False
        del self._nodes[node_id]
        self._name_index_dirty = True
        return True

    def search_nodes(self, query: str, limit: int = 10) -> list[Node]:
        q_norm = _normalize_entity_name(query)
        q_tokens = set(q_norm.split())
        if not q_tokens:
            return []
        scored: list[tuple[float, Node]] = []
        for node in self._nodes.values():
            terms = [node.canonical_name, node.core_knowledge, *node.metadata.get("aliases", ())]
            best = 0.0
            for t in terms:
                tn = _normalize_entity_name(str(t))
                if not tn:
                    continue
                if tn == q_norm:
                    best = max(best, 10.0)
                elif len(tn) >= 3 and tn in q_norm:
                    best = max(best, 3.0 + len(tn.split()) * 0.5)
                elif len(q_norm) >= 3 and q_norm in tn:
                    best = max(best, 2.0)
                else:
                    tt = set(tn.split())
                    overlap = len(q_tokens & tt)
                    if overlap:
                        best = max(best, overlap / len(tt))
            if best > 0.0:
                scored.append((best, node))
        scored.sort(key=lambda item: (-item[0], item[1].node_id))
        return [n for _, n in scored[:limit]]

    def __contains__(self, node_id: int) -> bool:
        return node_id in self._nodes

    def __len__(self) -> int:
        return len(self._nodes)

    def all_node_ids(self) -> list[int]:
        return list(self._nodes.keys())

    def all_nodes(self) -> list[Node]:
        return list(self._nodes.values())


class SynapseRepository:
    """Independently addressable repository for a single synapse relationship type."""

    __slots__ = (
        "synapse_type",
        "_synapses",
        "_forward_index",
        "_reverse_index",
        "_indexed",
    )

    def __init__(self, synapse_type: str, allow_dynamic: bool = True) -> None:
        if not synapse_type or not isinstance(synapse_type, str):
            raise ValueError(f"Invalid synapse type: {synapse_type!r}")
        if not allow_dynamic and synapse_type not in SYNAPSE_TYPES:
            raise ValueError(f"Unknown synapse type: {synapse_type}")
        self.synapse_type = synapse_type
        self._synapses: list[Synapse] = []
        self._forward_index: dict[int, list[Synapse]] = {}
        self._reverse_index: dict[int, list[Synapse]] = {}
        self._indexed: bool = False

    def add_synapse(self, synapse: Synapse, update_index: bool = False) -> None:
        if synapse.synapse_type != self.synapse_type:
            raise ValueError(
                f"Synapse type mismatch: expected {self.synapse_type}, got {synapse.synapse_type}"
            )
        self._synapses.append(synapse)
        if update_index and self._indexed:
            fwd_bucket = self._forward_index.get(synapse.source_id)
            if fwd_bucket is None:
                self._forward_index[synapse.source_id] = [synapse]
            else:
                fwd_bucket.append(synapse)

            rev_bucket = self._reverse_index.get(synapse.dest_id)
            if rev_bucket is None:
                self._reverse_index[synapse.dest_id] = [synapse]
            else:
                rev_bucket.append(synapse)
        elif not update_index:
            self._indexed = False

    def update_synapse(self, updated: Synapse) -> bool:
        """Safely replace an existing synapse by synapse_id and refresh indexes if built."""
        if updated.synapse_type != self.synapse_type:
            raise ValueError(
                f"Synapse type mismatch: expected {self.synapse_type}, got {updated.synapse_type}"
            )
        for idx, existing in enumerate(self._synapses):
            if existing.synapse_id == updated.synapse_id:
                self._synapses[idx] = updated
                if self._indexed:
                    if existing.source_id == updated.source_id:
                        bucket = self._forward_index.get(existing.source_id, [])
                        for b_idx, s in enumerate(bucket):
                            if s.synapse_id == updated.synapse_id:
                                bucket[b_idx] = updated
                                break
                    else:
                        self._remove_from_index(self._forward_index, existing.source_id, existing.synapse_id)
                        self._forward_index.setdefault(updated.source_id, []).append(updated)

                    if existing.dest_id == updated.dest_id:
                        rbucket = self._reverse_index.get(existing.dest_id, [])
                        for b_idx, s in enumerate(rbucket):
                            if s.synapse_id == updated.synapse_id:
                                rbucket[b_idx] = updated
                                break
                    else:
                        self._remove_from_index(self._reverse_index, existing.dest_id, existing.synapse_id)
                        self._reverse_index.setdefault(updated.dest_id, []).append(updated)
                return True
        return False

    def delete_synapse(self, synapse_id: int) -> bool:
        """Safely delete a synapse by synapse_id and clean up forward/reverse indexes."""
        for idx, existing in enumerate(self._synapses):
            if existing.synapse_id == synapse_id:
                self._synapses.pop(idx)
                if self._indexed:
                    self._remove_from_index(self._forward_index, existing.source_id, synapse_id)
                    self._remove_from_index(self._reverse_index, existing.dest_id, synapse_id)
                return True
        return False

    @staticmethod
    def _remove_from_index(index: dict[int, list[Synapse]], key: int, synapse_id: int) -> None:
        bucket = index.get(key)
        if not bucket:
            return
        new_bucket = [s for s in bucket if s.synapse_id != synapse_id]
        if new_bucket:
            index[key] = new_bucket
        else:
            del index[key]

    def build_indexes(self) -> None:
        """Build forward (source_id) and reverse (dest_id) adjacency indexes."""
        fwd: dict[int, list[Synapse]] = {}
        rev: dict[int, list[Synapse]] = {}
        for syn in self._synapses:
            sid = syn.source_id
            bucket = fwd.get(sid)
            if bucket is None:
                fwd[sid] = [syn]
            else:
                bucket.append(syn)

            did = syn.dest_id
            rbucket = rev.get(did)
            if rbucket is None:
                rev[did] = [syn]
            else:
                rbucket.append(syn)
        self._forward_index = fwd
        self._reverse_index = rev
        self._indexed = True

    def clear_indexes(self) -> None:
        """Reset indexes (used for cold-start benchmarking)."""
        self._forward_index = {}
        self._reverse_index = {}
        self._indexed = False

    @property
    def is_indexed(self) -> bool:
        return self._indexed

    def get_outgoing(self, source_id: int) -> list[Synapse]:
        if not self._indexed:
            self.build_indexes()
        return self._forward_index.get(source_id, _EMPTY_LIST)

    def get_incoming(self, dest_id: int) -> list[Synapse]:
        if not self._indexed:
            self.build_indexes()
        return self._reverse_index.get(dest_id, _EMPTY_LIST)

    def all_synapses(self) -> list[Synapse]:
        return self._synapses

    def __len__(self) -> int:
        return len(self._synapses)


_EMPTY_LIST: list[Synapse] = []


class SynapseRepositoryRegistry:
    """Container managing independently indexed synapse repositories without type-count limits."""

    def __init__(self, dynamic_registry: Optional["DynamicSynapseRegistry"] = None) -> None:
        self.dynamic_registry = dynamic_registry
        initial_types = (
            dynamic_registry.all_canonical_names()
            if dynamic_registry is not None
            else SYNAPSE_TYPES
        )
        self._repos: dict[str, SynapseRepository] = {
            stype: SynapseRepository(stype) for stype in initial_types
        }
        self._version: int = 1
        self._next_synapse_id: int = 1
        if dynamic_registry is not None:
            dynamic_registry.register_listener(self.ensure_repository)

    @property
    def version(self) -> int:
        return self._version

    def ensure_repository(self, synapse_type: str) -> SynapseRepository:
        """Create a new repository dynamically without rebuilding any existing repositories."""
        repo = self._repos.get(synapse_type)
        if repo is None:
            repo = SynapseRepository(synapse_type)
            self._repos[synapse_type] = repo
            self._version += 1
        return repo

    def next_synapse_id(self) -> int:
        sid = self._next_synapse_id
        self._next_synapse_id += 1
        return sid

    def add_synapse(self, synapse: Synapse, update_index: bool = False) -> None:
        repo = self._repos.get(synapse.synapse_type)
        if repo is None:
            if self.dynamic_registry is not None and synapse.synapse_type in self.dynamic_registry:
                canonical = self.dynamic_registry.resolve_name(synapse.synapse_type) or synapse.synapse_type
                repo = self.ensure_repository(canonical)
            else:
                raise KeyError(
                    f"No repository registered for synapse type '{synapse.synapse_type}'. "
                    "Register it in DynamicSynapseRegistry or call ensure_repository() first."
                )
        repo.add_synapse(synapse, update_index=update_index)
        if synapse.synapse_id >= self._next_synapse_id:
            self._next_synapse_id = synapse.synapse_id + 1
        self._version += 1

    def update_synapse(self, synapse: Synapse) -> bool:
        repo = self._repos.get(synapse.synapse_type)
        if repo is None:
            return False
        ok = repo.update_synapse(synapse)
        if ok:
            self._version += 1
        return ok

    def delete_synapse(self, synapse_id: int, synapse_type: Optional[str] = None) -> bool:
        if synapse_type is not None:
            repo = self._repos.get(synapse_type)
            if repo is None:
                return False
            ok = repo.delete_synapse(synapse_id)
            if ok:
                self._version += 1
            return ok
        for repo in self._repos.values():
            if repo.delete_synapse(synapse_id):
                self._version += 1
                return True
        return False

    def bulk_load(self, synapses: Iterable[Synapse], build_indexes: bool = True) -> None:
        max_id = self._next_synapse_id - 1
        for syn in synapses:
            repo = self._repos.get(syn.synapse_type)
            if repo is None:
                if self.dynamic_registry is not None and syn.synapse_type in self.dynamic_registry:
                    repo = self.ensure_repository(syn.synapse_type)
                else:
                    raise KeyError(f"Unregistered synapse type: {syn.synapse_type}")
            repo.add_synapse(syn, update_index=False)
            if syn.synapse_id > max_id:
                max_id = syn.synapse_id
        self._next_synapse_id = max_id + 1
        if build_indexes:
            self.build_all_indexes()
        self._version += 1

    def build_all_indexes(self) -> None:
        for repo in self._repos.values():
            repo.build_indexes()

    def clear_all_indexes(self) -> None:
        for repo in self._repos.values():
            repo.clear_indexes()

    def get(self, synapse_type: str) -> Optional[SynapseRepository]:
        return self._repos.get(synapse_type)

    def activate(self, synapse_types: Iterable[str]) -> tuple[SynapseRepository, ...]:
        """Return repository references for valid synapse types, ensuring indexes are built."""
        active: list[SynapseRepository] = []
        repos = self._repos
        for stype in synapse_types:
            repo = repos.get(stype)
            if repo is not None:
                if not repo.is_indexed:
                    repo.build_indexes()
                active.append(repo)
        return tuple(active)

    def activate_warm(self, synapse_types: Iterable[str]) -> tuple[SynapseRepository, ...]:
        """Fast activation assuming repositories are already indexed."""
        repos = self._repos
        return tuple(repos[s] for s in synapse_types if s in repos)

    def repository_count(self) -> int:
        return len(self._repos)

    def total_synapses(self) -> int:
        return sum(len(r) for r in self._repos.values())

    def all_synapses_iter(self) -> Iterable[Synapse]:
        for repo in self._repos.values():
            yield from repo.all_synapses()

    def registered_types(self) -> tuple[str, ...]:
        return tuple(self._repos.keys())
