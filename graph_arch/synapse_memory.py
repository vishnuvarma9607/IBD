"""Persistent Synapse Memory Layer for IBD.

Sole responsibility: persistently store and search the canonical names of all
synapse types currently registered in IBD's DynamicSynapseRegistry.
Does NOT store definitions, descriptions, dictionaries, or intent mappings.
"""

from __future__ import annotations

import json
from pathlib import Path
import re
from typing import TYPE_CHECKING, Optional

if TYPE_CHECKING:
    from .dynamic_registry import DynamicSynapseRegistry


def _normalize_name(name: str) -> str:
    return re.sub(r"[^a-zA-Z0-9]+", "_", name.strip().lower()).strip("_")


def _stem(tok: str) -> str:
    if len(tok) > 5 and tok.endswith("ing"):
        base = tok[:-3]
    elif len(tok) > 4 and tok.endswith("ed"):
        base = tok[:-2]
    elif len(tok) > 4 and tok.endswith("ies"):
        base = tok[:-3] + "y"
    elif len(tok) > 3 and tok.endswith("es"):
        base = tok[:-2]
    elif len(tok) > 3 and tok.endswith("s") and not tok.endswith("ss"):
        base = tok[:-1]
    else:
        base = tok
    if len(base) > 3 and base.endswith("e"):
        return base[:-1]
    return base


_AUX_TOKENS = frozenset({"is", "by", "of", "to", "in", "as", "at", "on", "an", "from", "with"})


def _tokens_and_stems(text: str) -> set[str]:
    raw = re.findall(r"[a-z0-9]+", text.lower())
    content: set[str] = set()
    all_toks: set[str] = set()
    for t in raw:
        if len(t) <= 1:
            continue
        all_toks.add(t)
        if t not in _AUX_TOKENS:
            content.add(_stem(t))
    return content if content else all_toks


def _trigrams(text: str) -> set[str]:
    s = f"_{_normalize_name(text)}_"
    if len(s) < 3:
        return {s}
    return {s[i : i + 3] for i in range(len(s) - 2)}


class SynapseMemory:
    """Persistent memory layer dedicated exclusively to registered synapse type names."""

    def __init__(
        self,
        registry: Optional["DynamicSynapseRegistry"] = None,
        storage_path: str | Path = ".ibd_synapse_memory.json",
        auto_attach_listener: bool = True,
    ) -> None:
        self.storage_path = Path(storage_path)
        self._names: list[str] = []
        self._name_set: set[str] = set()

        if self.storage_path.exists():
            self.load()

        if registry is not None:
            self.sync_from_registry(registry)
            if auto_attach_listener:
                registry.register_listener(
                    lambda new_name: self.add_registered(new_name, registry)
                )

    def sync_from_registry(self, registry: "DynamicSynapseRegistry") -> int:
        """Synchronize memory directly from the authoritative DynamicSynapseRegistry.

        Retrieves every canonical synapse type name from the registry without omitting
        or manually recreating names. Returns number of newly added names.
        """
        added = 0
        registry_names = registry.all_canonical_names()
        for name in registry_names:
            norm = _normalize_name(name)
            if norm and norm not in self._name_set:
                self._names.append(norm)
                self._name_set.add(norm)
                added += 1
        if added > 0 or not self.storage_path.exists():
            self.save()
        return added

    def add_registered(self, name: str, registry: "DynamicSynapseRegistry") -> bool:
        """Add a synapse name ONLY after verifying it is registered in DynamicSynapseRegistry."""
        norm = _normalize_name(name)
        if not norm:
            raise ValueError("Synapse name cannot be empty.")
        # Enforce authoritative registry check: never store unregistered names
        canonical = registry.resolve_name(norm)
        if canonical is None or canonical != norm:
            raise ValueError(
                f"Cannot add '{name}' to SynapseMemory before it is registered in DynamicSynapseRegistry."
            )
        if norm in self._name_set:
            return False
        self._names.append(norm)
        self._name_set.add(norm)
        self.save()
        return True

    def exists(self, name: str) -> bool:
        """Check whether a particular synapse name exists in SynapseMemory."""
        return _normalize_name(name) in self._name_set

    def search(self, query: str, limit: int = 10) -> list[str]:
        """Search existing synapse names by substring or token match."""
        q_norm = _normalize_name(query)
        q_tokens = _tokens_and_stems(query)
        if not q_norm and not q_tokens:
            return []

        scored: list[tuple[float, str]] = []
        for cname in self._names:
            score = 0.0
            if cname == q_norm:
                score = 10.0
            elif q_norm and q_norm in cname:
                score = 5.0
            elif q_norm and cname in q_norm:
                score = 4.0
            else:
                c_tokens = _tokens_and_stems(cname)
                overlap = len(q_tokens & c_tokens)
                if overlap > 0:
                    score = 2.0 * (overlap / max(1, len(c_tokens)))
            if score > 0.0:
                scored.append((score, cname))

        scored.sort(key=lambda item: (-item[0], item[1]))
        return [name for _, name in scored[:limit]]

    def retrieve_relevant(self, query: str, limit: int = 8) -> list[str]:
        """Retrieve relevant existing synapse names using per-term token/stem and trigram similarity."""
        raw_parts = [p.strip() for p in re.split(r"[,;\n]+|\s+", query) if p.strip()]
        subqueries: list[tuple[str, set[str], set[str]]] = []
        for part in raw_parts:
            p_norm = _normalize_name(part)
            p_toks = _tokens_and_stems(part)
            if p_norm or p_toks:
                subqueries.append((p_norm, p_toks, _trigrams(part)))
        if not subqueries:
            return []

        scored: list[tuple[float, str]] = []
        for cname in self._names:
            c_tokens = _tokens_and_stems(cname)
            c_tri = _trigrams(cname)
            best = 0.0
            for p_norm, p_toks, p_tri in subqueries:
                if cname == p_norm:
                    best = max(best, 10.0)
                    continue
                tok_union = p_toks | c_tokens
                tok_sim = (len(p_toks & c_tokens) / len(tok_union)) if tok_union else 0.0
                tri_union = p_tri | c_tri
                tri_sim = (len(p_tri & c_tri) / len(tri_union)) if tri_union else 0.0
                substr_bonus = 0.35 if (p_norm and len(p_norm) >= 4 and (p_norm in cname or cname in p_norm)) else 0.0
                score = 0.65 * tok_sim + 0.35 * tri_sim + substr_bonus
                if score > best:
                    best = score
            if best >= 0.42:
                scored.append((best, cname))

        scored.sort(key=lambda item: (-item[0], item[1]))
        return [name for _, name in scored[:limit]]

    def get_all(self) -> list[str]:
        """Retrieve the complete list of stored synapse names when explicitly required."""
        return list(self._names)

    def count(self) -> int:
        return len(self._names)

    def __len__(self) -> int:
        return len(self._names)

    def __contains__(self, name: str) -> bool:
        return self.exists(name)

    def save(self) -> None:
        self.storage_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {"synapse_names": self._names}
        self.storage_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    def load(self) -> None:
        data = json.loads(self.storage_path.read_text(encoding="utf-8"))
        names = data.get("synapse_names", [])
        self._names = []
        self._name_set = set()
        for raw in names:
            norm = _normalize_name(str(raw))
            if norm and norm not in self._name_set:
                self._names.append(norm)
                self._name_set.add(norm)
