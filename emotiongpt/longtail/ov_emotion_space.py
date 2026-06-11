"""Open-vocabulary / long-tail emotion representation space (Feature 3).

Traditional MER predicts a fixed label set (happy/sad/angry...). Real emotions
are open-vocabulary and long-tailed: "bittersweet", "vindicated", "overwhelmed".
This module builds an *open emotion embedding space* so any free-text emotion
word can be placed and mapped to a scalable set of prototype categories:

    1. Build embeddings for AffectGPT's emotion-wheel vocabulary (~1.2k words).
    2. Cluster them into K prototype categories (word-vector clustering).
    3. LLM semantic guidance: optionally ask an LLM to *name* each cluster;
       otherwise the centroid's nearest word is the name.
    4. ``assign(word)`` maps an arbitrary / long-tail emotion to its nearest
       prototype with a similarity score; ``add_word`` extends the space online.

Runs offline with a deterministic hashing embedder; swap in a real text encoder
or LLM by passing ``embedder=`` / ``llm_namer=``.
"""

import csv
import hashlib
import os
import re
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional

import numpy as np

# Small fallback vocabulary if the emotion_wheel csv is not found.
_FALLBACK_VOCAB = [
    "happy", "joyful", "content", "excited", "proud", "grateful", "relieved",
    "hopeful", "calm", "sad", "lonely", "disappointed", "hopeless", "guilty",
    "ashamed", "angry", "irritated", "frustrated", "resentful", "jealous",
    "afraid", "anxious", "nervous", "overwhelmed", "surprised", "shocked",
    "confused", "curious", "disgusted", "bored", "embarrassed", "nostalgic",
    "bittersweet", "vindicated", "envious", "sympathetic", "amused",
]


@dataclass
class EmotionPrototype:
    cluster_id: int
    name: str
    members: List[str]
    centroid: np.ndarray = field(repr=False, default=None)


@dataclass
class Assignment:
    word: str
    cluster_id: int
    prototype: str
    similarity: float
    neighbors: List[str]


class HashingEmbedder:
    """Deterministic offline word embedder (char-ngram hashing)."""

    def __init__(self, dim: int = 128, seed: int = 42):
        self.dim = dim
        self.seed = seed

    def __call__(self, word: str) -> np.ndarray:
        vec = np.zeros(self.dim, dtype=np.float32)
        w = f"#{word.lower().strip()}#"
        grams = [w[i:i + 3] for i in range(len(w) - 2)] or [w]
        for g in grams:
            h = int(hashlib.md5((g + str(self.seed)).encode()).hexdigest(), 16)
            vec[h % self.dim] += 1.0
            vec[(h // 13) % self.dim] -= 0.5
        n = np.linalg.norm(vec)
        return vec / n if n > 0 else vec


class OVEmotionSpace:
    def __init__(self, num_clusters: int = 24, embed_dim: int = 128, seed: int = 42,
                 embedder: Optional[Callable[[str], np.ndarray]] = None,
                 llm_namer: Optional[Callable[[List[str]], str]] = None):
        self.num_clusters = num_clusters
        self.seed = seed
        self.embedder = embedder or HashingEmbedder(embed_dim, seed)
        self.llm_namer = llm_namer
        self.vocab: List[str] = []
        self.embeddings: Optional[np.ndarray] = None
        self.labels: Optional[np.ndarray] = None
        self.prototypes: Dict[int, EmotionPrototype] = {}

    # ------------------------------------------------------------------ #
    def load_vocab(self, csv_path: Optional[str] = None) -> "OVEmotionSpace":
        words: List[str] = []
        if csv_path and os.path.exists(csv_path):
            with open(csv_path, newline="", encoding="utf-8") as fh:
                for row in csv.reader(fh):
                    if not row or row[0].strip().lower() == "name":
                        continue
                    w = row[0].strip().lower()
                    if re.fullmatch(r"[a-z][a-z\- ]+", w):
                        words.append(w)
        if not words:
            words = list(_FALLBACK_VOCAB)
        # dedupe, keep order
        seen = set()
        self.vocab = [w for w in words if not (w in seen or seen.add(w))]
        self.embeddings = np.stack([self.embedder(w) for w in self.vocab])
        return self

    def build(self, csv_path: Optional[str] = None) -> "OVEmotionSpace":
        if self.embeddings is None:
            self.load_vocab(csv_path)
        k = min(self.num_clusters, len(self.vocab))
        self.labels, centroids = _kmeans(self.embeddings, k, seed=self.seed)
        self.prototypes = {}
        for cid in range(k):
            members_idx = np.where(self.labels == cid)[0]
            members = [self.vocab[i] for i in members_idx]
            # representative word = closest member to centroid
            if len(members_idx):
                dists = np.linalg.norm(self.embeddings[members_idx] - centroids[cid], axis=1)
                rep = self.vocab[members_idx[int(dists.argmin())]]
            else:
                rep = f"cluster_{cid}"
            name = self.llm_namer(members) if self.llm_namer else rep
            self.prototypes[cid] = EmotionPrototype(
                cluster_id=cid, name=name, members=members, centroid=centroids[cid])
        return self

    # ------------------------------------------------------------------ #
    def assign(self, word: str, topn_neighbors: int = 5) -> Assignment:
        if not self.prototypes:
            raise RuntimeError("call build() before assign()")
        v = self.embedder(word)
        cids = list(self.prototypes)
        cents = np.stack([self.prototypes[c].centroid for c in cids])
        sims = _cosine(v, cents)
        best = int(sims.argmax())
        cid = cids[best]
        proto = self.prototypes[cid]
        # nearest in-vocab neighbours (across the whole space)
        all_sims = _cosine(v, self.embeddings)
        order = all_sims.argsort()[::-1]
        neighbors = [self.vocab[i] for i in order[:topn_neighbors]]
        return Assignment(word=word, cluster_id=cid, prototype=proto.name,
                          similarity=float(sims[best]), neighbors=neighbors)

    def explain_assignment(self, word: str, topn_neighbors: int = 5) -> dict:
        """Human-readable routing explanation for interviews / debugging."""
        a = self.assign(word, topn_neighbors=topn_neighbors)
        proto = self.prototypes[a.cluster_id]
        return {
            "word": word,
            "prototype": a.prototype,
            "cluster_id": a.cluster_id,
            "similarity": round(a.similarity, 4),
            "neighbors": a.neighbors,
            "cluster_members_sample": proto.members[:8],
            "cluster_size": len(proto.members),
            "reason": (
                f"'{word}' is closest to prototype '{a.prototype}' "
                f"(cluster {a.cluster_id}, sim={a.similarity:.2f}). "
                f"Nearest in-vocab neighbours: {', '.join(a.neighbors[:3])}."
            ),
        }

    def build_from_custom_vocab(self, words: List[str]) -> "OVEmotionSpace":
        """Build from a user-maintained word list (no external csv needed)."""
        seen = set()
        self.vocab = [w.lower().strip() for w in words if w.strip()
                      and not (w.lower().strip() in seen or seen.add(w.lower().strip()))]
        self.embeddings = np.stack([self.embedder(w) for w in self.vocab])
        return self.build()

    def add_word(self, word: str) -> Assignment:
        """Online extension: add a long-tail word and route it to a prototype."""
        word = word.lower().strip()
        a = self.assign(word)
        if word not in self.vocab:
            self.vocab.append(word)
            self.embeddings = np.vstack([self.embeddings, self.embedder(word)])
            self.labels = np.append(self.labels, a.cluster_id)
            self.prototypes[a.cluster_id].members.append(word)
        return a

    def summary(self, max_members: int = 6) -> str:
        lines = [f"OVEmotionSpace: {len(self.vocab)} words -> {len(self.prototypes)} prototypes"]
        for cid in sorted(self.prototypes):
            p = self.prototypes[cid]
            ex = ", ".join(p.members[:max_members])
            more = f" (+{len(p.members) - max_members})" if len(p.members) > max_members else ""
            lines.append(f"  [{cid:02d}] {p.name:<16} | {ex}{more}")
        return "\n".join(lines)


# ---------------------------------------------------------------------- #
def _cosine(v: np.ndarray, mat: np.ndarray) -> np.ndarray:
    vn = v / (np.linalg.norm(v) + 1e-8)
    mn = mat / (np.linalg.norm(mat, axis=1, keepdims=True) + 1e-8)
    return mn @ vn


def _kmeans(x: np.ndarray, k: int, iters: int = 50, seed: int = 42):
    rng = np.random.default_rng(seed)
    # k-means++ style init
    n = x.shape[0]
    first = rng.integers(n)
    centers = [x[first]]
    for _ in range(1, k):
        d = np.min([np.linalg.norm(x - c, axis=1) for c in centers], axis=0)
        probs = d ** 2
        s = probs.sum()
        idx = rng.integers(n) if s == 0 else rng.choice(n, p=probs / s)
        centers.append(x[idx])
    centroids = np.stack(centers)
    labels = np.zeros(n, dtype=int)
    for _ in range(iters):
        dists = np.stack([np.linalg.norm(x - c, axis=1) for c in centroids], axis=1)
        new_labels = dists.argmin(axis=1)
        if np.array_equal(new_labels, labels):
            labels = new_labels
            break
        labels = new_labels
        for c in range(k):
            pts = x[labels == c]
            if len(pts):
                centroids[c] = pts.mean(axis=0)
    return labels, centroids
