"""Trail as a chain of real links: every step is a page readers actually click to from the
step before, picked to be a surprising but genuine connection (DATA_AND_ML §5.6).

Hop choice, among the current page's links inside the rabbit hole:
  surprise   = how different the next page is in meaning (1 - cosine of embeddings)
  realness   = how often readers take that link (click share, from the graph's cost)
  obscurity  = fewer views is better: the hidden corner, not the famous page
Each is turned into a percentile among the candidate links and summed (surprise counts
double), plus a bonus when the current page's own text names the next page, so the caption
can quote the sentence the link sits in. Hubs, pages already on the trail and
near-duplicates are skipped, and a page with no onward link is only taken as the last step.
"""

import re
from collections.abc import Callable, Mapping

import numpy as np

from rabbithole.recommend.catalog import Catalog
from rabbithole.recommend.ranker import percentile

NEAR_DUPLICATE = 0.92  # cosine above this to a page already on the trail = same topic again
MENTION_BONUS = 3.0  # a link the page text explains beats a slightly more surprising one


def _links(catalog: Catalog, node: int) -> tuple[np.ndarray, np.ndarray]:
    g = catalog.graph
    lo, hi = g.indptr[node], g.indptr[node + 1]
    return g.indices[lo:hi], g.data[lo:hi]


def walk(
    catalog: Catalog,
    start: int,
    community_id: int,
    views: Mapping[int, float],
    length: int = 7,
    chunks_of: Callable[[int], list[tuple[int, str]]] | None = None,
) -> list[int]:
    """Article ids from `start`, each linked from the one before, up to `length` pages.
    `chunks_of(article_id)` gives a page's passages, for the mention bonus."""
    in_comm = catalog.article_community == community_id
    vecs = catalog.article_vecs
    path = [start]
    while len(path) < length:
        cur = path[-1]
        dst, cost = _links(catalog, cur)
        keep = in_comm[dst] & ~catalog.hub[dst] & ~np.isin(dst, path)
        if keep.any():
            sim_to_path = vecs[dst] @ vecs[path].T
            keep &= sim_to_path.max(axis=1) < NEAR_DUPLICATE
        dst, cost = dst[keep], cost[keep]
        if len(dst) == 0:
            break
        surprise = 1 - vecs[dst] @ vecs[cur]
        obscurity = -np.log1p([views.get(int(d), 0.0) for d in dst])
        score = 2 * percentile(surprise) + percentile(-cost) + percentile(obscurity)
        if chunks_of is not None:
            text = " ".join(body for _, body in chunks_of(cur))
            named = [_names_in(text, catalog.titles[int(d)]) for d in dst]
            score = score + MENTION_BONUS * np.array(named, dtype=float)
        # Prefer pages that lead on, unless this is the last step.
        if len(path) < length - 1:
            onward = np.array([_has_onward(catalog, int(d), in_comm, path) for d in dst])
            if onward.any():
                score = np.where(onward, score, -np.inf)
        path.append(int(dst[int(np.argmax(score))]))
    return path


def _has_onward(catalog: Catalog, node: int, in_comm: np.ndarray, path: list[int]) -> bool:
    dst, _ = _links(catalog, node)
    return bool((in_comm[dst] & ~catalog.hub[dst] & ~np.isin(dst, [*path, node])).any())


def _names_in(text: str, title: str) -> bool:
    return any(
        re.search(rf"\b{re.escape(n)}\b", text, re.IGNORECASE) for n in names(title) if len(n) > 3
    )


def names(title: str) -> list[str]:
    """Ways a page is mentioned in running text: "Rook_(chess)" -> ["Rook (chess)", "Rook"]."""
    full = title.replace("_", " ")
    short = re.sub(r"\s*\([^)]*\)$", "", full)
    return [full] if short == full else [full, short]


SENTENCE = re.compile(r"(?<=[.!?])\s+(?=[A-Z\"'(])")


def clean(body: str) -> str:
    """Passage text for quoting: drop the "Title — Section" header line our chunker adds and
    the gaps left where markup (dates, units, pronunciations) was stripped."""
    lines = body.split("\n", 1)
    if len(lines) == 2 and len(lines[0]) < 120 and not lines[0].rstrip().endswith("."):
        body = lines[1]
    body = re.sub(r"\s+", " ", body)
    body = re.sub(r"\s*\(\s*[;,]?\s*\)", "", body)  # "( )", "( ; )"
    body = re.sub(r"\s+([,.;:])", r"\1", body)  # "word ." -> "word."
    body = re.sub(r",(\s*,)+", ",", body)  # ", ," -> ","
    return body.strip()


def mention(
    chunks: list[tuple[int, str]], title: str, max_chars: int = 260
) -> tuple[int, str] | None:
    """First sentence in `chunks` (chunk_id, text) that names `title`, with its chunk id."""
    pats = [re.compile(rf"\b{re.escape(n)}\b", re.IGNORECASE) for n in names(title) if len(n) > 3]
    for cid, body in chunks:
        for sent in SENTENCE.split(clean(body)):
            if any(p.search(sent) for p in pats):
                sent = sent.strip()
                return cid, sent if len(sent) <= max_chars else sent[: max_chars - 1] + "…"
    return None


def connection(
    a_title: str, a_chunks: list[tuple[int, str]], b_title: str, b_chunks: list[tuple[int, str]]
) -> tuple[str, int | None]:
    """Why page B follows page A, from their own text: the sentence of A that mentions B
    (where the link lives), else the sentence of B that mentions A, else the click fact."""
    a, b = a_title.replace("_", " "), b_title.replace("_", " ")
    hit = mention(a_chunks, b_title)
    if hit:
        return f"From {a}: “{hit[1]}”", hit[0]
    hit = mention(b_chunks, a_title)
    if hit:
        return f"“{hit[1]}”", hit[0]
    return f"Readers of {a} click through to {b}.", None
