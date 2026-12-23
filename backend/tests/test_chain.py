"""Trail chain: every hop is a real link, picks the surprising one, grounds the caption."""

import itertools

import numpy as np
from scipy.sparse import csr_matrix

from rabbithole.rag.chain import connection, mention, walk
from rabbithole.recommend.catalog import Catalog


def catalog(edges: list[tuple[int, int]], vecs: np.ndarray, community: list[int]) -> Catalog:
    n = len(vecs)
    src, dst = zip(*edges, strict=True)
    graph = csr_matrix((np.ones(len(edges)), (src, dst)), shape=(n, n))
    return Catalog(
        titles=[f"A{i}" for i in range(n)],
        article_vecs=vecs / np.linalg.norm(vecs, axis=1, keepdims=True),
        article_community=np.array(community),
        community_ids=np.array([0]),
        centroids=np.zeros((1, vecs.shape[1])),
        rh_score=np.zeros(1),
        views=np.ones(1),
        graph=graph,
        hub=np.zeros(n, dtype=bool),
    )


def test_walk_follows_real_links_and_prefers_the_surprising_one() -> None:
    # 0 links to 1 (almost the same topic) and 2 (different); both lead on to 3 and 4.
    vecs = np.array([[1, 0, 0], [1, 0.1, 0], [0.3, 1, 0], [0, 0.5, 1], [0, 0, 1], [0, 1, 1]])
    edges = [(0, 1), (0, 2), (1, 3), (2, 3), (3, 4), (4, 5), (0, 5)]
    cat = catalog(edges, vecs.astype(float), [0, 0, 0, 0, 0, 1])  # page 5 is outside
    path = walk(cat, 0, 0, {i: 100.0 for i in range(6)}, length=5)
    assert path[:2] == [0, 2]  # the surprising link, not the near-duplicate
    assert 5 not in path  # never leaves the rabbit hole
    links = set(edges)
    assert all(pair in links for pair in itertools.pairwise(path))


def test_mention_and_connection_are_grounded_in_page_text() -> None:
    film = [(10, "Field of Dreams is a 1989 film. Ray Liotta plays Shoeless Joe Jackson.")]
    joe = [(20, "Joseph Jackson was an outfielder. He was banned in 1921.")]
    assert mention(film, "Shoeless_Joe_Jackson") == (10, "Ray Liotta plays Shoeless Joe Jackson.")
    why, chunk = connection("Field_of_Dreams", film, "Shoeless_Joe_Jackson", joe)
    assert chunk == 10 and "Ray Liotta plays Shoeless Joe Jackson." in why
    why, chunk = connection("Shoeless_Joe_Jackson", joe, "Rook_(chess)", [(30, "A piece.")])
    assert chunk is None and why == "Readers of Shoeless Joe Jackson click through to Rook (chess)."


def test_clean_drops_chunk_header_and_markup_gaps() -> None:
    from rabbithole.rag.chain import clean

    body = "Naruhito — Family\nThey have one daughter, , born 2001 ( ; ) in Tokyo ."
    assert clean(body) == "They have one daughter, born 2001 in Tokyo."
