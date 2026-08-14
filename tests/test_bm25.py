"""Tests for lecore-bm25.

The interesting ones are the two IDENTITY tests: bm25.py's ATTRIBUTION header
claims the fast default paths (doc-major postings build, postings-based
scores) are bit-identical to the original leCore reference implementations,
which are kept in the module precisely so the claim stays re-checkable. These
tests re-check it.
"""
import numpy as np
import pytest

from lecore_bm25 import BM25, reciprocal_rank_fusion, tokenize

DOCS = [
    "smooth out the bumpy surface of a mesh",
    "denoise a grainy image with a median filter",
    "compute the convolution of two signals",
    "subdivide a polygon mesh into smaller pieces",
    "the quick brown fox jumps over the lazy dog",
]


def test_tokenize_drops_stopwords():
    toks = tokenize("the quick brown fox and the lazy dog")
    assert "the" not in toks
    assert "and" not in toks
    assert "quick" in toks


def test_tokenize_stems_inflections_together():
    assert tokenize("meshes") == tokenize("mesh")
    assert tokenize("jumping")[0] == tokenize("jumps")[0]


def test_tokenize_empty():
    assert tokenize("") == []
    assert tokenize("the and of") == []


def test_scores_matches_reference_bit_for_bit():
    """scores() (postings scatter-add) must equal _scores_reference() (the
    original per-doc Python loop) exactly -- the header's identity claim."""
    bm = BM25(DOCS)
    for q in ["bumpy surface", "mesh", "grainy image filter", "nonexistent",
              "mesh mesh", "mesh mesh mesh surface", "filter image filter"]:
        np.testing.assert_array_equal(bm.scores(q), bm._scores_reference(q))


def test_repeated_query_terms_scale_scores_linearly():
    """Query-side term frequency: a term repeated q times must contribute q x its
    weight, matching what rank_bm25 does by iterating the raw token list. The
    original leCore deduped with set(q_terms), which silently discarded repeats
    and cost 5.7 nDCG@10 on ArguAna's passage-length queries."""
    bm = BM25(DOCS)
    once = bm.scores("mesh")
    assert np.any(once), "fixture term must actually score"
    np.testing.assert_allclose(bm.scores("mesh mesh"), 2.0 * once, rtol=0, atol=0)
    np.testing.assert_allclose(bm.scores("mesh mesh mesh"), 3.0 * once, rtol=0, atol=0)


def test_repeated_term_shifts_ranking_toward_that_term():
    """Repetition is not merely a constant factor across docs -- it re-weights
    which term dominates, so the ranking itself can change. Without this, the
    qtf fix would be unobservable through rank()."""
    bm = BM25(DOCS)
    balanced = bm.scores("mesh convolution")
    skewed = bm.scores("mesh mesh mesh mesh convolution")
    mesh_doc, conv_doc = 3, 2
    assert balanced[conv_doc] > balanced[mesh_doc]
    assert skewed[mesh_doc] > skewed[conv_doc]


def test_doc_major_postings_match_vocab_major_bit_for_bit():
    """The O(total tokens) doc-major build used by __init__ must equal the
    original O(vocab x N) build term-for-term, index-for-index, weight-for-weight."""
    bm = BM25(DOCS)
    ref = bm._build_postings_vocab_major()
    assert set(bm._postings) == set(ref)
    for term, (idxs, wts) in ref.items():
        got_idxs, got_wts = bm._postings[term]
        np.testing.assert_array_equal(got_idxs, idxs)
        np.testing.assert_array_equal(got_wts, wts)


def test_rank_is_relevant_and_descending():
    bm = BM25(DOCS)
    ranked = bm.rank("bumpy surface mesh")
    assert ranked[0][0] == 0
    scores = [s for _, s in ranked]
    assert scores == sorted(scores, reverse=True)


def test_rank_top_k_limits_results():
    bm = BM25(DOCS)
    assert len(bm.rank("mesh", top=2)) == 2


def test_query_with_no_known_terms_scores_zero():
    bm = BM25(DOCS)
    assert not np.any(BM25(DOCS).scores("zzzz qqqq"))
    assert bm.scores("").shape == (len(DOCS),)


def test_expand_runs_and_matches_shape():
    bm = BM25(DOCS)
    assert bm.scores("subdivision", expand=True).shape == (len(DOCS),)


def test_empty_corpus():
    bm = BM25([])
    assert bm.N == 0
    assert bm.scores("anything").shape == (0,)


def test_k1_b_are_respected():
    a = BM25(DOCS, k1=1.5, b=0.75).scores("mesh")
    b = BM25(DOCS, k1=0.5, b=0.0).scores("mesh")
    assert not np.array_equal(a, b)


def test_rrf_fuses_and_rewards_agreement():
    # doc 7 is top of one list and second of the other -> should win overall
    fused = reciprocal_rank_fusion([[7, 1, 2], [3, 7, 1]])
    assert fused[0][0] == 7
    scores = [s for _, s in fused]
    assert scores == sorted(scores, reverse=True)


def test_rrf_top_and_weights():
    assert len(reciprocal_rank_fusion([[1, 2, 3], [3, 2, 1]], top=2)) == 2
    weighted = reciprocal_rank_fusion([[1, 2], [2, 1]], weights=[10.0, 0.1])
    assert weighted[0][0] == 1


@pytest.mark.parametrize("bad", ["", "the"])
def test_rank_handles_degenerate_queries(bad):
    assert len(BM25(DOCS).rank(bad)) == len(DOCS)
