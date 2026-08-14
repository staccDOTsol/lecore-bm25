"""lecore-bm25 -- Okapi BM25 lexical retrieval + reciprocal rank fusion.

Vendored from leCore (holographic/semantic_router/holographic_bm25.py) by
AnOversizedMooseWithSocks, MIT licensed. See LICENSE and the ATTRIBUTION
block at the top of bm25.py -- the algorithm, tokenizer and API are his.
"""

from .bm25 import BM25, reciprocal_rank_fusion, tokenize

__all__ = ["BM25", "tokenize", "reciprocal_rank_fusion"]
__version__ = "0.2.0"
