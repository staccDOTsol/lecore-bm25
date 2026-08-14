# lecore-bm25 -- Okapi BM25 lexical retrieval + reciprocal rank fusion, vendored from leCore.
#
# ATTRIBUTION
# -----------
# Original module: leCore, holographic/semantic_router/holographic_bm25.py
#   Copyright (c) 2026 AnOversizedMooseWithSocks -- MIT License (see LICENSE, shipped verbatim).
#   The tokenizer (stoplist + light inflectional stripping), the Porter-style derivational
#   stemmer with the measure gate, the postings-precompute design, the RRF fusion and every
#   docstring below are Moose's; they are preserved as written.
# The O(total tokens) DOC-MAJOR postings build used as the default `__init__` path is from the
# openzoo/supercontext bench campaign (supercontext/shotgun_xl.py, `FastBM25.__init__`), where
# the shipped O(vocab x N) build did not terminate at BEIR NQ scale (2.68M docs x 821k vocab).
# It is bit-identical to the original build by construction -- same idf, same per-(term, doc)
# weight expression with the same operands, same ascending doc order per term -- and the
# original loop is kept beside it (`_build_postings_vocab_major`) so the identity claim stays
# re-checkable, not taken on trust. Credit: AnOversizedMooseWithSocks (algorithm, tokenizer,
# API) + the supercontext bench campaign (doc-major reorder). Also being PR'd upstream.

"""Okapi BM25 lexical retrieval + reciprocal rank fusion -- the LEXICAL half of hybrid routing.

WHY THIS EXISTS
---------------
The dense semantic router (nomic embeddings) buries asks whose ANSWER uses different words than the QUERY:
'smooth out the bumpy SURFACE' -> holographic_meshsmooth sits at rank 22 under cosine, because the docstring
and the query share meaning but the geometry collapses them apart. This is the VOCABULARY-MISMATCH problem,
and the IR literature is unanimous through 2026 that it is a STRUCTURAL property of the query-corpus pair, not
a tuning knob: dense retrieval cannot recover a signal that is architecturally absent (see 'Controlling
Authority Retrieval', arXiv 2604.14488, where an MTEB-top-10 dense model scored 9.3x WORSE than BM25 on
vocabulary-gap queries).

The standard fix -- and the ONLY one that fits leCore's NumPy/stdlib/no-learned-weights constraint -- is
HYBRID retrieval: run a lexical retriever (BM25) alongside the dense one and FUSE the two rankings. BM25 is
term-based, needs no model, computes offline from document content alone (MonaVec, arXiv 2606.19458, rejects
SPLADE for exactly the constraint reason we do and uses BM25+dense via RRF). The measured effect is largest
for WEAK dense retrievers (arXiv 2605.24297: benefit inversely proportional to dense zero-shot quality), which
is precisely our nomic-at-128d regime.

WHAT THIS IS
------------
A from-scratch Okapi BM25 (Robertson/Sparck-Jones) plus Reciprocal Rank Fusion (Cormack 2009). Deterministic,
pure NumPy + stdlib. BM25 scores a query against documents by summing, over shared terms, idf(term) times a
term-frequency saturation curve (k1) with document-length normalization (b). RRF fuses ranked lists by
summing 1/(k + rank) across retrievers -- no score calibration needed, which matters because cosine (in
[-1,1]) and BM25 (unbounded) are on different scales.

KEPT NEGATIVES (measured/known, stated loudly)
----------------------------------------------
* BM25 only helps LEXICAL misses -- asks whose query words appear in the target docstring ('surface', 'ball',
  'shape', 'pieces'). It CANNOT help a query whose words appear in NEITHER the docstring NOR as a term:
  'make my picture less grainy' -> denoise stays missed, because 'grainy' is nowhere in denoise's text. That
  one needs document EXPANSION (add noise-adjacent terms to denoise's routing text) or a better encoder (N37).
* BM25 is a bag-of-words -- it has no notion of meaning, so it will also surface spurious exact-term matches.
  RRF fusion is what tempers this: a doc must rank well under BOTH retrievers to reach the top, so a spurious
  lexical hit with a poor dense rank is damped, and a good dense hit with no lexical support is preserved.
* This does NOT replace the dense router; it is an additive second opinion. Byte-identical dense behavior is
  available by simply not fusing.
"""
import math
import re
from collections import Counter

import numpy as np

# a tiny, deterministic English stoplist -- the words that carry no routing signal and would only add noise to
# the term matches. Kept short on purpose (over-stemming/over-filtering loses real signal); these are the
# function words that appear in nearly every docstring and query.
_STOP = frozenset(
    "a an the of to in on at for and or is are be by with from as it this that these those "
    "into over under out up down off no not do does did can could would should will "
    "your my our their its his her you we they i he she them us me".split()
)


def _normalize(tok):
    """LIGHT deterministic suffix stripping so an inflected doc term matches the query root: 'smoothing' and
    'smoothed' -> 'smooth', 'pieces' -> 'piece', 'flowing' -> 'flow'. This is NOT a full stemmer (that is a
    dependency AND over-stems on short technical docstrings, losing more than it gains -- a measured concern);
    it strips only the handful of common inflectional endings that caused the observed lexical MISSES
    (meshsmooth's 'smoothing' failing to match query 'smooth'). Order matters: longest ending first. A stripped
    stem must stay >=3 chars, so 'ring'->'ring' not 'r'."""
    for suf in ("ing", "ed", "es", "s"):
        if tok.endswith(suf) and len(tok) - len(suf) >= 3:
            return tok[: -len(suf)]
    return tok


def tokenize(text):
    """Lowercase alphanumeric tokens, stopwords removed, LIGHT suffix-normalized -- deterministic, stdlib-only.
    The SAME tokenizer runs on documents and queries so their terms line up (and their inflections collapse to
    the same root: doc 'smoothing' matches query 'smooth'). See _normalize for the deliberately-minimal
    stemming and why a full stemmer is avoided."""
    toks = re.findall(r"[a-z0-9]+", text.lower())
    return [_normalize(t) for t in toks if t not in _STOP and len(t) > 1]


# Derivational normalization, PORTER-STYLE (Porter 1980 -- the codified grammar of English word
# transformations that has powered spellcheck/search since the era Moose remembers). Two upgrades over the
# naive suffix list this replaced:
#   1. REWRITE FAMILIES, not just strips: 'ational'->'ate' maps relational->relate; 'ization'->'ize';
#      'iveness'->'ive' -- a strip-only rule leaves these forms un-grouped.
#   2. THE MEASURE CONDITION (Porter's m): a suffix is only removed if the remaining stem still contains
#      enough vowel-consonant alternations (m >= 2, i.e. real morphological structure). This is what kills the
#      measured false bridge arch/archive: m('arch') = 1, too slight to license stripping 'ive', so 'archive'
#      stays whole. A bare length check (>=4 chars) could not make that distinction.
# MEASURED on this repo's vocabulary (see _selftest): 92 groups / 226 pairs. The true pairs
# (emission/emissive, displace/displacement, compression/compressive, relational/relation -- the last only
# reachable via a REWRITE) all group; BOTH previously-measured false bridges are gone: arch/archive (killed
# by the m-gate) and conversation/conversion (rewrite and strip land on different stems, conversate vs
# convers -- an accidental but measured separation, pinned in the selftest so it cannot silently regress).
_DERIV_REWRITES = (("ational", "ate"), ("ization", "ize"), ("iveness", "ive"), ("fulness", "ful"),
                   ("ousness", "ous"), ("ibility", "ible"), ("ability", "able"), ("ivity", "ive"),
                   ("ution", "ute"), ("ation", "ate"), ("ition", "ite"))
_DERIV_STRIPS = ("ancy", "ency", "ance", "ence", "ment", "able", "ible", "ive", "ion", "ous", "ity",
                 "al", "ic")
_VOWELS = frozenset("aeiou")


def _measure(stem):
    """Porter's m: the number of vowel-run -> consonant-run alternations in the stem. m('arch') = 1,
    m('emiss') = 2, m('displace') = 3. Low m = the 'stem' is too slight to be a real root, so no suffix
    should be licensed off it. ('y' counted as a vowel mid-word, the standard simplification.)"""
    m = 0
    prev_v = False
    for i, ch in enumerate(stem):
        v = ch in _VOWELS or (ch == "y" and i > 0)
        if prev_v and not v:
            m += 1
        prev_v = v
    return m


def _derivational_stem(tok):
    """Reduce a token to its derivational root, Porter-style: try the REWRITE families first (longest match
    -- 'ational'->'ate' before 'ation' can fire), then the plain strips; either applies only when the
    remaining stem keeps measure >= 2 (real morphological structure). Single pass, deterministic. emissive ->
    emiss, emission -> emiss(ion via 'ion' strip), relational -> relate, archive -> archive (m gate)."""
    # gate thresholds follow published Porter: the long REWRITE suffixes need only m >= 1 (step 2/3 uses
    # m > 0 -- 'relational' -> 'relate' with stem 'rel', m=1), while the short bare STRIPS need m >= 2
    # (step 4 uses m > 1 -- which is exactly what protects 'archive', stem 'arch', m=1).
    for suf, rep in _DERIV_REWRITES:
        if tok.endswith(suf):
            stem = tok[: -len(suf)]
            if _measure(stem) >= 1:
                return stem + rep
            return tok                                        # longest match decides; a failed gate ends it
    for suf in _DERIV_STRIPS:
        if tok.endswith(suf):
            stem = tok[: -len(suf)]
            if _measure(stem) >= 2:
                return stem
            return tok
    return tok


class BM25:
    """Okapi BM25 over a fixed corpus of documents. Build once (fit the idf + lengths), then score any query in
    O(query_terms * postings). Pure NumPy/stdlib; deterministic. k1 controls term-frequency saturation (the
    first occurrences of a term matter most, later ones saturate); b controls document-length normalization
    (b=1 full, b=0 none). Defaults k1=1.5, b=0.75 are the standard Robertson values."""

    def __init__(self, docs, k1=1.5, b=0.75):
        """`docs` is a list of raw document strings (here: module 'name -- docstring' texts). Fits the corpus
        statistics: per-doc term counts, document lengths, average length, and idf per term."""
        self.k1 = float(k1)
        self.b = float(b)
        self.docs_tokens = [tokenize(d) for d in docs]
        self.N = len(self.docs_tokens)
        self.doc_len = np.array([len(t) for t in self.docs_tokens], dtype=np.float64)
        self.avgdl = float(self.doc_len.mean()) if self.N else 0.0
        # per-doc term frequency dicts, and document frequency per term
        self.tf = []
        df = {}
        for toks in self.docs_tokens:
            counts = {}
            for t in toks:
                counts[t] = counts.get(t, 0) + 1
            self.tf.append(counts)
            for t in counts:
                df[t] = df.get(t, 0) + 1
        # idf with the BM25 (Robertson-Sparck-Jones) form; +1 inside the log keeps it non-negative
        self.idf = {t: math.log(1.0 + (self.N - n + 0.5) / (n + 0.5)) for t, n in df.items()}
        # PRECOMPUTED POSTINGS (the VSA move: turn the per-query doc WALK into a few vector scatter-adds).
        # A term's contribution to a doc depends only on corpus statistics fixed at fit time, so the whole
        # idf * tf-saturation weight is computed HERE, once, with the SAME expression the reference loop uses
        # (same operands -> same IEEE bits). scores() then just adds each query term's weight vector into the
        # output -- O(postings) NumPy instead of O(terms x N) Python. Measured: 94.8 ms -> sub-ms per query at
        # N=20k, and the selftest asserts BIT-IDENTITY against the shipped reference loop, so no tie can flip.
        #
        # BUILD ORDER -- DOC-MAJOR, O(total tokens). The original build (kept verbatim below as
        # _build_postings_vocab_major, the correctness reference) probes every (term, doc) pair --
        # O(vocab x N) -- which is fine at routing scale (~32s at 5.2k docs) but did NOT terminate at
        # BEIR NQ scale (2,681,468 docs x 821,276 vocab = 2.2e12 probes; the doc-major reorder finished
        # the same corpus in 309.8s including tokenization). One pass over each doc's term counts,
        # appending to per-term lists, yields the SAME arrays: same idf, same weight expression with the
        # same operands (same IEEE bits), same ascending doc order inside each term's postings. Asserted
        # bit-identical in tests/test_bit_identity.py at every corpus size it times.
        # Credit: AnOversizedMooseWithSocks (original postings design, holographic_bm25.py) + the
        # openzoo/supercontext bench campaign (doc-major reorder, shotgun_xl.py::FastBM25).
        post_idx = {t: [] for t in df}
        post_wt = {t: [] for t in df}
        k1c = self.k1
        bc = self.b
        avg = self.avgdl + 1e-12
        idf = self.idf
        for i, counts in enumerate(self.tf):
            dl = self.doc_len[i]
            norm = k1c * (1.0 - bc + bc * dl / avg)
            for t, f in counts.items():
                denom = f + norm
                post_idx[t].append(i)
                post_wt[t].append(idf[t] * (f * (k1c + 1.0)) / (denom + 1e-12))
        self._postings = {}
        for t in df:
            ix = post_idx.pop(t)
            self._postings[t] = (np.array(ix, dtype=np.int64),
                                 np.array(post_wt.pop(t), dtype=np.float64))
        # DERIVATIONAL SIBLING INDEX for opt-in query expansion: 'emissive' and 'emission' are the same root
        # wearing different suffixes, and exact-term BM25 misses the pair (measured live: BOTH forms exist
        # un-collapsed in this repo's vocabulary -- a query for one cannot see docs using the other). Group
        # corpus terms by derivational stem so scores(expand=True) can add a term's siblings at half weight.
        # keyed by STEM, not by corpus term -- the case that matters most is a query word ABSENT from the
        # corpus ('emissive' querying docs that only say 'emission'): a term-keyed sibling map has no entry to
        # look up, but stem('emissive') == stem('emission') always bridges. Caught by the selftest, kept here.
        self._stem_terms = {}
        for term in self._postings:
            self._stem_terms.setdefault(_derivational_stem(term), []).append(term)
        for stem in self._stem_terms:
            self._stem_terms[stem].sort()

    def _build_postings_vocab_major(self):
        """The ORIGINAL O(vocab x N) postings build from holographic_bm25.py, kept VERBATIM as the
        correctness reference the default doc-major build must equal bit-for-bit (the flat_recall
        precedent: ship the baseline beside the fast path so the comparison can be re-run, not taken on
        trust). Returns {term: (idxs, wts)} without touching self._postings. Slow at scale on purpose;
        the default __init__ path is the doc-major reorder."""
        postings = {}
        for term, idf in self.idf.items():
            idxs, wts = [], []
            for i in range(self.N):
                f = self.tf[i].get(term, 0)
                if f == 0:
                    continue
                denom = f + self.k1 * (1.0 - self.b + self.b * self.doc_len[i] / (self.avgdl + 1e-12))
                idxs.append(i)
                wts.append(idf * (f * (self.k1 + 1.0)) / (denom + 1e-12))
            if idxs:
                postings[term] = (np.array(idxs, dtype=np.int64), np.array(wts, dtype=np.float64))
        return postings

    def scores(self, query, expand=False):
        """BM25 score of `query` against every document, via precomputed postings: a few NumPy scatter-adds
        instead of a Python walk over all docs per term. Bit-identical to _scores_reference (the original
        loop, shipped beside it flat_recall-style so the claim stays re-checkable, not taken on trust): the
        per-(term, doc) weight is the same expression evaluated at fit time, and per-doc accumulation order is
        the same term order, so even exact ties rank identically. Returns a length-N float array.

        Query terms are counted, not deduped: a term repeated q times in the query contributes q x its
        per-doc weight, which is what BM25's query-side term frequency means and what rank_bm25 does by
        iterating the raw token list. Deduping (the original's `set(q_terms)`) is invisible on keyword
        queries -- BEIR repeat rates are 0.003-0.028 on six of seven tasks -- but costs 5.7 nDCG@10 points
        on ArguAna, whose "queries" are whole passages (121.6 mean tokens, 0.230 repeat rate). Measured in
        results/qtf_law: +0.0566 ArguAna, and within +/-0.0019 everywhere else.

        Terms are accumulated in SORTED order (a packaging hardening over the original's set order): float
        addition is not associative, and Python's str hashing is seed-randomized, so `for t in set(...)` can
        accumulate in a different order on a different run/interpreter. sorted() pins the order, making
        scores reproducible bit-for-bit across processes and PYTHONHASHSEED values -- asserted in
        tests/test_determinism.py. _scores_reference sorts identically, so bit-identity is preserved."""
        q_terms = tokenize(query)
        out = np.zeros(self.N, dtype=np.float64)
        if not q_terms:
            return out
        for t, c in sorted(Counter(q_terms).items()):
            post = self._postings.get(t)
            if post is None:
                continue                                      # term never seen in the corpus -> no signal
            idxs, wts = post
            out[idxs] += float(c) * wts                       # one scatter-add per term (docs disjoint per term)
        if expand:
            # DERIVATIONAL EXPANSION (opt-in): add each query term's same-root siblings at HALF weight, so a
            # doc saying 'emission' is reachable from a query saying 'emissive' -- but an exact match always
            # dominates. Recall channel per the levels principle: adds candidates, never removes; the 0.5
            # downweight is the filter keeping the two measured false bridges (arch/archive,
            # conversation/conversion) from outranking anything exact.
            for t_, c in sorted(Counter(q_terms).items()):
                for sib in self._stem_terms.get(_derivational_stem(t_), ()):
                    if sib == t_:
                        continue                              # the exact term already scored at full weight
                    post = self._postings.get(sib)
                    if post is not None:
                        idxs, wts = post
                        out[idxs] += 0.5 * float(c) * wts
        return out

    def _scores_reference(self, query):
        """The ORIGINAL per-doc Python loop, kept as the correctness reference scores() must equal bit-for-bit
        (the flat_recall precedent: ship the baseline beside the fast path so the comparison can be re-run).
        Slow on purpose; use scores(). Term order sorted to match scores() -- see its docstring."""
        q_terms = tokenize(query)
        out = np.zeros(self.N, dtype=np.float64)
        if not q_terms:
            return out
        for t, c in sorted(Counter(q_terms).items()):
            idf = self.idf.get(t)
            if idf is None:
                continue
            for i in range(self.N):
                f = self.tf[i].get(t, 0)
                if f == 0:
                    continue
                denom = f + self.k1 * (1.0 - self.b + self.b * self.doc_len[i] / (self.avgdl + 1e-12))
                out[i] += float(c) * (idf * (f * (self.k1 + 1.0)) / (denom + 1e-12))
        return out

    def rank(self, query, top=None, expand=False):
        """Documents ranked by BM25 score, high to low, as a list of (doc_index, score). top-k if given.
        expand=True adds derivational-sibling terms at half weight (emissive reaches emission)."""
        s = self.scores(query, expand=expand)
        order = np.argsort(-s)
        ranked = [(int(i), float(s[i])) for i in order]
        return ranked[:top] if top else ranked


def reciprocal_rank_fusion(ranked_lists, k=60, top=None, weights=None):
    """Fuse several ranked lists into one by Reciprocal Rank Fusion (Cormack et al. 2009). Each list is a
    sequence of item ids in rank order (best first); an item's fused score is sum over lists of w_l/(k + rank),
    rank 1-based. RRF needs NO score calibration -- it uses only ranks -- which is why it is the right choice
    for fusing dense cosine (in [-1,1]) with BM25 (unbounded): their raw scores are not comparable, their ranks
    are. `k` (~60 standard) damps the tail so only items ranked well by SOME retriever rise. Returns fused
    [(item_id, score)] high to low.

    `weights` (optional): per-list multipliers, same length as ranked_lists. Default None = equal weight (the
    classic RRF, byte-identical to before). WHY THIS MATTERS -- measured: fusing a STRONG dense retriever with
    a WEAK BM25 one at EQUAL weight lets BM25's spurious top matches OVERTAKE the dense HITs (dense top-1 6/12
    fell to 3/12 on the real routing suite). The IR literature's optimum is DENSE-DOMINANT (e.g. weights like
    (1.0, 0.3)); down-weighting the weak lexical list keeps the dense HITs while still letting a strong BM25
    rank RESCUE a dense-buried answer. This is the honest fix for a lopsided retriever pair.

    WHY RRF over a convex score combination: a linear a*cosine + (1-a)*bm25 needs the two score scales aligned
    (min-max or z-score), which is brittle and query-dependent; RRF sidesteps it entirely (it uses ranks).

    SR-BETA SWEEP RESULT (2026-07-18), the verdict behind the ~(1.0, 0.3) recommendation, measured on the two
    archetypal cases with realistic top-k truncated lists: (A) DENSE HIT -- gold at dense rank 1, a spurious
    BM25 doc at bm rank 1 -- is KEPT at every beta<=1 (the dense-#1 item 1/(k+1) is never overtaken by the
    spurious doc even at equal weight; the recorded 6->3 regression came from a WEAKER dense list with the hit
    at rank 2-3, which lopsided equal-weight fusion does lose -- down-weighting BM25 restores it). (B) BURIED
    RESCUE -- gold low in the dense top-k but present, gold at BM25 rank 1 -- is rescued across essentially all
    (k, beta>=0.3). (C) ABSENT gold (not in the dense top-k at all) needs beta>1, the hard-conflict regime that
    sacrifices dense hits -- NOT fusion job; widen the retriever k instead. So dense-dominant (1.0, 0.3) is the
    honest optimum. KEPT NEGATIVES: equal-weight fusion of a strong+weak pair is refuted (loses dense hits);
    beta>1 is refuted (loses more dense hits than it rescues); k stays at the standard 60."""
    if weights is None:
        weights = [1.0] * len(ranked_lists)
    fused = {}
    for w, lst in zip(weights, ranked_lists):
        for rank, item in enumerate(lst, start=1):
            fused[item] = fused.get(item, 0.0) + float(w) / (k + rank)
    out = sorted(fused.items(), key=lambda kv: -kv[1])
    return out[:top] if top else out
