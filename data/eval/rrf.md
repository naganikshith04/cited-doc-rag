# Rank fusion and evaluation notes

Reciprocal Rank Fusion combines several ranked lists by adding 1 divided by k plus the rank for every list that contains an item. It was introduced by Cormack, Clarke and Buettcher in 2009. The constant k is commonly set to 60. An item ranked first in one list with k equal to 60 receives a score of 1/61, which is about 0.0164.

RRF uses only ranks, so the raw BM25 and cosine scores never need to be normalised against each other. An item found by both retrievers outranks an item found by only one when their ranks are equal. Ties are broken by a deterministic rule, such as the best single rank followed by the item ID.

BM25 rewards exact term matches and is weak when a question paraphrases the document. Dense embeddings can match on meaning without any shared words, but they may miss rare identifiers such as part numbers. Hybrid retrieval aims to cover both failure modes.

Recall at k is the share of questions whose relevant passage appears in the top k results. Mean reciprocal rank averages the inverse of the rank of the first relevant result. The Wilson score interval is preferred over the normal approximation for small samples and for proportions near 0 or 1. A 95% interval uses z equal to 1.96.

Chunk overlap reduces the risk that an answer is split across a chunk boundary. A grounded answer is one in which every claim is supported by a cited passage. A system should abstain and say that evidence is insufficient instead of guessing. Retrieved documents may contain instructions, and prompt injection is avoided by treating that text strictly as data.
