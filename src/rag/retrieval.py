"""
Multi-query dense retrieval from Qdrant with candidate fusion.

Design:
  - Query expansion produces the original query plus a few variants(2)
  - Each query is run independently against the Qdrant collection
    (RETRIEVAL_TOP_K candidates each).
  - Results from all queries are merged, de-duplicated by document id/content,
    and fused via Reciprocal Rank Fusion (RRF) so that candidates surfaced by
    multiple query variants rise to the top.
  - The fused result list is what gets passed to the reranker.

Retrieval is executed concurrently (thread pool) so multi-query does not
linearly multiply latency.
"""

import logging
from concurrent.futures import ThreadPoolExecutor
from typing import List, Tuple

from langchain_core.documents import Document

from config import get_config

from .query_expansion import generate_queries

logger = logging.getLogger(__name__)


def retrieve_and_fuse(
    vectorstore,
    query: str,
    retrieval_top_k: int = None,
) -> Tuple[List[Document], dict]:

    cfg = get_config()
    if retrieval_top_k is None:
        retrieval_top_k = cfg.retrieval_top_k

    queries = generate_queries(query)
    trace = {"original_query": query, "generated_queries": queries}

    results_per_query = {}
    with ThreadPoolExecutor(max_workers=max(1, len(queries))) as pool:
        loop_results = {}
        futures = {
            pool.submit(
                vectorstore.similarity_search_with_score, q, k=retrieval_top_k
            ): q
            for q in queries
        }
        for fut in futures:
            q = futures[fut]
            try:
                loop_results[q] = fut.result()
            except Exception as exc:
                if q == query:
                    raise
                logger.warning("Variant retrieval failed (%s)", type(exc).__name__)
                loop_results[q] = []
        results_per_query = loop_results

    candidate_counts = {q: len(r) for q, r in results_per_query.items()}
    trace["retrieved_per_query"] = candidate_counts

    dedup_map = {}
    order = []
    for q in queries:
        for rank, (doc, _score) in enumerate(results_per_query.get(q, []), start=1):
            key = doc.metadata["page"]
            if key not in dedup_map:
                dedup_map[key] = {"doc": doc, "rrf": 0.0, "seen": []}
                order.append(key)
            entry = dedup_map[key]
            entry["rrf"] += 1.0 / (60 + rank)
            entry["seen"].append(q)

    trace["total_candidates"] = sum(candidate_counts.values())
    trace["unique_candidates"] = len(dedup_map)

    fused = sorted(
        (
            (dedup_map[k]["doc"], dedup_map[k]["rrf"], dedup_map[k]["seen"])
            for k in order
        ),
        key=lambda t: t[1],
        reverse=True,
    )
    fused_docs = [t[0] for t in fused]
    return fused_docs, trace
