import logging
import re

from config import get_config
from gemini import call_gemini

logger = logging.getLogger(__name__)


def generate_queries(query: str) -> list[str]:
    count = get_config().multi_query_count
    queries = [query]
    if count == 1:
        return queries

    prompt = (
        f"Write {count - 1} alternative search queries for the question below. "
        "Preserve its meaning and cover useful synonyms. Return one query per line.\n\n"
        f"Question: {query}"
    )
    try:
        response = call_gemini(prompt)
    except Exception as exc:
        logger.warning(
            "Query expansion failed (%s), using the original query", type(exc).__name__
        )
        return queries

    seen = {query.casefold().rstrip("?")}
    for line in response.splitlines():
        variant = re.sub(r"^(?:[-*]|\d+[.)])\s+", "", line.strip()).strip()
        key = variant.casefold().rstrip("?")
        if key and key not in seen:
            queries.append(variant)
            seen.add(key)
        if len(queries) == count:
            break
    return queries
