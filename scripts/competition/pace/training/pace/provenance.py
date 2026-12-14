"""Check input separation, training provenance, hash consistency and merge integrity."""

import json

from panel import normalize, shingles


def texts(data):
    for row in data:
        for message in row["messages"]:
            for field in ["content", "reasoning_content", "tool_calls"]:
                value = message.get(field)
                if value:
                    yield (
                        value
                        if isinstance(value, str)
                        else json.dumps(value, ensure_ascii=False, sort_keys=True)
                    )


def overlap(dataset, evals):
    passages = list(texts(dataset))
    grams = set().union(*(shingles(v) for v in passages))
    norm = set(map(normalize, passages))
    return {
        name: {
            "exact": sum(normalize(text) in norm for text in seq),
            "shared_13gram": sum(bool(shingles(text) & grams) for text in seq),
        }
        for name, seq in evals.items()
    }
