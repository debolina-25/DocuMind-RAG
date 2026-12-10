
from collections import Counter, defaultdict
from math import log2
from typing import Hashable, Mapping, Sequence


def entropy(labels: Sequence[Hashable]) -> float:
    """
    Calculate Shannon entropy of a collection of class labels.

    H(S) = -sum(p_i * log2(p_i))
    """
    if not labels:
        raise ValueError("Cannot calculate entropy of an empty dataset.")

    counts = Counter(labels)
    total = len(labels)

    result = 0.0

    for count in counts.values():
        probability = count / total
        result -= probability * log2(probability)

    return result


def information_gain(
    records: Sequence[Mapping[str, Hashable]],
    target: str,
    attribute: str,
) -> float:
    """
    Calculate information gain of an attribute.

    IG(S, A) = H(S) - sum((|S_v| / |S|) * H(S_v))
    """
    if not records:
        raise ValueError("Cannot calculate information gain on empty data.")

    required_fields = {target, attribute}

    for index, record in enumerate(records):
        missing = required_fields - record.keys()

        if missing:
            raise ValueError(
                f"Record {index} is missing fields: {sorted(missing)}"
            )

    parent_entropy = entropy([record[target] for record in records])

    groups = defaultdict(list)

    for record in records:
        groups[record[attribute]].append(record[target])

    total = len(records)
    weighted_entropy = 0.0

    for group_labels in groups.values():
        weight = len(group_labels) / total
        weighted_entropy += weight * entropy(group_labels)

    return parent_entropy - weighted_entropy

def analyze_information_gain(
    records: Sequence[Mapping[str, Hashable]],
    target: str,
    attributes: Sequence[str],
) -> dict:
    """
    Calculate target entropy and information gain for multiple attributes.
    """
    if not attributes:
        raise ValueError("At least one attribute is required.")

    labels = [record[target] for record in records]

    return {
        "target": target,
        "record_count": len(records),
        "class_counts": dict(Counter(labels)),
        "entropy": entropy(labels),
        "information_gain": {
            attribute: information_gain(records, target, attribute)
            for attribute in attributes
        },
    }
