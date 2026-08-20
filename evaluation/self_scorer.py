"""Self-scoring evaluation: parse the LLM's combined answer+scores response."""
from evaluation.constants import UNABLE_TO_ANSWER_PHRASES


def parse_combined_response(content: str) -> tuple[str, dict[str, float]]:
    """Split a combined answer+evaluation response into (answer, scores_dict).

    Returns an empty scores dict if the expected separator is missing, so the
    caller can detect a parsing failure without crashing.
    """
    parts = content.split("---EVALUATION---")
    if len(parts) != 2:
        return content.strip(), {}

    answer = parts[0].strip()
    evaluation_text = parts[1].strip()

    is_unable = any(phrase in answer.lower() for phrase in UNABLE_TO_ANSWER_PHRASES)

    scores: dict[str, float] = {}
    for line in evaluation_text.split("\n"):
        if ":" not in line:
            continue
        criterion, raw = line.split(":", 1)
        try:
            scores[criterion.strip()] = 0.0 if is_unable else round(float(raw.strip()))
        except ValueError:
            continue

    return answer, scores


def aggregate_scores(evaluations: list[dict]) -> tuple[dict[str, float], dict[str, float]]:
    """Return per-criterion mean and population std-dev across evaluation records."""
    buckets: dict[str, list[float]] = {}
    for record in evaluations:
        for criterion, score in record.get("scores", {}).items():
            buckets.setdefault(criterion, []).append(score)

    averages: dict[str, float] = {}
    stds: dict[str, float] = {}
    for criterion, values in buckets.items():
        if not values:
            continue
        mean = round(sum(values) / len(values), 2)
        variance = sum((v - mean) ** 2 for v in values) / len(values)
        averages[criterion] = mean
        stds[criterion] = round(variance ** 0.5, 2)

    return averages, stds
