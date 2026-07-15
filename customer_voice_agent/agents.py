import json

try:
    from .client import call_claude, parse_json_response
except ImportError:
    from client import call_claude, parse_json_response


def extract_themes(reviews: list[dict], product: str) -> list[dict]:
    product_reviews = [review for review in reviews if review.get("product") == product]
    review_lines = "\n".join(
        f"- {review['id']}: {review['text']}" for review in product_reviews
    )
    prompt = (
        f"Reviews for {product}:\n"
        f"{review_lines}\n\n"
        'Identify 2-4 recurring themes (complaints or praise) from these reviews. '
        'Return a JSON object of the exact form: {"themes": [{"theme": str, "review_ids": [ids]}]}'
    )

    raw = call_claude(
        prompt,
        system=(
            "You identify recurring themes in customer reviews. "
            "Always respond with a JSON object."
        ),
    )
    parsed = parse_json_response(raw)
    themes = parsed.get("themes") if isinstance(parsed, dict) else None
    if not isinstance(themes, list):
        raise ValueError(f"Expected JSON object with list key 'themes': {raw}")

    for item in themes:
        if not isinstance(item, dict):
            raise ValueError(f"Theme item must be an object: {raw}")
        if "theme" not in item or "review_ids" not in item:
            raise ValueError(f"Theme item missing required keys: {raw}")

    return themes


def get_trend(reviews: list[dict], theme: str, review_ids: list[str]) -> dict:
    review_map = {review["id"]: review for review in reviews}
    matching = [review_map[rid] for rid in review_ids if rid in review_map]

    buckets = {}
    for review in matching:
        month = review["date"][:7]
        buckets.setdefault(month, []).append(review)

    if len(matching) == 0 or len(buckets) < 2:
        return {
            "theme": theme,
            "trend": "insufficient_data",
            "reasoning": "Not enough reviews across enough months to determine a trend.",
            "monthly_sentiment": {},
        }

    bucket_lines = []
    for month in sorted(buckets):
        bucket_lines.append(f"{month}:")
        for review in buckets[month]:
            bucket_lines.append(f"- {review['id']}: {review['text']}")

    prompt = (
        f"Theme: {theme}\n\n"
        "Reviews grouped by month:\n"
        f"{chr(10).join(bucket_lines)}\n\n"
        "Rate sentiment per month as positive/neutral/negative and give an overall trend. "
        'Return a JSON object of the exact form: {"theme": str, '
        '"monthly_sentiment": {"YYYY-MM": str}, '
        '"trend": "worsening"|"improving"|"stable", '
        '"reasoning": str referencing specific review ids}'
    )

    raw = call_claude(
        prompt,
        system=(
            "You analyze sentiment trends in customer reviews. "
            "Always respond with a JSON object."
        ),
    )
    parsed = parse_json_response(raw)
    required_keys = {"theme", "monthly_sentiment", "trend", "reasoning"}
    if not isinstance(parsed, dict) or not required_keys.issubset(parsed):
        raise ValueError(f"Trend response missing required keys: {raw}")

    return parsed


if __name__ == "__main__":
    try:
        from .data import REVIEWS
    except ImportError:
        from data import REVIEWS

    themes = extract_themes(REVIEWS, "Ceiling Fan")
    selected_theme = next(
        (
            theme
            for theme in themes
            if "noise" in str(theme.get("theme", "")).lower()
        ),
        themes[0],
    )
    trend = get_trend(
        REVIEWS,
        selected_theme["theme"],
        selected_theme["review_ids"],
    )
    print(json.dumps(trend, indent=2))
