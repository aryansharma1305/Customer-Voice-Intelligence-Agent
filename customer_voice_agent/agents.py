import json
import re

from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


DEBUG = False
VALID_PRODUCTS = ["Ceiling Fan", "Water Heater", "Mixer Grinder"]

try:
    from .client import call_claude, parse_json_response
except ImportError:
    from client import call_claude, parse_json_response


def tokenize_with_simple_stem(text: str) -> list[str]:
    tokens = re.findall(r"[a-z]+", text.lower())
    stemmed = []
    for token in tokens:
        if token in ENGLISH_STOP_WORDS:
            continue
        if len(token) > 4 and token.endswith("es"):
            token = token[:-2]
        elif len(token) > 3 and token.endswith("s") and not token.endswith("ss"):
            token = token[:-1]
        stemmed.append(token)
    return stemmed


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


def select_matching_theme(query: str, themes: list[dict]) -> dict | None:
    query_words = set(query.lower().split())
    best_theme = None
    best_score = 0

    for theme in themes:
        theme_words = set(str(theme.get("theme", "")).lower().split())
        score = len(query_words & theme_words)
        if score > best_score:
            best_theme = theme
            best_score = score

    return best_theme if best_score > 0 else None


def classify_query(query: str) -> dict:
    prompt = (
        f"Query: {query}\n"
        f"Valid products: {json.dumps(VALID_PRODUCTS)}\n\n"
        "Intent rules:\n"
        "- trend: user asks whether something is worsening, improving, stable, or changing over time.\n"
        "- themes: user asks to list, identify, summarize, or extract recurring themes/topics/issues.\n"
        "- qa: user asks a direct factual or yes/no question that should be answered from reviews.\n\n"
        'Classify the intent and product. Return a JSON object of the exact form: '
        '{"intent": "trend"|"themes"|"qa", "product": <one of the valid products, or null if none clearly mentioned>}'
    )
    raw = call_claude(
        prompt,
        system=(
            "You route product-manager questions about customer reviews to the right "
            "analysis tool. Always respond with a JSON object."
        ),
    )
    parsed = parse_json_response(raw)
    if not isinstance(parsed, dict):
        raise ValueError(f"Router response must be a JSON object: {raw}")

    intent = parsed.get("intent")
    product = parsed.get("product")
    if intent not in {"trend", "themes", "qa"}:
        raise ValueError(f"Invalid router intent: {raw}")
    if product is not None and product not in VALID_PRODUCTS:
        raise ValueError(f"Invalid router product: {raw}")

    return {"intent": intent, "product": product}


# Threshold calibrated empirically: motor-noise queries scored ~0.19 max similarity, unrelated queries (e.g. packaging) scored ~0.07 - 0.13 sits between the two with margin toward the conservative side.
def answer_question(reviews: list[dict], question: str, threshold: float = 0.13) -> dict:
    product_aliases = {
        "Ceiling Fan": ("ceiling fan", "fan"),
        "Water Heater": ("water heater", "heater"),
        "Mixer Grinder": ("mixer grinder", "mixer", "grinder"),
    }
    question_lower = question.lower()
    detected_product = next(
        (
            product
            for product, aliases in product_aliases.items()
            if any(alias in question_lower for alias in aliases)
        ),
        None,
    )
    if DEBUG:
        print(f"detected_product={detected_product or 'none'}")

    if detected_product:
        reviews = [review for review in reviews if review.get("product") == detected_product]

    if not reviews:
        if DEBUG:
            print("max_similarity=0.000")
        return {
            "answer": "Insufficient data to answer confidently.",
            "grounded": False,
            "sources": [],
            "confidence": "none",
        }

    review_texts = [f"{review['product']} {review['text']}" for review in reviews]
    vectorizer = TfidfVectorizer(
        ngram_range=(1, 2),
        tokenizer=tokenize_with_simple_stem,
        token_pattern=None,
    )
    vectors = vectorizer.fit_transform(review_texts + [question])
    scores = cosine_similarity(vectors[-1], vectors[:-1]).flatten()
    ranked_indexes = sorted(range(len(scores)), key=lambda index: scores[index], reverse=True)
    top_indexes = ranked_indexes[:3]
    max_similarity = float(scores[top_indexes[0]]) if top_indexes else 0.0
    if DEBUG:
        print(f"question={question}")
        print(f"max_similarity={max_similarity:.3f}")
        print("top_5_matches=")
        for rank, index in enumerate(ranked_indexes[:5], start=1):
            review = reviews[index]
            print(
                (
                    rank,
                    review["id"],
                    round(float(scores[index]), 3),
                    review["text"][:60],
                )
            )

    if max_similarity < threshold:
        return {
            "answer": "Insufficient data to answer confidently.",
            "grounded": False,
            "sources": [],
            "confidence": "none",
        }

    confidence = "high" if max_similarity > 0.30 else "medium"

    top_reviews = [reviews[index] for index in top_indexes]
    retrieved_ids = {review["id"] for review in top_reviews}
    review_lines = "\n".join(
        f"- {review['id']}: {review['text']}" for review in top_reviews
    )
    prompt = (
        "Retrieved reviews:\n"
        f"{review_lines}\n\n"
        f"Question: {question}\n\n"
        'Return a JSON object of the exact form: {"answer": str with inline '
        'citations like [r003], "sources": [ids actually cited]}. If the reviews '
        "don't support an answer, set sources to [] and explain why in answer."
    )

    raw = call_claude(
        prompt,
        system=(
            "You answer questions strictly using only the provided reviews. "
            "Always respond with a JSON object."
        ),
    )
    parsed = parse_json_response(raw)
    if not isinstance(parsed, dict) or "answer" not in parsed or "sources" not in parsed:
        raise ValueError(f"Answer response missing required keys: {raw}")

    raw_sources = parsed["sources"] if isinstance(parsed["sources"], list) else []
    sources = [source for source in raw_sources if source in retrieved_ids]

    return {
        "answer": parsed["answer"],
        "grounded": len(sources) > 0,
        "sources": sources,
        "confidence": confidence,
    }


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

    fan_noise_answer = answer_question(
        REVIEWS,
        "Are customers complaining about fan motor noise?",
    )
    print(json.dumps(fan_noise_answer, indent=2))

    packaging_answer = answer_question(
        REVIEWS,
        "Do customers like the packaging?",
    )
    print(json.dumps(packaging_answer, indent=2))
