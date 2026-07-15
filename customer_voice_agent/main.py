import json

try:
    from .agents import (
        answer_question,
        classify_query,
        extract_themes,
        get_trend,
        select_matching_theme,
    )
    from .data import REVIEWS
except ImportError:
    from agents import (
        answer_question,
        classify_query,
        extract_themes,
        get_trend,
        select_matching_theme,
    )
    from data import REVIEWS


def detect_product(query: str) -> str | None:
    product_aliases = {
        "Ceiling Fan": ("ceiling fan", "fan"),
        "Water Heater": ("water heater", "heater"),
        "Mixer Grinder": ("mixer grinder", "mixer", "grinder"),
    }
    query_lower = query.lower()
    return next(
        (
            product
            for product, aliases in product_aliases.items()
            if any(alias in query_lower for alias in aliases)
        ),
        None,
    )


def route_query_keyword_fallback(query: str) -> dict:
    query_lower = query.lower()
    if any(word in query_lower for word in ("trend", "worse", "worsening", "improve", "improving", "stable")):
        intent = "trend"
    elif any(word in query_lower for word in ("theme", "themes", "complaint", "complaints", "praise", "issues")):
        intent = "themes"
    else:
        intent = "qa"

    return {"intent": intent, "product": detect_product(query)}


def dispatch_query(query: str, route: dict, routing_method: str) -> dict:
    intent = route["intent"]
    product = route.get("product")

    if intent in {"trend", "themes"} and not product:
        result = {
            "answer": "Please mention a product so I can run this analysis.",
            "grounded": False,
            "sources": [],
        }
    elif intent == "themes":
        result = extract_themes(REVIEWS, product)
    elif intent == "trend":
        themes = extract_themes(REVIEWS, product)
        selected_theme = select_matching_theme(query, themes) or themes[0]
        result = get_trend(REVIEWS, selected_theme["theme"], selected_theme["review_ids"])
    else:
        scoped_reviews = [
            review for review in REVIEWS if review.get("product") == product
        ] if product else REVIEWS
        result = answer_question(scoped_reviews, query)

    return {
        "routing_method": routing_method,
        "intent": intent,
        "product": product,
        "result": result,
    }


def route_query(query: str) -> dict:
    try:
        route = classify_query(query)
        if route["intent"] in {"trend", "themes"} and not route.get("product"):
            raise ValueError("Trend/themes routing requires a product.")
        routing_method = "llm"
    except Exception:
        route = route_query_keyword_fallback(query)
        routing_method = "keyword_fallback"

    return dispatch_query(query, route, routing_method)


def main():
    queries = [
        "What are customers complaining about for the Ceiling Fan?",
        "Is the motor noise issue for the Ceiling Fan getting better or worse?",
        "Do customers like the packaging color?",
    ]
    for query in queries:
        print(json.dumps(route_query(query), indent=2))


if __name__ == "__main__":
    main()
