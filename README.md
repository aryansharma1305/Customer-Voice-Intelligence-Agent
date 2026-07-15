# Customer Voice Intelligence Agent

An agentic system that turns raw customer reviews into grounded, actionable insights for product managers. It supports recurring theme detection, sentiment trend tracking, and citation-backed Q&A, with a hard refusal mechanism when there is not enough review evidence to answer confidently.

## Problem Statement

Havells produces customer reviews faster than product management teams can read them manually. This system identifies recurring complaint themes per product, detects whether sentiment is worsening or improving over time, and answers manager questions in plain English. Every claim must be grounded in actual review data, and the system refuses rather than invents when evidence is insufficient.

## Architecture

```mermaid
flowchart LR
    manager["Manager Query"] --> router["Orchestrator / Router<br/>LLM classify_query<br/>keyword fallback"]
    data["Ingestion<br/>data.py REVIEWS"] --> theme["Theme Extraction Agent"]
    data --> trend["Trend Agent"]
    data --> qa["Grounded QA Agent"]
    router --> theme
    router --> trend
    router --> qa
    theme --> trend
    theme --> theme_output["Theme Output"]
    trend --> trend_output["Trend Output"]
    qa --> qa_output["Grounded Answer / Refusal"]
    theme_output --> manager
    trend_output --> manager
    qa_output --> manager
```

```mermaid
sequenceDiagram
    participant PM as Manager
    participant Router as Router
    participant Theme as extract_themes
    participant Match as select_matching_theme
    participant Trend as get_trend

    PM->>Router: Is the motor noise issue for the Ceiling Fan getting better or worse?
    Router->>Router: classify_query -> intent=trend, product=Ceiling Fan
    Router->>Theme: extract_themes(REVIEWS, "Ceiling Fan")
    Theme-->>Router: themes with review_ids
    Router->>Match: select_matching_theme(query, themes)
    Match-->>Router: motor-noise theme
    Router->>Trend: get_trend(REVIEWS, theme, review_ids)
    Trend-->>PM: trend=worsening / improving / stable with review-id reasoning
```

## Components

| File / Function | Purpose | Inputs | Outputs |
| --- | --- | --- | --- |
| `data.py` | Stores synthetic review data for Ceiling Fan, Water Heater, and Mixer Grinder. | None at runtime. | `REVIEWS`, a list of review dictionaries. |
| `client.py` | Wraps OpenAI chat calls and robust JSON parsing. | Prompt, optional system prompt, raw model text. | Text response from `call_claude`; parsed `dict` or `list` from `parse_json_response`. |
| `agents.py::extract_themes` | Finds 2-4 recurring themes for one product. | `reviews`, `product`. | List of theme dictionaries with `theme` and `review_ids`. |
| `agents.py::get_trend` | Buckets theme-linked reviews by month and asks the model for sentiment trend. | `reviews`, `theme`, `review_ids`. | Trend object with `theme`, `monthly_sentiment`, `trend`, and `reasoning`. |
| `agents.py::select_matching_theme` | Selects the extracted theme whose words best overlap the query. | `query`, extracted `themes`. | Best matching theme dict, or `None`. |
| `agents.py::answer_question` | Retrieves supporting reviews, answers with citations, or refuses. | `reviews`, `question`, optional `threshold`. | `{answer, grounded, sources}`. |
| `agents.py::classify_query` | LLM router for intent and product selection. | Manager query. | `{intent, product}` where intent is `trend`, `themes`, or `qa`. |
| `main.py::route_query` | Orchestrates routing and dispatches to the correct agent. | Manager query. | Envelope with `routing_method`, `intent`, `product`, and `result`. |

## Grounding & Anti-Hallucination Design

The Q&A agent uses `TfidfVectorizer(stop_words="english", ngram_range=(1, 2))` over `"{product} {review_text}"` strings, then computes cosine similarity between the question and reviews. It retrieves the top 3 reviews by score and only calls the LLM if the maximum similarity is at least `0.13`.

The threshold is calibrated in code from a small diagnostic run: motor-noise queries scored about `0.19` max similarity, unrelated queries such as packaging scored about `0.07`, and `0.13` sits between those values with conservative margin. If similarity is below the threshold, `answer_question` returns:

```json
{
  "answer": "Insufficient data to answer confidently.",
  "grounded": false,
  "sources": []
}
```

When the LLM does answer, it must return cited review IDs. The code defensively drops any cited source ID that was not in the top-3 retrieved review IDs, preventing hallucinated citations from being treated as grounded evidence.

## Known Limitations

- The dataset is synthetic and small.
- Retrieval uses TF-IDF, not semantic embeddings.
- Product detection assumes a single product per query.
- JSON-mode fallback and retry behavior have not been stress-tested under real API failures.
- Theme and trend evaluation has only been spot-checked manually rather than measured against a large labeled ground truth set.

## Scaling Considerations

- Use a vector database such as pgvector or FAISS, partitioned by product category.
- Precompute and cache theme summaries in batch jobs instead of extracting themes live for every request.
- Add rate limiting and query caching.
- Use a cheaper model for routing and a stronger model for final generation.
- Monitor refusal-rate drift and citation-verification failure rate as quality signals.

## Setup & Running

```bash
cd customer_voice_agent
pip install -r requirements.txt
export OPENAI_API_KEY=your_key_here
python3 main.py
```

## Example Output

```json
{
  "query": "Is the motor noise issue for the Ceiling Fan getting better or worse?",
  "routed_path": "llm -> trend -> extract_themes -> select_matching_theme -> get_trend",
  "result": {
    "theme": "Motor Noise",
    "monthly_sentiment": {
      "2026-05": "neutral",
      "2026-06": "neutral",
      "2026-07": "negative"
    },
    "trend": "worsening",
    "reasoning": "In May, the reviews (r002) reported faint motor hums that were not disturbing, indicating a neutral sentiment. June maintained a neutral sentiment with both r007 and r008 mentioning some motor noise but not deeming it overly problematic. However, by July, the sentiment turned negative, with r013 highlighting a loud hum disturbing sleep and r014 mentioning increasing rattling and noise levels."
  }
}
```
