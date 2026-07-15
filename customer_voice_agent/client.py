import json
import os
import re

from openai import OpenAI


OPENAI_MODEL = "gpt-4o-mini"

if not os.environ.get("OPENAI_API_KEY"):
    raise EnvironmentError("OPENAI_API_KEY environment variable is not set.")

client = OpenAI(api_key=os.environ.get("OPENAI_API_KEY"))


def call_claude(prompt: str, system: str = "") -> str:
    messages = []
    if system:
        messages.append({"role": "system", "content": system})
    messages.append({"role": "user", "content": prompt})

    response = client.chat.completions.create(
        model=OPENAI_MODEL,
        messages=messages,
    )
    return response.choices[0].message.content


def parse_json_response(raw_text: str) -> dict | list:
    candidate = raw_text.strip()
    candidate = re.sub(r"^```(?:json)?\s*", "", candidate, flags=re.IGNORECASE)
    candidate = re.sub(r"\s*```$", "", candidate)

    try:
        return json.loads(candidate)
    except json.JSONDecodeError:
        match = re.search(r"(\{.*\}|\[.*\])", candidate, flags=re.DOTALL)
        if match:
            try:
                return json.loads(match.group(1))
            except json.JSONDecodeError:
                pass

    raise ValueError(f"Model returned invalid JSON: {raw_text}")


if __name__ == "__main__":
    raw = call_claude('Return the JSON: {"ok": true}')
    print(parse_json_response(raw))
