try:
    from .agents import answer_question
    from .data import REVIEWS
except ImportError:
    from agents import answer_question
    from data import REVIEWS


TEST_CASES = [
    {
        "question": "Are customers complaining about fan motor noise?",
        "expected_grounded": True,
        "inspect_sources": True,
    },
    {
        "question": "Do mixer grinder users report a hot motor smell?",
        "expected_grounded": True,
        "inspect_sources": True,
    },
    {
        "question": "Do customers like the packaging?",
        "expected_grounded": False,
        "inspect_sources": False,
    },
    {
        "question": "Are water heater customers worried about power drain or switch trips?",
        "expected_grounded": True,
        "inspect_sources": True,
    },
    {
        "question": "Do water heater reviews mention quick or consistent heating?",
        "expected_grounded": True,
        "inspect_sources": True,
    },
    {
        "question": "Do Ceiling Fan and Mixer Grinder reviews both mention app connectivity?",
        "expected_grounded": False,
        "inspect_sources": False,
    },
    {
        "question": "What's the weather tomorrow?",
        "expected_grounded": False,
        "inspect_sources": False,
    },
    {
        "question": "Are customers discussing refrigerator cooling performance?",
        "expected_grounded": False,
        "inspect_sources": False,
    },
    {
        "question": "Is warranty registration easy?",
        "expected_grounded": False,
        "inspect_sources": False,
    },
]


def main():
    passed = 0

    for case in TEST_CASES:
        result = answer_question(REVIEWS, case["question"])
        actual = result["grounded"]
        status = "PASS" if actual == case["expected_grounded"] else "FAIL"
        if status == "PASS":
            passed += 1

        row = (
            f"question={case['question']!r} | "
            f"expected={case['expected_grounded']} | "
            f"actual={actual} | {status}"
            f" | confidence={result['confidence']}"
        )
        if case["inspect_sources"]:
            row += f" | sources={result['sources']}"
        print(row)

    print(f"{passed}/{len(TEST_CASES)} passed")


if __name__ == "__main__":
    main()
