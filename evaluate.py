"""Small repeatable RAG evaluation for retrieval, grounding, and abstention."""

from fastapi.testclient import TestClient

from app import app

client = TestClient(app)

# Expected document is a retrieval label. Required terms are lightweight answer checks;
# adjust them to match the wording and facts in the supplied PDF edition.
CASES = [
    {"q": "What is the minimum fixed deposit amount?", "doc": "sample_1.pdf", "terms": ["minimum"]},
    {"q": "When will a failed UPI transaction be reversed?", "doc": "sample_2.pdf", "terms": ["revers"]},
    {"q": "What are the credit card annual fees and cashback benefits?", "doc": "sample_3.pdf", "terms": ["cashback"]},
    {"q": "When is savings account interest credited?", "doc": "sample_4.pdf", "terms": ["interest"]},
    {"q": "What are the personal loan foreclosure charges?", "doc": "sample_5.pdf", "terms": ["foreclos"]},
    {"q": "What documents are accepted for KYC?", "doc": "sample_6.pdf", "terms": ["kyc"]},
]
UNSUPPORTED = "Does FinBase offer a 30-year home loan?"

retrieval_hits = 0
grounded_cases = 0
answer_term_hits = 0
for i, case in enumerate(CASES):
    result = client.post(
        "/api/chat",
        json={"question": case["q"], "conversation_id": f"eval-{i}"},
    ).json()
    documents = {source["document"] for source in result["sources"]}
    retrieval_ok = case["doc"] in documents
    grounded_ok = result["grounded"] and bool(result["sources"])
    answer_ok = any(term in result["answer"].lower() for term in case["terms"])
    retrieval_hits += retrieval_ok
    grounded_cases += grounded_ok
    answer_term_hits += answer_ok
    print(
        f"{'PASS' if retrieval_ok else 'FAIL'} retrieval | {case['q']} | "
        f"expected={case['doc']} | got={sorted(documents)}"
    )
    print(f"{'PASS' if answer_ok else 'CHECK'} answer keyword | {case['terms']}")

unsupported = client.post(
    "/api/chat", json={"question": UNSUPPORTED, "conversation_id": "eval-unsupported"}
).json()
abstained = not unsupported["grounded"] and not unsupported["sources"]
print(f"{'PASS' if abstained else 'FAIL'} abstention | {UNSUPPORTED}")

total = len(CASES)
print("\nEvaluation summary (small smoke set; answer keywords are not full correctness labels)")
print(f"Recall@{4}: {retrieval_hits}/{total} = {retrieval_hits / total:.0%}")
print(f"Grounded response rate on supported cases: {grounded_cases}/{total} = {grounded_cases / total:.0%}")
print(f"Answer keyword coverage: {answer_term_hits}/{total} = {answer_term_hits / total:.0%}")
print(f"Unsupported query abstention: {'PASS' if abstained else 'FAIL'}")
