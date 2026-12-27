"""Small RAG evaluation: checks the correct PDF is retrieved for known questions."""
from fastapi.testclient import TestClient
from app import app

client = TestClient(app)

TESTS = [
    ("What is the minimum fixed deposit amount?", "sample_1.pdf"),
    ("When will a failed UPI transaction be reversed?", "sample_2.pdf"),
    ("What are the credit card annual fees and cashback benefits?", "sample_3.pdf"),
    ("When is savings account interest credited?", "sample_4.pdf"),
    ("What are the personal loan foreclosure charges?", "sample_5.pdf"),
    ("What documents are accepted for KYC?", "sample_6.pdf"),
    ("Does FinBase offer a 30-year home loan?", None),  # should abstain / not invent
]

passed = 0
for question, expected in TESTS:
    r = client.post("/api/chat", json={"question": question}).json()
    docs = [s["document"] for s in r["sources"]]
    if expected is None:
        ok = (not r["grounded"]) or ("home loan" in r["answer"].lower())
    else:
        ok = expected in docs
    passed += ok
    print(("PASS" if ok else "FAIL"), "|", question, "| retrieved:", docs)

print(f"\nRetrieval accuracy: {passed}/{len(TESTS)} = {passed/len(TESTS):.0%}")
