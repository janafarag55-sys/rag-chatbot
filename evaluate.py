"""Test the chatbot on evaluation/questions.json.

    python evaluate.py              run all test questions, write results.csv
    python evaluate.py --calibrate  show the scores used to choose MIN_SCORE
    python evaluate.py --summary    totals, after you fill in the score columns

Filled in automatically:
evidence_retrieved  the passage that holds the answer was among the chunks
answer_similarity   cosine similarity between the answer and the expected answer
scores of questions outside the chapter: refused = 2, answered = 0

Chapter answers must be scored by hand in results.csv:
accuracy  2 = correct, 1 = partly correct, 0 = wrong or refused
relevance 2 = answers the question, 1 = partly, 0 = off topic or refused
Scores are kept on the next run if the model and the answer have not changed.
"""
import argparse
import csv
import json
from pathlib import Path

import rag_pipeline as rag

HERE = Path(__file__).parent
QUESTIONS = HERE / "evaluation" / "questions.json"
RESULTS = HERE / "evaluation" / "results.csv"


def build(pdf):
    chunks = rag.split_pages(rag.load_pdf(pdf))
    return rag.build_index(chunks, rag.load_embeddings())


def calibrate(index, data):
    for group, questions in data["calibration"].items():
        for question in questions:
            score = rag.retrieve(index, question, k=1)[0][1]
            print(f"{group:10} {score:.3f}  {question}")
    print(f"\nMIN_SCORE is {rag.MIN_SCORE}")


def read_results():
    if not RESULTS.exists():
        return []
    with open(RESULTS, encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def similarity(index, first, second):
    a, b = index.embeddings.embed_documents([first, second])
    return sum(x * y for x, y in zip(a, b))


def run(index, data, provider, model):
    llm = rag.make_llm(provider, model=model)
    earlier = {(r["question"], r["answer"], r["model"]): r for r in read_results()}
    rows = []
    for item in data["test"]:
        result = rag.answer_question(index, llm, item["question"])
        found = rag.retrieve(index, item["question"])
        evidence = item.get("evidence", "").lower()
        if item["type"] == "in_chapter":
            old = earlier.get((item["question"], result.text, llm.model_name), {})
            accuracy, relevance = old.get("accuracy", ""), old.get("relevance", "")
            closeness = f"{similarity(index, result.text, item['expected']):.2f}"
        else:
            accuracy = relevance = 2 if result.refused else 0
            closeness = ""
        rows.append({
            "id": item["id"],
            "type": item["type"],
            "question": item["question"],
            "expected": item["expected"],
            "answer": result.text,
            "pages": " ".join(
                str(p) for p in sorted({d.metadata["page"] for d, _ in result.sources})
            ),
            "top_score": f"{result.top_score:.3f}",
            "evidence_retrieved": (
                any(evidence in d.page_content.lower() for d, _ in found)
                if evidence else ""
            ),
            "refused": result.refused,
            "answer_similarity": closeness,
            "accuracy": accuracy,
            "relevance": relevance,
            "model": llm.model_name,
        })
        print(f"{item['id']:>2}. {item['question']}\n    {result.text}\n")
    with open(RESULTS, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    print(f"Saved {RESULTS}\n")
    summary()


def summary():
    rows = read_results()
    chapter = [r for r in rows if r["type"] == "in_chapter"]
    unrelated = [r for r in rows if r["type"] == "unrelated"]
    hits = sum(r["evidence_retrieved"] == "True" for r in chapter)
    print(f"Key passage retrieved: {hits}/{len(chapter)}")
    print(f"Unrelated refused:     {sum(r['refused'] == 'True' for r in unrelated)}/{len(unrelated)}")
    near = [r for r in rows if r["type"] == "near_topic"]
    print(f"Near-topic refused:    {sum(r['refused'] == 'True' for r in near)}/{len(near)}")
    print(f"Chapter refused:       {sum(r['refused'] == 'True' for r in chapter)}/{len(chapter)}")
    closeness = [float(r["answer_similarity"]) for r in chapter]
    print(f"Answer similarity:     {sum(closeness) / len(closeness):.2f} average")
    correct = sum((r["refused"] == "True") != (r["type"] == "in_chapter") for r in rows)
    print(f"Right to answer/refuse: {correct}/{len(rows)}")
    for column in ("accuracy", "relevance"):
        if all(r[column] for r in chapter):
            total = sum(int(r[column]) for r in chapter)
            print(f"{column.capitalize():22} {total}/{2 * len(chapter)}")
        else:
            missing = [r["id"] for r in chapter if not r[column]]
            print(f"{column.capitalize():22} still to score: {', '.join(missing)}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--pdf", default=str(HERE / "data" / "chapter.pdf"))
    parser.add_argument("--provider", default="on this computer", choices=list(rag.PROVIDERS))
    parser.add_argument("--model", default="")
    parser.add_argument("--calibrate", action="store_true")
    parser.add_argument("--summary", action="store_true")
    args = parser.parse_args()
    if args.summary:
        summary()
    else:
        questions = json.loads(QUESTIONS.read_text(encoding="utf-8"))
        chapter_index = build(args.pdf)
        if args.calibrate:
            calibrate(chapter_index, questions)
        else:
            run(chapter_index, questions, args.provider, args.model)
