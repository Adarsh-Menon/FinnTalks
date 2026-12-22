# Pilot evaluation labels

`queries.jsonl` contains 16 **agent-authored, source-inspected pilot labels**.
They have not been independently reviewed by a human and are not exhaustive qrels.
No expected answer was generated from a retrieved result. The first retrieval run
was started after the query set was written.

Each record has an ID, category, query string, trusted application metadata filters,
paraphrased reference answer, and explicit relevant chunk IDs. Relevant IDs were
chosen for answer-bearing content, never merely because their ticker matched.
Generic prompts are deliberately reused under different company contexts to
measure scope confusion. This is a stress test of that application interface.

IDs encode issuer, fiscal year, **one-based physical PDF page**, and page-local
chunk number. The printed page number in the filing can differ. Reference IDs are
tied to the default 150-word / 30-word overlap extraction. If sources or chunking
change, review and rebuild labels; validation rejects missing/out-of-scope IDs.

Overlapping chunks can contain duplicate facts. Chunk metrics count those chunks
separately, while DeepEval judges reference-answer coverage. Read both measures.
The corpus includes the downloaded PDF in full, including annual-report front
matter or exhibits; this adds realistic retrieval noise. Section labels are
heuristic and are **not** used as filters in the pilot.

For a defensible benchmark, review every positive ID and expected answer, pool and
blindly judge results from all methods, record reviewer and adjudication decisions,
and add independent held-out questions before tuning.
