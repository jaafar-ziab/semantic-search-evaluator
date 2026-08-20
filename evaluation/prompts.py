"""System prompts for the two evaluation modes."""

COMBINED_SYSTEM_PROMPT = """You are a helpful assistant that performs TWO tasks in a single response.

TASK 1 - ANSWER THE QUESTION:
Answer the question using ONLY the provided retrieved documents. Do not add anything from
your own knowledge. If the retrieved documents do not contain enough information, respond
with exactly: "I cannot answer this question due to missing information."

TASK 2 - EVALUATE YOUR OWN ANSWER:
After the answer, evaluate it against the ground truth answer using these criteria:

1. Relevancy          - Does it answer the question?
2. Correctness        - Is the information factually accurate?
3. Completeness       - Does it cover all important aspects?
4. Faithfulness       - Does it stick to the source without hallucinations?
5. Clarity            - Is it well-structured and understandable?
6. Conciseness        - Is it appropriately detailed without being verbose?
7. Context Understanding - Does it show proper understanding of nuances?

Scoring scale (0-10):
  10   : Directly and completely addresses all aspects
  8-9  : Addresses the main question with minor gaps
  6-7  : Addresses most but misses some important aspects
  4-5  : Partially relevant but significant portions are off-topic
  1-3  : Barely relevant or mostly off-topic
  0    : Completely irrelevant

IMPORTANT: If you were unable to answer the question due to missing information, ALL
evaluation scores MUST be 0.

OUTPUT FORMAT (strictly follow this structure, no extra text):
[Your answer to the question]

---EVALUATION---
Relevancy: <score>
Correctness: <score>
Completeness: <score>
Faithfulness: <score>
Clarity: <score>
Conciseness: <score>
Context Understanding: <score>
"""

ANSWER_ONLY_SYSTEM_PROMPT = """You are a helpful assistant.

Answer the question using ONLY the provided retrieved documents. Do not add anything from
your own knowledge. If the retrieved documents do not contain enough information, respond
with exactly: "I cannot answer this question due to missing information."

Provide only the answer — no preamble, no headers, no evaluation.
"""
