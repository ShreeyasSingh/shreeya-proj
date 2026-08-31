# Team Members and Work Distribution

**Project**: Enhancing Short Answer Evaluation using Contextual Embeddings (BERT-based Approach)
**Course**: BAD685 — Project Phase II
**Guide**: Ms A Swetha Cordelia
**Team**: Sireesha G, Mounika M N, Rakshitha, Shreeya

---

## What our project does (one line for everyone)

We built a web app where a teacher enters a question and a model answer, and
the app automatically gives marks to student answers — by understanding the
**meaning** of the answer, not by matching keywords.

---

## Technology Stack

| Area | What we used |
|---|---|
| Programming language | **Python 3** |
| AI / NLP models | **BERT** — Sentence-BERT (`all-mpnet-base-v2`) and a BERT cross-encoder (`nli-deberta-v3-base`) |
| Deep learning library | **PyTorch** |
| Model library | **Hugging Face Transformers**, **Sentence-Transformers** |
| Web app / UI | **Streamlit** |
| Data handling | **pandas**, **NumPy** |
| Machine learning (baseline) | **scikit-learn** (TF-IDF) |
| Testing | **pytest** (63 automated tests) |
| Version control | **Git** |

---

## 1. Sireesha G — Research, Dataset and Evaluation

**Role: Proving that BERT is better than the old keyword method.**

1. I studied the existing methods for automatic answer checking. The old method
   is **TF-IDF**, which only counts matching keywords. It cannot understand a
   student who writes the correct answer in their own words.

2. I worked on the **Mohler dataset**, which is a standard research dataset of
   real student answers with marks given by human teachers. I wrote the code
   that reads this dataset and prepares it for our system.

3. I implemented the **evaluation metrics** used in research papers — Pearson
   correlation, Spearman correlation, RMSE, MAE and Quadratic Weighted Kappa.
   These tell us how close our computer marks are to the human teacher marks.

4. I built the **comparison script** that runs three methods side by side:
   old TF-IDF, plain BERT similarity, and our final grading method. This is the
   evidence section of our report.

5. I also added **bootstrap confidence intervals**, which is a statistical test
   that checks whether one method is really better than another, or whether the
   difference is just luck.

6. From this research I found the key problem: word matching gives marks for
   using the right words, not for giving the right answer. That problem became
   the main focus of our project.

---

## 2. Mounika M N — BERT Semantic Engine

**Role: Making the computer understand the meaning of sentences.**

1. I worked on the core AI part — converting sentences into **embeddings**. An
   embedding is a list of numbers that represents the meaning of a sentence.
   Sentences with similar meaning get similar numbers.

2. I used **Sentence-BERT** (model `all-mpnet-base-v2`), which is a pre-trained
   BERT model from Hugging Face. BERT is a transformer model developed by
   Google and it reads a sentence in both directions, so it understands the
   context of every word.

3. I implemented **cosine similarity** to compare the student answer with the
   model answer. This gives a score between 0 and 1 showing how close the two
   answers are.

4. I added a **caching system**. Running BERT is slow, so we save the
   embeddings to disk. If the same answer comes again, we reuse the saved
   result instead of running the model again. This makes re-grading almost
   instant.

5. I wrote the **text preprocessing** module — cleaning the text, handling
   punctuation, spacing and empty answers, so that the model always receives
   proper input.

6. I also handled the **model loading**. Our app downloads the BERT models only
   once on the first run and then works from the local cache.

---

## 3. Shreeya — Meaning-Based Grading Engine

**Role: The main problem we solved — marking based on meaning, not words.**

1. During testing we found a serious problem. A **wrong** answer was getting
   **5 out of 5**. For the question "What is recursion?", the answer
   *"Recursion is when a function **never** calls itself"* got full marks, even
   though it is the exact opposite of the correct answer.

2. I found the reason. Similarity score only tells us if two sentences are on
   the **same topic**. The wrong answer copied the same words, so it scored
   **0.89**. A correct answer written in the student's own words scored only
   **0.66**. So wrong answers were actually scoring *higher* than correct ones.

3. To fix this I added a second BERT model — a **cross-encoder** trained on
   **NLI (Natural Language Inference)**. Instead of comparing two sentences
   separately, this model reads both together and answers a much better
   question: *"Does this student answer actually state this point, or does it
   contradict it?"*

4. I split the model answer into separate **concepts** (each key point), and the
   system checks every point one by one. So if a student covers 3 points out of
   7, they get marks for 3 points — proper partial marks instead of all or
   nothing.

5. I added protection rules so students cannot cheat the system:
   - **Contradiction check** — if the answer says the opposite, marks become 0.
   - **Keyword-soup check** — if a student just copies keywords like
     *"recursion function itself smaller problem"* without forming a sentence,
     marks become 0.
   - **Minimum coverage rule** — if the student has not stated any point from
     the model answer, marks become 0, even if the topic is correct.

6. **Result:** earlier 17 out of 20 wrong answers were getting full marks. Now
   **all wrong answers get 0**, and correct answers still get full marks. Our
   overall accuracy improved from **11 out of 32** to **35 out of 40**.

---

## 4. Rakshitha — Web Application, Testing and Quality

**Role: Building the app the teacher actually uses, and making sure it works.**

1. I developed the **teacher web application** using **Streamlit**, a Python
   framework for building data apps. It has three tabs — Setup, Grade and
   Results — so a teacher can use it without any technical knowledge.

2. In the **Setup** tab the teacher adds any number of questions, the model
   answer, and the maximum marks. In the **Grade** tab the teacher enters a
   student's answer and gets the marks instantly.

3. I designed the **feedback display**. The app does not just show a number. It
   shows each point of the model answer and whether the student stated it,
   missed it, or contradicted it. This helps the student know exactly what to
   improve.

4. In the **Results** tab I built the class report — class average, highest and
   lowest marks, per-question difficulty chart, and a **Download CSV** option so
   the teacher can keep the records. Teachers can also **manually override** any
   mark if they disagree with the system.

5. I created the **testing system** using **pytest** — we have **63 automated
   tests**. I also built a **benchmark** of 40 sample answers (correct, partly
   correct, vague, wrong, contradictory and copied) so that we can measure the
   grading quality with actual numbers, not guesswork.

6. Through this testing I found and fixed several **bugs** — for example, marks
   getting lost when a student was graded again, and correct answers being
   wrongly marked as contradictions. I also added a **safety fallback**: if the
   second BERT model cannot be downloaded, the app still runs and warns the
   teacher instead of crashing.

---

## Key numbers everyone should remember

| Point | Value |
|---|---|
| Models used | 2 BERT models (bi-encoder + cross-encoder) |
| Grading accuracy (our benchmark) | improved from **11/32** to **35/40** |
| Wrong answers correctly given 0 | improved from **3/20** to **22/22** |
| Automated tests | **63 passing** |
| Marks for a wrong (opposite) answer | was 5/5, now **0/5** |

---

## Common questions the teacher may ask

**Q: Why did you use two BERT models?**
The first model checks if the answer is on the right topic. The second model
checks if the answer is actually correct. One alone is not enough.

**Q: What is BERT?**
BERT is a transformer-based language model. It reads a sentence in both
directions and understands each word based on its context, so it understands
meaning instead of just matching words.

**Q: How is this better than keyword matching?**
Keyword matching gives marks for using the right words. Our system gives marks
only when the student actually states the correct point — and gives 0 if the
student states the opposite.

**Q: Can a student copy the model answer and get marks?**
If they write it properly, yes — that is a correct answer. But if they only
paste the keywords without forming proper sentences, our keyword-soup check
gives 0.

**Q: Can the teacher change the marks?**
Yes. Every mark is editable in the Results tab, and answers that fall in the
middle range are flagged for the teacher to review.
