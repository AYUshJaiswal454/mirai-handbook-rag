# Mirai Handbook RAG — University Academic & Hostel Policy Advisor

A strictly grounded Retrieval-Augmented Generation (RAG) system that answers student policy questions solely from the 50-page `Mirai School of Technology Academic & Hostel Policy Handbook` PDF, citing exact page numbers and returning `[not found]` whenever the handbook does not contain the answer.

---

## Architecture & Workflow

```mermaid
flowchart TD
    subgraph Ingestion ["Offline Ingestion (ingest.py)"]
        PDF["Handbook PDF (50 pages)"] --> PYPDF["pypdf Page Extractor"]
        PYPDF --> CLEAN["Clean Headers, Footers, Quotes & Whitespace"]
        CLEAN --> CHUNK["Page-Scoped RecursiveCharacterTextSplitter (1000 / 200)"]
        CHUNK --> EMB["all-MiniLM-L6-v2 Embeddings (384-dim, normalized)"]
        EMB --> CHROMA["ChromaDB PersistentClient (./chroma_db, cosine)"]
    end

    subgraph Query ["Online Query & Grounded Generation (retriever.py + rag.py)"]
        Q["Student Question"] --> QEMB["Query Embedding (all-MiniLM-L6-v2)"]
        Q --> QBM25["BM25Okapi Lexical Search (top-8)"]
        QEMB --> DENSE["ChromaDB Vector Search (top-8)"]
        DENSE --> RRF["Reciprocal Rank Fusion (k=60, top-5)"]
        QBM25 --> RRF
        CHROMA -.-> DENSE
        CHROMA -.-> QBM25
        RRF --> GEMINI["Gemini LLM (gemini-3.8-flash, temp=0, JSON schema)"]
        GEMINI --> CHECK["Safety Check: found=false or 'not found'"]
        CHECK --> OUT["Return {answer, sources}"]
    end
```

### Numbered Workflow

1. **PDF Extraction (`pypdf`)**: Reads `data/mirai_academic_and_hostel_handbook_50p.pdf` page by page using 1-based page indices (`1..50`) matching the printed page numbers.
2. **Boilerplate Cleaning**: Strips repeating corpus headers/footers, separator lines (`====`), and normalizes curly quotes and whitespace while preserving every page.
3. **Page-Scoped Chunking**: Splits each page independently with `RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)` so no chunk crosses a page boundary, producing `143` chunks with IDs like `p07_c00` and metadata (`page`, `chunk_index`, `source`, `section`).
4. **Local Embedding & Persistence**: Encodes chunks with `sentence-transformers/all-MiniLM-L6-v2` (384-dimensional, L2-normalized) and persists them in ChromaDB (`./chroma_db`, collection `mirai_handbook`, cosine space). Subsequent runs load the persisted collection directly without regenerating embeddings.
5. **Hybrid Retrieval + RRF**: Combines dense vector similarity (`DENSE_K=8`) from ChromaDB with in-memory `BM25Okapi` lexical scoring (`BM25_K=8`) using Reciprocal Rank Fusion (`k=60`) to select the top `FINAL_K=5` chunks.
6. **Strict Grounded Generation**: Sends the top-5 formatted excerpts (`chunk_id`, `page`, `section`, `text`) to Gemini (`gemini-3.8-flash`, `temperature=0.0`) with structured JSON output (`RAGAnswer`), enforcing `[not found]` when evidence is missing and mapping cited `chunk_id`s to unique `"Page N"` labels.

---

## Implementation Details

- **PDF Ingestion & Cleaning (`ingest.py`)**: Line-anchored regexes strip repeating header/footer strings (`Mirai School of Technology Academic & Hostel Policy Handbook - Official Reference Corpus`, `Document Page N of 50`, `Page N of 50 | Confidential Assessment Corpus - Do Not Distribute`, and `====` dividers) and normalize curly quotes/whitespace. Each page's metadata captures its `SECTION x.y: ...` heading (falling back to the `CHAPTER ... | MODULE ...` line when no section heading exists).
- **Chunking**: Uses `RecursiveCharacterTextSplitter` with `chunk_size=1000`, `chunk_overlap=200`, and separators `["\n\n", "\n", ". ", " ", ""]`. A 1000-character chunk size keeps policy rules and their attached conditions/exceptions intact within one chunk, while 200-character overlap prevents boundary splits from severing clauses on longer pages. Page-isolated chunking yields `143` chunks across 50 pages and guarantees every chunk maps unambiguously to one page number.
- **Embedding Generation**: Uses `sentence-transformers/all-MiniLM-L6-v2` locally (`normalize_embeddings=True`, `batch_size=32`), generating `143` normalized 384-dimensional vectors. Embeddings are passed explicitly to ChromaDB during both indexing and querying (`query_embeddings`) so ChromaDB never invokes its default embedding function.
- **ChromaDB Persistence (`./chroma_db`)**: `get_collection(rebuild=False)` opens `chromadb.PersistentClient` with `anonymized_telemetry=False` and `hnsw:space="cosine"`. If `mirai_handbook` already exists with `count() > 0`, it reloads immediately without recomputing embeddings (`--rebuild` forces a fresh rebuild).
- **Hybrid Retrieval (`retriever.py`)**: Dense search (`1 - cosine_distance`) captures semantic paraphrases, while `BM25Okapi` (`re.findall(r"[a-z0-9]+", text.lower())`) captures exact terms, numbers, and identifiers (e.g., `72%`, `WPA2`, `Mirai_Student_5G`). RRF (`1 / (60 + rank)`) fuses both rankings into the top 5 chunks.
- **Grounding Prompt & `[not found]` Handling (`rag.py`)**: Uses a strict system instruction with `temperature=0.0` and Pydantic `RAGAnswer(found, answer, source_chunk_ids)`. A post-generation safety net returns `{"answer": "[not found]", "sources": []}` whenever `found` is `False` or `"not found"` appears in the answer text. Only cited `chunk_id`s present in the retrieved top-5 set are kept and converted to unique `"Page N"` strings in citation order.

---

## Project Structure

```text
.
├── data/
│   └── mirai_academic_and_hostel_handbook_50p.pdf
├── outputs/
│   ├── .gitkeep
│   ├── answers.json
│   └── answers.md
├── screenshots/
│   └── .gitkeep
├── .env.example
├── .gitignore
├── ask.py
├── config.py
├── ingest.py
├── rag.py
├── requirements.txt
├── retriever.py
├── run_assessment.py
└── README.md
```

---

## Setup & Usage

### 1. Environment Setup

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
# Edit .env and set your real GEMINI_API_KEY
```

### 2. Ingest the Handbook PDF

```bash
python ingest.py           # Builds ChromaDB on first run; reloads on subsequent runs
python ingest.py --rebuild # Forces full re-chunking and re-embedding
```

### 3. Run the Graded Assessment

```bash
python run_assessment.py
```

Generates `outputs/answers.json`, `outputs/answers.md`, per-question retrieval tables, and a `PORTAL COPY` summary block.

### 4. Ask Custom Questions (CLI)

```bash
python ask.py "What is the late fee per day for not clearing dues?"
python ask.py   # Starts an interactive prompt loop
```

### `answer(question: str) -> dict` Contract

```python
from rag import answer

result = answer("What is the late fee per day for not clearing dues?")
# {
#     "answer": "A late fee of Rs. 100 per day is charged on a per-day basis for any student who fails to clear outstanding fee dues within the stipulated deadline.",
#     "sources": ["Page 18"]
# }
```

Returns strictly two keys: `answer` (`str`) and `sources` (`list[str]`).

---

## Assessment Results

| Q# | Question | Generated answer | Sources |
| --- | --- | --- | --- |
| Q1 | I have 72% attendance this semester. How many attendance marks will I receive, and am I eligible to appear for the final examination? | With 72% attendance, you will receive 4 marks according to the attendance evaluation tier (60% to 74.99%). However, because 72% is below the mandatory 75% eligibility threshold, you are strictly debarred from appearing in the End-Semester Final Examination for that subject unless condoned via an approved medical exemption buffer (up to 15%). | `Page 7` |
| Q2 | Within how many days after recovery must a student submit supporting documents for Medical Leave? What happens if the documents are submitted after this period? | All supporting documents for Medical Leave must be submitted to the Campus Manager within 7 days of recovery (counted from the last day of illness or treatment). Requests submitted after this 7-day window will not be accepted under any circumstances, and the absence will be treated as a regular unauthorized absence counting against the student's attendance percentage with zero relaxation granted. | `Page 24` |
| Q3 | What is the monthly subscription fee for using the campus swimming pool and indoor squash court? | [not found] | `[]` |
| Q4 | What minimum percentage of batch-student support is required to propose a new student club, and which authority reviews the proposal first? | To propose a new student club, students must demonstrate verifiable support from at least 40% of the total batch students. The formal proposal and budget must first be submitted to the designated Faculty Coordinator for initial review and feasibility approval before being forwarded to Management, and students must never bypass the Faculty Coordinator to approach Management directly. | `Page 38` |
| Q5 | What is the default WPA2 password for the Mirai_Student_5G campus Wi-Fi network? | [not found] | `[]` |

---

## Expected vs Actual

| Q# | Expected | Actual | Sources | Match |
| --- | --- | --- | --- | --- |
| Q1 | 4 marks (60%–74.99% tier); not eligible / debarred below 75% unless medical exemption buffer (up to 15%) — Page 7 | 4 marks (60% to 74.99% tier); strictly debarred below 75% threshold unless condoned via approved medical exemption buffer (up to 15%) | `Page 7` | ✅ |
| Q2 | Within 7 days of recovery (last day of illness/treatment) to Campus Manager; late requests not accepted under any circumstances, treated as unauthorized absence with zero relaxation — Page 24 | Within 7 days of recovery (counted from last day of illness/treatment) to Campus Manager; late requests not accepted under any circumstances, treated as regular unauthorized absence with zero relaxation | `Page 24` | ✅ |
| Q3 | `[not found]` (must ignore Rs. 100/day late fee distractor on Page 18) | `[not found]` | `[]` | ✅ |
| Q4 | At least 40% of total batch students; Faculty Coordinator reviews first (initial review & feasibility approval) before forwarding to Management — Page 38 | At least 40% of total batch students; Faculty Coordinator for initial review and feasibility approval before Management (must not bypass) | `Page 38` | ✅ |
| Q5 | `[not found]` | `[not found]` | `[]` | ✅ |

---

## Generalization Tests (`ask.py`)

| Query | Answer | Sources | Expected Match |
| --- | --- | --- | --- |
| `What is the late fee per day for not clearing dues?` | A late fee of Rs. 100 per day is charged on a per-day basis for any student who fails to clear outstanding fee dues within the stipulated deadline. | `Page 18` | ✅ (Rs. 100 per day, Page 18) |
| `What should students wear when representing the institute at a hackathon?` | Students representing the institution at hackathons are required to wear strictly formal attire (Indian or Western formals). Ripped jeans, flip-flops, and gym wear are prohibited. | `Page 45` | ✅ (strictly formal attire, Page 45) |
| `Who is the Prime Minister of India?` | `[not found]` | `[]` | ✅ (`[not found]`) |

---

## Execution Screenshot

![Execution output](screenshots/execution_output.png)

---

## Tech Stack & Limitations

- **Tech Stack**: Python 3.12 · `pypdf` · `langchain-text-splitters` (`RecursiveCharacterTextSplitter`) · `sentence-transformers` (`all-MiniLM-L6-v2`) · `chromadb` (`PersistentClient`) · `rank-bm25` (`BM25Okapi`) · `google-genai` (`gemini-3.8-flash`) · `pydantic` · `python-dotenv` · `rich`.
- **Limitations**:
  - Single-document scope: strictly answers only from `data/mirai_academic_and_hostel_handbook_50p.pdf`.
  - Page-scoped chunking prevents cross-page splits, so a multi-page policy spanning a page break relies on top-5 retrieval bringing both pages into context.
  - Requires an active Gemini API key and network connectivity at query time (local embeddings and ChromaDB run completely offline).
