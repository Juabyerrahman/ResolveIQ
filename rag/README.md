# ResolveIQ — Ingestion & Embeddings Pipeline

Data preprocessing, document transformation, text chunking, and embedding generation pipeline using `intfloat/multilingual-e5-base`.

## Setup

1. Create and activate a virtual environment:

   **Linux / macOS / WSL:**
   ```bash
   python3 -m venv .venv
   source .venv/bin/activate
   ```

   **Windows (PowerShell):**
   ```powershell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   ```

2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

## Run

Place input `.csv` files in `dataset/incoming/` (already includes `support_dataset_annotated.csv`) and run:

```bash
python main.py
```

### What `main.py` does
1. Loads `.csv` files from `dataset/incoming/`.
2. Saves a raw copy to `dataset/raw/`.
3. Cleans and validates required columns (`id`, `thread_id`, `question`, `answer`, `Annotated_Summary`).
4. Transforms rows into structured documents and chunks them (`chunk_size=1000`, `overlap=150`).
5. Saves chunks to `dataset/processed/chunked_documents.json`.
6. Downloads `intfloat/multilingual-e5-base` (first run) and generates normalized embeddings in `dataset/processed/chunk_embeddings.npz`.
7. Runs a sample semantic similarity query (`"query: How can I register for a course?"`) and prints the top 5 matches.
8. Saves the cleaned dataset to `dataset/processed/processed_<filename>.csv`.
