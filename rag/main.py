
from pathlib import Path
import pandas as pd
from ingestion.document_loader import load_document
import data_preproccesing.clean_data as clean_data
import transformation.document_transform as document_transform
import chunk.text_chunker as text_chunker
import json
from collections import Counter
import json
import numpy as np

from embeddings.embedding_model import (
    load_embedding_model,
    generate_embeddings
)


BASE_DIR = Path(__file__).resolve().parent

INCOMING_DIR = BASE_DIR / "dataset" /"incoming"
RAW_DIR = BASE_DIR / "dataset" / "raw"
PROCESSED_DIR = BASE_DIR / "dataset" / "processed"


INCOMING_DIR.mkdir(parents=True, exist_ok=True)
RAW_DIR.mkdir(parents=True, exist_ok=True)
PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

SUPPORTED_FILES = {
    ".csv", ".xlsx", ".xls", ".pdf", ".txt"
}


def ingest_files():

    files_found = 0

    for file_path in INCOMING_DIR.iterdir():

        # Process CSV files only
        if not file_path.is_file():
            continue

        if file_path.suffix.lower() != ".csv":
            print(f"Skipping unsupported file: {file_path.name}")
            continue

        files_found += 1

        print(f"\nLoading: {file_path.name}")

        try:
            # Step 1: Load dataset
            records = load_document(file_path)

            df = pd.DataFrame(records)

            print("Records loaded:", len(df))
            print("Original shape:", df.shape)

            # Step 2: Preserve original dataset in raw
            raw_path = RAW_DIR / file_path.name

            df.to_csv(
                raw_path,
                index=False,
                encoding="utf-8-sig"
            )

            print("Original dataset saved:", raw_path)

            # Step 3: Preprocess dataset
            df = clean_data.preprocess_data(df)

            # Step 4: Convert the processed dataset into documents
            documents = document_transform.create_documents(df)



            print("Documents created:", len(documents))

            

            # Step 5: Chunk the documents
            chunked_documents = text_chunker.chunk_documents(
                documents,
                chunk_size=1000,
                overlap=150
            )
            

            chunk_output_path = PROCESSED_DIR / "chunked_documents.json"

            with open(chunk_output_path, "w", encoding="utf-8") as file:
                json.dump(
                    chunked_documents,
                    file,
                    ensure_ascii=False,
                    indent=2
                )

            print("Chunks saved:", chunk_output_path)

          

            chunk_counts = Counter(
                chunk["metadata"]["id"]
                for chunk in chunked_documents
            )

            print("Original documents:", len(documents))
            print("Total chunks:", len(chunked_documents))
            print("Documents split:", sum(1 for count in chunk_counts.values() if count > 1))
            print("Documents kept intact:", sum(1 for count in chunk_counts.values() if count == 1))
            print(
                "Maximum chunk length:",
                max(len(chunk["page_content"]) for chunk in chunked_documents)
            )



            # Step 6: Generate embeddings for the chunked documents
            # Load saved chunks
            with open(chunk_output_path, "r", encoding="utf-8") as file:
                chunks = json.load(file)

            # Load embedding model
            model = load_embedding_model()

            # Generate embeddings
            embeddings = generate_embeddings(chunks, model)

            # Save embeddings and their corresponding IDs
            embedding_output_path = PROCESSED_DIR / "chunk_embeddings.npz"

            np.savez_compressed(
                embedding_output_path,
                embeddings=embeddings,
                document_ids=np.array([
                    chunk["metadata"]["id"] for chunk in chunks
                ]),
                chunk_ids=np.array([
                    chunk["metadata"]["chunk_id"] for chunk in chunks
                ])
            )

            print("\nEmbedding generation completed!")
            print("Embedding shape:", embeddings.shape)
            print("Embeddings saved:", embedding_output_path)


            # Test semantic similarity
            query = "query: How can I register for a course?"

            query_embedding = model.encode(
                [query],
                normalize_embeddings=True,
                convert_to_numpy=True
            )

            # Calculate cosine similarity
            similarities = embeddings @ query_embedding[0]

            # Get top 5 results
            top_indices = np.argsort(similarities)[::-1][:5]

            print("\nTop 5 semantically similar chunks:")

            for index in top_indices:
                print("\nSimilarity:", round(float(similarities[index]), 4))
                print("Document ID:", chunks[index]["metadata"]["id"])
                print("Text:", chunks[index]["page_content"][:300])


            

            # Step 7: Save processed dataset
            output_path = PROCESSED_DIR / f"processed_{file_path.name}"

            df.to_csv(
                output_path,
                index=False,
                encoding="utf-8-sig"
            )

          

        except Exception as error:
            print(f"Error processing {file_path.name}: {error}")

    if files_found == 0:
        print("No CSV files found in incoming folder.")

if __name__ == "__main__":
    ingest_files()