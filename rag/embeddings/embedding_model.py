
import torch
from sentence_transformers import SentenceTransformer


MODEL_NAME = "intfloat/multilingual-e5-base"


def load_embedding_model():
    

    device = "cuda" if torch.cuda.is_available() else "cpu"

    print("Loading embedding model...")
    print("Selected device:", device)

    model = SentenceTransformer(
        MODEL_NAME,
        device=device
    )

    print("Embedding model loaded successfully!")

    return model


def generate_embeddings(documents, model, batch_size=16):
    """
    Generate normalized embeddings for document chunks.
    """

    texts = [
        "passage: " + document["page_content"]
        for document in documents
    ]

    embeddings = model.encode(
        texts,
        batch_size=batch_size,
        show_progress_bar=True,
        convert_to_numpy=True,
        normalize_embeddings=True
    )

    return embeddings
