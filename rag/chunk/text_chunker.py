
def split_text(text, chunk_size=1000, overlap=150):

    if not text:
        return []

    if overlap >= chunk_size:
        raise ValueError("Overlap must be smaller than chunk size")

    chunks = []

    start = 0
    text_length = len(text)

    while start < text_length:

        end = min(start + chunk_size, text_length)

        chunk = text[start:end].strip()

        if chunk:
            chunks.append(chunk)

        if end == text_length:
            break

        start = end - overlap

    return chunks


def chunk_documents(documents, chunk_size=1000, overlap=150):

    chunked_documents = []

    for document in documents:

        text = document["page_content"]
        metadata = document["metadata"]

        chunks = split_text(
            text,
            chunk_size,
            overlap
        )

        for index, chunk in enumerate(chunks):

            chunked_documents.append({
                "page_content": chunk,
                "metadata": {
                    **metadata,
                    "chunk_id": index,
                    "total_chunks": len(chunks)
                }
            })

    return chunked_documents
