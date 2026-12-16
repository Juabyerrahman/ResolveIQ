
import pandas as pd


def safe_text(value):

    if pd.isna(value):
        return ""

    return str(value).strip()


def create_documents(df):

    documents = []

    for _, row in df.iterrows():

        # Extract useful text fields
        context = safe_text(row["context"])
        question = safe_text(row["question"])
        answer = safe_text(row["answer"])
        summary = safe_text(row["Annotated_Summary"])

        # Build searchable document text
        content = f"""
Problem Summary:
{summary}

Context:
{context}

Question:
{question}

Answer:
{answer}
""".strip()

        # Store additional information as metadata
        metadata = {
            "id": int(row["id"]),
            "thread_id": int(row["thread_id"]),
            "Problem_Category": safe_text(row["Problem_Category"]),
            "Intent_Type": safe_text(row["Intent_Type"]),
            "Urgency_Level": safe_text(row["Urgency_Level"]),
            "support_agent": safe_text(row["support_agent"]),
            "low_info_answer": bool(row["low_info_answer"]),
            "Has_Problem": safe_text(row["Has_Problem"])
        }

        document = {
            "page_content": content,
            "metadata": metadata
        }

        documents.append(document)

    return documents
