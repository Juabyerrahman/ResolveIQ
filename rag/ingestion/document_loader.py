
from pathlib import Path
import pandas as pd
from pypdf import PdfReader


def load_csv(file_path):
    df = pd.read_csv(file_path, encoding="utf-8-sig")
    return df.to_dict(orient="records")


def load_excel(file_path):
    sheets = pd.read_excel(
        file_path,
        sheet_name=None
    )

    records = []

    for sheet_name, df in sheets.items():
        for record in df.to_dict(orient="records"):
            record["_sheet"] = sheet_name
            records.append(record)

    return records


def load_pdf(file_path):
    reader = PdfReader(file_path)

    documents = []

    for page_number, page in enumerate(reader.pages):
        text = page.extract_text() or ""

        documents.append({
            "page": page_number + 1,
            "content": text
        })

    return documents


def load_txt(file_path):
    text = file_path.read_text(encoding="utf-8")

    return [{
        "content": text
    }]


def load_document(file_path):

    file_path = Path(file_path)

    extension = file_path.suffix.lower()

    if extension == ".csv":
        return load_csv(file_path)

    elif extension in [".xlsx", ".xls"]:
        return load_excel(file_path)

    elif extension == ".pdf":
        return load_pdf(file_path)

    elif extension == ".txt":
        return load_txt(file_path)

    else:
        raise ValueError(
            f"Unsupported file format: {extension}"
        )
