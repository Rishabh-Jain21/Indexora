import pymupdf

from app.core.exceptions import ValidationError


def extract_text_from_pdf(file_path: str) -> list[dict]:
    pages = []

    try:
        with pymupdf.open(file_path) as pdf:
            for page_index in range(pdf.page_count):
                page = pdf.load_page(page_index)
                page_number = page_index + 1

                text = str(page.get_text("text")).strip()

                if text:
                    pages.append(
                        {
                            "page_number": page_number,
                            "text": text,
                        }
                    )

    except (pymupdf.FileDataError, pymupdf.EmptyFileError) as exc:
        raise ValidationError(f"Unable to read PDF: {exc}") from exc

    if not pages:
        raise ValidationError(
            "No extractable text found in PDF. Scanned PDFs are not supported yet."
        )

    return pages
