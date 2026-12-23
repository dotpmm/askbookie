from io import BytesIO
from pathlib import Path
import shutil
import subprocess
from tempfile import TemporaryDirectory

from langchain_core.documents import Document
from pypdf import PdfReader
from pypdf.errors import PyPdfError

OFFICE_FORMATS = {".doc", ".docx", ".odt", ".ppt", ".pptx", ".odp", ".xls", ".xlsx", ".ods"}


class DocumentError(ValueError):
    pass


def _office_to_pdf(data: bytes, suffix: str) -> bytes:
    executable = shutil.which("libreoffice")
    if executable is None:
        raise DocumentError("Install LibreOffice or export this document to PDF")
    with TemporaryDirectory() as directory:
        folder = Path(directory)
        source = folder / f"document{suffix}"
        output = folder / "document.pdf"
        source.write_bytes(data)
        try:
            subprocess.run(
                [executable, f"-env:UserInstallation={(folder / 'profile').as_uri()}",
                 "--headless", "--convert-to", "pdf", "--outdir", directory, str(source)],
                check=True, capture_output=True, timeout=60,
            )
            return output.read_bytes()
        except (subprocess.SubprocessError, OSError) as exc:
            raise DocumentError("Could not convert this Office document to PDF") from exc


def read_pages(filename: str, data: bytes) -> list[Document]:
    suffix = Path(filename).suffix.lower()
    if suffix in {".txt", ".md"}:
        try:
            texts = data.decode("utf-8-sig").split("\f")
        except UnicodeDecodeError as exc:
            raise DocumentError("Plain text documents must use UTF-8") from exc
    elif suffix == ".pdf" or suffix in OFFICE_FORMATS:
        pdf = data if suffix == ".pdf" else _office_to_pdf(data, suffix)
        try:
            reader = PdfReader(BytesIO(pdf))
            if reader.is_encrypted and not reader.decrypt(""):
                raise DocumentError("Password-protected PDFs must be unlocked before upload")
            texts = [page.extract_text() or "" for page in reader.pages]
        except PyPdfError as exc:
            raise DocumentError("Could not read this PDF") from exc
    else:
        raise DocumentError("Upload a PDF, Office document, or UTF-8 TXT or Markdown file")

    pages = [
        Document(page_content=text.strip(), metadata={"filename": filename, "page": number})
        for number, text in enumerate(texts, start=1)
        if text.strip()
    ]
    if not pages:
        raise DocumentError("No extractable text found. Run OCR first for scanned documents.")
    return pages
