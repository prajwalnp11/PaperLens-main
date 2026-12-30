import hashlib, re
import fitz

def extract(data: bytes, name: str, max_mb: int = 20):
    """Return (doc_id, [(page_number, text)]). Raises ValueError with a readable message."""
    if not name.lower().endswith(".pdf") or b"%PDF" not in data[:1024]:
        raise ValueError("Not a PDF file.")
    if len(data) > max_mb * 1024 * 1024:
        raise ValueError(f"File is larger than {max_mb} MB.")
    try:
        with fitz.open(stream=data, filetype="pdf") as doc:
            if doc.needs_pass:
                raise ValueError("PDF is password protected.")
            pages = [(i, clean(p.get_text(sort=False))) for i, p in enumerate(doc, 1)]
    except ValueError:
        raise
    except Exception as e:
        raise ValueError(f"Could not read PDF: {e}")
    pages = [(n, t) for n, t in pages if t]
    if not pages:
        raise ValueError("No extractable text. This looks empty or scanned (OCR is not supported).")
    return hashlib.sha256(data).hexdigest(), pages

def clean(t: str) -> str:
    t = re.sub(r"(\w)-\n([a-z])", r"\1\2", t.replace("\x00", ""))
    return "\n".join(" ".join(l.split()) for l in t.splitlines() if l.strip())
