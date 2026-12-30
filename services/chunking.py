import re
HEADING = re.compile(r"^(?:(?:\d+(?:\.\d+)*|[IVX]+)\.?\s+)?(abstract|introduction|related work|background|"
    r"method(?:s|ology)?|materials and methods|proposed .{0,30}|datasets?|experiments?(?: and results)?|"
    r"results?(?: and discussion)?|evaluation|discussion|limitations?|conclusions?(?: and future work)?|"
    r"future work|references)\s*:?$", re.I)

def chunk_pages(pages, doc_id, doc_name, size=900, overlap=150):
    """Chunks never cross a page, so every citation has one exact page number."""
    if not 0 <= overlap < size:
        raise ValueError("Need 0 <= CHUNK_OVERLAP < CHUNK_SIZE")
    chunks, section = [], ""
    def add(text, page, sec):
        chunks.append(dict(doc_id=doc_id, doc_name=doc_name, page=page, section=sec,
                           chunk_id=f"{doc_id[:12]}-{len(chunks)}", text=text))
    for page, text in pages:
        buf = ""
        for line in text.split("\n"):
            if HEADING.match(line):
                if buf: add(buf, page, section)
                buf, section = "", line
            for word in line.split():
                if buf and len(buf) + len(word) + 1 > size:
                    add(buf, page, section)
                    tail = buf[-overlap:] if overlap else ""
                    buf = tail[tail.find(" ") + 1:]
                buf = f"{buf} {word}".strip()
        if buf: add(buf, page, section)
    return chunks
