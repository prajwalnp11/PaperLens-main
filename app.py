import os
import streamlit as st

st.set_page_config(page_title="PaperLens", page_icon="🔎", layout="wide")
try:
    for key, value in st.secrets.items(): os.environ.setdefault(key, str(value))
except Exception:
    pass  # no secrets file locally; .env is used

from config import settings
from services import rag
from services.chunking import chunk_pages
from services.llm_service import LLM
from services.pdf_processor import extract
from services.vector_store import Embedder, VectorStore

cfg = settings()

def get_llm():
    if not cfg["groq_key"]:
        st.error("GROQ_API_KEY is not configured. Add it to .env or Streamlit secrets.")
        return None
    return LLM(cfg["groq_key"], cfg["groq_model"])

@st.cache_resource(show_spinner="Loading embedding model and connecting to Qdrant...")
def get_store():
    return VectorStore(Embedder(cfg["embed_model"]), cfg["collection"], cfg["qdrant_url"], cfg["qdrant_key"])

docs = st.session_state.setdefault("docs", {})  # only this session's papers are visible
chat = st.session_state.setdefault("chat", [])

def evidence(chunks):
    for c in chunks:
        score = f" · score {c['score']:.2f}" if "score" in c else ""
        with st.expander(f"[{c['label']}] {c['doc_name']}, page {c['page']}{score}"):
            if c["section"]: st.caption(c["section"])
            st.text(c["text"])

def debug_panel(debug):
    if not debug:
        return
    with st.expander("Retrieval and citation debug", expanded=True):
        st.subheader("Question")
        st.write("Original:", debug["original_question"])
        st.write("Rewritten:", debug["rewritten_query"])

        st.subheader("Initial retrieval")
        st.json({
            "weak_initial_criteria": debug.get("weak_initial_criteria", {}),
            "results": debug.get("initial_retrieval", []),
        })

        st.subheader("Fallback retrieval")
        st.write("Used:", debug.get("fallback_used", False))
        st.json(debug.get("fallback_retrieval", []))

        st.subheader("Final context passed to Groq")
        st.write("System:")
        st.code(debug.get("groq_system", ""), language="text")
        st.write("User:")
        st.code(debug.get("groq_context", ""), language="text")

        st.subheader("Raw Groq response")
        st.code(debug.get("raw_llm_response", ""), language="text")
        st.write("Normalized citation response:")
        st.code(debug.get("normalized_citation_response", ""), language="text")

        st.subheader("Citation validation")
        st.json(debug.get("citation_validation", {"valid": False, "rejection_reason": "No passages retrieved"}))

def pick(label="Papers"):
    return st.multiselect(label, list(docs), default=list(docs), format_func=lambda d: docs[d]["name"])

st.sidebar.title("🔎 PaperLens")
page = st.sidebar.radio("Go to", ["Dashboard", "Upload", "Chat", "Compare", "Summaries", "Research gaps"])
k = st.sidebar.slider("Passages to retrieve (top-k)", 2, 10, min(max(cfg["top_k"], 2), 10))
debug_enabled = st.sidebar.checkbox("Retrieval debug", value=cfg["debug_mode"])
st.title("PaperLens" if page == "Dashboard" else page)

try:
    if page == "Dashboard":
        st.write("Ask, summarise and compare research papers, with page-level citations.")
        a, b, c = st.columns(3)
        a.metric("Papers", len(docs)); b.metric("Pages", sum(d["pages"] for d in docs.values()))
        c.metric("Chunks", sum(d["chunks"] for d in docs.values()))
        if docs: st.dataframe(list(docs.values()), width="stretch")
        else: st.info("Start on the Upload page. A sample paper is in data/sample_paper.pdf.")
    elif page == "Upload":
        files = st.file_uploader("Research papers (PDF)", type="pdf", accept_multiple_files=True)
        if files and st.button("Ingest", type="primary"):
            store, bar = get_store(), st.progress(0.0)
            for i, f in enumerate(files, 1):
                try:
                    with st.spinner(f"Processing {f.name}..."):
                        doc_id, pages = extract(f.getvalue(), f.name, cfg["max_mb"])
                        chunks = chunk_pages(pages, doc_id, f.name, cfg["chunk_size"], cfg["overlap"])
                        new = store.add(chunks)
                        docs[doc_id] = dict(name=f.name, pages=len(pages), chunks=len(chunks))
                    st.success(f"{f.name}: {'ingested' if new else 'already stored, reused'}")
                except ValueError as e:
                    st.error(f"{f.name}: {e}")
                bar.progress(i / len(files))
    elif not docs:
        st.info("Upload at least one paper first.")
    elif page == "Chat":
        ids = pick()
        if st.button("Clear conversation"): chat.clear()
        for m in chat:
            st.chat_message("user").write(m["q"])
            with st.chat_message("assistant"):
                st.markdown(m["a"]); evidence(m["sources"])
                if debug_enabled and m.get("debug"):
                    debug_panel(m["debug"])
        q = st.chat_input("Ask about the selected papers")
        if q and ids:
            st.chat_message("user").write(q)
            with st.spinner("Searching and answering..."):
                debug = {}
                llm = get_llm()
                if llm is None:
                    st.stop()
                a, src = rag.answer(get_store(), llm, q, ids, k,
                                    cfg["min_score"], [m["q"] for m in chat], debug=debug)
                if debug_enabled:
                    debug_panel(debug)
            chat.append(dict(q=q, a=a, sources=src, debug=debug)); st.rerun()
    elif page == "Compare":
        if len(docs) < 2: st.info("Upload a second paper to compare.")
        else:
            name = lambda d: docs[d]["name"]
            a = st.selectbox("Paper A", list(docs), format_func=name)
            b = st.selectbox("Paper B", [d for d in docs if d != a], format_func=name)
            if st.button("Compare", type="primary"):
                with st.spinner("Comparing..."):
                    llm = get_llm()
                    if llm is None:
                        st.stop()
                    st.session_state.cmp = (a, b, [rag.extract_fields(get_store(), llm, d, rag.FIELDS) for d in (a, b)])
            res = st.session_state.get("cmp")
            if res and res[:2] == (a, b):
                (va, sa), (vb, sb) = res[2]
                cell = lambda s: s.replace("|", "\\|").replace("\n", " ")
                rows = "".join(f"| {f} | {cell(va[f])} | {cell(vb[f])} |\n" for f in rag.FIELDS)
                st.markdown("| Aspect | Paper A | Paper B |\n|---|---|---|\n" + rows)
                st.caption(f"'{rag.MISSING}' means no evidence was retrieved, not that the papers differ.")
                st.subheader("Evidence: Paper A"); evidence(sa)
                st.subheader("Evidence: Paper B"); evidence(sb)
    elif page == "Summaries":
        d = st.selectbox("Paper", list(docs), format_func=lambda x: docs[x]["name"])
        cache = st.session_state.setdefault("summaries", {})
        if st.button("Summarise", type="primary"):
            with st.spinner("Summarising..."):
                llm = get_llm()
                if llm is None:
                    st.stop()
                cache[d] = rag.extract_fields(get_store(), llm, d, rag.SUMMARY_FIELDS)
        if d in cache:
            for field, value in cache[d][0].items():
                st.subheader(field); st.markdown(value)
            st.divider(); evidence(cache[d][1])
    else:
        ids = pick()
        q = st.text_input("Question", "What limitations and future directions appear across these papers?")
        if st.button("Explore", type="primary") and ids and q:
            with st.spinner("Analysing..."):
                llm = get_llm()
                if llm is None:
                    st.stop()
                st.session_state.gap = rag.answer(get_store(), llm, q, ids, k, 0.0, gaps=True)
        if "gap" in st.session_state:
            st.markdown(st.session_state.gap[0]); evidence(st.session_state.gap[1])
except Exception as e:
    st.error(f"Something went wrong: {e}")
