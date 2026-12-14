from pathlib import Path
import tempfile
import re
from langchain_community.document_loaders import PyPDFLoader, TextLoader, Docx2txtLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings

ROOT = Path(__file__).resolve().parents[1]
INDEX_DIR = ROOT / 'data' / 'vectorstore'
DOCUMENTS_DIR = ROOT / 'data' / 'documents'
SUPPORTED_EXTENSIONS = {'.pdf', '.docx', '.txt'}
EMBED_MODEL = 'sentence-transformers/all-MiniLM-L6-v2'

def get_embeddings():
    return HuggingFaceEmbeddings(model_name=EMBED_MODEL, model_kwargs={'device':'cpu'})

def list_stored_documents():
    document_dirs = (DOCUMENTS_DIR, INDEX_DIR / 'documents')
    return sorted({
        path.name
        for directory in document_dirs
        if directory.is_dir()
        for path in directory.iterdir()
        if path.is_file() and path.suffix.lower() in SUPPORTED_EXTENSIONS
    }, key=str.casefold)

def load_path(path):
    suffix = Path(path).suffix.lower()
    if suffix == '.pdf': return PyPDFLoader(path).load()
    if suffix == '.docx': return Docx2txtLoader(path).load()
    if suffix == '.txt': return TextLoader(path, encoding='utf-8').load()
    return []

def find_section(text):
    """Extract an explicit section heading when the document text provides one."""
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        markdown = re.match(r'^#{1,6}\s+(.{1,150})$', line)
        if markdown:
            return markdown.group(1).strip()
        numbered = re.match(r'^(\d+(?:\.\d+)*\.?\s+[A-Z][^.!?]{2,149})$', line)
        if numbered:
            return numbered.group(1).strip()
        if 3 <= len(line) <= 120 and line.upper() == line and re.search(r'[A-Z]', line):
            return line.title()
    return None

def add_citation_metadata(doc):
    source_name = Path(str(doc.metadata.get('source', 'Unknown document'))).name
    doc.metadata['source'] = source_name
    doc.metadata['document'] = source_name

    section = None
    for key in ('section', 'heading', 'section_title', 'chapter', 'chapter_title'):
        value = doc.metadata.get(key)
        if isinstance(value, str) and value.strip():
            section = value.strip()
            break
    if not section:
        section = find_section(doc.page_content)
    if section:
        doc.metadata['section'] = section

    page = doc.metadata.get('page')
    if isinstance(page, int):
        doc.metadata['page'] = page
        doc.metadata['page_number'] = page + 1

    return doc

def ingest_files(uploaded_files):
    docs=[]
    saved_uploads = []
    with tempfile.TemporaryDirectory() as td:
        for f in uploaded_files:
            filename = Path(f.name).name
            content = f.getvalue()
            path=Path(td)/filename
            path.write_bytes(content)
            saved_uploads.append((filename, content))
            docs.extend(load_path(str(path)))
    if not docs: return 0
    splitter=RecursiveCharacterTextSplitter(chunk_size=900, chunk_overlap=150, add_start_index=True)
    chunks=splitter.split_documents(docs)
    for d in chunks:
        add_citation_metadata(d)
    INDEX_DIR.parent.mkdir(parents=True,exist_ok=True)
    if (INDEX_DIR / 'index.faiss').exists() or (INDEX_DIR / 'index.pkl').exists():
        db=FAISS.load_local(str(INDEX_DIR), get_embeddings(), allow_dangerous_deserialization=True)
        db.add_documents(chunks)
    else:
        db=FAISS.from_documents(chunks,get_embeddings())
    db.save_local(str(INDEX_DIR))
    DOCUMENTS_DIR.mkdir(parents=True, exist_ok=True)
    for filename, content in saved_uploads:
        (DOCUMENTS_DIR / filename).write_bytes(content)
    return len(chunks)

def load_index():
    if not INDEX_DIR.exists(): return None
    return FAISS.load_local(str(INDEX_DIR), get_embeddings(), allow_dangerous_deserialization=True)
