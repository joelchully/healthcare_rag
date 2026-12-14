import os
import streamlit as st
from dotenv import load_dotenv
from src.ingestion import ingest_files, list_stored_documents
from src.graph import build_graph

load_dotenv()
st.set_page_config(page_title='Healthcare Knowledge Assistant', page_icon='🩺', layout='centered')
with st.sidebar:
    theme = st.radio('Theme', ['Dark', 'Light'], horizontal=True)

if theme == 'Dark':
    theme_colors = {
        'mode': 'dark',
        'primary': '#7CB7FF',
        'background': '#111827',
        'secondary': '#1F2937',
        'text': '#F3F4F6',
    }
else:
    theme_colors = {
        'mode': 'light',
        'primary': '#2563EB',
        'background': '#F8FAFC',
        'secondary': '#FFFFFF',
        'text': '#1F2937',
    }

st.markdown(
    f"""
    <style>
    :root {{
        color-scheme: {theme_colors['mode']};
        --primary-color: {theme_colors['primary']};
        --background-color: {theme_colors['background']};
        --secondary-background-color: {theme_colors['secondary']};
        --text-color: {theme_colors['text']};
    }}
    .stApp {{
        background-color: var(--background-color);
        color: var(--text-color);
    }}
    [data-testid="stSidebar"] {{
        background-color: var(--secondary-background-color);
    }}
    section.main > div.block-container {{
        width: 100%;
        max-width: 900px;
        margin: 0 auto;
        padding: clamp(1rem, 3vw, 2rem);
    }}
    [data-testid="stAlert"] {{
        padding: 0.5rem 0.75rem;
    }}
    @media (max-width: 640px) {{
        section.main > div.block-container {{
            padding: 0.75rem 0.85rem 1rem;
        }}
        h1 {{
            font-size: clamp(1.6rem, 7vw, 2.2rem);
        }}
        .stButton button {{
            width: 100%;
        }}
    }}
    </style>
    """,
    unsafe_allow_html=True,
)

st.title('Healthcare Knowledge Assistant')
st.caption('Ask questions using your trusted medical documents.')
st.info('For education and reference only—not a substitute for clinical care')

with st.sidebar:
    st.header('Model configuration')
    provider = st.selectbox('LLM provider', ['Groq', 'OpenAI', 'Gemini'])
    model_defaults = {'Groq':'openai/gpt-oss-120b','OpenAI':'gpt-4o-mini','Gemini':'gemini-2.5-flash'}
    model_name = st.text_input('Model name', model_defaults[provider])
    key_env = {'Groq':'GROQ_API_KEY','OpenAI':'OPENAI_API_KEY','Gemini':'GOOGLE_API_KEY'}[provider]
    key = st.text_input(f'{key_env} (or set it in .env)', value=os.getenv(key_env,''), type='password')
    st.divider()
    st.markdown('**Knowledge base**')
    uploads = st.file_uploader('Add PDF, DOCX or TXT files', type=['pdf','docx','txt'], accept_multiple_files=True)
    if st.button('Add documents', type='primary', disabled=not uploads):
        with st.spinner('Extracting, chunking and indexing documents...'):
            count = ingest_files(uploads)
        st.success(f'Indexed {count} chunks. The knowledge base is ready.')
    st.markdown('**Uploaded PDF/DOCX/TXT documents**')
    stored_documents = list_stored_documents()
    if stored_documents:
        for document in stored_documents:
            st.markdown(f'- {document}')
    else:
        st.caption('No uploaded documents found.')
    st.caption('Documents and index are stored locally in the project folder.')

if key:
    os.environ[key_env] = key

question = st.text_area('Ask a question', placeholder='e.g. What are the key clinical features and management considerations for...', height=85)
if st.button('Get answer', type='primary'):
    if not question.strip():
        st.warning('Please enter a question.')
    elif not key:
        st.error(f'Enter your {key_env} or configure it in your .env file.')
    else:
        try:
            with st.spinner('Searching your documents and preparing an answer...'):
                graph = build_graph(provider, model_name)
                result = graph.invoke({'question':question, 'provider':provider, 'model_name':model_name})
            st.subheader('Answer')
            st.markdown(result.get('answer','No answer returned.'))
            sources = result.get('sources', [])
            if sources:
                st.subheader('Retrieved evidence')
                for i, s in enumerate(sources,1):
                    document = s.get('document') or s.get('source') or 'Unknown document'
                    metadata = []
                    if s.get('page') is not None:
                        metadata.append(f"Page {s['page']}")
                    if s.get('section'):
                        metadata.append(f"Section: {s['section']}")
                    location = ' | '.join(metadata) if metadata else 'Page and section unavailable'
                    with st.expander(f"Source {i}: {document} | {location} (relevance: {s.get('score','N/A')})"):
                        st.caption(location)
                        st.write(s.get('text',''))
        except Exception as e:
            st.error(f'Unable to complete query: {e}')

st.divider()
st.markdown('**Getting started:** Upload authoritative medical documents (PDF/DOCX/TXT) in the sidebar.')
