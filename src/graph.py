from typing import TypedDict, List, Dict, Any
from pathlib import Path
from langgraph.graph import StateGraph, START, END
from langchain_core.prompts import ChatPromptTemplate
from src.ingestion import load_index

class RAGState(TypedDict, total=False):
    question: str
    provider: str
    model_name: str
    context: str
    sources: List[Dict[str,Any]]
    answer: str

PROMPT=ChatPromptTemplate.from_messages([
 ('system', "You are a medical knowledge retrieval assistant. Answer only to the extent supported by the retrieved context. If evidence is missing or insufficient, clearly say so and do not invent details. Provide a concise, structured educational answer. Include appropriate caution that this is not individualized medical advice. Cite evidence inline as [Source 1], [Source 2] using the supplied source labels.\n\nRetrieved context:\n{context}"),
 ('human','Question: {question}')
])

def make_llm(provider, model):
    if provider=='Groq':
        from langchain_groq import ChatGroq
        return ChatGroq(model=model, temperature=0)
    if provider=='OpenAI':
        from langchain_openai import ChatOpenAI
        return ChatOpenAI(model=model, temperature=0)
    from langchain_google_genai import ChatGoogleGenerativeAI
    return ChatGoogleGenerativeAI(model=model, temperature=0)

def retrieve(state):
    db=load_index()
    if db is None:
        return {'context':'No indexed documents are available. Inform the user to upload and index documents first.', 'sources':[]}
    hits=db.similarity_search_with_score(state['question'], k=5)
    sources=[]
    parts=[]
    for i,(doc,score) in enumerate(hits,1):
        document = doc.metadata.get('document') or doc.metadata.get('source') or 'Unknown document'
        page_number = doc.metadata.get('page_number')
        if not isinstance(page_number, int):
            page = doc.metadata.get('page')
            if isinstance(page, int):
                page_number = page + 1
        section = doc.metadata.get('section')
        if not isinstance(section, str) or not section.strip():
            section = None

        location_parts = []
        if isinstance(page_number, int):
            location_parts.append(f'page {page_number}')
        if section:
            location_parts.append(f'section: {section}')
        location = '; '.join(location_parts)
        citation = f'[Source {i}] {document}'
        if location:
            citation += f' — {location}'

        parts.append(f'{citation}\n{doc.page_content}')
        sources.append({
            'source': document,
            'document': document,
            'page': page_number,
            'section': section,
            'citation': citation,
            'score': round(float(score),4),
            'text': doc.page_content,
        })
    return {'context':'\n\n'.join(parts), 'sources':sources}

def generate(state):
    llm=make_llm(state['provider'],state['model_name'])
    msg=PROMPT.format_messages(question=state['question'], context=state.get('context',''))
    response=llm.invoke(msg)
    return {'answer':response.content}

def build_graph(provider, model_name):
    graph=StateGraph(RAGState)
    graph.add_node('retrieve',retrieve)
    graph.add_node('generate',generate)
    graph.add_edge(START,'retrieve')
    graph.add_edge('retrieve','generate')
    graph.add_edge('generate',END)
    return graph.compile()
