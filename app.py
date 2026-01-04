import os
import streamlit as st

# --- Loaders ---
from langchain_community.document_loaders import PyPDFLoader, TextLoader, Docx2txtLoader, UnstructuredFileLoader

# --- Splitters ---
from langchain_text_splitters import RecursiveCharacterTextSplitter
try:
    from langchain_experimental.text_splitter import SemanticChunker
    SEMANTIC_AVAILABLE = True
except ImportError:
    SEMANTIC_AVAILABLE = False

# --- Vector Store & Embeddings ---
from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings

# --- LLM ---
from openai import OpenAI

# --- Configuration ---
UPLOAD_DIR = "uploads"
VECTOR_DIR = "vectorstore"
os.makedirs(UPLOAD_DIR, exist_ok=True)
os.makedirs(VECTOR_DIR, exist_ok=True)

# --- 1. Load Models ---
@st.cache_resource
def load_embedding_model():
    return HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")

# --- 2. File Processing Logic ---
def get_loader(file_path):
    ext = file_path.split(".")[-1].lower()
    if ext == "pdf": return PyPDFLoader(file_path)
    elif ext == "txt": return TextLoader(file_path, encoding="utf-8")
    elif ext in ["doc", "docx"]: return Docx2txtLoader(file_path)
    else: return UnstructuredFileLoader(file_path)

def build_index(uploaded_file, splitter_type, chunk_size=800, chunk_overlap=100):
    file_path = os.path.join(UPLOAD_DIR, uploaded_file.name)
    with open(file_path, "wb") as f:
        f.write(uploaded_file.getbuffer())

    with st.spinner(f"Reading {uploaded_file.name}..."):
        loader = get_loader(file_path)
        documents = loader.load()
        
    embeddings = load_embedding_model()
    if splitter_type == "Semantic (Smart)" and SEMANTIC_AVAILABLE:
        splitter = SemanticChunker(embeddings, breakpoint_threshold_type="percentile")
    else:
        splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            separators=["\n\n", "\n", " ", ""]
        )

    chunks = splitter.split_documents(documents)

    if os.path.exists(os.path.join(VECTOR_DIR, "index.faiss")):
        db = FAISS.load_local(VECTOR_DIR, embeddings, allow_dangerous_deserialization=True)
        db.add_documents(chunks)
    else:
        db = FAISS.from_documents(chunks, embeddings)
    
    db.save_local(VECTOR_DIR)
    st.session_state.vector_db = db
    
    return len(chunks)

# --- 3. UI & Flow Control ---
st.set_page_config(page_title="RAG Assistant", layout="wide")
st.title("🤖 Chat with Your Documents")

# --- Notification System ---
if "index_status" in st.session_state:
    status = st.session_state["index_status"]
    st.success(f"✅ Indexed {status['filename']} ({status['chunks']} chunks)")
    del st.session_state["index_status"]

# --- Sidebar ---
with st.sidebar:
    st.header("1. Setup")
    api_key = st.secrets["OPENAI_API_KEY"]

    st.header("⚙️ Splitter Strategy")
    options = ["Recursive (Standard)"]
    if SEMANTIC_AVAILABLE: options.append("Semantic (Smart)")
    splitter_method = st.radio("Method:", options)
    
    if splitter_method == "Recursive (Standard)":
        chunk_size = st.slider("Size", 100, 2000, 800, 50)
        chunk_overlap = st.slider("Overlap", 0, 500, 100, 50)
    else:
        chunk_size, chunk_overlap = 0, 0

    st.divider()
    
    st.header("2. Upload Knowledge")
    uploaded_file = st.file_uploader("Upload Document", type=["pdf", "txt", "docx"])
    
    if uploaded_file and st.button("Index File"):
        count = build_index(uploaded_file, splitter_method, chunk_size, chunk_overlap)
        st.session_state["index_status"] = {"filename": uploaded_file.name, "chunks": count}
        st.rerun()

# --- Main: Chat Area ---
if "messages" not in st.session_state:
    st.session_state.messages = []

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

if question := st.chat_input("Ask a question about your documents..."):
    st.chat_message("user").markdown(question)
    st.session_state.messages.append({"role": "user", "content": question})

    if "vector_db" not in st.session_state and not os.path.exists(os.path.join(VECTOR_DIR, "index.faiss")):
        st.error("⚠️ No knowledge base found! Please upload a file first.")
    else:
        with st.chat_message("assistant"):
            with st.spinner("Searching documents..."):
                try:
                    embeddings = load_embedding_model()
                    if "vector_db" not in st.session_state:
                        st.session_state.vector_db = FAISS.load_local(
                            VECTOR_DIR, embeddings, allow_dangerous_deserialization=True
                        )
                    db = st.session_state.vector_db

                    # Search
                    results = db.similarity_search_with_score(question, k=4)
                    
                    context_text = ""
                    sources_list = []
                    
                    # --- NEW: Show Chunks WITH SCORES ---
                    with st.expander("🔍 Retrieved Chunks (Score: Lower is Better)"):
                        for i, (doc, score) in enumerate(results):
                            score_label = f"{score:.4f}"
                            if score > 1.0:
                                score_label += " ⚠️ (Low Relevance)"
                            else:
                                score_label += " ✅"
                                
                            st.markdown(f"**Chunk {i+1}** | Score: `{score_label}`")
                            st.caption(doc.page_content)
                            st.markdown("---")
                            
                            context_text += doc.page_content + "\n\n"
                            source_name = doc.metadata.get("source", "Unknown")
                            page_num = doc.metadata.get("page", "N/A")
                            sources_list.append(f"📄 {os.path.basename(source_name)} (Page {page_num})")

                    prompt = f"""
                    You are a helpful assistant. Answer the question using ONLY the context below."
                    
                    Context:
                    {context_text}
                    
                    Question: {question}


                    If the answer is not contained in the context, say "Not found in provided documents.
                    """

                    client = OpenAI(api_key=api_key)
                    response = client.chat.completions.create(
                        model="gpt-4o-mini",
                        messages=[{"role": "user", "content": prompt}],
                        temperature=0.0
                    )
                    
                    answer = response.choices[0].message.content
                    
                    if "I couldn't find the answer" in answer:
                        final_display = answer
                    else:
                        unique_sources = list(set(sources_list))
                        final_display = f"{answer}\n\n---\n**📚 Sources:**\n" + "\n".join(f"- {s}" for s in unique_sources)

                    st.markdown(final_display)
                    st.session_state.messages.append({"role": "assistant", "content": final_display})

                except Exception as e:
                    st.error(f"Error: {str(e)}")
