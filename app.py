
import os
import streamlit as st
from dotenv import load_dotenv

from langchain_huggingface import HuggingFaceEmbeddings
from langchain_qdrant import (
    FastEmbedSparse,
    QdrantVectorStore,
    RetrievalMode
)
from langchain_google_genai import ChatGoogleGenerativeAI

# 1. Page configuration
st.set_page_config(
    page_title="Hybrid RAG Assistant",
    page_icon="🤖"
)

st.title("🤖 Qdrant Hybrid RAG Assistant")
st.caption("Pre-built Qdrant DB (Dense + BM25) + Gemini 3.5 Flash")

# 2. Load Gemini API Key (Local + Streamlit Cloud)
load_dotenv()

api_key = (
    st.secrets.get("GOOGLE_API_KEY", None)
    or st.secrets.get("GEMINI_API_KEY", None)
    or os.getenv("GEMINI_API_KEY")
    or os.getenv("GOOGLE_API_KEY")
)

if not api_key:
    st.error("Gemini API key not found. Please configure Streamlit Secrets.")
    st.stop()

os.environ["GOOGLE_API_KEY"] = api_key

# 3. Connect to Qdrant Hybrid Database
@st.cache_resource
def load_retriever():
    dense_embeddings = HuggingFaceEmbeddings(
        model_name="all-MiniLM-L6-v2"
    )

    sparse_embeddings = FastEmbedSparse(
        model_name="Qdrant/bm25"
    )

    return QdrantVectorStore.from_existing_collection(
        embedding=dense_embeddings,
        sparse_embedding=sparse_embeddings,
        path="./qdrant_db",
        collection_name="company_policy",
        retrieval_mode=RetrievalMode.HYBRID,
    )

qdrant = load_retriever()

# 4. Initialize Gemini LLM
llm = ChatGoogleGenerativeAI(
    model="gemini-3.5-flash",
    temperature=0,
    google_api_key=api_key
)

# 5. Ask Question
query = st.text_input(
    "Ask a question about the company policy:",
    placeholder="e.g., What is the budget code for AI researchers?"
)

if st.button("Ask") and query:
    with st.spinner("Searching Qdrant Hybrid DB..."):

        relevant_docs = qdrant.similarity_search(query, k=3)

        context = "\n\n".join(
            [doc.page_content for doc in relevant_docs]
        )

        prompt = f"""
        Answer in clean Markdown using ONLY this context:

        {context}

        Question: {query}
        """

        response = llm.invoke(prompt)

        answer = (
            response.content[0]["text"]
            if isinstance(response.content, list)
            else response.content
        )

        st.markdown("### Answer")
        st.markdown(answer)

        with st.expander("View Retrieved Hybrid Chunks"):
            for i, doc in enumerate(relevant_docs, 1):
                st.markdown(f"**Chunk {i}:** {doc.page_content}")
