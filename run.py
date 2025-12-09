import streamlit as st
from urllib.parse import urlparse, parse_qs

from youtube_transcript_api import YouTubeTranscriptApi, TranscriptsDisabled, RequestBlocked

from transformers import AutoModelForCausalLM, AutoTokenizer, pipeline
from sentence_transformers import SentenceTransformer

from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_core.embeddings import Embeddings
from langchain_huggingface import HuggingFacePipeline
from langchain_core.prompts import PromptTemplate
from langchain_core.runnables import RunnableParallel, RunnablePassthrough, RunnableLambda
from langchain_core.output_parsers import StrOutputParser


# ---------- Helper: extract video ID from YouTube URL ----------
def extract_video_id(url: str) -> str:
    """
    Supports:
    - https://www.youtube.com/watch?v=VIDEO_ID
    - https://youtu.be/VIDEO_ID
    - https://www.youtube.com/shorts/VIDEO_ID
    """
    parsed = urlparse(url)

    # youtu.be/<id>
    if parsed.netloc in ["youtu.be"]:
        return parsed.path.lstrip("/")

    # youtube.com/watch?v=<id>
    if parsed.path == "/watch":
        qs = parse_qs(parsed.query)
        return qs.get("v", [""])[0]

    # youtube.com/shorts/<id>
    if parsed.path.startswith("/shorts/"):
        return parsed.path.split("/")[2]

    # if user directly pasted the ID (no url)
    return url.strip()


# ---------- Embeddings class (your SentenceT5Embeddings) ----------
class SentenceT5Embeddings(Embeddings):
    def __init__(self, model_name: str = "sentence-transformers/sentence-t5-base"):
        self.model = SentenceTransformer(model_name)

    def embed_documents(self, texts):
        return self.model.encode(texts, show_progress_bar=False).tolist()

    def embed_query(self, text):
        return self.model.encode([text], show_progress_bar=False)[0].tolist()


# ---------- Cached resources (LLM + embeddings) ----------
@st.cache_resource
def load_llm():
    model_id = "TinyLlama/TinyLlama-1.1B-Chat-v1.0"

    tokenizer = AutoTokenizer.from_pretrained(model_id)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        low_cpu_mem_usage=True,
    )

    text_gen = pipeline(
        "text-generation",
        model=model,
        tokenizer=tokenizer,
        max_new_tokens=512,
        pad_token_id=tokenizer.pad_token_id,
        return_full_text=False,
    )

    llm = HuggingFacePipeline(pipeline=text_gen)
    return llm


@st.cache_resource
def load_embeddings():
    return SentenceT5Embeddings()


# ---------- Build retriever from transcript ----------
@st.cache_data(show_spinner=False)
def build_retriever_from_transcript(transcript: str):
    splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=100)
    chunks = splitter.create_documents([transcript])

    embeddings = load_embeddings()
    vector_store = FAISS.from_documents(documents=chunks, embedding=embeddings)

    retriever = vector_store.as_retriever(
        search_type="similarity",
        search_kwargs={"k": 4},
    )
    return retriever


# ---------- Fetch transcript ----------
@st.cache_data(show_spinner=False)
def fetch_transcript(video_id: str) -> str:
    transcript_list = YouTubeTranscriptApi().fetch(video_id, languages=["en"])
    transcript = " ".join(snippet["text"] if isinstance(snippet, dict) else snippet.text
                          for snippet in transcript_list)
    return transcript


# ---------- LangChain RAG chain builder ----------
def build_rag_chain(retriever, llm):
    def formatdocs(retrieved_docs):
        context_text = "\n\n".join(doc.page_content for doc in retrieved_docs)
        return context_text

    prompt = PromptTemplate(
        template="""
You are a helpful assistant.
Answer ONLY from the provided transcript context.
If the context is insufficient, just say you don't know.

{context}
Question: {question}
""".strip(),
        input_variables=["context", "question"],
    )

    parallel_chain = RunnableParallel(
        {
            "context": retriever | RunnableLambda(formatdocs),
            "question": RunnablePassthrough(),
        }
    )

    parser = StrOutputParser()

    # llm is HuggingFacePipeline, so we use that directly (not Chat wrapper)
    main_chain = parallel_chain | prompt | llm | parser
    return main_chain


# ---------- Streamlit UI ----------
def main():
    st.title("YouTube RAG Q&A 🎥📚")
    st.write("Paste a YouTube link, ask a question, and get an answer from the transcript.")

    yt_url = st.text_input("YouTube URL or Video ID")
    question = st.text_area("Your question", height=100)

    if st.button("Get Answer"):
        if not yt_url.strip():
            st.error("Please paste a YouTube link or video ID.")
            return
        if not question.strip():
            st.error("Please enter a question.")
            return

        video_id = extract_video_id(yt_url)
        st.write(f"**Video ID:** `{video_id}`")

        try:
            with st.spinner("Fetching transcript..."):
                transcript = fetch_transcript(video_id)

            with st.spinner("Building vector store & retriever..."):
                retriever = build_retriever_from_transcript(transcript)

            with st.spinner("Loading LLM (TinyLlama)..."):
                llm = load_llm()

            with st.spinner("Generating answer..."):
                rag_chain = build_rag_chain(retriever, llm)
                answer = rag_chain.invoke(question)

            st.subheader("Answer")
            st.write(answer)

            # Optional: show retrieved context
            with st.expander("Show context used"):
                docs = retriever.invoke(question)
                for i, doc in enumerate(docs, start=1):
                    st.markdown(f"**Chunk {i}:**")
                    st.write(doc.page_content)
                    st.markdown("---")

        except TranscriptsDisabled:
            st.error("❌ Transcripts are disabled for this video.")
        except RequestBlocked:
            st.error("❌ YouTube blocked this IP / environment. Try another network.")
        except Exception as e:
            st.error(f"Unexpected error: {e}")


if __name__ == "__main__":
    main()
