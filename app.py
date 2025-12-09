# %%
from youtube_transcript_api import YouTubeTranscriptApi
import youtube_transcript_api
import inspect

print("Module file loaded from:")
print(youtube_transcript_api.__file__)
print("\nAvailable attributes on YouTubeTranscriptApi:")
print(dir(YouTubeTranscriptApi))


# %%
from dotenv import load_dotenv
import os
import google.generativeai as genai

load_dotenv()
api_key = os.getenv("AIzaSyDoGehEyEIBjwTHqb0TBvKOzDiLyS1P4OM")
genai.configure(api_key=api_key)


# %%
from youtube_transcript_api import YouTubeTranscriptApi, TranscriptsDisabled, RequestBlocked

video_id = "Gfr50f6ZBvo"   # only video ID

try:
    transcript_list = YouTubeTranscriptApi().fetch(video_id, languages=['en'])

    # ✅ use .text, not ["text"]
    transcript = " ".join(snippet.text for snippet in transcript_list)
    print(transcript)

except TranscriptsDisabled:
    print("❌ Transcripts are disabled for this video")

except RequestBlocked:
    print("❌ YouTube blocked this IP / environment. Try running locally or use a different network")

# %%
transcript_list
# %%
from youtube_transcript_api import YouTubeTranscriptApi, TranscriptsDisabled
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_google_genai import GoogleGenerativeAIEmbeddings, ChatGoogleGenerativeAI
from langchain_community.vectorstores import FAISS
from langchain_core.prompts import PromptTemplate
# %%
from langchain_text_splitters import RecursiveCharacterTextSplitter
splitter = RecursiveCharacterTextSplitter(chunk_size = 1000, chunk_overlap = 100)
chunks = splitter.create_documents([transcript])
# %%
len(chunks)
# %%
chunks[0]
# %%
from sentence_transformers import SentenceTransformer
from langchain_community.vectorstores import FAISS
from langchain_core.embeddings import Embeddings  # or from langchain.embeddings.base import Embeddings in older versions


class SentenceT5Embeddings(Embeddings):
    def __init__(self, model_name: str = "sentence-transformers/sentence-t5-base"):
        self.model = SentenceTransformer(model_name)

    def embed_documents(self, texts):
        # texts: List[str]
        return self.model.encode(texts, show_progress_bar=False).tolist()

    def embed_query(self, text):
        # text: str
        return self.model.encode([text], show_progress_bar=False)[0].tolist()


embeddings = SentenceT5Embeddings()

# `chunks` should be a list of LangChain `Document` objects
vector_store = FAISS.from_documents(documents=chunks, embedding=embeddings)

# %%
vector_store.index_to_docstore_id
# %%
vector_store.get_by_ids(['9c275b12-bd2c-49dd-9032-ccc44553f2c3'])
# %%
retriever = vector_store.as_retriever(search_type="similarity",search_kwargs={"k":4})
# %%
retriever
# %%
retriever.invoke("what is deepmind?")
# %%
from transformers import AutoModelForCausalLM, AutoTokenizer, pipeline
from langchain_huggingface import HuggingFacePipeline, ChatHuggingFace

model_id = "TinyLlama/TinyLlama-1.1B-Chat-v1.0"

# tokenizer
tokenizer = AutoTokenizer.from_pretrained(model_id)
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token

# model (no device_map → no accelerate needed)
model = AutoModelForCausalLM.from_pretrained(
    model_id,
    low_cpu_mem_usage=True,   # helps a bit with RAM
)

# pipeline with longer outputs
pipe = pipeline(
    "text-generation",
    model=model,
    tokenizer=tokenizer,
    max_new_tokens=512,        # more words
    pad_token_id=tokenizer.pad_token_id,
    return_full_text=False,    # don't repeat prompt
)

llm = HuggingFacePipeline(pipeline=pipe)
chat_model = ChatHuggingFace(llm=llm)


# %%
from langchain_core.prompts import PromptTemplate

prompt = PromptTemplate(
    template="""
You are a helpful assistant.
Answer ONLY from the provided transcript context.
If the context is insufficient, just say you don't know.

{context}
Question: {question}
""",
    input_variables=['context', 'question']
)

# %%
question = "Is the topic of aliens discussed in this video? If yes then what was discussed"
retriever_docs = retriever.invoke(question)
# %%
retriever_docs
# %%
context_text = "\n\n".join(doc.page_content for doc in retriever_docs)
context_text
# %%
final_prompt = prompt.invoke({"context" : context_text , "question" : question})
final_prompt
# %%
answer = chat_model.invoke(final_prompt)
print(answer.content)
# %%







from langchain_core.runnables import RunnableParallel,RunnablePassthrough,RunnableLambda
from langchain_core.output_parsers import StrOutputParser
# %%
def formatdocs(retrieved_docs):
    context_text = "\n\n".join(doc.page_content for doc in retrieved_docs)
    return context_text
# %%
parallel_chain = RunnableParallel({
    'context': retriever | RunnableLambda(formatdocs),
    'question' : RunnablePassthrough()
})
# %%
parallel_chain.invoke("who is Demis?")
# %%
parser = StrOutputParser()
# %%
main_chain = parallel_chain | prompt | llm | parser
# %%
main_chain.invoke("Can you summarize the video?")
# %%
