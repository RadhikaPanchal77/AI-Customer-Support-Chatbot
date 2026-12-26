
import os
from pathlib import Path

import streamlit as st
import faiss
import numpy as np

from google import genai
from sentence_transformers import SentenceTransformer


# -----------------------------------
# 1. Streamlit page settings
# -----------------------------------

st.set_page_config(
    page_title="ShopEase Customer Support",
    page_icon="🛍️",
    layout="centered"
)

st.title("🛍️ ShopEase Customer Support")
st.write("Hello! Welcome to ShopEase. How can I help you today?")


# -----------------------------------
# 2. Project and knowledge-base paths
# -----------------------------------

BASE_DIR = Path(__file__).parent
KNOWLEDGE_DIR = BASE_DIR / "knowledge_base"

DOCUMENT_NAMES = [
    "company.txt",
    "products.txt",
    "faq.txt",
    "shipping.txt",
    "payment.txt",
    "refund.txt"
]


# -----------------------------------
# 3. Read all six knowledge-base files
# -----------------------------------

def load_documents():

    documents = []

    for filename in DOCUMENT_NAMES:

        file_path = KNOWLEDGE_DIR / filename

        if not file_path.exists():
            raise FileNotFoundError(
                f"Missing knowledge-base file: {filename}"
            )

        content = file_path.read_text(encoding="utf-8")

        if not content.strip():
            raise ValueError(
                f"The file {filename} is empty."
            )

        documents.append({
            "name": filename,
            "content": content
        })

    return documents


# -----------------------------------
# 4. Split documents into small chunks
# -----------------------------------

def create_chunks(documents):

    chunks = []

    for document in documents:

        words = document["content"].split()

        chunk_size = 120
        overlap = 20

        for start in range(0, len(words), chunk_size - overlap):

            chunk_words = words[start:start + chunk_size]

            if chunk_words:

                chunks.append({
                    "text": " ".join(chunk_words),
                    "source": document["name"]
                })

    return chunks


# -----------------------------------
# 5. Load embedding model and FAISS
# -----------------------------------

@st.cache_resource
def create_knowledge_search():

    documents = load_documents()

    chunks = create_chunks(documents)

    if not chunks:
        raise ValueError("No knowledge-base content was found.")

    embedding_model = SentenceTransformer(
        "all-MiniLM-L6-v2"
    )

    texts = [chunk["text"] for chunk in chunks]

    embeddings = embedding_model.encode(
        texts,
        convert_to_numpy=True
    )

    embeddings = np.asarray(
        embeddings,
        dtype="float32"
    )

    index = faiss.IndexFlatL2(
        embeddings.shape[1]
    )

    index.add(embeddings)

    return embedding_model, index, chunks


# -----------------------------------
# 6. Search the knowledge base
# -----------------------------------

def search_knowledge_base(question, top_k=3):

    embedding_model, index, chunks = create_knowledge_search()

    question_embedding = embedding_model.encode(
        [question],
        convert_to_numpy=True
    )

    question_embedding = np.asarray(
        question_embedding,
        dtype="float32"
    )

    number_of_results = min(top_k, len(chunks))

    distances, indices = index.search(
        question_embedding,
        number_of_results
    )

    results = []

    for i in indices[0]:

        if i >= 0:
            results.append(chunks[i])

    return results


# -----------------------------------
# 7. Connect Gemini AI
# -----------------------------------

def get_gemini_client():

    api_key = st.secrets.get(
        "GEMINI_API_KEY",
        os.getenv("GEMINI_API_KEY")
    )

    if not api_key:
        raise ValueError(
            "Gemini API key is missing. "
            "Add GEMINI_API_KEY to Streamlit Secrets."
        )

    return genai.Client(api_key=api_key)


# -----------------------------------
# 8. Generate answer using Gemini
# -----------------------------------

def generate_answer(question):

    results = search_knowledge_base(question)

    if not results:
        return "Sorry, I could not find relevant information."

    context = "\n\n".join(
        [
            f"Source: {item['source']}\n{item['text']}"
            for item in results
        ]
    )

    prompt = f"""
You are ShopEase's customer support assistant.

Answer the customer's question using the knowledge-base
information provided below.

Give simple, friendly and helpful answers.

Do not invent prices, policies, order details or other facts.
If the information is not available, politely say that
you do not have that information.

KNOWLEDGE BASE:
{context}

CUSTOMER QUESTION:
{question}

YOUR ANSWER:
"""

    client = get_gemini_client()

    response = client.models.generate_content(
        model="gemini-3.5-flash-lite",
        contents=prompt
    )

    if not response.text:
        return "Sorry, I could not generate an answer. Please try again."

    return response.text


# -----------------------------------
# 9. Check knowledge base before chat
# -----------------------------------

try:

    with st.spinner("Loading ShopEase knowledge base..."):
        create_knowledge_search()

    st.success("ShopEase knowledge base loaded successfully!")

except Exception as e:

    st.error(f"Knowledge-base loading error: {e}")
    st.stop()


# -----------------------------------
# 10. Streamlit chatbot interface
# -----------------------------------

if "messages" not in st.session_state:
    st.session_state.messages = [
        {
            "role": "assistant",
            "content": "Hello! Welcome to ShopEase. How can I assist you today?"
        }
    ]


# Display previous messages

for message in st.session_state.messages:

    with st.chat_message(message["role"]):
        st.write(message["content"])


# Get customer question

question = st.chat_input("Ask your ShopEase question...")


# -----------------------------------
# 11. Process customer question
# -----------------------------------

if question:

    st.session_state.messages.append(
        {
            "role": "user",
            "content": question
        }
    )

    with st.chat_message("user"):
        st.write(question)

    with st.chat_message("assistant"):

        with st.spinner("ShopEase is preparing your answer..."):

            try:

                answer = generate_answer(question)

                st.write(answer)

                st.session_state.messages.append(
                    {
                        "role": "assistant",
                        "content": answer
                    }
                )

            except Exception as e:

                error_message = (
                    "Sorry! Something went wrong. "
                    "Please try again later."
                )

                st.error(error_message)

                st.caption(f"Technical details: {e}")

                st.session_state.messages.append(
                    {
                        "role": "assistant",
                        "content": error_message
                    }
                )


# -----------------------------------
# 12. Footer
# -----------------------------------

st.divider()

st.caption(
    "ShopEase AI Customer Support Chatbot | "
    "Powered by Gemini AI, FAISS and Streamlit"
)
