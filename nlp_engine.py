import os
import re
import json
import PyPDF2
from langchain_community.vectorstores import FAISS
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.prompts import ChatPromptTemplate
from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings

FAISS_DB_PATH = "faiss_index"


def get_llm_and_embeddings():
    """Initializes Google Gemini LLM and Embeddings instances."""
    api_key = os.getenv("GOOGLE_API_KEY")
    llm = ChatGoogleGenerativeAI(
        model="gemini-2.5-flash",
        google_api_key=api_key,
        temperature=0.1,
    )
    embeddings = GoogleGenerativeAIEmbeddings(
        model="models/gemini-embedding-001",
        google_api_key=api_key,
    )
    return llm, embeddings


def _extract_text(result) -> str:
    """Normalizes LLM outputs (AIMessage, content-block lists, dicts, or str) into plain text."""
    if hasattr(result, "content"):
        result = result.content

    if isinstance(result, list):
        parts = []
        for item in result:
            if isinstance(item, str):
                if item:
                    parts.append(item)
            elif isinstance(item, dict):
                block_type = item.get("type")
                if block_type == "text":
                    text_val = item.get("text") or ""
                    if text_val:
                        parts.append(text_val)
                elif block_type is None:
                    text_val = item.get("text")
                    parts.append(text_val if text_val else json.dumps(item))
        return "\n".join(parts)

    if isinstance(result, dict):
        return json.dumps(result)

    return "" if result is None else str(result)


def load_vector_store(embeddings):
    """Loads existing FAISS vector store from local disk if present."""
    if os.path.exists(FAISS_DB_PATH):
        try:
            return FAISS.load_local(
                FAISS_DB_PATH, embeddings, allow_dangerous_deserialization=True
            )
        except Exception:
            return None
    return None


def extract_text_from_pdf(uploaded_file):
    """Extracts raw text from an uploaded PDF file."""
    reader = PyPDF2.PdfReader(uploaded_file)
    text = ""
    for page in reader.pages:
        extracted = page.extract_text()
        if extracted:
            text += extracted + "\n"
    return text


def update_faiss_vector_store(text, embeddings, current_vector_store):
    """Chunks text and merges it into the local persistent FAISS vector store."""
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
    chunks = text_splitter.split_text(text)
    new_vector_store = FAISS.from_texts(chunks, embedding=embeddings)

    if current_vector_store is not None:
        current_vector_store.merge_from(new_vector_store)
        updated_store = current_vector_store
    else:
        updated_store = new_vector_store

    updated_store.save_local(FAISS_DB_PATH)
    return updated_store


def extract_structured_complaint(text, llm):
    """Extracts structured metadata using Gemini LLM into clean JSON."""
    prompt = ChatPromptTemplate.from_template(
        "Analyze the following complaint/feedback document and extract all individual complaints into a JSON list of objects. Return ONLY the JSON array with no markdown formatting.\n"
        "[\n"
        "  {{\n"
        '    "customer_name": "Extract name if present, else \'Unknown\'",\n'
        '    "category": "E.g., Billing, Technical Bug, Shipping, Product Quality",\n'
        '    "product_type": "Specific product mentioned, else \'General\'",\n'
        '    "issue_summary": "1 sentence summary of the exact problem",\n'
        '    "sentiment": "Positive, Neutral, or Negative"\n'
        "  }}\n"
        "]\n"
        "Text: {text}"
    )
    chain = prompt | llm
    result = chain.invoke({"text": text})

    try:
        raw_text = _extract_text(result)
        fence_match = re.search(r"```(?:json)?\s*([\s\S]*?)\s*```", raw_text)
        clean_json = fence_match.group(1).strip() if fence_match else raw_text.strip()

        try:
            parsed = json.loads(clean_json)
        except json.JSONDecodeError:
            if "[" in clean_json and "]" in clean_json:
                sliced = clean_json[clean_json.find("["):clean_json.rfind("]") + 1]
                parsed = json.loads(sliced)
            else:
                raise

        if isinstance(parsed, dict):
            return [parsed]
        if isinstance(parsed, list):
            return parsed
        raise json.JSONDecodeError("Expected JSON array or object", clean_json, 0)
    except json.JSONDecodeError:
        return [{
            "customer_name": "Parsing Error",
            "category": "Parsing Error",
            "product_type": "Parsing Error",
            "issue_summary": "Could not extract data.",
            "sentiment": "Neutral",
        }]


def query_rag_assistant(query, vector_store, chat_history, llm):
    """Queries vector store with similarity search and multi-turn context memory."""
    docs = vector_store.similarity_search(query, k=3)
    context = "\n---\n".join([d.page_content for d in docs])

    formatted_history = (
        "\n".join([
            f"{msg['role'].capitalize()}: {_extract_text(msg['content'])}"
            for msg in chat_history[-6:]
        ])
        if chat_history else "None"
    )

    prompt = ChatPromptTemplate.from_template(
        "You are an AI Helpdesk Assistant. Answer the user's question based on the retrieved context below, while respecting past chat history.\n\n"
        "Retrieved Context:\n{context}\n\n"
        "Recent Conversation History:\n{history}\n\n"
        "User Question: {query}"
    )
    chain = prompt | llm
    response = _extract_text(chain.invoke({
        "context": context,
        "history": formatted_history,
        "query": query,
    }))

    return response, context