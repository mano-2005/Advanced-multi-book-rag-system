import os
import re
import shutil
import time
import fitz  # PyMuPDF
from PIL import Image
from google import genai
from google.genai import types
from google.genai.errors import APIError
from langchain_community.document_loaders import PyMuPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_ollama import ChatOllama
from langchain_core.documents import Document
from dotenv import load_dotenv

# Initialize client using new SDK
load_dotenv()
api_key = os.getenv("GEMINI_API_KEY")
client = genai.Client(api_key=api_key) if api_key else None

def extract_manga_page_vision(img_path: str, max_retries: int = 3) -> str:
    """Extracts manga text using Gemini Vision with the updated google-genai SDK."""
    if not client:
        return "(API Key Missing for Vision Model)"
    
    prompt = """Extract all speech bubbles, text boxes, and captions from this manga page in reading order.

For each speech bubble:
1. Look at the tail of the bubble and identify which character it points to.
2. If the character's name is known (e.g., Ryuk, Light Yagami), use their name.
3. If the name is unknown, describe their visual appearance (e.g., [Tall Shinigami], [Brown-haired student in uniform]).
4. If it is a setting banner or narrator box, label it as [Caption/Setting].

Output strictly in this format:
- [Speaker / Description]: "Dialogue text"
"""

    for attempt in range(max_retries):
        try:
            with Image.open(img_path) as img:
                # Updated active model endpoint
                response = client.models.generate_content(
                    model='gemini-3.5-flash-lite',
                    contents=[prompt, img]
                )
                
                if response.text:
                    return response.text
                
                if response.candidates and response.candidates[0].finish_reason:
                    return f"(Page content restricted: {response.candidates[0].finish_reason})"

        except APIError as e:
            if "429" in str(e) or "RESOURCE_EXHAUSTED" in str(e):
                wait_time = 15 * (attempt + 1)
                print(f"[RATE LIMIT] Gemini API limit hit. Waiting {wait_time}s before retry (Attempt {attempt+1}/{max_retries})...")
                time.sleep(wait_time)
            else:
                print(f"Vision API Error: {e}")
                time.sleep(2)
        except Exception as e:
            print(f"Unexpected Vision Error: {e}")
            time.sleep(2)

    return "(Error reading page dialogue)"

# Initialize Vector DB and Embeddings
BASE_DB_DIR = "./chroma_db"
os.makedirs(BASE_DB_DIR, exist_ok=True)

embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")

def initialize_llm():
    return ChatOllama(
        model="llama3:instruct",
        temperature=0.0  # Set to 0.0 to eliminate hallucinations
    )

llm = initialize_llm()

def process_and_store_document(file_path: str, book_type: str = "coding") -> str:
    db_dir = f"{BASE_DB_DIR}_{book_type}"
    if os.path.exists(db_dir):
        shutil.rmtree(db_dir)
    os.makedirs(db_dir, exist_ok=True)

    if book_type == "manga":
        docs = []
        pdf = fitz.open(file_path)
        total_pages = len(pdf)

        for page_num in range(total_pages):
            page = pdf[page_num]
            print(f"Processing Manga Page {page_num + 1}/{total_pages} with Gemini Vision...")
            pix = page.get_pixmap(dpi=150)
            os.makedirs("temp", exist_ok=True)
            img_path = os.path.join("temp", f"page_{page_num}.png")
            pix.save(img_path)
            
            extracted_text = extract_manga_page_vision(img_path)
            full_content = f"[Source: PDF Page {page_num + 1}]\n{extracted_text}"
            docs.append(
                Document(
                    page_content=full_content,
                    metadata={"page": page_num + 1, "book_type": "manga"}
                )
            )
            
            time.sleep(2)

            if os.path.exists(img_path):
                try:
                    os.remove(img_path)
                except PermissionError:
                    pass
        pdf.close()
        chunks = docs

    else:
        loader = PyMuPDFLoader(file_path)
        docs = loader.load()

        current_chapter = "Unknown"

        for i, doc in enumerate(docs):
            pdf_page_number = i + 1
            text = doc.page_content.strip()

            if re.match(r'^[ivxlcdm\s]+$', text.lower()):
                text = f"(PDF Page {pdf_page_number} contains front matter / roman numbering)\n{text}"

            match = re.search(
                r'^\s*(chapter\s+\d+)\s*[:.\-]?\s*(.*)',
                text,
                re.IGNORECASE
            )
            if match:
                current_chapter = match.group(1).strip()
                title = match.group(2).strip()
                title = re.sub(r'[^A-Za-z0-9 ,:-]', '', title)

                if 0 < len(title.split()) <= 8:
                    current_chapter += f". {title}"

            doc.metadata["page"] = pdf_page_number
            doc.metadata["chapter"] = current_chapter

            lines = text.split("\n")
            numbered_text = "\n".join(
                [f"[PDF Page {pdf_page_number} | Line {k+1}] {line}" for k, line in enumerate(lines)]
            )

            doc.page_content = numbered_text

        text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=1200,
            chunk_overlap=200,
            separators=["\n\n", "\n", ".", " ", ""]
        )

        chunks = text_splitter.split_documents(docs)
        for chunk in chunks:
            page = chunk.metadata.get("page", "Unknown")
            chapter = chunk.metadata.get("chapter", "Unknown")

            chunk.page_content = f"""[Source: PDF Page {page}]
[Chapter: {chapter}]
{chunk.page_content}"""

    vector_db = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        persist_directory=db_dir
    )

    return f"Document processed successfully. Total chunks: {len(chunks)}"


def extract_page_numbers_from_query(query: str) -> list[int]:
    """Helper function to extract all numbers mentioned as pages in a query."""
    # Matches patterns like "page 89,167,55", "pages 89, 167 and 55", or "page 89"
    matches = re.findall(r'pages?\s*(?:numbers?|nos?\.?)?\s*([\d\s,and&]+)', query, re.IGNORECASE)
    pages = []
    if matches:
        for match in matches:
            nums = re.findall(r'\b\d+\b', match)
            pages.extend([int(n) for n in nums])
    else:
        # Fallback to direct digit extraction if explicit keyword isn't hit
        pages = [int(n) for n in re.findall(r'\b\d+\b', query)]
    return sorted(list(set(pages)))


def query_rag_system(user_message: str, book_type: str = "coding", history=None) -> str:
    if llm is None:
        return "ERROR: LLM is not initialized."
    db_dir = f"{BASE_DB_DIR}_{book_type}"

    if not os.path.exists(db_dir):
        return "Please upload a document first."

    history_text = ""
    if history:
        for msg in history[-6:]:
            role = msg.get("role", "")
            content = msg.get("content", "")
            history_text += f"{role.upper()}: {content}\n"

    style_instruction = ""
    if book_type == "coding":
        style_instruction = "Answer technically and precisely. Output clear, runnable code."
    elif book_type == "novel":
        style_instruction = "Answer strictly based on plot facts. Always cite exact PDF Page numbers."
    elif book_type == "manga":
        style_instruction = "Extract dialogues and events strictly as given in the context. Never infer or add outside knowledge."

    vector_db = Chroma(persist_directory=db_dir, embedding_function=embeddings)
    msg = user_message.lower()

    is_comparison = any(word in msg for word in ["compare", "versus", "vs", "difference", "better", "best", "useless"])
    
    #PAGE RANGE QUESTIONS 
    range_match = re.search(r'pages?\s*(\d+)\s*(?:-|to)\s*(\d+)', msg)
    if range_match:
        start_page, end_page = int(range_match.group(1)), int(range_match.group(2))
        all_docs = vector_db.get()
        range_docs = []

        for i, meta in enumerate(all_docs["metadatas"]):
            try:
                p = int(meta.get("page", -1))
                if start_page <= p <= end_page:
                    range_docs.append(all_docs["documents"][i])
            except:
                continue

        if not range_docs:
            return f"No content found for PDF pages {start_page} to {end_page}."

        context = "\n\n".join(range_docs[:30])
        
        range_prompt = """Summarize or explain the content across the requested page range based STRICTLY on the provided context. Always cite exact PDF Page numbers. Do NOT invent facts.

STYLE:
{style}

Context:
{context}

Answer:"""
        template = ChatPromptTemplate.from_template(range_prompt)
        return (template | llm | StrOutputParser()).invoke({"context": context, "style": style_instruction})

    # MULTIPLE OR SINGLE PAGE SPECIFIC QUESTIONS
    page_matches = extract_page_numbers_from_query(msg)

    if len(page_matches) > 1 and not is_comparison:
        all_docs = vector_db.get()
        combined_contexts = []

        for page_num in page_matches:
            p_docs = []
            for i, meta in enumerate(all_docs["metadatas"]):
                try:
                    if int(meta.get("page", -1)) == page_num:
                        p_docs.append(all_docs["documents"][i])
                except:
                    continue
            
            if p_docs:
                combined_contexts.append(f"--- CONTENT FOR PDF PAGE {page_num} ---\n" + "\n".join(p_docs))
            else:
                combined_contexts.append(f"--- CONTENT FOR PDF PAGE {page_num} ---\nNo text found on PDF Page {page_num}.")

        context = "\n\n".join(combined_contexts)
        
        multi_page_prompt = """Provide a clear breakdown of what occurs on EACH specified page listed in the context. 

STRICT RULES:
- Detail Page {page_list} separately under clear headers.
- Extract dialogue/events STRICTLY from the provided context for that page.
- DO NOT invent facts not present in the text.

Context:
{context}

Answer:"""
        template = ChatPromptTemplate.from_template(multi_page_prompt)
        return (template | llm | StrOutputParser()).invoke({"context": context, "page_list": ", ".join(map(str, page_matches))})

    if len(page_matches) == 1 and not is_comparison:
        page_number = page_matches[0]
        line_match = re.search(r'line\s+(\d+)', msg)
        all_docs = vector_db.get()
        page_docs = []

        for i, meta in enumerate(all_docs["metadatas"]):
            try:
                if int(meta.get("page", -1)) == page_number:
                    page_docs.append(all_docs["documents"][i])
            except:
                continue

        if not page_docs:
            return f"PDF Page {page_number} exists but contains little or no readable text."

        context = "\n\n".join(page_docs).strip()

        if line_match:
            target_line = int(line_match.group(1))
            line_pattern = rf"\[PDF Page {page_number} \| Line {target_line}\]\s*(.*)"
            matched_line = re.search(line_pattern, context)
            if matched_line:
                return f"PDF Page {page_number}, Line {target_line}: {matched_line.group(1).strip()}"
            else:
                return f"Line {target_line} was not found on PDF Page {page_number}."

        if book_type == "manga":
            page_prompt = """Extract manga dialogue and events from the context for PDF Page {page_num}.

STRICT RULES:
- Retain the speaker names/descriptions in brackets [ ]
- DO NOT rewrite, rephrase, or merge lines
- Rely strictly on the context provided below.

Context:
{context}

Answer:"""
            page_template = ChatPromptTemplate.from_template(page_prompt)
            return (page_template | llm | StrOutputParser()).invoke({"context": context, "page_num": page_number})
        else:
            page_prompt = """Detail what is present on PDF Page {page_num} based strictly on the context.

Context:
{context}

Answer:"""

            page_template = ChatPromptTemplate.from_template(page_prompt)
            return (page_template | llm | StrOutputParser()).invoke({"context": context, "page_num": page_number})

    # GENERAL QA & STRICT NON-HALLUCINATING EXTRACTION
    retriever = vector_db.as_retriever(search_type="mmr", search_kwargs={"k": 25, "fetch_k": 50})
    docs = retriever.invoke(user_message)
    context_chunks = [doc.page_content for doc in docs]

    context = "\n\n".join(context_chunks)

    template = """You are a strict document QA assistant.

STYLE INSTRUCTION:
{style}

Conversation History:
{history}

STRICT INSTRUCTIONS:
- Base your response ONLY on the provided context chunks.
- NEVER add rules, facts, or assumptions that are not directly stated in the context.
- If a fact or rule is NOT stated explicitly in the text, DO NOT list or infer it.
- Always cite the exact [Source: PDF Page X] for every fact or rule you provide.

Context:
{context}

Question:
{question}

Answer:"""
    prompt = ChatPromptTemplate.from_template(template)
    return (prompt | llm | StrOutputParser()).invoke({
        "style": style_instruction,
        "history": history_text,
        "context": context,
        "question": user_message
    })