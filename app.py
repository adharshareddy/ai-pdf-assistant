import streamlit as st
from groq import Groq
import PyPDF2
import os
from dotenv import load_dotenv

# Load API key
load_dotenv()
client = Groq(api_key=os.getenv("GROQ_API_KEY"))

# ---- Extract text from PDF ----
def extract_pdf_text(uploaded_file):
    reader = PyPDF2.PdfReader(uploaded_file)
    text = ""
    for page in reader.pages:
        extracted = page.extract_text()
        if extracted:
            text += extracted
    return text

# ---- Split text into chunks ----
def split_into_chunks(text, chunk_size=3000):
    words = text.split()
    chunks = []
    current_chunk = []
    current_length = 0

    for word in words:
        current_chunk.append(word)
        current_length += len(word) + 1
        if current_length >= chunk_size:
            chunks.append(" ".join(current_chunk))
            current_chunk = []
            current_length = 0

    if current_chunk:
        chunks.append(" ".join(current_chunk))

    return chunks

# ---- Summarise each chunk then combine ----
def get_summary(pdf_text):
    chunks = split_into_chunks(pdf_text, chunk_size=3000)
    chunk_summaries = []

    for i, chunk in enumerate(chunks):
        response = client.chat.completions.create(
            messages=[
                {
                    "role": "user",
                    "content": f"Summarise this section of a document clearly and concisely. This is part {i+1} of {len(chunks)}:\n\n{chunk}"
                }
            ],
            model="llama-3.3-70b-versatile",
        )
        chunk_summaries.append(response.choices[0].message.content)

    # If only one chunk, return directly
    if len(chunk_summaries) == 1:
        return chunk_summaries[0]

    # If multiple chunks, combine summaries into final summary
    combined = "\n\n".join(chunk_summaries)
    final_response = client.chat.completions.create(
        messages=[
            {
                "role": "user",
                "content": f"Below are summaries of different sections of a large document. Combine them into one clear, concise, well-structured final summary:\n\n{combined}"
            }
        ],
        model="llama-3.3-70b-versatile",
    )
    return final_response.choices[0].message.content

# ---- Answer question across chunks ----
def answer_question(pdf_text, question):
    chunks = split_into_chunks(pdf_text, chunk_size=3000)
    chunk_answers = []

    for i, chunk in enumerate(chunks):
        response = client.chat.completions.create(
            messages=[
                {
                    "role": "user",
                    "content": f"Using only the text below, answer this question if the information is present. If not found, say 'Not found in this section'.\n\nText:\n{chunk}\n\nQuestion: {question}"
                }
            ],
            model="llama-3.3-70b-versatile",
        )
        answer = response.choices[0].message.content
        if "not found in this section" not in answer.lower():
            chunk_answers.append(answer)

    if not chunk_answers:
        return "This information is not available in the uploaded document."

    if len(chunk_answers) == 1:
        return chunk_answers[0]

    # Combine all relevant answers
    combined = "\n\n".join(chunk_answers)
    final_response = client.chat.completions.create(
        messages=[
            {
                "role": "user",
                "content": f"Combine these answers into one clear, concise response:\n\n{combined}"
            }
        ],
        model="llama-3.3-70b-versatile",
    )
    return final_response.choices[0].message.content

# ---- Page Setup ----
st.set_page_config(
    page_title="AI PDF Research Assistant",
    page_icon="📄",
    layout="centered"
)

# ---- Sidebar ----
with st.sidebar:
    st.title("📄 How to use")
    st.markdown("""
    1. Upload any PDF file
    2. Click **Generate Summary**
    3. Ask any question about the document
    4. Get instant AI answers!
    """)
    st.markdown("---")
    st.caption("Built with Streamlit + Groq AI (LLaMA 3.3)")

# ---- Main Page ----
st.title("📄 AI PDF Research Assistant")
st.subheader("Upload a PDF. Get a summary. Ask questions.")
st.markdown("---")

# ---- Upload Section ----
uploaded_file = st.file_uploader(
    "Upload your PDF here",
    type=["pdf"],
    help="Supports large PDFs — no size worries!"
)

if uploaded_file is not None:
    st.success(f"✅ File uploaded: {uploaded_file.name}")

    with st.spinner("Reading your PDF..."):
        pdf_text = extract_pdf_text(uploaded_file)

    if not pdf_text.strip():
        st.error("Could not extract text from this PDF. Try a different file.")
    else:
        # Show page count info
        word_count = len(pdf_text.split())
        st.info(f"📊 Document loaded: ~{word_count} words detected")

        st.markdown("---")

        # ---- Summary ----
        st.subheader("📝 Document Summary")
        if st.button("Generate Summary"):
            with st.spinner("Analysing document in sections... this may take a moment for large files"):
                summary = get_summary(pdf_text)
            st.success("Summary ready!")
            st.write(summary)

        st.markdown("---")

        # ---- Q&A ----
        st.subheader("💬 Ask a Question")
        question = st.text_input("Type your question about the document here:")
        if st.button("Get Answer"):
            if question.strip() == "":
                st.warning("Please type a question first.")
            else:
                with st.spinner("Searching through document..."):
                    answer = answer_question(pdf_text, question)
                st.success("Answer ready!")
                st.write(answer)
else:
    st.info("👆 Please upload a PDF file to get started.")