import streamlit as st
import PyPDF2
import io
import os
from openai import OpenAI
from dotenv import load_dotenv

load_dotenv()

st.set_page_config(page_title="AI Resume Reviewer", page_icon="📄", layout="centered")

st.title("AI Resume Reviewer")
st.markdown("Upload your resume and get AI-powered feedback tailored to your needs!")

# Load API key
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
if not OPENAI_API_KEY:
    st.error("OpenAI API key not found. Please set it in your .env file as OPENAI_API_KEY.")
    st.stop()

uploaded_file = st.file_uploader("Upload your resume (PDF or TXT)", type=["pdf", "txt"])
job_role = st.text_input("What role are you looking for? (Optional)")
btn = st.button("Analyze Resume")


def extract_text_from_pdf(pdf_file):
    """Extract text from PDF with progress feedback."""
    pdf_reader = PyPDF2.PdfReader(pdf_file)
    text = ""
    total_pages = len(pdf_reader.pages)

    progress_bar = st.progress(0)
    status_text = st.empty()

    for i, page in enumerate(pdf_reader.pages):
        page_text = page.extract_text() or ""
        text += page_text + "\n"
        # Update progress
        progress = int((i + 1) / total_pages * 100)
        progress_bar.progress(progress)
        status_text.text(f"Reading page {i + 1}/{total_pages}...")

    status_text.text("")  # clear status text
    progress_bar.empty()
    return text


def extract_text_from_file(file):
    """Extract text from PDF or TXT."""
    if file.type == "application/pdf":
        return extract_text_from_pdf(io.BytesIO(file.read()))
    return file.read().decode("utf-8")


def chunk_text(text, max_chars=3000):
    """Split text into chunks to avoid token limits."""
    chunks = []
    start = 0
    while start < len(text):
        chunks.append(text[start:start + max_chars])
        start += max_chars
    return chunks


if btn and uploaded_file:
    try:
        # Extract text from uploaded file
        file_content = extract_text_from_file(uploaded_file)
        if not file_content.strip():
            st.error("Error: File does not have any content!")
            st.stop()

        # Split into chunks if very long
        resume_chunks = chunk_text(file_content, max_chars=3000)

        client = OpenAI(api_key=OPENAI_API_KEY)
        all_results = []

        for idx, chunk in enumerate(resume_chunks):
            with st.spinner(f"Analyzing chunk {idx + 1}/{len(resume_chunks)}..."):
                prompt = f"""
                Please analyze this resume and provide constructive feedback. Focus on:
                1. Content clarity and impact
                2. Skills presentation
                3. Experience descriptions
                4. Specific improvements for {job_role if job_role else 'general job applications'}

                Resume content (chunk {idx + 1} of {len(resume_chunks)}): 
                {chunk}
                """
                response = client.chat.completions.create(
                    model="gpt-4o-mini",
                    messages=[
                        {"role": "system", "content": "You are an expert resume reviewer with years of experience in HR and recruitment."},
                        {"role": "user", "content": prompt}
                    ],
                    max_completion_tokens=800
                )

                # Safely extract AI's reply
                if response.choices and len(response.choices) > 0:
                    analysis_text = str(response.choices[0].message.content).strip()
                    if analysis_text:
                        all_results.append(analysis_text)
                    else:
                        all_results.append("[No analysis returned for this chunk]")
                else:
                    all_results.append("[No response received for this chunk]")

        # Display all analysis results
        st.success("Analysis complete!")
        st.markdown("### Analysis Results")
        for i, result in enumerate(all_results, start=1):
            st.markdown(f"#### Chunk {i}")
            st.markdown(result)

    except Exception as e:
        st.error(f"An error has occurred: {str(e)}")
