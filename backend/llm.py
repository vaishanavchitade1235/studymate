import os

from dotenv import load_dotenv
from groq import Groq

load_dotenv()  # reads backend/.env

API_KEY = os.getenv("GROQ_API_KEY")
MODEL = os.getenv("GROQ_MODEL", "openai/gpt-oss-120b")

if not API_KEY:
    raise RuntimeError("GROQ_API_KEY is missing. Add it to backend/.env")

client = Groq(api_key=API_KEY)


def answer_question(question, hits):
    """Send the question and the best chunks to the AI and return its answer."""
    context = "\n\n".join(
        f"[Source: {h['source']}, page {h['page']}]\n{h['text']}" for h in hits
    )

    prompt = f"""You are a helpful study assistant.
Answer the question using ONLY the context below.
If the answer is not in the context, say exactly: "I could not find this in your notes."
Mention the page number(s) you used.

CONTEXT:
{context}

QUESTION: {question}"""

    response = client.chat.completions.create(
        model=MODEL,
        messages=[{"role": "user", "content": prompt}],
        temperature=0.2,  # low = more factual, less creative
    )
    return response.choices[0].message.content
