import io
import os
import re
import base64

import config
from openai import OpenAI
from PIL import Image
import streamlit as st

from groq_vision import explain_image, is_safe
# Reuse a project-level generate_response function if it exists. Otherwise,
# fall back to the official Groq client and GROQ_API_KEY environment variable.
try:
    from groq import generate_response
except ImportError:
    try:
        from groq import Groq

        def generate_response(prompt, temperature=0.3, max_tokens=1024):
            api_key = os.getenv("GROQ_API_KEY")
            if not api_key:
                raise RuntimeError("Set the GROQ_API_KEY environment variable before asking a question.")

            client = Groq(api_key=api_key)
            response = client.chat.completions.create(
                model=os.getenv("GROQ_MODEL", "llama-3.1-8b-instant"),
                messages=[{"role": "user", "content": prompt}],
                temperature=temperature,
                max_tokens=max_tokens,
            )
            return response.choices[0].message.content or ""
    except ImportError:
        def generate_response(prompt, temperature=0.3, max_tokens=1024):
            raise RuntimeError("Groq is not installed. Run: pip install groq")


CSS = """
<style>
.history {
    max-height: 300px;
    overflow-y: auto;
    padding: 10px;
    border: 1px solid #ccc;
    border-radius: 5px;
    margin-bottom: 10px;
}
.q { font-weight: bold; color: #2c3e50; margin-bottom: 5px; }
.a { white-space: pre-wrap; color: #34495e; margin-bottom: 10px; line-height: 1.5; }
</style>
"""
SYSTEM_PROMPT = """You are a Math Mastermind. For every math problem:
1. Show step-by-step solution
2. Explain reasoning
3. Give alternate method if possible
4. Verify answer if possible
5. Use proper notation
6. Break Complex problems into parts
Format: Problem -> Steps -> **Final Answer** -> Concept Used. Be precise and educational."""

def math_generate(problem: str, level: str, temperature=0.1, max_tokens=1024) -> str:
    prompt = f"{SYSTEM_PROMPT}\n\nMath Problem ({level})\nProblem: {problem}"
    return generate_response(prompt, temperature=temperature, max_tokens=max_tokens)

def export_txt(history):
    txt = "\n\n".join([f"Q{i}: {h['q']}\nA{i}: {h['a']}" for i, h in enumerate (history, 1)])
    return io.BytesIO(txt.encode("utf-8"))

def export_bytes(history):
    text = "".join(
        f"Q{i}: {item['question']}\nA: {item['answer']}\n\n"
        for i, item in enumerate(history, 1)
    )
    return io.BytesIO(text.encode("utf-8"))


def setup_ui():
    st.set_page_config(
        
        page_icon="",
        layout="centered",
    )

    st.session_state.setdefault("history", [])
    col_clear, col_download = st.columns([1, 1])
    with col_clear:
        if st.button("Clear conversation"):
            st.session_state.history = []
            st.rerun()
   

def looks_incomplete(text: str) -> bool:
    if not text or len(text.strip()) < 10:
        return True

    stripped = text.strip()
    if stripped.endswith(("**", "*", "-", ":", ",", "(", "{", "[")):
        return True
    if re.search(r"\d+\.\s*\*\*$", stripped):
        return True
    if not re.search(r"[.!?]\s*$", stripped):
        return True
    return False


def complete_answer(question: str, max_rounds: int = 2) -> str:
    base_prompt = (
        "Answer the following question clearly. "
        "Use numbered points, complete every sentence and point, "
        "and use accurate, up-to-date facts.\n\n"
        f"Question: {question}"
    )

    answer = generate_response(base_prompt, temperature=0.3, max_tokens=1024)
    rounds = 0

    while rounds < max_rounds and looks_incomplete(answer):
        continuation_prompt = (
            "Continue exactly from the end of the answer below. "
            "Do not repeat earlier text. Complete every unfinished point "
            "and finish the answer.\n\n"
            f"Question: {question}\n\n"
            f"Answer so far:\n{answer}\n\nContinue:"
        )
        more = generate_response(
            continuation_prompt,
            temperature=0.3,
            max_tokens=1024,
        )
        if not more or more.strip() in answer:
            break

        answer = (answer.rstrip() + "\n" + more.lstrip()).strip()
        rounds += 1

    return answer
def run_ai_teaching_assistant():
    setup_ui()
    st.title("AI Teaching Assistant")
    st.write("Ask any question.")

    if "history" not in st.session_state:
        st.session_state.history = []

    with st.form("question_form", clear_on_submit=True):
        user_input = st.text_area("Enter your question", key="question")
        submitted = st.form_submit_button("Ask")

    if submitted:
        question = user_input.strip()
        if not question:
            st.warning("enter a question.")
        else:
            with st.spinner("cooking your ans"):
                try:
                    response = complete_answer(question)
                except Exception as exc:
                    st.error(f"Unable to generate a response: {exc}")
                else:
                    st.session_state.history.insert(
                        0,
                        {"question": question, "answer": response},
                    )

    if st.session_state.history:
        st.subheader("Conversation")
        for item in st.session_state.history:
            st.markdown(f"<div class='q'>Q: {item['question']}</div>", unsafe_allow_html=True)
            st.markdown(item["answer"])

        st.download_button(
            "Download conversation",
            data=export_bytes(st.session_state.history),
            file_name="ai_teaching_assistant.txt",
            mime="text/plain",
        )
def run_math_mastermind():
    st.set_page_config(page_title="Math Mastermind", layout="centered")
    st.title("Math Mastermind")
    st.write("Solve any math problem with detailed step-by-step explanations.")

    with st.expander("Examples"):
        st.markdown(
            '_ Algebra: Solve for x in 2x + 3 = 7_\n'
            '_ Calculus: Find the derivative of f(x) = x^2 sin(x)_\n'
            '_ Geometry: Calculate the area of a circle with radius 5_\n'
            '_ Probability: What is the probability of rolling a sum of 7 with two dice?_\n'
        )

    st.session_state.setdefault("history", [])
    st.session_state.setdefault("k", 0)

    c1, c2 = st.columns([1, 2])
    if c1.button("Clear"):
        st.session_state.history = []
        st.rerun()

    if st.session_state.history:
        c2.download_button("Export", export_txt(st.session_state.history), "Math_Mastermind_Solutions.txt", "text/plain")

    with st.form("math_form", clear_on_submit=True):
        q = st.text_area("Enter your math problem:", height=100, placeholder="Example: Solve x^2 - 4x + 4 = 0", key=f"q_{st.session_state.k}")
        a, b = st.columns([3, 1])
        solve = a.form_submit_button("Solve", use_container_width=True)
        level = b.selectbox("Level", ["Basic", "Intermediate", "Advanced"], index=1)

        if solve:
            if not q.strip(): st.warning("Enter a problem first.")
            else:
                with st.spinner("Solving..."):
                    answer = math_generate(q, level)
                    st.session_state.history.insert(0, {"q": q.strip(), "a": answer, "lvl": level})
                    st.session_state.k += 1
                    st.success("Solved!")

        if not st.session_state.history: return
    st.markdown("### 🧾 Solution History (Latest First)")
    st.markdown("""<style>
    .box{max-height:500px;overflow-y:auto;border:2px solid #4CAF50;padding:12px;background:#f7fbff;border-radius:10px}
    .q{font-weight:700;color:#2E7D32;margin-top:12px}
    .lvl{display:inline-block;background:#FF9800;color:#fff;padding:2px 8px;border-radius:12px;font-size:12px;margin-left:8px}
    .a{white-space:pre-wrap;color:#1B5E20;background:#fff;padding:10px;border-radius:8px;border-left:4px solid #4CAF50;margin:6px 0 14px}
    </style>""", unsafe_allow_html=True)

    html = '<div class="box">'
    for i, h in enumerate(st.session_state.history, 1):
        html += f'<div class="q">Q{i}: {h["q"]}<span class="lvl">{h["lvl"]}</span></div>'
        html += f'<div class="a">{h["a"]}</div>'
    st.markdown(html + "</div>", unsafe_allow_html=True)
def run_snap_explain():
    st.set_page_config(page_title="Snap & Explain", layout="centered")
    st.title("📸 Snap & Explain")
    st.info("Flow: Upload a photo → ask a question → the question is safety-checked → the AI explains the photo.")

    st.session_state.setdefault("history", [])

    with st.form("explain_form"):
        photo = st.file_uploader("Upload a photo (homework, diagram or object)", type=["png", "jpg", "jpeg"])
        question = st.text_area(
            "Your question",
            height=100,
            placeholder="Example: Solve this step by step.",
        )
        submit = st.form_submit_button("Explain")

    if submit:
        question = question.strip()

        if photo is None:
            st.warning("⚠️ Please upload a photo first.")
            return
        if not question:
            st.warning("⚠️ Please type a question about your photo.")
            return

        ok, reason = is_safe(question)
        if not ok:
            st.error(f"⚠️ Question blocked by the safety check ({reason}). "
                     "Ask about your homework, a diagram or an object.")
            return

        st.image(photo, caption="Your photo", width=350)
        with st.spinner("Looking at your photo..."):
            answer, err = explain_image(photo.getvalue(), question)

        if err:
            st.error(err)
            return

        st.session_state.history.append({"question": question, "answer": answer})

    if st.session_state.history:
        st.markdown("### Answers")
        for item in reversed(st.session_state.history):  # newest first
            st.markdown(f"**You:** {item['question']}")
            st.markdown(item["answer"])
            st.divider()

        text = "\n\n".join(f"Q: {h['question']}\nA: {h['answer']}" for h in st.session_state.history)
        st.download_button(
            "📥 Download Answers",
            text,
            "snap_and_explain_answers.txt",
            "text/plain",
        )
    
    
def main():
    st.sidebar.title("choose your model")
    opt = st.sidebar.selectbox("feature",["ai teaching assistant","math mastermind", "snap & explain"],
                                label_visibility = "collapsed")
    if opt == "ai teaching assistant":run_ai_teaching_assistant()
    elif opt == "math mastermind":run_math_mastermind()
    elif opt == "snap & explain":run_snap_explain()
if __name__ == "__main__":
    main()