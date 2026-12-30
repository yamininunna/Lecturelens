import streamlit as st
from faster_whisper import WhisperModel
import tempfile
import os
import json
import re
import time
from datetime import datetime
from google import genai

# ============================================================
# LECTURELENS — MULTILINGUAL AI LEARNING PLATFORM
# ============================================================

st.set_page_config(
    page_title="LectureLens | Knowledge Garden",
    page_icon="🌿",
    layout="wide",
    initial_sidebar_state="expanded"
)

# --------------------------------
# LOGIN SYSTEM
# --------------------------------

DEMO_EMAIL = "student@lecturelens.com"
DEMO_PASSWORD = "learn123"


def login_page():
    st.markdown("""
        <style>
        .stApp { background-color: #F7F5EC; }
        .login-title {
            text-align: center; color: #244B38;
            font-size: 42px; font-weight: bold;
        }
        .login-subtitle {
            text-align: center; color: #777; font-size: 17px;
        }
        </style>
    """, unsafe_allow_html=True)

    st.markdown("<br><br>", unsafe_allow_html=True)
    col1, col2, col3 = st.columns([1, 1.5, 1])
    with col2:
        st.markdown('<div class="login-title">🎓 LectureLens</div>', unsafe_allow_html=True)
        st.markdown('<div class="login-subtitle">Your Personal AI Learning Assistant</div>', unsafe_allow_html=True)
        st.markdown("<br>", unsafe_allow_html=True)
        st.markdown("### Welcome Back!")
        st.write("Login to continue your learning journey.")
        email = st.text_input("Email Address", placeholder="Enter your email")
        password = st.text_input("Password", type="password", placeholder="Enter your password")
        if st.button("Login →", use_container_width=True):
            if email.strip() and password.strip():
                st.session_state.logged_in = True
                st.session_state.user_email = email.strip()
                st.success("Login successful!")
                st.rerun()
            else:
                st.error("Please enter email and password.")
        st.markdown("---")
        st.caption("Demo Login Credentials")
        st.code("Email: student@lecturelens.com\nPassword: learn123")


if "logged_in" not in st.session_state:
    st.session_state.logged_in = False

if not st.session_state.logged_in:
    login_page()
    st.stop()

# ------------------------- THEME ----------------------------

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Playfair+Display:wght@600;700&display=swap');
:root {
    --forest: #183F35; --forest-light: #28594B; --cream: #F8F5EC;
    --sage: #E8EFE3; --orange: #E88B42; --ink: #203B32;
    --muted: #647568; --line: #E5E3D8;
}
.stApp { background: var(--cream); color: var(--ink); font-family: 'DM Sans', sans-serif; }
.block-container { max-width: 1250px; padding-top: 1.7rem; padding-bottom: 3rem; }
[data-testid="stSidebar"] { background: var(--forest); }
[data-testid="stSidebar"] * { color: #F8F5EC; }
[data-testid="stSidebar"] [data-testid="stRadio"] label { padding: 7px 9px; border-radius: 9px; }
.hero { background: var(--sage); border-left: 7px solid var(--orange); border-radius: 22px; padding: 30px 34px; margin-bottom: 22px; }
.hero h1 { color: var(--forest); font-family: 'Playfair Display', serif; font-size: clamp(30px, 4vw, 45px); margin: 0 0 8px 0; }
.hero p { color: #52675B; font-size: 16px; margin: 5px 0; }
.section-heading { color: var(--forest); font-family: 'Playfair Display', serif; font-size: 27px; margin: 20px 0 10px 0; }
.feature-card { background: #fff; border: 1px solid var(--line); border-radius: 17px; min-height: 165px; padding: 18px 10px; text-align: center; }
.feature-card .emoji { font-size: 29px; }
.feature-card h3 { color: var(--forest); font-size: 18px; margin: 8px 0; }
.feature-card p { color: var(--muted); font-size: 13px; margin: 0; }
div.stButton > button, div.stDownloadButton > button { border-radius: 11px; font-weight: 600; min-height: 42px; }
div.stButton > button { background: var(--orange); color: white; border: 0; }
div.stButton > button:hover { background: #C96E2D; color: white; border: 0; }
div.stDownloadButton > button { background: var(--forest); color: white; border: 0; }
div.stDownloadButton > button:hover { background: var(--forest-light); color: white; }
div[data-testid="stMetric"] { background: white; border: 1px solid var(--line); padding: 15px; border-radius: 15px; }
div[data-testid="stExpander"] { background: white; border: 1px solid var(--line); border-radius: 12px; }
.stTabs [data-baseweb="tab-list"] { gap: 8px; }
.stTabs [data-baseweb="tab"] { background: #EFEDE4; border-radius: 9px 9px 0 0; padding: 10px 16px; }
.small-note { color: var(--muted); font-size: 13px; }
</style>
""", unsafe_allow_html=True)

# ------------------------- CONSTANTS -------------------------

LANGUAGES = {
    "English": "en", "Telugu": "te", "Hindi": "hi", "Tamil": "ta",
    "Kannada": "kn", "Malayalam": "ml", "Bengali": "bn",
    "Marathi": "mr", "Urdu": "ur", "Spanish": "es"
}

PAGES = [
    "🏡 Home",
    "ℹ️ About Us",
    "✨ Features",
    "⚙️ How It Works",
    "🛠️ Services",
    "📩 Contact Us",
    "🎙️ Lecture Studio",
    "🌿 Knowledge Garden",
    "📚 Study Hub",
    "📊 Progress & History"
]

# ------------------------- SESSION STATE ---------------------

DEFAULTS = {
    "page": "🏡 Home", "transcript": "", "timestamped_transcript": "",
    "selected_language": "English", "translated_transcript": "",
    "bilingual_notes": "", "summary": "", "topics_data": None,
    "quiz_data": None, "flashcards": [], "history": [],
    "lecture_title": "", "audio_bytes": None, "audio_name": "",
    "quiz_submitted": False
}
for key, value in DEFAULTS.items():
    if key not in st.session_state:
        st.session_state[key] = value


@st.cache_resource
def load_model():
    return WhisperModel("tiny", device="cpu", compute_type="int8")


# ------------------------- AI HELPERS ------------------------

def get_client():
    api_key = st.secrets.get("GEMINI_API_KEY", "")
    if not api_key:
        raise ValueError("GEMINI_API_KEY is missing. Add it to .streamlit/secrets.toml.")
    return genai.Client(api_key=api_key)


def get_model_name():
    return st.secrets.get("GEMINI_MODEL", "gemini-3.5-flash-lite")


def ask_gemini(prompt, temperature=0.3):
    client = get_client()
    last_error = None
    for attempt in range(3):
        try:
            response = client.models.generate_content(
                model=get_model_name(), contents=prompt,
                config={"temperature": temperature}
            )
            if not response.text:
                raise ValueError("The AI returned an empty response.")
            return response.text.strip()
        except Exception as exc:
            last_error = exc
            if attempt < 2:
                time.sleep(2 ** (attempt + 1))
    raise RuntimeError(f"Gemini request failed: {last_error}")


def extract_json(text):
    cleaned = text.strip()
    cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned, flags=re.I)
    cleaned = re.sub(r"\s*```$", "", cleaned)
    start, end = cleaned.find("{"), cleaned.rfind("}")
    if start == -1 or end == -1:
        raise ValueError("AI response did not contain valid JSON.")
    return json.loads(cleaned[start:end + 1])


def chunk_text(text, size=9000):
    return [text[i:i + size] for i in range(0, len(text), size)]


def make_notes(transcript, language):
    chunks, partials = chunk_text(transcript), []
    progress = st.progress(0, text="Preparing lecture notes...")
    for index, chunk in enumerate(chunks):
        prompt = f"""
You are an expert academic note-making assistant.
Create accurate, detailed and student-friendly lecture notes in {language}.
Use the headings: Lecture Overview, Detailed Summary, Important Points,
Key Concepts, Important Definitions, Examples (only if present), Conclusion.
Use clear headings and bullet points. Preserve important information.
Do not invent facts. If a detail is unclear, say so.

LECTURE TRANSCRIPT:
{chunk}
"""
        partials.append(ask_gemini(prompt))
        progress.progress((index + 1) / (len(chunks) + 1),
                          text=f"Analysing section {index + 1}/{len(chunks)}")
    if len(partials) == 1:
        result = partials[0]
    else:
        result = ask_gemini(
            f"Combine these partial lecture notes into one coherent set of "
            f"complete notes in {language}. Remove repetition but preserve "
            f"all important information:\n\n" + "\n\n".join(partials)
        )
    progress.progress(1.0, text="Notes are ready!")
    return result


def translate_text(transcript, language):
    translated_chunks = []
    chunks = chunk_text(transcript)
    progress = st.progress(0, text=f"Translating into {language}...")
    for index, chunk in enumerate(chunks):
        translated_chunks.append(ask_gemini(f"""
Translate the following lecture transcript into {language}.
Keep technical terms accurate. Preserve meaning, speaker intent, examples,
numbers and names. Do not summarise or add information. Return only the
translation.

TEXT:
{chunk}
""", temperature=0.1))
        progress.progress((index + 1) / len(chunks),
                          text=f"Translated section {index + 1}/{len(chunks)}")
    return "\n\n".join(translated_chunks)


def make_knowledge_map(transcript, language):
    raw = ask_gemini(f"""
Analyse this lecture and return ONLY valid JSON.
Use this exact structure:
{{
 "title": "short lecture title",
 "topics": [{{"id":"t1","name":"topic name","description":"one or two sentence explanation"}}],
 "connections": [{{"from":"t1","to":"t2","label":"how they relate"}}]
}}
Create 5 to 9 important topics. Use IDs t1, t2, t3 etc.
Connections must refer to existing topic IDs. Use language: {language}.
Do not invent concepts absent from the transcript.

LECTURE:
{transcript[:18000]}
""")
    data = extract_json(raw)
    if not isinstance(data.get("topics"), list):
        raise ValueError("The AI did not return a topic list.")
    return data


def make_quiz(transcript, language, count=5):
    raw = ask_gemini(f"""
Create {count} multiple-choice questions based only on this lecture.
Return ONLY valid JSON in this format:
{{
 "questions": [{{
   "question":"question",
   "options":["option A","option B","option C","option D"],
   "answer":0,
   "explanation":"short explanation"
 }}]
}}
The answer is the zero-based index of the correct option.
Use language: {language}. Ensure exactly four options per question.
Do not make up facts.

LECTURE:
{transcript[:18000]}
""")
    data = extract_json(raw)
    questions = data.get("questions", [])
    valid = []
    for q in questions:
        if (isinstance(q.get("options"), list) and len(q["options"]) == 4
                and isinstance(q.get("answer"), int) and 0 <= q["answer"] < 4):
            valid.append(q)
    if not valid:
        raise ValueError("No valid quiz questions were generated.")
    return valid


def notes_to_pdf_bytes(title, notes):
    try:
        from reportlab.lib.pagesizes import A4
        from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
        from reportlab.lib.enums import TA_LEFT
        from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer
        from reportlab.lib.units import mm
        from xml.sax.saxutils import escape
        import io

        buffer = io.BytesIO()
        doc = SimpleDocTemplate(buffer, pagesize=A4, rightMargin=18*mm,
                                leftMargin=18*mm, topMargin=18*mm, bottomMargin=18*mm)
        styles = getSampleStyleSheet()
        heading = ParagraphStyle("LectureTitle", parent=styles["Title"],
                                  fontName="Helvetica-Bold", fontSize=18,
                                  leading=23, alignment=TA_LEFT, spaceAfter=12)
        body = ParagraphStyle("LectureBody", parent=styles["BodyText"],
                              fontName="Helvetica", fontSize=9.5,
                              leading=14, spaceAfter=7)
        story = [Paragraph(escape(title or "Lecture Notes"), heading)]
        for line in notes.splitlines():
            clean = line.strip()
            if not clean:
                story.append(Spacer(1, 4))
            elif clean.startswith("#"):
                story.append(Paragraph(f"<b>{escape(clean.lstrip('# ').strip())}</b>", body))
            elif clean.startswith(("-", "*")):
                story.append(Paragraph(f"&bull; {escape(clean[1:].strip())}", body))
            else:
                story.append(Paragraph(escape(clean), body))
        doc.build(story)
        return buffer.getvalue()
    except ImportError as exc:
        raise RuntimeError("PDF export needs reportlab. Run: pip install reportlab") from exc


def make_flashcards(transcript, language, count=8):
    raw = ask_gemini(f"""
Create up to {count} useful study flashcards from this lecture.
Return ONLY valid JSON:
{{
 "cards":[{{"front":"question or term","back":"answer or explanation"}}]
}}
Use language: {language}. Keep answers concise and accurate.
Do not invent information.

LECTURE:
{transcript[:18000]}
""")
    data = extract_json(raw)
    return [c for c in data.get("cards", []) if c.get("front") and c.get("back")]


# ------------------------- UI HELPERS ------------------------

def page_title(title, subtitle):
    st.markdown(f'<div class="section-heading">{title}</div>', unsafe_allow_html=True)
    st.caption(subtitle)


def require_transcript():
    if not st.session_state.transcript:
        st.info("First upload and transcribe a lecture in Lecture Studio.")
        return False
    return True


def save_history():
    entry = {
        "title": st.session_state.lecture_title or st.session_state.audio_name or "Untitled lecture",
        "date": datetime.now().strftime("%d %b %Y, %I:%M %p"),
        "has_transcript": bool(st.session_state.transcript),
        "has_notes": bool(st.session_state.summary)
    }
    history = st.session_state.history
    if not history or history[-1]["title"] != entry["title"] or history[-1]["date"] != entry["date"]:
        history.append(entry)
    st.session_state.history = history[-30:]


# ------------------------- SIDEBAR ---------------------------

with st.sidebar:
    st.markdown("# 🌿 LectureLens")
    st.caption("YOUR PERSONAL KNOWLEDGE GARDEN")
    st.markdown("---")
    st.markdown("### 🧭 Explore the Website")
    selected_page = st.radio(
        "Navigate", PAGES,
        index=PAGES.index(st.session_state.page) if st.session_state.page in PAGES else 0,
        label_visibility="collapsed"
    )
    st.session_state.page = selected_page
    st.markdown("---")
    st.markdown("### ✨ Learning Journey")
    st.write("🎧 Listen")
    st.write("🌍 Translate")
    st.write("🧠 Understand")
    st.write("📚 Remember")
    st.write("🌱 Master")
    st.markdown("---")
    st.caption("Made with 💚 for curious learners")
    if st.sidebar.button("🚪 Logout"):
        st.session_state.logged_in = False
        st.session_state.user_email = ""
        st.rerun()

# ------------------------- HEADER ----------------------------

st.markdown("""
<div class="hero">
  <h1>LectureLens 🌿</h1>
  <p><b>Your lectures deserve a second life.</b></p>
  <p>Listen, translate, understand and grow your knowledge — all in one learning space.</p>
</div>
""", unsafe_allow_html=True)

# ------------------------- HOME ------------------------------

if st.session_state.page == "🏡 Home":
    page_title("🌱 Welcome to your Knowledge Garden",
               "Turn every lecture into an opportunity to learn something deeply.")
    cols = st.columns(5)
    features = [
        ("🎧", "Listen", "Audio to text"),
        ("🌍", "Translate", "Learn in your language"),
        ("🧠", "Understand", "AI-powered notes"),
        ("🃏", "Remember", "Flashcards & quizzes"),
        ("🌿", "Master", "Track your progress")
    ]
    for col, item in zip(cols, features):
        with col:
            st.markdown(f"""
            <div class="feature-card">
              <div class="emoji">{item[0]}</div>
              <h3>{item[1]}</h3>
              <p>{item[2]}</p>
            </div>
            """, unsafe_allow_html=True)
    st.markdown("### 🚀 Quick actions")
    a, b, c = st.columns(3)
    with a:
        if st.button("🎙️ Start a new lecture", use_container_width=True):
            st.session_state.page = "🎙️ Lecture Studio"
            st.rerun()
    with b:
        if st.button("🌿 Explore Knowledge Garden", use_container_width=True):
            st.session_state.page = "🌿 Knowledge Garden"
            st.rerun()
    with c:
        if st.button("📚 Open Study Hub", use_container_width=True):
            st.session_state.page = "📚 Study Hub"
            st.rerun()
    st.markdown("### 📌 Your learning snapshot")
    m1, m2, m3 = st.columns(3)
    m1.metric("Lectures in this session", len(st.session_state.history))
    m2.metric("Transcript ready", "Yes" if st.session_state.transcript else "Not yet")
    m3.metric("Study notes ready", "Yes" if st.session_state.summary else "Not yet")
    if st.session_state.summary:
        with st.expander("✨ Continue your latest learning"):
            st.markdown(st.session_state.summary[:2500])
            if len(st.session_state.summary) > 2500:
                st.caption("Open Study Hub to view the complete notes.")

# ------------------------- ABOUT US --------------------------

elif st.session_state.page == "ℹ️ About Us":
    page_title("ℹ️ About LectureLens", "A learning space designed to make every lecture easier to revisit.")
    st.markdown("""
    <div class="hero">
      <h1>Learning should speak your language. 🌍</h1>
      <p>LectureLens is a multilingual AI learning assistant that transforms lecture recordings
      into useful study resources, helping learners listen, understand, revise and remember.</p>
    </div>
    """, unsafe_allow_html=True)
    left, right = st.columns(2)
    with left:
        st.subheader("Our vision")
        st.write("Make learning materials easier to access, understand and revise, regardless of the language a learner is most comfortable with.")
    with right:
        st.subheader("Our mission")
        st.write("Bring transcription, translation and AI-assisted study tools together in one simple learning workspace.")
    st.info("LectureLens is a student-built project prototype. AI-generated material should be reviewed against the original lecture.")

# ------------------------- FEATURES --------------------------

elif st.session_state.page == "✨ Features":
    page_title("✨ Explore the features", "One workspace, from lecture audio to active revision.")
    feature_details = [
        ("🎧", "Audio transcription", "Convert supported lecture audio into readable text with speech recognition."),
        ("🌍", "Multilingual translation", "Translate lecture transcripts and study notes into supported languages."),
        ("📝", "AI lecture notes", "Turn lecture content into structured summaries, key points and definitions."),
        ("🌿", "Knowledge Garden", "Explore key topics and visual connections between ideas from a lecture."),
        ("🎯", "Interactive quizzes", "Generate multiple-choice questions and check your understanding."),
        ("🃏", "Study flashcards", "Create quick question-and-answer cards for revision."),
        ("📄", "Study exports", "Download transcripts and notes for later study.")
    ]
    for start in range(0, len(feature_details), 2):
        cols = st.columns(2)
        for col, item in zip(cols, feature_details[start:start + 2]):
            with col:
                st.markdown(f"""
                <div class="feature-card">
                  <div class="emoji">{item[0]}</div>
                  <h3>{item[1]}</h3>
                  <p>{item[2]}</p>
                </div><br>
                """, unsafe_allow_html=True)

# ------------------------- HOW IT WORKS ----------------------

elif st.session_state.page == "⚙️ How It Works":
    page_title("⚙️ How LectureLens works", "A simple workflow to turn a recording into revision material.")
    steps = [
        ("01", "Upload", "Choose a supported lecture audio file in Lecture Studio."),
        ("02", "Transcribe", "Speech recognition converts the recording into text."),
        ("03", "Choose a language", "Translate the transcript when you want to study in another supported language."),
        ("04", "Generate study material", "Create structured notes, topic maps, quizzes and flashcards."),
        ("05", "Revise", "Review your material and download useful study files.")
    ]
    for number, heading, description in steps:
        with st.container(border=True):
            st.markdown(f"### {number} · {heading}")
            st.write(description)
    if st.button("🎙️ Open Lecture Studio", use_container_width=True):
        st.session_state.page = "🎙️ Lecture Studio"
        st.rerun()

# ------------------------- SERVICES --------------------------

elif st.session_state.page == "🛠️ Services":
    page_title("🛠️ Learning services", "AI-assisted tools available inside the LectureLens workspace.")
    services = [
        ("Lecture-to-text", "Readable transcripts from supported audio recordings."),
        ("Multilingual study support", "Transcript and note translation across the languages listed in the app."),
        ("Smart note-making", "Structured lecture overviews, summaries, concepts and definitions."),
        ("Revision toolkit", "Knowledge maps, quizzes, flashcards and practice questions.")
    ]
    for title, description in services:
        with st.container(border=True):
            st.markdown(f"### ✨ {title}")
            st.write(description)
    st.caption("Feature availability depends on a working audio-processing setup and Gemini API configuration.")

# ------------------------- CONTACT ---------------------------

elif st.session_state.page == "📩 Contact Us":
    page_title("📩 Contact LectureLens", "Questions or feedback about the learning experience?")
    st.write("Use this demo form to prepare a message about LectureLens.")
    with st.form("contact_form"):
        contact_name = st.text_input("Your name")
        contact_email = st.text_input("Your email")
        contact_message = st.text_area("Your message")
        submitted = st.form_submit_button("Submit feedback")
    if submitted:
        if contact_name.strip() and contact_email.strip() and contact_message.strip():
            st.success("Thank you! Your feedback has been captured for this demo session.")
            st.caption("Note: this prototype does not send emails or store form submissions in a database.")
        else:
            st.warning("Please complete all fields before submitting.")

# ------------------------- LECTURE STUDIO --------------------

elif st.session_state.page == "🎙️ Lecture Studio":
    page_title("🎙️ Lecture Studio",
               "Upload your class recording, transcribe it and create multilingual study material.")
    title_col, lang_col = st.columns([2, 1])
    with title_col:
        lecture_title = st.text_input("Lecture title", value=st.session_state.lecture_title,
                                      placeholder="Example: Introduction to Artificial Intelligence")
        st.session_state.lecture_title = lecture_title
    with lang_col:
        language = st.selectbox("Output language", list(LANGUAGES.keys()), index=0)
        st.session_state.selected_language = language
    audio = st.file_uploader("📁 Upload lecture audio",
                             type=["mp3", "wav", "m4a", "mpeg", "mpga", "webm"],
                             help="Supported audio formats: MP3, WAV, M4A and WEBM.")
    if audio:
        st.session_state.audio_bytes = audio.getvalue()
        st.session_state.audio_name = audio.name
        st.success(f"Uploaded: {audio.name}")
        st.audio(st.session_state.audio_bytes)
        left, right = st.columns(2)
        with left:
            if st.button("🎧 Transcribe lecture", use_container_width=True):
                temp_path = None
                try:
                    with st.spinner("Whisper is listening to your lecture..."):
                        suffix = os.path.splitext(audio.name)[1] or ".mp3"
                        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as temp:
                            temp.write(st.session_state.audio_bytes)
                            temp_path = temp.name
                        model = load_model()
                        segments, info = model.transcribe(
                            temp_path, language=LANGUAGES[language],
                            beam_size=1, vad_filter=True
                        )
                        segments = list(segments)
                        transcript = "".join(segment.text for segment in segments).strip()
                        timestamped_transcript = "\n".join(
                            f"[{int(segment.start // 60):02d}:{int(segment.start % 60):02d}] "
                            f"{segment.text.strip()}" for segment in segments
                        )
                        st.session_state.transcript = transcript
                        st.session_state.timestamped_transcript = timestamped_transcript
                        st.session_state.selected_language = language
                        st.session_state.translated_transcript = ""
                        st.session_state.summary = ""
                        st.session_state.topics_data = None
                        st.session_state.quiz_data = None
                        st.session_state.flashcards = []
                        st.session_state.quiz_submitted = False
                        save_history()
                    st.success("Transcription completed!")
                except Exception as exc:
                    st.error(f"Transcription failed: {exc}")
                finally:
                    if temp_path and os.path.exists(temp_path):
                        os.remove(temp_path)
        with right:
            if st.button("🌍 Translate transcript", use_container_width=True,
                         disabled=not bool(st.session_state.transcript)):
                try:
                    with st.spinner("Translating your lecture..."):
                        st.session_state.translated_transcript = translate_text(
                            st.session_state.transcript, language
                        )
                    st.success(f"Translated into {language}.")
                except Exception as exc:
                    st.error(str(exc))
    if st.session_state.transcript:
        st.markdown("---")
        tab1, tab2, tab3 = st.tabs(["📝 Original transcript", "⏱️ Timestamps", "🌍 Translated transcript"])
        with tab1:
            st.text_area("Transcript", st.session_state.transcript, height=260, key="transcript_view")
        with tab2:
            timed_text = st.session_state.timestamped_transcript or st.session_state.transcript
            st.text_area("Timestamped transcript", timed_text, height=300, key="timestamped_transcript_view")
            st.download_button("⬇️ Download timestamps", timed_text,
                               file_name="lecture_timestamps.txt", use_container_width=True)
            st.download_button("⬇️ Download original transcript", st.session_state.transcript,
                               file_name="lecture_transcript.txt", use_container_width=True)
        with tab3:
            if st.session_state.translated_transcript:
                st.text_area("Translation", st.session_state.translated_transcript,
                             height=260, key="translated_view")
                st.download_button("⬇️ Download translated transcript",
                                   st.session_state.translated_transcript,
                                   file_name="translated_transcript.txt", use_container_width=True)
            else:
                st.info("Click 'Translate transcript' after transcription to create this version.")
        st.markdown("### 🤖 Generate your study notes")
        source_choice = st.radio(
            "Create notes using", ["Original transcript", "Translated transcript"],
            horizontal=True, disabled=not bool(st.session_state.translated_transcript)
        )
        if st.button("✨ Generate complete lecture notes", use_container_width=True):
            source = (st.session_state.translated_transcript
                      if source_choice == "Translated transcript" and st.session_state.translated_transcript
                      else st.session_state.transcript)
            try:
                with st.spinner("Gemini is organising your lecture into study notes..."):
                    st.session_state.summary = make_notes(source, language)
                    save_history()
                st.success("Your lecture notes are ready!")
            except Exception as exc:
                st.error(f"Could not generate notes: {exc}")
        if st.session_state.summary:
            with st.expander("📚 Preview lecture notes", expanded=True):
                st.markdown(st.session_state.summary)
            st.download_button("⬇️ Download lecture notes (Markdown)", st.session_state.summary,
                               file_name="lecture_notes.md", use_container_width=True)
            try:
                pdf_data = notes_to_pdf_bytes(
                    st.session_state.lecture_title or "LectureLens Study Notes",
                    st.session_state.summary
                )
                st.download_button("📄 Download professional PDF", pdf_data,
                                   file_name="lecture_notes.pdf", mime="application/pdf",
                                   use_container_width=True)
            except Exception as pdf_error:
                st.caption(str(pdf_error))

# ------------------------- KNOWLEDGE GARDEN ------------------

elif st.session_state.page == "🌿 Knowledge Garden":
    page_title("🌿 Knowledge Garden",
               "Discover the important ideas in your lecture and how they connect.")
    if require_transcript():
        if st.button("🌱 Grow my Knowledge Garden", use_container_width=True):
            try:
                with st.spinner("Finding topics and relationships..."):
                    st.session_state.topics_data = make_knowledge_map(
                        st.session_state.translated_transcript or st.session_state.transcript,
                        st.session_state.selected_language
                    )
                st.success("Your topic garden has grown!")
            except Exception as exc:
                st.error(f"Could not build the topic map: {exc}")
        data = st.session_state.topics_data
        if data:
            st.subheader(data.get("title", "Your lecture topic map"))
            topics, connections = data.get("topics", []), data.get("connections", [])
            if topics:
                nodes, edges = [], []
                for topic in topics:
                    label = topic.get("name", "").replace('"', "'")
                    nodes.append(f'"{topic.get("id")}" [label="{label}"];')
                for edge in connections:
                    source, target = edge.get("from"), edge.get("to")
                    label = edge.get("label", "").replace('"', "'")
                    edges.append(f'"{source}" -> "{target}" [label="{label}"];')
                graph = """
                digraph KnowledgeGarden {
                    graph [bgcolor="transparent", rankdir="LR", nodesep="0.55", ranksep="0.8"];
                    node [shape=box, style="rounded,filled", fillcolor="#E8EFE3",
                          color="#28594B", fontname="Arial", fontsize=11,
                          fontcolor="#183F35", margin="0.18,0.12"];
                    edge [color="#E88B42", fontname="Arial", fontsize=9,
                          fontcolor="#647568", arrowsize=0.7];
                """ + "\n".join(nodes + edges) + "\n}"
                st.graphviz_chart(graph, use_container_width=True)
                st.markdown("### 🌱 Explore each topic")
                topic_cols = st.columns(2)
                for index, topic in enumerate(topics):
                    with topic_cols[index % 2]:
                        with st.expander(f"🌿 {topic.get('name', 'Topic')}"):
                            st.write(topic.get("description", ""))
                if connections:
                    st.markdown("### 🔗 Topic connections")
                    for edge in connections:
                        st.write(f"**{edge.get('from')} → {edge.get('to')}** — {edge.get('label', 'Related concepts')}")
        else:
            st.info("Generate your Knowledge Garden to see a visual map of lecture concepts.")

# ------------------------- STUDY HUB -------------------------

elif st.session_state.page == "📚 Study Hub":
    page_title("📚 Study Hub",
               "Revise your lecture with notes, practice questions and flip-style flashcards.")
    if require_transcript():
        tabs = st.tabs(["📖 Notes", "🎯 Quiz Mode", "🃏 Flashcards", "✍️ Revision Questions"])
        with tabs[0]:
            if st.session_state.summary:
                st.markdown(st.session_state.summary)
                bilingual_language = st.selectbox(
                    "Create a translated version of these notes",
                    [name for name in LANGUAGES if name != st.session_state.selected_language],
                    key="bilingual_notes_language"
                )
                if st.button("🌐 Generate bilingual notes"):
                    try:
                        with st.spinner("Translating study notes..."):
                            st.session_state.bilingual_notes = translate_text(
                                st.session_state.summary, bilingual_language
                            )
                        st.success("Translated notes are ready.")
                    except Exception as exc:
                        st.error(f"Could not translate notes: {exc}")
                if st.session_state.get("bilingual_notes"):
                    st.markdown("### 🌍 Translated study notes")
                    st.markdown(st.session_state.bilingual_notes)
                st.download_button("⬇️ Download notes (Markdown)", st.session_state.summary,
                                   file_name="lecture_notes.md")
                try:
                    pdf_data = notes_to_pdf_bytes(
                        st.session_state.lecture_title or "LectureLens Study Notes",
                        st.session_state.summary
                    )
                    st.download_button("📄 Download PDF", pdf_data,
                                       file_name="lecture_notes.pdf", mime="application/pdf")
                except Exception as pdf_error:
                    st.caption(str(pdf_error))
            else:
                st.info("Generate notes from Lecture Studio first.")
        with tabs[1]:
            st.markdown("### 🎯 Test your understanding")
            quiz_count = st.slider("Number of questions", 3, 10, 5)
            if st.button("✨ Generate a new quiz"):
                try:
                    with st.spinner("Creating questions from your lecture..."):
                        st.session_state.quiz_data = make_quiz(
                            st.session_state.translated_transcript or st.session_state.transcript,
                            st.session_state.selected_language, quiz_count
                        )
                        st.session_state.quiz_submitted = False
                        st.session_state.pop("quiz_answers", None)
                    st.success("Quiz is ready!")
                except Exception as exc:
                    st.error(f"Quiz generation failed: {exc}")
            questions = st.session_state.quiz_data
            if questions:
                with st.form("lecture_quiz"):
                    answers = {}
                    for i, question in enumerate(questions):
                        st.markdown(f"**Q{i + 1}. {question.get('question', '')}**")
                        answers[i] = st.radio(
                            f"Choose your answer for question {i + 1}",
                            question["options"], index=None, key=f"quiz_q_{i}",
                            label_visibility="collapsed"
                        )
                    submitted = st.form_submit_button("Check my answers")
                if submitted:
                    st.session_state.quiz_answers = answers
                    st.session_state.quiz_submitted = True
                if st.session_state.quiz_submitted:
                    answers = st.session_state.get("quiz_answers", {})
                    score = 0
                    for i, question in enumerate(questions):
                        chosen = answers.get(i)
                        correct = question["options"][question["answer"]]
                        if chosen == correct:
                            score += 1
                            st.success(f"Q{i + 1}: Correct!")
                        else:
                            st.error(f"Q{i + 1}: Correct answer: {correct}")
                        st.caption(question.get("explanation", ""))
                    st.metric("Your score", f"{score} / {len(questions)}")
                    if st.button("Try quiz again"):
                        st.session_state.quiz_submitted = False
                        st.session_state.pop("quiz_answers", None)
                        st.rerun()
        with tabs[2]:
            st.markdown("### 🃏 Recall and remember")
            if st.button("✨ Create flashcards"):
                try:
                    with st.spinner("Preparing your flashcards..."):
                        st.session_state.flashcards = make_flashcards(
                            st.session_state.translated_transcript or st.session_state.transcript,
                            st.session_state.selected_language
                        )
                    st.success(f"{len(st.session_state.flashcards)} flashcards created.")
                except Exception as exc:
                    st.error(f"Flashcard generation failed: {exc}")
            if st.session_state.flashcards:
                st.caption("Select a card to reveal its answer.")
                for index, card in enumerate(st.session_state.flashcards):
                    with st.expander(f"🃏 Card {index + 1}: {card['front']}"):
                        st.markdown("**Answer**")
                        st.write(card["back"])
            else:
                st.info("Create flashcards to start revising.")
        with tabs[3]:
            st.markdown("### ✍️ Practice descriptive questions")
            if st.button("✨ Generate revision questions"):
                try:
                    with st.spinner("Preparing revision questions..."):
                        raw_questions = ask_gemini(f"""
Create 8 short-answer and long-answer revision questions based only on this lecture.
Use language: {st.session_state.selected_language}.
Return numbered questions only. Do not include answers.
LECTURE:
{(st.session_state.translated_transcript or st.session_state.transcript)[:18000]}
""")
                    st.session_state.revision_questions = raw_questions
                except Exception as exc:
                    st.error(f"Could not create revision questions: {exc}")
            if st.session_state.get("revision_questions"):
                st.markdown(st.session_state.revision_questions)
                st.download_button("⬇️ Download revision questions",
                                   st.session_state.revision_questions,
                                   file_name="revision_questions.txt")

# ------------------------- PROGRESS & HISTORY ----------------

elif st.session_state.page == "📊 Progress & History":
    page_title("📊 Progress & History",
               "A simple record of your learning activity in this app session.")
    h1, h2, h3 = st.columns(3)
    h1.metric("Lectures processed", len(st.session_state.history))
    h2.metric("Transcript available", "Yes" if st.session_state.transcript else "No")
    h3.metric("Notes created", "Yes" if st.session_state.summary else "No")
    st.markdown("### 🕘 Recent activity")
    if st.session_state.history:
        for item in reversed(st.session_state.history):
            with st.container(border=True):
                st.markdown(f"**🎧 {item['title']}**")
                st.caption(item["date"])
                status = []
                if item["has_transcript"]:
                    status.append("Transcript ready")
                if item["has_notes"]:
                    status.append("Notes ready")
                st.write(" · ".join(status) if status else "Activity recorded")
    else:
        st.info("Your lecture activity will appear here after you transcribe a recording.")
    st.caption("Note: this version stores history in the current Streamlit session. Persistent accounts and cloud storage are not configured.")

# ------------------------- FOOTER ----------------------------

st.markdown("---")
st.markdown(
    "<p style='text-align:center;color:#647568;font-size:13px;'>"
    "🌿 LectureLens · Listen deeply. Understand clearly. Learn continuously."
    "</p>",
    unsafe_allow_html=True
)
