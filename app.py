
import os
import json
import base64
import mimetypes
import uuid

import cv2
import streamlit as st
from dotenv import load_dotenv
from groq import Groq
from tavily import TavilyClient
from video_processor import extract_video_frames


# =========================================================
# CONFIGURATION
# =========================================================

load_dotenv()

GROQ_API_KEY = os.getenv("GROQ_API_KEY")
TAVILY_API_KEY = os.getenv("TAVILY_API_KEY")

TEXT_MODEL = "openai/gpt-oss-20b"
VISION_MODEL = "qwen/qwen3.8-27b"
AUDIO_MODEL = "whisper-large-v3"

HISTORY_FILE = "chat_history.json"
IMAGE_FOLDER = "uploads/images"
VIDEO_FOLDER = "uploads/videos"
AUDIO_FOLDER = "uploads/audio"

for folder in (IMAGE_FOLDER, VIDEO_FOLDER, AUDIO_FOLDER):
    os.makedirs(folder, exist_ok=True)

st.set_page_config(
    page_title="Multimodal AI | Intelligent Workspace",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded"
)

if not GROQ_API_KEY:
    st.error("Groq API key not found. Please configure GROQ_API_KEY in .env.")
    st.stop()

client = Groq(api_key=GROQ_API_KEY)
tavily_client = TavilyClient(api_key=TAVILY_API_KEY) if TAVILY_API_KEY else None


# =========================================================
# PROFESSIONAL UI DESIGN
# =========================================================

st.markdown("""
<style>

/* Main application */
.stApp {
    background: #f5f7fc;
    color: #17233d;
    font-family: 'Inter', sans-serif;
}

.block-container {
    max-width: 1180px;
    padding-top: 2rem;
    padding-bottom: 7rem;
}

/* Sidebar */
[data-testid="stSidebar"] {
    background: #101a30;
    border-right: 1px solid #253550;
}

[data-testid="stSidebar"] * {
    color: #e8efff;
}

[data-testid="stSidebar"] h1,
[data-testid="stSidebar"] h2,
[data-testid="stSidebar"] h3 {
    color: #ffffff;
}

[data-testid="stSidebar"] [data-testid="stVerticalBlock"] {
    gap: 0.8rem;
}

/* Sidebar cards */
.side-brand {
    padding: 12px 4px 25px 4px;
    border-bottom: 1px solid #293853;
    margin-bottom: 20px;
}

.side-brand-title {
    font-size: 21px;
    font-weight: 800;
    letter-spacing: 1px;
    color: #ffffff;
}

.side-brand-sub {
    font-size: 10px;
    letter-spacing: 3px;
    color: #8ca8d8;
    margin-top: 5px;
}

.side-section {
    font-size: 12px;
    color: #8fa7cf;
    font-weight: 700;
    letter-spacing: 1.5px;
    margin-top: 12px;
}

.status-card {
    background: #1a2944;
    border: 1px solid #2c4163;
    border-radius: 10px;
    padding: 12px;
    font-size: 12px;
    margin: 5px 0;
}

.status-dot {
    color: #45d6a0;
    font-size: 13px;
    margin-right: 7px;
}

.model-card {
    background: #1a2944;
    border: 1px solid #2c4163;
    border-radius: 10px;
    padding: 12px;
    margin: 6px 0;
}

.model-label {
    color: #91a9d0;
    font-size: 9px;
    letter-spacing: 1px;
    margin-bottom: 6px;
}

.model-value {
    color: #ffffff;
    font-size: 11px;
    font-weight: 600;
    overflow-wrap: anywhere;
}

/* Hero */
.hero {
    position: relative;
    overflow: hidden;
    background: linear-gradient(120deg, #101d39 0%, #164b91 55%, #3979ed 100%);
    border-radius: 22px;
    padding: 42px 42px;
    margin-bottom: 25px;
    box-shadow: 0 15px 35px rgba(30, 75, 145, 0.16);
}

.hero-eyebrow {
    color: #a9ceff;
    font-size: 10px;
    letter-spacing: 3px;
    font-weight: 800;
    margin-bottom: 17px;
}

.hero h1 {
    color: #ffffff;
    font-size: 37px;
    line-height: 1.2;
    font-weight: 800;
    margin: 0 0 14px 0;
}

.hero h1 span {
    color: #a9d1ff;
}

.hero p {
    color: #e0ebff;
    font-size: 14px;
    line-height: 1.8;
    max-width: 720px;
    margin-bottom: 0;
}

.hero-pill {
    display: inline-block;
    background: rgba(255,255,255,0.13);
    border: 1px solid rgba(255,255,255,0.25);
    padding: 7px 13px;
    border-radius: 30px;
    color: #ffffff;
    font-size: 10px;
    margin-top: 22px;
}

/* Feature cards */
.feature-card {
    background: #ffffff;
    border: 1px solid #e5eaf3;
    border-radius: 15px;
    text-align: center;
    padding: 19px 8px;
    min-height: 115px;
    box-shadow: 0 4px 15px rgba(24, 45, 80, 0.035);
}

.feature-icon {
    font-size: 23px;
    margin-bottom: 8px;
}

.feature-name {
    color: #234b91;
    font-size: 11px;
    font-weight: 800;
    letter-spacing: 1px;
}

.feature-desc {
    color: #8290a5;
    font-size: 10px;
    margin-top: 5px;
}

/* Section headings */
.section-title {
    font-size: 23px;
    font-weight: 800;
    color: #17233d;
    margin: 30px 0 5px 0;
}

.section-subtitle {
    color: #8290a5;
    font-size: 12px;
    margin-bottom: 18px;
}

/* Welcome card */
.welcome-card {
    background: #ffffff;
    border: 1px solid #e5eaf3;
    border-radius: 18px;
    padding: 48px 20px;
    text-align: center;
    margin: 15px 0 25px 0;
}

.welcome-icon {
    font-size: 37px;
    margin-bottom: 12px;
}

.welcome-title {
    color: #1c2d4a;
    font-size: 18px;
    font-weight: 750;
    margin-bottom: 9px;
}

.welcome-text {
    color: #8290a5;
    font-size: 12px;
    line-height: 1.7;
}

/* Media cards */
.media-card {
    background: #ffffff;
    border: 1px solid #e5eaf3;
    border-radius: 15px;
    padding: 18px;
    margin: 15px 0;
}

/* Chat messages */
[data-testid="stChatMessage"] {
    background: #ffffff;
    border: 1px solid #e7ebf3;
    border-radius: 15px;
    padding: 17px;
    margin-bottom: 13px;
    box-shadow: 0 3px 12px rgba(25, 45, 80, 0.025);
}

[data-testid="stChatMessage"] p {
    line-height: 1.75;
}

/* Chat input */
[data-testid="stChatInput"] {
    background: #ffffff;
}

[data-testid="stChatInput"] textarea {
    font-size: 14px;
}

/* Buttons */
.stButton > button {
    border-radius: 9px;
    font-weight: 600;
    border: 1px solid #dce5f3;
    transition: 0.2s ease;
}

.stButton > button:hover {
    border-color: #3979ed;
    color: #2862c5;
}

/* Footer */
.app-footer {
    text-align: center;
    padding: 24px 10px;
    margin-top: 35px;
    border-top: 1px solid #e3e8f1;
    color: #8793a7;
    font-size: 11px;
    line-height: 1.8;
}

/* Responsive */
@media (max-width: 768px) {
    .hero {
        padding: 28px 22px;
    }

    .hero h1 {
        font-size: 27px;
    }

    .block-container {
        padding-left: 15px;
        padding-right: 15px;
    }
}

</style>
""", unsafe_allow_html=True)


# =========================================================
# CHAT HISTORY
# =========================================================

def load_chat_history():
    if os.path.exists(HISTORY_FILE):
        try:
            with open(HISTORY_FILE, "r", encoding="utf-8") as file:
                data = json.load(file)
                return data if isinstance(data, list) else []
        except (json.JSONDecodeError, OSError):
            return []
    return []


def save_chat_history(messages):
    with open(HISTORY_FILE, "w", encoding="utf-8") as file:
        json.dump(messages, file, indent=4, ensure_ascii=False)


# =========================================================
# IMAGE AND VIDEO HELPERS
# =========================================================

def encode_image(image_bytes, mime_type):
    encoded = base64.b64encode(image_bytes).decode("utf-8")
    return f"data:{mime_type};base64,{encoded}"


def encode_video_frame(frame_path):
    frame = cv2.imread(frame_path)

    if frame is None:
        raise ValueError(f"Could not read video frame: {frame_path}")

    height, width = frame.shape[:2]
    max_width = 768

    if width > max_width:
        new_height = int(height * max_width / width)
        frame = cv2.resize(frame, (max_width, new_height))

    success, buffer = cv2.imencode(
        ".jpg",
        frame,
        [cv2.IMWRITE_JPEG_QUALITY, 75]
    )

    if not success:
        raise ValueError("Could not encode video frame.")

    return encode_image(buffer.tobytes(), "image/jpeg")


# =========================================================
# GROQ TEXT MODEL
# =========================================================

def ask_text_model(messages):
    response = client.chat.completions.create(
        model=TEXT_MODEL,
        messages=messages,
        max_completion_tokens=1500
    )

    return response.choices[0].message.content or "I could not generate a response."


# =========================================================
# IMAGE AND VIDEO ANALYSIS
# =========================================================

def ask_vision_model(prompt, image_data_urls):
    content = [{"type": "text", "text": prompt}]

    for image_url in image_data_urls:
        content.append({
            "type": "image_url",
            "image_url": {"url": image_url}
        })

    messages = [
        {
            "role": "system",
            "content": (
                "You are a helpful multimodal assistant. Analyze supplied "
                "images or video frames carefully. Answer only from visible "
                "evidence. If something is unclear, say so. Do not invent details."
            )
        },
        {"role": "user", "content": content}
    ]

    response = client.chat.completions.create(
        model=VISION_MODEL,
        messages=messages,
        max_completion_tokens=1500
    )

    return response.choices[0].message.content or "I could not analyze the media."


# =========================================================
# AUDIO TRANSCRIPTION
# =========================================================

def transcribe_audio(audio_bytes, filename):
    response = client.audio.transcriptions.create(
        file=(filename, audio_bytes),
        model=AUDIO_MODEL,
        response_format="json",
        temperature=0.0
    )

    return response.text or ""


# =========================================================
# TAVILY LIVE WEB SEARCH
# =========================================================

def should_use_web_search(prompt):
    keywords = [
        "latest", "current", "currently", "today", "tonight",
        "right now", "at present", "recent", "recently",
        "this week", "this month", "this year", "breaking",
        "news", "headlines", "trend", "trends", "updates",
        "update", "current affairs", "latest version",
        "who is the cm", "who is cm", "chief minister",
        "prime minister", "president of", "2026"
    ]

    prompt_lower = prompt.lower()
    return any(word in prompt_lower for word in keywords)


def ask_web_search_model(prompt, previous_messages=None):
    if tavily_client is None:
        raise RuntimeError(
            "Tavily API key missing. Add TAVILY_API_KEY to .env."
        )

    lower_prompt = prompt.lower()

    news_query = any(word in lower_prompt for word in [
        "news", "headlines", "breaking", "current affairs"
    ])

    options = {
        "query": prompt,
        "search_depth": "advanced",
        "max_results": 5
    }

    if news_query:
        options["topic"] = "news"
        options["time_range"] = "week"

    search_data = tavily_client.search(**options)
    results = search_data.get("results", [])

    if not results:
        return "I could not find useful web results. Please try another query."

    source_context = []
    source_links = []

    for number, item in enumerate(results, start=1):
        title = item.get("title") or f"Source {number}"
        url = item.get("url", "")
        snippet = item.get("content", "")

        source_context.append(
            f"Source {number}: {title}\nURL: {url}\nDetails: {snippet}"
        )

        if url:
            source_links.append(f"- [{title}]({url})")

    messages = [{
        "role": "system",
        "content": (
            "Answer using the live web search results provided. Do not make "
            "up current facts. If sources are unclear or disagree, explain that. "
            "Answer in the same language as the user."
        )
    }]

    if previous_messages:
        for old in previous_messages[-4:]:
            if old.get("role") in ("user", "assistant"):
                messages.append({
                    "role": old["role"],
                    "content": str(old.get("content", ""))[:2000]
                })

    context_text = "\n\n".join(source_context)

    messages.append({
        "role": "user",
        "content": (
            f"Question: {prompt}\n\n"
            f"Live search results:\n{context_text}\n\n"
            "Give a clear answer based on these results. Do not add a sources "
            "section; the application will display the links."
        )
    })

    response = client.chat.completions.create(
        model=TEXT_MODEL,
        messages=messages,
        max_completion_tokens=1500
    )

    answer = response.choices[0].message.content or "I could not summarize the search results."

    if source_links:
        answer += "\n\n### Sources\n" + "\n".join(source_links)

    return answer


# =========================================================
# SESSION STATE
# =========================================================

if "messages" not in st.session_state:
    st.session_state.messages = load_chat_history()

if "active_image" not in st.session_state:
    st.session_state.active_image = None

if "active_image_name" not in st.session_state:
    st.session_state.active_image_name = None

if "active_video_frames" not in st.session_state:
    st.session_state.active_video_frames = []

if "active_video_name" not in st.session_state:
    st.session_state.active_video_name = None

if "active_video_path" not in st.session_state:
    st.session_state.active_video_path = None


# =========================================================
# SIDEBAR
# =========================================================

with st.sidebar:

    st.markdown("""
    <div class="side-brand">
        <div class="side-brand-title">🤖 MULTIMODAL AI</div>
        <div class="side-brand-sub">INTELLIGENT WORKSPACE</div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown('<div class="side-section">WORKSPACE STATUS</div>', unsafe_allow_html=True)

    st.markdown("""
    <div class="status-card">
        <span class="status-dot">●</span> Groq AI Connected
    </div>
    """, unsafe_allow_html=True)

    if tavily_client:
        st.markdown("""
        <div class="status-card">
            <span class="status-dot">●</span> Tavily Search Connected
        </div>
        """, unsafe_allow_html=True)
    else:
        st.warning("Tavily API key not configured")

    st.markdown('<div class="side-section">AI MODEL CONFIGURATION</div>', unsafe_allow_html=True)

    st.markdown(f"""
    <div class="model-card">
        <div class="model-label">TEXT MODEL</div>
        <div class="model-value">{TEXT_MODEL}</div>
    </div>
    <div class="model-card">
        <div class="model-label">VISION MODEL</div>
        <div class="model-value">{VISION_MODEL}</div>
    </div>
    <div class="model-card">
        <div class="model-label">AUDIO MODEL</div>
        <div class="model-value">{AUDIO_MODEL}</div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown('<div class="side-section">CHAT MANAGEMENT</div>', unsafe_allow_html=True)

    st.caption("Your conversation history and uploaded media are stored locally.")

    if st.button("🗑️ Clear Conversation", use_container_width=True):
        st.session_state.messages = []
        st.session_state.active_image = None
        st.session_state.active_image_name = None
        st.session_state.active_video_frames = []
        st.session_state.active_video_name = None
        st.session_state.active_video_path = None

        save_chat_history([])
        st.rerun()

    st.markdown("---")
    st.caption("POWERED BY")
    st.caption("Groq · Tavily · Streamlit · Python")


# =========================================================
# MAIN HERO SECTION
# =========================================================

st.markdown("""
<div class="hero">
    <div class="hero-eyebrow">INTELLIGENT MULTIMODAL AI PLATFORM</div>
    <h1>
        Intelligence Beyond Text.<br>
        <span>Multiple Modalities.</span>
    </h1>
    <p>
        Experience intelligent conversations with text, images, videos and audio.
        Analyze visual content, transcribe speech and access real-time information
        — all in one unified AI workspace.
    </p>
    <div class="hero-pill">✦ MULTIMODAL INTELLIGENCE · REAL-TIME WEB SEARCH</div>
</div>
""", unsafe_allow_html=True)


# =========================================================
# FEATURE CARDS
# =========================================================

feature_columns = st.columns(5)

features = [
    ("💬", "TEXT", "AI Conversations"),
    ("🖼️", "IMAGE", "Visual Analysis"),
    ("🎬", "VIDEO", "Video Insights"),
    ("🎧", "AUDIO", "Speech Transcription"),
    ("🌐", "WEB", "Live Search")
]

for column, feature in zip(feature_columns, features):
    icon, name, description = feature

    with column:
        st.markdown(f"""
        <div class="feature-card">
            <div class="feature-icon">{icon}</div>
            <div class="feature-name">{name}</div>
            <div class="feature-desc">{description}</div>
        </div>
        """, unsafe_allow_html=True)


# =========================================================
# CHAT WORKSPACE HEADING
# =========================================================

st.markdown("""
<div class="section-title">💬 AI Conversation</div>
<div class="section-subtitle">
    Your intelligent assistant is ready. Start chatting or upload your media.
</div>
""", unsafe_allow_html=True)


# =========================================================
# ACTIVE IMAGE / VIDEO PREVIEW
# =========================================================

if st.session_state.active_image:

    st.markdown("""
    <div class="media-card">
        <b>📷 Active Image</b>
        <div style="color:#8290a5;font-size:12px;margin-top:5px;">
            Image ready for AI visual analysis
        </div>
    </div>
    """, unsafe_allow_html=True)

    st.caption(st.session_state.active_image_name or "Uploaded image")

    image_bytes = base64.b64decode(
        st.session_state.active_image.split(",", 1)[1]
    )

    st.image(image_bytes, width=450)

elif st.session_state.active_video_frames:

    st.markdown("""
    <div class="media-card">
        <b>🎬 Active Video</b>
        <div style="color:#8290a5;font-size:12px;margin-top:5px;">
            Video ready for AI analysis
        </div>
    </div>
    """, unsafe_allow_html=True)

    st.caption(st.session_state.active_video_name or "Uploaded video")

    if (
        st.session_state.active_video_path
        and os.path.exists(st.session_state.active_video_path)
    ):
        st.video(st.session_state.active_video_path)

    st.success(
        f"Video ready for analysis "
        f"({len(st.session_state.active_video_frames)} frames selected)."
    )


if st.session_state.active_image or st.session_state.active_video_frames:

    if st.button("✕ Remove Active Media"):
        st.session_state.active_image = None
        st.session_state.active_image_name = None
        st.session_state.active_video_frames = []
        st.session_state.active_video_name = None
        st.session_state.active_video_path = None
        st.rerun()


# =========================================================
# CHAT HISTORY DISPLAY
# =========================================================

if not st.session_state.messages:

    st.markdown("""
    <div class="welcome-card">
        <div class="welcome-icon">✨</div>
        <div class="welcome-title">Welcome to your AI workspace</div>
        <div class="welcome-text">
            Ask anything, upload an image, analyze a video,<br>
            or convert spoken audio into text.
        </div>
    </div>
    """, unsafe_allow_html=True)

else:

    for message in st.session_state.messages:
        with st.chat_message(message.get("role", "assistant")):
            st.markdown(message.get("content", ""))


# =========================================================
# CHAT INPUT
# =========================================================

submission = st.chat_input(
    "Message your AI assistant or attach a file...",
    accept_file=True,
    file_type=[
        "jpg", "jpeg", "png", "webp",
        "mp4", "mov", "avi", "mkv", "webm",
        "mp3", "wav", "m4a", "ogg", "flac", "mpga", "mpeg"
    ]
)


# =========================================================
# PROCESS USER SUBMISSION
# =========================================================

if submission:

    prompt = (submission.text or "").strip()
    uploaded_files = submission.files or []

    if len(uploaded_files) > 1:
        st.error("Please upload only one file at a time.")
        st.stop()

    try:

        audio_transcript = None
        audio_filename = None
        media_type = None

        # -------------------------------------------------
        # FILE UPLOAD
        # -------------------------------------------------

        if uploaded_files:

            uploaded_file = uploaded_files[0]
            filename = uploaded_file.name
            extension = os.path.splitext(filename)[1].lower()
            file_id = uuid.uuid4().hex
            file_bytes = uploaded_file.getvalue()

            # IMAGE
            if extension in (".jpg", ".jpeg", ".png", ".webp"):

                if len(file_bytes) > 20 * 1024 * 1024:
                    raise ValueError("Image size must be below 20 MB.")

                mime_type = mimetypes.guess_type(filename)[0]

                if mime_type not in ("image/jpeg", "image/png", "image/webp"):
                    raise ValueError("Unsupported image format.")

                image_path = os.path.join(
                    IMAGE_FOLDER,
                    file_id + extension
                )

                with open(image_path, "wb") as file:
                    file.write(file_bytes)

                st.session_state.active_image = encode_image(
                    file_bytes,
                    mime_type
                )

                st.session_state.active_image_name = filename
                st.session_state.active_video_frames = []
                st.session_state.active_video_name = None
                st.session_state.active_video_path = None

                media_type = "image"

                if not prompt:
                    prompt = "Please describe this image in detail."

            # VIDEO
            elif extension in (".mp4", ".mov", ".avi", ".mkv", ".webm"):

                if len(file_bytes) > 100 * 1024 * 1024:
                    raise ValueError("Video size must be below 100 MB.")

                video_path = os.path.join(
                    VIDEO_FOLDER,
                    file_id + extension
                )

                with open(video_path, "wb") as file:
                    file.write(file_bytes)

                frame_folder = os.path.join(
                    VIDEO_FOLDER,
                    file_id + "_frames"
                )

                with st.spinner("🎬 Processing video and extracting frames..."):

                    result = extract_video_frames(
                        video_path,
                        frame_folder,
                        frame_interval=2
                    )

                    frame_paths = result.get("frames", [])

                    if not frame_paths:
                        raise ValueError(
                            "No frames could be extracted from this video."
                        )

                    if len(frame_paths) > 2:
                        selected_paths = [
                            frame_paths[0],
                            frame_paths[-1]
                        ]
                    else:
                        selected_paths = frame_paths

                    st.session_state.active_video_frames = [
                        encode_video_frame(path)
                        for path in selected_paths
                    ]

                st.session_state.active_video_name = filename
                st.session_state.active_video_path = video_path
                st.session_state.active_image = None
                st.session_state.active_image_name = None

                media_type = "video"

                if not prompt:
                    prompt = "Please analyze this video and describe what is happening."

            # AUDIO
            elif extension in (
                ".mp3", ".wav", ".m4a", ".ogg",
                ".flac", ".mpga", ".mpeg"
            ):

                if len(file_bytes) > 25 * 1024 * 1024:
                    raise ValueError("Audio size must be below 25 MB.")

                audio_path = os.path.join(
                    AUDIO_FOLDER,
                    file_id + extension
                )

                with open(audio_path, "wb") as file:
                    file.write(file_bytes)

                audio_filename = filename

                with st.spinner("🎧 Transcribing your audio..."):

                    audio_transcript = transcribe_audio(
                        file_bytes,
                        filename
                    )

                st.session_state.active_image = None
                st.session_state.active_image_name = None
                st.session_state.active_video_frames = []
                st.session_state.active_video_name = None
                st.session_state.active_video_path = None

                media_type = "audio"

            else:
                raise ValueError("Unsupported file type.")

        # -------------------------------------------------
        # AUDIO TRANSCRIPTION RESULT
        # -------------------------------------------------

        if audio_transcript is not None:

            st.session_state.messages.append({
                "role": "user",
                "content": f"🎧 Uploaded audio: {audio_filename}"
            })

            transcript_text = (
                audio_transcript.strip()
                or "No clear speech was detected in this audio."
            )

            transcript_message = (
                f"### 🎧 Audio Transcription\n\n{transcript_text}"
            )

            st.session_state.messages.append({
                "role": "assistant",
                "content": transcript_message
            })

            save_chat_history(st.session_state.messages)
            st.rerun()

        # -------------------------------------------------
        # TEXT / IMAGE / VIDEO QUESTION
        # -------------------------------------------------

        if prompt:

            st.session_state.messages.append({
                "role": "user",
                "content": prompt
            })

            with st.chat_message("user"):
                st.markdown(prompt)

            with st.chat_message("assistant"):

                try:

                    with st.spinner("✨ AI is thinking..."):

                        # IMAGE ANALYSIS
                        if (
                            media_type == "image"
                            and st.session_state.active_image
                        ):

                            answer = ask_vision_model(
                                prompt,
                                [st.session_state.active_image]
                            )

                        # VIDEO ANALYSIS
                        elif (
                            media_type == "video"
                            and st.session_state.active_video_frames
                        ):

                            answer = ask_vision_model(
                                prompt,
                                st.session_state.active_video_frames
                            )

                        # LIVE WEB SEARCH
                        elif should_use_web_search(prompt):

                            answer = ask_web_search_model(
                                prompt,
                                st.session_state.messages[:-1]
                            )

                        # NORMAL TEXT CHAT
                        else:

                            api_messages = [
                                {
                                    "role": "system",
                                    "content": (
                                        "You are a helpful AI assistant. "
                                        "Give clear, accurate and friendly answers."
                                    )
                                }
                            ] + st.session_state.messages

                            answer = ask_text_model(api_messages)

                    st.markdown(answer)

                    st.session_state.messages.append({
                        "role": "assistant",
                        "content": answer
                    })

                    save_chat_history(st.session_state.messages)

                except Exception as error:

                    st.error(f"AI API Error: {error}")
                    print("API ERROR:", type(error).__name__, str(error))

    except Exception as error:

        st.error(f"Media Processing Error: {error}")
        print("MEDIA ERROR:", type(error).__name__, str(error))


# =========================================================
# PROFESSIONAL FOOTER
# =========================================================

st.markdown("""
<div class="app-footer">
    <b>AI-POWERED MULTIMODAL ASSISTANT</b><br>
    Intelligent conversations across text, image, video and audio.<br>
    Built with Python · Streamlit · Groq AI · Tavily
</div>
""", unsafe_allow_html=True)
