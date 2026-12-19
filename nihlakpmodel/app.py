
import os
import re
import json

from fastapi import FastAPI, Request
from fastapi.responses import HTMLResponse, JSONResponse
import uvicorn


# ==========================================
# NIHLAKP - FASTAPI APPLICATION
# ==========================================

app = FastAPI(
    title="NIHLAKP AI",
    description="Personal Knowledge Assistant",
    version="1.0"
)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATASET_PATH = os.path.join(BASE_DIR, "train.jsonl")


# ==========================================
# LOAD KNOWLEDGE BASE
# ==========================================

def load_knowledge():

    knowledge_base = []

    if not os.path.exists(DATASET_PATH):
        print("Warning: train.jsonl not found.")
        return knowledge_base

    with open(DATASET_PATH, "r", encoding="utf-8") as file:

        for line_number, line in enumerate(file, start=1):

            if not line.strip():
                continue

            try:
                record = json.loads(line)

                if (
                    isinstance(record, dict)
                    and "category" in record
                    and "text" in record
                ):
                    knowledge_base.append(record)

            except json.JSONDecodeError:
                print(f"Invalid JSON at line {line_number}")

    return knowledge_base


knowledge_base = load_knowledge()


# ==========================================
# CATEGORY DEFINITIONS
# ==========================================

CATEGORY_ALIASES = {

    "personal": [
        "personal", "name", "age", "location"
    ],

    "education": [
        "education", "college", "university",
        "degree", "study", "studies", "academic"
    ],

    "skills": [
        "skill", "skills", "technology",
        "technologies", "programming", "technical"
    ],

    "projects": [
        "project", "projects", "developed",
        "built", "created"
    ],

    "internship": [
        "internship", "intern", "training"
    ],

    "experience": [
        "experience", "experiences",
        "certification", "achievement"
    ],

    "interests": [
        "interest", "interests", "hobby",
        "hobbies", "enjoy", "passion"
    ],

    "career": [
        "career", "goal", "goals",
        "future", "job", "profession"
    ]
}


# ==========================================
# KEYWORD EXTRACTION
# ==========================================

STOP_WORDS = {
    "is", "am", "are", "was", "were",
    "my", "your", "you", "i", "the",
    "a", "an", "what", "who", "where",
    "when", "how", "do", "does", "did",
    "in", "at", "of", "to", "and",
    "me", "about", "tell", "show",
    "give", "can", "could", "would",
    "please", "this", "that", "for",
    "on", "with", "have", "has",
    "describe", "explain"
}


SYNONYMS = {

    "skills": [
        "know", "technologies",
        "programming", "technical"
    ],

    "skill": [
        "know", "technologies", "programming"
    ],

    "college": [
        "study", "university", "education"
    ],

    "education": [
        "degree", "study", "academic"
    ],

    "age": [
        "old", "years"
    ],

    "location": [
        "live", "city", "country"
    ],

    "hobby": [
        "interests", "enjoy"
    ],

    "career": [
        "goal", "engineer", "future"
    ],

    "project": [
        "developed", "built", "created"
    ],

    "projects": [
        "developed", "built", "created"
    ]
}


def normalize_word(word):

    if len(word) > 4 and word.endswith("ies"):
        return word[:-3] + "y"

    if len(word) > 3 and word.endswith("s") and not word.endswith("ss"):
        return word[:-1]

    return word


def extract_keywords(text):

    words = re.findall(
        r"\b[a-zA-Z0-9]+\b",
        text.lower()
    )

    return {
        normalize_word(word)
        for word in words
        if word not in STOP_WORDS
    }


def expand_keywords(words):

    expanded = set(words)

    for word in words:

        if word in SYNONYMS:
            expanded.update(
                normalize_word(item)
                for item in SYNONYMS[word]
            )

    return expanded


# ==========================================
# CATEGORY DETECTION
# ==========================================

def detect_category(question):

    question_words = extract_keywords(question)

    for category, aliases in CATEGORY_ALIASES.items():

        for alias in aliases:

            alias_words = extract_keywords(alias)

            if alias_words and alias_words.issubset(question_words):
                return category

    return None


# ==========================================
# SIMILARITY CALCULATION
# ==========================================

def calculate_similarity(question, record):

    question_words = expand_keywords(
        extract_keywords(question)
    )

    record_words = extract_keywords(
        record["text"]
    )

    if not question_words:
        return 0

    matched_words = question_words.intersection(record_words)

    return len(matched_words) / len(question_words)


# ==========================================
# INFORMATION RETRIEVAL
# ==========================================

def get_category_information(category):

    return [
        record["text"]
        for record in knowledge_base
        if record.get("category", "").lower() == category
    ]


def retrieve_information(question):

    best_record = None
    best_score = 0

    for record in knowledge_base:

        if record.get("category") == "unknown":
            continue

        score = calculate_similarity(question, record)

        if score > best_score:
            best_score = score
            best_record = record

    return best_record, best_score


# ==========================================
# PROFILE GENERATION
# ==========================================

def make_profile_sentence(text):

    replacements = [
        ("My name is ", "The person's name is "),
        ("I am ", "They are "),
        ("I study ", "They study "),
        ("I know ", "Their skills include "),
        ("I developed ", "They developed "),
        ("I enjoy ", "Their interests include "),
        ("My career goal is ", "Their career goal is "),
        ("I completed ", "They completed "),
        ("I have ", "They have "),
        ("I use ", "They use "),
        ("I worked ", "They worked "),
        ("I want ", "They want "),
        ("I am learning ", "They are learning ")
    ]

    for old, new in replacements:

        if text.startswith(old):
            text = text.replace(old, new, 1)
            break

    return text.rstrip(".") + "."


def get_about_me():

    categories = [
        "personal",
        "education",
        "skills",
        "projects",
        "internship",
        "experience",
        "interests",
        "career"
    ]

    sections = []

    for category in categories:

        records = get_category_information(category)

        if records:

            sentences = [
                make_profile_sentence(record)
                for record in records
            ]

            sections.append(" ".join(sentences))

    if not sections:
        return "I don't have enough information about this person yet."

    return (
        "Here is a brief introduction based on my knowledge:\n\n"
        + "\n\n".join(sections)
    )


# ==========================================
# CHAT ENGINE
# ==========================================

def nihlakp_chat(question):

    question_lower = question.lower().strip()

    about_phrases = [
        "about me",
        "about yourself",
        "about myself",
        "who am i",
        "what do you know about me",
        "tell me about me",
        "tell me about yourself",
        "introduce me",
        "describe me",
        "my profile"
    ]

    if any(phrase in question_lower for phrase in about_phrases):
        return get_about_me()

    category = detect_category(question)

    if category:

        records = get_category_information(category)

        if not records:
            return "I don't have any information about this topic yet."

        title = category.capitalize()

        return (
            f"Here is the available information about {title}:\n\n"
            + "\n".join(f"• {record}" for record in records)
        )

    record, score = retrieve_information(question)

    if record is None or score < 0.20:
        return "I don't know this information."

    return record["text"]


# ==========================================
# FRONTEND - HTML + CSS + JAVASCRIPT
# ==========================================

HTML = r"""
<!DOCTYPE html>
<html lang="en">

<head>

<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">

<title>NIHLAKP | Personal AI Assistant</title>

<style>

:root {
    --background: #F5F3EE;
    --surface: #FFFFFF;
    --sidebar: #F0EEE8;
    --text: #292F2D;
    --secondary: #858B86;
    --accent: #78958C;
    --accent-dark: #617E75;
    --accent-light: #E5ECE7;
    --border: #E7E5DF;
}

* {
    margin: 0;
    padding: 0;
    box-sizing: border-box;
}

body {
    font-family: "Segoe UI", Arial, sans-serif;
    background: var(--background);
    color: var(--text);
    height: 100vh;
    overflow: hidden;
}

/* LAYOUT */

.container {
    display: flex;
    height: 100vh;
}

/* SIDEBAR */

.sidebar {
    width: 265px;
    flex-shrink: 0;
    background: var(--sidebar);
    border-right: 1px solid var(--border);
    padding: 27px 19px;
    display: flex;
    flex-direction: column;
}

.logo {
    font-size: 25px;
    font-weight: 750;
    letter-spacing: -1px;
    color: var(--accent-dark);
}

.logo-sub {
    font-size: 10px;
    color: var(--secondary);
    letter-spacing: 2px;
    margin-top: 7px;
    margin-bottom: 43px;
}

.nav-title {
    color: var(--secondary);
    font-size: 10px;
    font-weight: 650;
    letter-spacing: 1.5px;
    margin: 0 0 14px 10px;
}

.nav-item {
    width: 100%;
    text-align: left;
    padding: 13px 14px;
    border: none;
    border-radius: 9px;
    margin-bottom: 7px;
    color: #626B66;
    background: transparent;
    font-size: 14px;
    cursor: pointer;
}

.nav-item:hover {
    background: #E7E8E1;
}

.nav-item.active {
    background: var(--accent-light);
    color: var(--accent-dark);
    font-weight: 600;
}

.sidebar-bottom {
    margin-top: auto;
}

.status-card {
    background: white;
    border: 1px solid var(--border);
    padding: 17px;
    border-radius: 12px;
}

.status-title {
    font-size: 12px;
    margin-bottom: 15px;
}

.status-dot {
    color: var(--accent);
}

.status-info {
    font-size: 12px;
    color: var(--secondary);
}

.status-info strong {
    color: var(--accent-dark);
}

/* MAIN */

.main {
    flex: 1;
    min-width: 0;
    display: flex;
    flex-direction: column;
}

.topbar {
    height: 72px;
    flex-shrink: 0;
    background: rgba(255,255,255,.65);
    border-bottom: 1px solid var(--border);
    display: flex;
    align-items: center;
    justify-content: space-between;
    padding: 0 35px;
}

.topbar h2 {
    font-size: 16px;
}

.online {
    font-size: 12px;
    color: var(--accent-dark);
}

/* CHAT */

.chat-area {
    flex: 1;
    min-height: 0;
    overflow-y: auto;
    padding: 35px 10%;
}

.welcome {
    text-align: center;
    margin: 75px auto 35px;
    max-width: 550px;
}

.welcome-icon {
    width: 68px;
    height: 68px;
    border-radius: 20px;
    background: var(--accent-light);
    color: var(--accent-dark);
    display: flex;
    align-items: center;
    justify-content: center;
    font-size: 31px;
    margin: 0 auto 22px;
}

.welcome h1 {
    font-size: 31px;
    margin-bottom: 12px;
}

.welcome h1 span {
    color: var(--accent-dark);
}

.welcome p {
    color: var(--secondary);
    font-size: 14px;
    line-height: 1.8;
}

.suggestions {
    display: flex;
    flex-wrap: wrap;
    justify-content: center;
    gap: 9px;
    margin-top: 25px;
}

.suggestion {
    border: 1px solid var(--border);
    border-radius: 20px;
    padding: 10px 15px;
    background: white;
    color: #59635D;
    font-size: 12px;
    cursor: pointer;
}

.suggestion:hover {
    border-color: var(--accent);
    background: var(--accent-light);
}

/* MESSAGES */

.messages {
    display: flex;
    flex-direction: column;
    gap: 23px;
    padding-bottom: 20px;
}

.message {
    display: flex;
    gap: 12px;
    align-items: flex-start;
}

.message.user {
    flex-direction: row-reverse;
}

.avatar {
    width: 36px;
    height: 36px;
    flex-shrink: 0;
    border-radius: 11px;
    background: var(--accent-light);
    color: var(--accent-dark);
    display: flex;
    justify-content: center;
    align-items: center;
}

.user .avatar {
    background: #EAE8E1;
    color: #626B66;
}

.message-content {
    max-width: 78%;
    padding: 14px 17px;
    background: white;
    border: 1px solid var(--border);
    border-radius: 5px 14px 14px 14px;
    font-size: 14px;
    line-height: 1.85;
    white-space: pre-wrap;
    overflow-wrap: anywhere;
    box-shadow: 0 2px 7px rgba(40,45,40,.025);
}

.user .message-content {
    background: var(--accent-light);
    border-color: #D8E2DA;
    border-radius: 14px 5px 14px 14px;
}

/* INPUT */

.input-section {
    flex-shrink: 0;
    background: rgba(255,255,255,.55);
    border-top: 1px solid var(--border);
    padding: 19px 10% 17px;
}

.input-box {
    display: flex;
    align-items: center;
    background: white;
    border: 1px solid #DEDFD8;
    border-radius: 13px;
    padding: 7px;
}

.input-box:focus-within {
    border-color: var(--accent);
}

.input-box input {
    flex: 1;
    min-width: 0;
    border: none;
    outline: none;
    background: transparent;
    color: var(--text);
    padding: 13px;
    font-size: 14px;
}

.input-box input::placeholder {
    color: #A0A59F;
}

.input-box button {
    border: none;
    background: var(--accent);
    color: white;
    padding: 12px 22px;
    border-radius: 9px;
    font-size: 13px;
    font-weight: 600;
    cursor: pointer;
}

.input-box button:hover {
    background: var(--accent-dark);
}

.input-box button:disabled {
    opacity: .6;
    cursor: not-allowed;
}

.hint {
    text-align: center;
    font-size: 10px;
    color: #A0A59F;
    margin-top: 11px;
}

/* KNOWLEDGE VIEW */

.content-view {
    flex: 1;
    min-height: 0;
    overflow-y: auto;
    padding: 35px 8%;
}

.page-heading {
    font-size: 25px;
    margin-bottom: 8px;
}

.page-description {
    font-size: 13px;
    color: var(--secondary);
    margin-bottom: 27px;
    line-height: 1.7;
}

.category-card, .about-card {
    background: white;
    border: 1px solid var(--border);
    border-radius: 12px;
    padding: 20px;
    margin-bottom: 15px;
}

.category-card h3 {
    color: var(--accent-dark);
    font-size: 15px;
    margin-bottom: 14px;
    text-transform: capitalize;
}

.record {
    padding: 11px 0;
    border-top: 1px solid #F0EFEA;
    font-size: 13px;
    line-height: 1.7;
    color: #535D57;
}

.about-card h3 {
    margin-bottom: 10px;
    font-size: 15px;
}

.about-card p {
    color: var(--secondary);
    font-size: 13px;
    line-height: 1.8;
}

/* SCROLLBAR */

::-webkit-scrollbar {
    width: 5px;
}

::-webkit-scrollbar-thumb {
    background: #D4D7CF;
    border-radius: 10px;
}

/* MOBILE */

@media(max-width:750px) {

    .sidebar {
        display: none;
    }

    .chat-area {
        padding: 20px 15px;
    }

    .input-section {
        padding: 15px;
    }

    .topbar {
        padding: 0 18px;
    }

    .welcome {
        margin-top: 55px;
    }

    .welcome h1 {
        font-size: 26px;
    }

    .message-content {
        max-width: 87%;
    }

    .content-view {
        padding: 22px 15px;
    }
}

</style>
</head>

<body>

<div class="container">

    <aside class="sidebar">

        <div class="logo">✦ NIHLAKP</div>

        <div class="logo-sub">
            PERSONAL AI ASSISTANT
        </div>

        <div class="nav-title">WORKSPACE</div>

        <button class="nav-item active" id="chatNav"
                onclick="showView('chat')">
            ◈ &nbsp; Chat Assistant
        </button>

        <button class="nav-item" id="knowledgeNav"
                onclick="showView('knowledge')">
            ▤ &nbsp; Knowledge Base
        </button>

        <button class="nav-item" id="aboutNav"
                onclick="showView('about')">
            ⚙ &nbsp; About NIHLAKP
        </button>

        <div class="sidebar-bottom">

            <div class="status-card">

                <div class="status-title">
                    <span class="status-dot">●</span>
                    System Ready
                </div>

                <div class="status-info">
                    Knowledge Records:
                    <strong>{{ record_count }}</strong>
                </div>

            </div>

        </div>

    </aside>


    <main class="main">

        <header class="topbar">
            <h2 id="pageTitle">Chat Assistant</h2>
            <span class="online">● Online</span>
        </header>


        <!-- CHAT VIEW -->

        <section class="chat-area" id="chatView">

            <div class="welcome" id="welcome">

                <div class="welcome-icon">✦</div>

                <h1>Welcome to <span>NIHLAKP</span></h1>

                <p>
                    Your personal knowledge assistant.<br>
                    Ask questions and explore the information
                    stored in my knowledge base.
                </p>

                <div class="suggestions">

                    <button class="suggestion"
                        onclick="askSuggestion('Tell me about me')">
                        Tell me about me
                    </button>

                    <button class="suggestion"
                        onclick="askSuggestion('What are my skills?')">
                        My skills
                    </button>

                    <button class="suggestion"
                        onclick="askSuggestion('Tell me about my projects')">
                        My projects
                    </button>

                    <button class="suggestion"
                        onclick="askSuggestion('What is my education?')">
                        My education
                    </button>

                </div>

            </div>

            <div class="messages" id="messages"></div>

        </section>


        <!-- CHAT INPUT -->

        <section class="input-section" id="inputSection">

            <form class="input-box" id="chatForm">

                <input
                    type="text"
                    id="userInput"
                    placeholder="Message NIHLAKP..."
                    autocomplete="off"
                    required
                >

                <button type="submit" id="sendButton">
                    Send ➤
                </button>

            </form>

            <div class="hint">
                NIHLAKP · Personal Knowledge Assistant
            </div>

        </section>


        <!-- KNOWLEDGE VIEW -->

        <section class="content-view" id="knowledgeView"
                 style="display:none;">

            <h1 class="page-heading">Knowledge Base</h1>

            <p class="page-description">
                Explore information loaded from train.jsonl.
            </p>

            <div id="knowledgeContent">
                Loading knowledge...
            </div>

        </section>


        <!-- ABOUT VIEW -->

        <section class="content-view" id="aboutView"
                 style="display:none;">

            <h1 class="page-heading">About NIHLAKP</h1>

            <p class="page-description">
                Your personal knowledge assistant.
            </p>

            <div class="about-card">
                <h3>✦ What is NIHLAKP?</h3>
                <p>
                    NIHLAKP is a personal chatbot designed to retrieve
                    and present information from a structured knowledge base.
                </p>
            </div>

            <div class="about-card">
                <h3>Technology</h3>
                <p>
                    Python · FastAPI · HTML · CSS · JavaScript
                </p>
            </div>

            <div class="about-card">
                <h3>How it works</h3>
                <p>
                    NIHLAKP reads information from train.jsonl,
                    identifies relevant records and returns answers
                    based on the available data.
                </p>
            </div>

            <div class="about-card">
                <h3>Knowledge Records</h3>
                <p>
                    Current records: {{ record_count }}
                </p>
            </div>

        </section>

    </main>

</div>


<script>

const form = document.getElementById("chatForm");
const input = document.getElementById("userInput");
const messages = document.getElementById("messages");
const chatArea = document.getElementById("chatView");
const welcome = document.getElementById("welcome");
const sendButton = document.getElementById("sendButton");

const knowledgeView = document.getElementById("knowledgeView");
const aboutView = document.getElementById("aboutView");
const inputSection = document.getElementById("inputSection");
const pageTitle = document.getElementById("pageTitle");


/* NAVIGATION */

function showView(view) {

    chatArea.style.display = "none";
    knowledgeView.style.display = "none";
    aboutView.style.display = "none";
    inputSection.style.display = "none";

    document.querySelectorAll(".nav-item").forEach(button => {
        button.classList.remove("active");
    });

    if (view === "chat") {

        chatArea.style.display = "block";
        inputSection.style.display = "block";

        document.getElementById("chatNav").classList.add("active");

        pageTitle.textContent = "Chat Assistant";

    }

    else if (view === "knowledge") {

        knowledgeView.style.display = "block";

        document.getElementById("knowledgeNav").classList.add("active");

        pageTitle.textContent = "Knowledge Base";

        loadKnowledge();

    }

    else {

        aboutView.style.display = "block";

        document.getElementById("aboutNav").classList.add("active");

        pageTitle.textContent = "About NIHLAKP";

    }

}


/* DISPLAY MESSAGES */

function addMessage(text, role) {

    welcome.style.display = "none";

    const message = document.createElement("div");
    message.className = "message " + role;

    const avatar = document.createElement("div");
    avatar.className = "avatar";
    avatar.textContent = role === "user" ? "👤" : "✦";

    const content = document.createElement("div");
    content.className = "message-content";
    content.textContent = text;

    message.appendChild(avatar);
    message.appendChild(content);

    messages.appendChild(message);

    chatArea.scrollTop = chatArea.scrollHeight;

}


/* SEND MESSAGE */

async function sendMessage(question) {

    question = question.trim();

    if (!question) return;

    showView("chat");

    addMessage(question, "user");

    input.value = "";

    sendButton.disabled = true;
    sendButton.textContent = "Thinking...";

    try {

        const response = await fetch("/api/chat", {

            method: "POST",

            headers: {
                "Content-Type": "application/json"
            },

            body: JSON.stringify({
                question: question
            })

        });

        const data = await response.json();

        if (!response.ok) {
            throw new Error(data.detail || "Server error");
        }

        addMessage(data.answer, "assistant");

    }

    catch (error) {

        addMessage(
            "Unable to connect to NIHLAKP. Please try again.",
            "assistant"
        );

    }

    finally {

        sendButton.disabled = false;
        sendButton.textContent = "Send ➤";
        input.focus();

    }

}


form.addEventListener("submit", function(event) {

    event.preventDefault();
    sendMessage(input.value);

});


function askSuggestion(question) {
    sendMessage(question);
}


/* LOAD KNOWLEDGE BASE */

async function loadKnowledge() {

    const container = document.getElementById("knowledgeContent");

    container.textContent = "Loading knowledge...";

    try {

        const response = await fetch("/api/knowledge");

        if (!response.ok) {
            throw new Error("Unable to load knowledge");
        }

        const data = await response.json();

        container.innerHTML = "";

        const groups = {};

        data.records.forEach(record => {

            const category = record.category || "other";

            if (!groups[category]) {
                groups[category] = [];
            }

            groups[category].push(record.text);

        });

        Object.keys(groups).forEach(category => {

            const card = document.createElement("div");
            card.className = "category-card";

            const heading = document.createElement("h3");
            heading.textContent = category;

            card.appendChild(heading);

            groups[category].forEach(text => {

                const item = document.createElement("div");
                item.className = "record";
                item.textContent = text;

                card.appendChild(item);

            });

            container.appendChild(card);

        });

        if (Object.keys(groups).length === 0) {
            container.textContent = "No knowledge records found.";
        }

    }

    catch (error) {

        container.textContent = "Unable to load the knowledge base.";

    }

}


input.focus();

</script>

</body>
</html>
"""


# ==========================================
# FASTAPI ROUTES
# ==========================================

@app.get("/", response_class=HTMLResponse)
async def home():

    html = HTML.replace(
        "{{ record_count }}",
        str(len(knowledge_base))
    )

    return HTMLResponse(content=html)


@app.post("/api/chat")
async def chat(request: Request):

    try:
        data = await request.json()
    except Exception:
        return JSONResponse(
            status_code=400,
            content={"detail": "Invalid request."}
        )

    question = data.get("question", "").strip()

    if not question:
        return JSONResponse(
            status_code=400,
            content={"detail": "Please enter a question."}
        )

    answer = nihlakp_chat(question)

    return {
        "answer": answer
    }


@app.get("/api/knowledge")
async def get_knowledge():

    return {
        "records": knowledge_base,
        "total_records": len(knowledge_base)
    }


# ==========================================
# RUN APPLICATION
# ==========================================

if __name__ == "__main__":

    print("=" * 45)
    print("       NIHLAKP AI ASSISTANT")
    print("=" * 45)

    print(f"Knowledge records: {len(knowledge_base)}")
    print("Open: http://127.0.0.1:8000")

    uvicorn.run(
        app,
        host="127.0.0.1",
        port=8000
    )
