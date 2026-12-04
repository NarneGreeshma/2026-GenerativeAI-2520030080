import streamlit as st
from pathlib import Path

from modules.bert_resume import process_resume, match_skills
from modules.bert_classifier import classify_resume
from modules.t5_page import render_t5_page


# ==========================================================
# PAGE CONFIGURATION
# ==========================================================

st.set_page_config(
    page_title="HRModelSelect",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded",
)


# ==========================================================
# SESSION STATE
# ==========================================================

PAGES = [
    "Home",
    "BERT - Resume Screening",
    "GPT - HR Assistant",
    "T5 - Resume Summarisation",
    "Model Comparison",
]

if "main_navigation" not in st.session_state:
    st.session_state["main_navigation"] = "Home"

if "dark_mode" not in st.session_state:
    st.session_state["dark_mode"] = True


def navigate_to(page):
    """Change navigation through a callback, before the radio reruns."""
    st.session_state["main_navigation"] = page


# ==========================================================
# THEME SYSTEM
# ==========================================================

LIGHT_THEME = """
:root {
    --background: #FAF8F5;
    --sidebar: #F4EDF3;
    --surface: #FFFFFF;
    --surface-hover: #F8F3F7;
    --text: #392D39;
    --muted: #817581;
    --subtle: #A69AA5;
    --plum: #794F78;
    --plum-dark: #624061;
    --mauve: #B99AB8;
    --sage: #719F91;
    --border: #EAE1E8;
    --cream: #F2E5C7;
    --shadow: 0 8px 28px rgba(79,48,76,.06);
}
"""

DARK_THEME = """
:root {
    --background: #151219;
    --sidebar: #1C1720;
    --surface: #241E29;
    --surface-hover: #352B3B;
    --text: #F5EFF5;
    --muted: #B5A8B8;
    --subtle: #8C8090;
    --plum: #A77BA8;
    --plum-dark: #875D89;
    --mauve: #C6A4C5;
    --sage: #86B9A7;
    --border: #3A3040;
    --cream: #F2E5C7;
    --shadow: 0 10px 35px rgba(0,0,0,.20);
}
"""

CUSTOM_CSS = """
<style>

/* GLOBAL */

.stApp {
    background: var(--background) !important;
    color: var(--text) !important;
}

html, body, [class*="css"] {
    font-family: Inter, Arial, sans-serif;
}

[data-testid="stHeader"] {
    background: transparent;
}

[data-testid="stSidebar"] {
    background: var(--sidebar) !important;
    border-right: 1px solid var(--border);
}

[data-testid="stSidebar"] * {
    color: var(--text);
}

.main .block-container {
    max-width: 1200px;
    padding-top: 1.5rem;
    padding-bottom: 3rem;
}

/* HEADINGS */

h1, h2, h3, h4 {
    color: var(--text) !important;
    font-weight: 750 !important;
}

p, label, .stCaption {
    color: var(--muted);
}

/* SIDEBAR BRAND */

.sidebar-brand-name {
    font-size: 24px;
    font-weight: 850;
    color: var(--plum);
    margin-top: 15px;
}

.sidebar-brand-caption {
    color: var(--muted);
    font-size: 12px;
    margin-top: 5px;
}

.sidebar-brand-line {
    width: 35px;
    height: 3px;
    background: var(--mauve);
    border-radius: 5px;
    margin-top: 18px;
    margin-bottom: 25px;
}

/* TOP HEADER */

.top-header {
    display: flex;
    justify-content: space-between;
    align-items: center;
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 15px;
    padding: 17px 22px;
    margin-bottom: 35px;
    box-shadow: var(--shadow);
}

.brand-name {
    color: var(--plum);
    font-weight: 850;
    font-size: 18px;
}

.brand-caption {
    color: var(--muted);
    font-size: 11px;
    margin-top: 3px;
}

.status-badge {
    background: var(--cream);
    color: #80683F;
    border-radius: 30px;
    padding: 9px 15px;
    font-size: 10px;
    font-weight: 800;
}

/* HERO */

.hero-section {
    position: relative;
    overflow: hidden;
    background: linear-gradient(
        115deg,
        #F5EDF4 0%,
        #FAF8F5 55%,
        #EAF2EF 100%
    );
    border: 1px solid var(--border);
    border-radius: 20px;
    padding: 40px;
    margin-bottom: 45px;
    min-height: 270px;
}

.hero-eyebrow {
    color: var(--plum);
    font-size: 10px;
    font-weight: 850;
    letter-spacing: 2px;
    margin-bottom: 20px;
}

.hero-title {
    color: #392D39;
    font-size: 39px;
    line-height: 1.15;
    font-weight: 850;
    margin-bottom: 15px;
}

.hero-description {
    color: #746776;
    font-size: 14px;
    line-height: 1.8;
    max-width: 600px;
}

.hero-pills {
    display: flex;
    gap: 10px;
    margin-top: 20px;
}

.pill {
    padding: 8px 15px;
    border-radius: 30px;
    font-size: 10px;
    font-weight: 850;
}

.pill-bert, .bert-icon {
    background: #F0E6F0;
    color: #794F78;
}

.pill-gpt, .gpt-icon {
    background: #EFE5EF;
    color: #956F96;
}

.pill-t5, .t5-icon {
    background: #E5F0EC;
    color: #609987;
}

.hero-decoration {
    position: absolute;
    width: 155px;
    height: 155px;
    border: 1px solid rgba(121,79,120,.13);
    border-radius: 50%;
    right: 40px;
    top: 35px;
}

.hero-decoration-inner {
    position: absolute;
    width: 105px;
    height: 105px;
    border-radius: 50%;
    background: rgba(121,79,120,.07);
    right: 65px;
    top: 60px;
}

/* MODEL CARDS */

.interactive-model-card,
.custom-card {
    position: relative;
    overflow: hidden;
    min-height: 205px;
    padding: 20px;
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 17px;
    box-shadow: var(--shadow);
    transition: transform .22s ease, box-shadow .22s ease;
}

.interactive-model-card:hover,
.custom-card:hover {
    transform: translateY(-5px);
    box-shadow: 0 15px 35px rgba(79,48,76,.13);
}

.card-top-line {
    height: 3px;
    width: 32px;
    border-radius: 5px;
    margin-bottom: 20px;
}

.bert-line { background: #A77BA8; }
.gpt-line { background: #B99AB8; }
.t5-line { background: #86B9A7; }

.card-icon {
    display: inline-flex;
    align-items: center;
    justify-content: center;
    width: 38px;
    height: 38px;
    border-radius: 11px;
    font-size: 20px;
    margin-bottom: 15px;
}

.card-model {
    font-size: 9px;
    font-weight: 900;
    letter-spacing: 2px;
    color: var(--plum);
    margin-bottom: 10px;
}

.card-title {
    font-size: 16px;
    font-weight: 850;
    color: var(--plum);
    margin-bottom: 12px;
}

.card-description {
    color: var(--muted);
    font-size: 11px;
    line-height: 1.8;
    position: relative;
    z-index: 2;
}

.card-watermark {
    position: absolute;
    bottom: -25px;
    right: 10px;
    font-size: 85px;
    font-weight: 900;
    opacity: .055;
    color: var(--plum);
    pointer-events: none;
}

.comparison-card {
    min-height: 205px;
}

/* PROGRESS */

.progress-card {
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 14px;
    padding: 17px;
    box-shadow: var(--shadow);
    min-height: 95px;
}

.progress-card-header {
    display: flex;
    justify-content: space-between;
    align-items: center;
    margin-bottom: 13px;
}

.progress-model {
    font-weight: 900;
    font-size: 16px;
}

.bert-text { color: #A77BA8; }
.gpt-text { color: #B99AB8; }
.t5-text { color: #719F91; }

.progress-status {
    font-size: 8px;
    font-weight: 850;
    border-radius: 20px;
    padding: 6px 9px;
}

.status-complete {
    color: #548B75;
    background: #E5F0E9;
}

.status-progress {
    color: #95713F;
    background: #F5EBD4;
}

.status-testing {
    color: #648F84;
    background: #E5F0EC;
}

.progress-task {
    color: var(--muted);
    font-size: 11px;
}

/* BUTTONS */

.stButton > button {
    border-radius: 10px !important;
    border: 1px solid var(--border) !important;
    background: var(--surface) !important;
    color: var(--plum) !important;
    font-weight: 700 !important;
    transition: all .2s ease !important;
}

.stButton > button:hover {
    background: var(--plum) !important;
    color: white !important;
    border-color: var(--plum) !important;
    transform: translateY(-2px);
    box-shadow: var(--shadow);
}

/* INPUTS */

.stTextInput input,
.stTextArea textarea {
    background: var(--surface) !important;
    color: var(--text) !important;
    border: 1px solid var(--border) !important;
    border-radius: 10px !important;
}

[data-testid="stFileUploader"] {
    background: var(--surface);
    border: 1px dashed var(--mauve);
    border-radius: 14px;
    padding: 12px;
}

/* ALERTS AND METRICS */

[data-testid="stMetric"] {
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 13px;
    padding: 15px;
}

[data-testid="stAlert"] {
    border-radius: 12px;
}

/* TABLES */

[data-testid="stDataFrame"] {
    border: 1px solid var(--border);
    border-radius: 12px;
    overflow: hidden;
}

/* FOOTER */

.custom-footer {
    text-align: center;
    padding: 20px;
    font-size: 11px;
    color: var(--muted);
    border-top: 1px solid var(--border);
    margin-top: 35px;
}

.custom-footer strong {
    color: var(--plum);
}

/* SIDEBAR PROJECT */

.sidebar-project-heading {
    color: var(--plum);
    font-size: 9px;
    font-weight: 900;
    letter-spacing: 1.3px;
    line-height: 1.8;
}

.sidebar-project-models {
    color: var(--muted);
    font-size: 11px;
    margin-top: 12px;
}

.sidebar-workspace {
    margin-top: 20px;
    padding: 13px;
    border: 1px solid var(--border);
    border-radius: 12px;
    background: var(--surface);
}

.sidebar-workspace-title {
    font-size: 9px;
    font-weight: 850;
    color: var(--plum);
}

.sidebar-workspace-caption {
    font-size: 10px;
    color: var(--muted);
    margin-top: 6px;
}

/* DARK THEME OVERRIDES */

html[data-theme="dark"] .hero-section {
    background: linear-gradient(
        115deg,
        #2C2230 0%,
        #241E29 55%,
        #24332F 100%
    );
}

html[data-theme="dark"] .hero-title {
    color: #F5EFF5;
}

html[data-theme="dark"] .hero-description {
    color: #C4B7C8;
}

html[data-theme="dark"] .status-badge {
    background: #403624;
    color: #E5C98D;
}

/* RESPONSIVE */

@media (max-width: 700px) {
    .hero-section {
        padding: 25px;
    }

    .hero-title {
        font-size: 29px;
    }

    .hero-decoration,
    .hero-decoration-inner {
        display: none;
    }

    .top-header {
        gap: 12px;
        flex-wrap: wrap;
    }
}

</style>
"""


def apply_theme():
    theme_variables = (
        DARK_THEME if st.session_state["dark_mode"] else LIGHT_THEME
    )

    st.html(
        f"""
        {CUSTOM_CSS}
        <style>
        {theme_variables}
        </style>
        """
    )


# ==========================================================
# SIDEBAR
# ==========================================================

st.sidebar.html(
    """
    <div class="sidebar-brand-name">HRModelSelect</div>
    <div class="sidebar-brand-caption">
        Intelligent HR Automation
    </div>
    <div class="sidebar-brand-line"></div>
    """
)

st.sidebar.markdown("### WORKSPACE")

menu = st.sidebar.radio(
    "Select Module",
    PAGES,
    label_visibility="collapsed",
    key="main_navigation",
)

st.sidebar.divider()

st.sidebar.markdown("### APPEARANCE")

st.sidebar.toggle(
    "🌙 Midnight Plum",
    key="dark_mode",
    help="Switch between Elegant Light and Midnight Plum themes.",
)

st.sidebar.caption(
    "Currently using Midnight Plum"
    if st.session_state["dark_mode"]
    else "Currently using Elegant Light"
)

st.sidebar.divider()

st.sidebar.html(
    """
    <div class="sidebar-project-heading">
        GENERATIVE AI & AI PLATFORM ENGINEERING
    </div>
    <div class="sidebar-project-models">BERT · GPT · T5</div>
    <div class="sidebar-workspace">
        <div class="sidebar-workspace-title">PROJECT WORKSPACE</div>
        <div class="sidebar-workspace-caption">
            Review 3 · Partial Implementation
        </div>
    </div>
    """
)

apply_theme()


# ==========================================================
# TOP HEADER
# ==========================================================

st.html(
    """
    <div class="top-header">
        <div>
            <div class="brand-name">HRModelSelect</div>
            <div class="brand-caption">
                Intelligent HR Automation Platform
            </div>
        </div>
        <div class="status-badge">
            ● REVIEW 3 · PARTIAL IMPLEMENTATION
        </div>
    </div>
    """
)


# ==========================================================
# HOME DASHBOARD
# ==========================================================

if menu == "Home":

    st.html(
        """
        <div class="hero-section">
            <div class="hero-eyebrow">
                INTELLIGENT HUMAN RESOURCE AUTOMATION
            </div>
            <div class="hero-title">
                Smarter HR Decisions,<br>Powered by AI.
            </div>
            <div class="hero-description">
                Explore how transformer-based language models can
                simplify recruitment, employee assistance and
                resume understanding.
            </div>
            <div class="hero-pills">
                <span class="pill pill-bert">BERT</span>
                <span class="pill pill-gpt">GPT</span>
                <span class="pill pill-t5">T5</span>
            </div>
            <div class="hero-decoration"></div>
            <div class="hero-decoration-inner"></div>
        </div>
        """
    )

    st.subheader("Explore Our AI Models")
    st.caption(
        "Three specialised language models. "
        "Three different HR applications."
    )

    col1, col2, col3 = st.columns(3)

    with col1:
        st.html(
            """
            <div class="interactive-model-card">
                <div class="card-top-line bert-line"></div>
                <div class="card-icon bert-icon">◈</div>
                <div class="card-model">BERT</div>
                <div class="card-title">Resume Intelligence</div>
                <div class="card-description">
                    Analyse candidate resumes, identify skills,
                    match job requirements and classify candidates.
                </div>
                <div class="card-watermark">B</div>
            </div>
            """
        )
        st.button(
            "Explore BERT →",
            key="home_bert",
            use_container_width=True,
            on_click=navigate_to,
            args=("BERT - Resume Screening",),
        )

    with col2:
        st.html(
            """
            <div class="interactive-model-card">
                <div class="card-top-line gpt-line"></div>
                <div class="card-icon gpt-icon">✧</div>
                <div class="card-model">GPT</div>
                <div class="card-title">HR Assistant</div>
                <div class="card-description">
                    Interact with an AI assistant for HR questions,
                    company policies and workplace guidance.
                </div>
                <div class="card-watermark">G</div>
            </div>
            """
        )
        st.button(
            "Explore GPT →",
            key="home_gpt",
            use_container_width=True,
            on_click=navigate_to,
            args=("GPT - HR Assistant",),
        )

    with col3:
        st.html(
            """
            <div class="interactive-model-card">
                <div class="card-top-line t5-line"></div>
                <div class="card-icon t5-icon">▤</div>
                <div class="card-model">T5</div>
                <div class="card-title">Resume Summarisation</div>
                <div class="card-description">
                    Generate concise resume summaries and extract
                    important candidate information.
                </div>
                <div class="card-watermark">T</div>
            </div>
            """
        )
        st.button(
            "Explore T5 →",
            key="home_t5",
            use_container_width=True,
            on_click=navigate_to,
            args=("T5 - Resume Summarisation",),
        )

    st.markdown("<br>", unsafe_allow_html=True)

    st.subheader("Implementation Progress")
    st.caption("Current development status of the three AI models.")

    p1, p2, p3 = st.columns(3)

    with p1:
        st.html(
            """
            <div class="progress-card">
                <div class="progress-card-header">
                    <span class="progress-model bert-text">BERT</span>
                    <span class="progress-status status-complete">
                        COMPLETED
                    </span>
                </div>
                <div class="progress-task">
                    Resume Screening & Classification
                </div>
            </div>
            """
        )
        st.progress(1.0)
        st.caption("Implementation complete")

    with p2:
        st.html(
            """
            <div class="progress-card">
                <div class="progress-card-header">
                    <span class="progress-model gpt-text">GPT</span>
                    <span class="progress-status status-progress">
                        IN PROGRESS
                    </span>
                </div>
                <div class="progress-task">HR Question Answering</div>
            </div>
            """
        )
        st.progress(0.70)
        st.caption("Core assistant implemented")

    with p3:
        st.html(
            """
            <div class="progress-card">
                <div class="progress-card-header">
                    <span class="progress-model t5-text">T5</span>
                    <span class="progress-status status-testing">
                        TESTING
                    </span>
                </div>
                <div class="progress-task">Resume Summarisation</div>
            </div>
            """
        )
        st.progress(0.85)
        st.caption("Implemented · Testing and validation")

    st.markdown("<br>", unsafe_allow_html=True)

    st.subheader("Platform Overview")

    a, b, c = st.columns(3)

    with a:
        st.metric("AI Models", "03")

    with b:
        st.metric("HR Applications", "03")

    with c:
        st.metric("Project Domain", "Human Resources")


# ==========================================================
# BERT PAGE
# ==========================================================

elif menu == "BERT - Resume Screening":

    st.header("BERT — Resume Intelligence")
    st.write(
        "Analyse candidate resumes and evaluate their "
        "compatibility with job requirements."
    )

    st.divider()
    st.subheader("Candidate Information")

    uploaded_file = st.file_uploader(
        "Upload Candidate Resume",
        type=["pdf"],
        key="bert_resume",
    )

    job_description = st.text_area(
        "Job Description",
        height=150,
        placeholder="Enter required skills and qualifications...",
        key="bert_job_description",
    )

    if st.button("Analyse Resume", use_container_width=True):

        if uploaded_file is None:
            st.warning("Please upload a resume.")

        elif not job_description.strip():
            st.warning("Please enter a job description.")

        else:
            try:
                with st.spinner("Extracting resume content..."):
                    resume_text = process_resume(uploaded_file)

                if not resume_text:
                    st.error(
                        "Unable to extract text from the uploaded PDF."
                    )

                else:
                    results = match_skills(
                        resume_text,
                        job_description
                    )

                    st.success("Resume analysis completed!")
                    st.divider()

                    st.subheader("Skill Matching Results")

                    if not results["required_skills"]:
                        st.warning(
                            "No recognized skills were found "
                            "in the job description."
                        )

                    else:
                        score_col, matched_col, missing_col = st.columns(3)

                        with score_col:
                            st.metric(
                                "Matching Score",
                                f"{results['matching_percentage']}%",
                            )

                        with matched_col:
                            st.metric(
                                "Matched Skills",
                                len(results["matched_skills"]),
                            )

                        with missing_col:
                            st.metric(
                                "Missing Skills",
                                len(results["missing_skills"]),
                            )

                        st.progress(
                            max(
                                0,
                                min(
                                    1,
                                    results["matching_percentage"] / 100
                                )
                            )
                        )

                        left, right = st.columns(2)

                        with left:
                            st.subheader("Matched Skills")
                            for skill in results["matched_skills"]:
                                st.success(f"✓ {skill}")

                        with right:
                            st.subheader("Missing Skills")
                            for skill in results["missing_skills"]:
                                st.error(f"✗ {skill}")

                    st.divider()
                    st.subheader("BERT Resume Classification")

                    with st.spinner(
                        "Loading BERT and analysing resume..."
                    ):
                        classification = classify_resume(resume_text)

                    st.success("Classification completed!")

                    x, y = st.columns(2)

                    with x:
                        st.metric(
                            "Predicted Job Category",
                            classification["predicted_category"],
                        )

                    with y:
                        st.metric(
                            "Semantic Similarity Score",
                            classification["best_similarity"],
                        )

                    st.caption(
                        "Similarity score represents cosine similarity, "
                        "not classification accuracy or probability."
                    )

                    st.subheader("Category-wise Similarity")

                    st.bar_chart(
                        classification["similarity_scores"]
                    )

            except Exception as error:
                st.error(
                    f"An error occurred during resume analysis: {error}"
                )


# ==========================================================
# GPT PAGE
# ==========================================================

elif menu == "GPT - HR Assistant":

    st.header("GPT — HR Assistant")
    st.write(
        "Your conversational assistant for HR policies, "
        "employee benefits and workplace guidance."
    )

    from modules.gpt_page import render_gpt_page

    render_gpt_page()


# ==========================================================
# T5 PAGE
# ==========================================================

elif menu == "T5 - Resume Summarisation":

    st.header("T5 — Resume Summarisation")
    st.write(
        "Extract important candidate information and "
        "generate concise resume summaries."
    )

    render_t5_page()


# ==========================================================
# MODEL COMPARISON
# ==========================================================

elif menu == "Model Comparison":

    st.header("Model Comparison")
    st.write(
        "Explore the architectures and HR applications "
        "of BERT, GPT and T5."
    )

    st.divider()

    c1, c2, c3 = st.columns(3)

    with c1:
        st.html(
            """
            <div class="custom-card comparison-card">
                <div class="card-top-line bert-line"></div>
                <div class="card-icon bert-icon">◈</div>
                <div class="card-model">BERT</div>
                <div class="card-title">Encoder-only</div>
                <div class="card-description">
                    Designed for contextual understanding,
                    resume classification and skill analysis.
                </div>
                <div class="card-watermark">BERT</div>
            </div>
            """
        )

    with c2:
        st.html(
            """
            <div class="custom-card comparison-card">
                <div class="card-top-line gpt-line"></div>
                <div class="card-icon gpt-icon">✧</div>
                <div class="card-model">GPT</div>
                <div class="card-title">Decoder-only</div>
                <div class="card-description">
                    Designed for natural language generation
                    and conversational HR assistance.
                </div>
                <div class="card-watermark">GPT</div>
            </div>
            """
        )

    with c3:
        st.html(
            """
            <div class="custom-card comparison-card">
                <div class="card-top-line t5-line"></div>
                <div class="card-icon t5-icon">▤</div>
                <div class="card-model">T5</div>
                <div class="card-title">Encoder-Decoder</div>
                <div class="card-description">
                    Designed for text-to-text tasks,
                    including resume summarisation.
                </div>
                <div class="card-watermark">T5</div>
            </div>
            """
        )

    st.markdown("<br>", unsafe_allow_html=True)

    st.subheader("Model Overview")

    comparison_data = {
        "Model": ["BERT", "GPT", "T5"],
        "Primary Task": [
            "Resume Classification",
            "HR Question Answering",
            "Resume Summarisation",
        ],
        "Architecture": [
            "Encoder-only",
            "Decoder-only",
            "Encoder-Decoder",
        ],
        "Implementation Status": [
            "Completed",
            "In Progress",
            "Implemented - Testing",
        ],
    }

    st.dataframe(
        comparison_data,
        use_container_width=True,
        hide_index=True,
    )

    st.info(
        "Experimental performance results will be displayed "
        "after evaluating all three models."
    )


# ==========================================================
# FOOTER
# ==========================================================

st.html(
    """
    <div class="custom-footer">
        <strong>HRModelSelect</strong>
        &nbsp; | &nbsp; BERT · GPT · T5
        &nbsp; | &nbsp; Generative AI and AI Platform Engineering
    </div>
    """
)