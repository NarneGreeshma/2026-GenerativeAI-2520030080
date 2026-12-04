import streamlit as st

from modules.gpt_chatbot import generate_hr_response


# ==========================================================
# CONFIGURATION
# ==========================================================

HISTORY_KEY = "gpt_chat_history"
CONTEXT_KEY = "gpt_policy_context"
MAX_QUERY_CHARS = 2000

EXAMPLE_QUESTIONS = [
    "How many sick leaves are available?",
    "Can unused casual leaves be carried forward?",
    "What is the notice period?",
    "Can employees work overtime?",
    "What benefits do employees receive?",
    "What is the difference between BERT, GPT and T5?"
]


# ==========================================================
# GPT PAGE STYLING
# ==========================================================

def inject_gpt_styles():

    st.html("""
    <style>

    /* GPT welcome panel */

    .gpt-welcome {
        background: linear-gradient(
            125deg,
            var(--surface),
            var(--surface-elevated)
        );
        border: 1px solid var(--border);
        border-radius: 20px;
        padding: 30px;
        margin: 12px 0 25px 0;
        position: relative;
        overflow: hidden;
    }

    .gpt-eyebrow {
        color: var(--plum);
        font-size: 10px;
        font-weight: 800;
        letter-spacing: 2px;
        margin-bottom: 13px;
    }

    .gpt-welcome-title {
        color: var(--text);
        font-size: 27px;
        font-weight: 800;
        line-height: 1.3;
        margin-bottom: 10px;
    }

    .gpt-welcome-description {
        color: var(--muted);
        font-size: 13px;
        line-height: 1.8;
        max-width: 650px;
    }

    .gpt-status {
        display: inline-block;
        margin-top: 18px;
        padding: 7px 12px;
        border-radius: 20px;
        background: var(--success-bg);
        color: var(--sage);
        font-size: 10px;
        font-weight: 700;
    }

    /* Section headings */

    .gpt-section-label {
        color: var(--text);
        font-size: 16px;
        font-weight: 750;
        margin: 25px 0 5px 0;
    }

    .gpt-section-caption {
        color: var(--muted);
        font-size: 12px;
        margin-bottom: 15px;
    }

    /* Message appearance */

    [data-testid="stChatMessage"] {
        border-radius: 15px !important;
        border: 1px solid var(--border) !important;
        padding: 17px !important;
        margin-bottom: 13px !important;
    }

    [data-testid="stChatMessage"] p {
        color: var(--text) !important;
        line-height: 1.8 !important;
    }

    /* Chat input */

    [data-testid="stChatInput"] {
        background: var(--surface) !important;
        border: 1px solid var(--border) !important;
        border-radius: 15px !important;
        box-shadow: var(--shadow) !important;
    }

    [data-testid="stChatInput"] textarea {
        background: transparent !important;
        color: var(--text) !important;
    }

    [data-testid="stChatInput"] textarea::placeholder {
        color: var(--muted) !important;
    }

    /* Example question buttons */

    div[data-testid="stButton"] button {
        min-height: 55px;
        white-space: normal;
        text-align: left;
        padding: 10px 14px;
        font-size: 12px;
    }

    </style>
    """)


# ==========================================================
# WELCOME SCREEN
# ==========================================================

def render_welcome():

    st.html("""
    <div class="gpt-welcome">

        <div class="gpt-eyebrow">
            YOUR INTELLIGENT HR COMPANION
        </div>

        <div class="gpt-welcome-title">
            How can I help you today?
        </div>

        <div class="gpt-welcome-description">
            Ask questions about employee policies, workplace
            procedures, recruitment and HR management.
            Your AI assistant is ready to help.
        </div>

        <div class="gpt-status">
            ● HR ASSISTANT READY
        </div>

    </div>
    """)

    st.html("""
    <div class="gpt-section-label">
        Try asking something
    </div>

    <div class="gpt-section-caption">
        Select a suggested question to get started.
    </div>
    """)


# ==========================================================
# EXAMPLE QUESTIONS
# ==========================================================

def render_examples():

    selected_question = None

    questions = EXAMPLE_QUESTIONS[:4]

    col1, col2 = st.columns(2)

    for index, question in enumerate(questions):

        with col1 if index % 2 == 0 else col2:

            if st.button(
                question,
                key=f"gpt_suggestion_{index}",
                use_container_width=True
            ):
                selected_question = question

    return selected_question


# ==========================================================
# POLICY CONTEXT
# ==========================================================

def render_policy_context():

    with st.expander(
        "📄  Company policy knowledge",
        expanded=False
    ):

        st.markdown(
            "Provide your company's HR policy so the assistant "
            "can answer company-specific questions using that text."
        )

        st.text_area(
            "Company policy text",
            key=CONTEXT_KEY,
            height=180,
            placeholder=(
                "Paste your company's HR policy here..."
            )
        )

        if st.session_state.get(CONTEXT_KEY, "").strip():

            st.success(
                "Company policy information is available "
                "to the HR assistant."
            )

        else:

            st.info(
                "No company policy has been provided. "
                "The assistant will provide general HR guidance."
            )


# ==========================================================
# CHAT HISTORY
# ==========================================================

def render_history():

    history = st.session_state[HISTORY_KEY]

    for message in history:

        with st.chat_message(message["role"]):

            st.markdown(message["content"])


# ==========================================================
# RESPONSE GENERATION
# ==========================================================

def process_question(question):

    question = question.strip()

    if not question:
        return

    if len(question) > MAX_QUERY_CHARS:

        st.warning(
            f"Please keep your question under "
            f"{MAX_QUERY_CHARS} characters."
        )

        return

    history_before = list(
        st.session_state[HISTORY_KEY]
    )

    policy_text = st.session_state.get(
        CONTEXT_KEY,
        ""
    )

    # Display user message.

    with st.chat_message("user"):

        st.markdown(question)

    # Generate assistant response.

    with st.chat_message("assistant"):

        try:

            with st.spinner(
                "Thinking... Your HR assistant is preparing a response."
            ):

                answer = generate_hr_response(
                    question,
                    context=policy_text,
                    history=history_before
                )

        except Exception as error:

            st.error(
                "The HR assistant could not generate a response."
            )

            st.caption(
                f"{type(error).__name__}: {error}"
            )

            return

        if not answer:

            st.warning(
                "The model returned an empty response. "
                "Please try again."
            )

            return

        st.markdown(answer)

    # Save only successful conversations.

    st.session_state[HISTORY_KEY] = history_before + [
        {
            "role": "user",
            "content": question
        },
        {
            "role": "assistant",
            "content": answer
        }
    ]


# ==========================================================
# MAIN GPT PAGE
# ==========================================================

def render_gpt_page():

    inject_gpt_styles()

    # Initialise conversation.

    if HISTORY_KEY not in st.session_state:

        st.session_state[HISTORY_KEY] = []

    # Header description.

    st.caption(
        "Your conversational assistant for HR policies, "
        "employee benefits and workplace guidance."
    )

    st.caption(
        "General HR guidance only, not legal advice. "
        "Verify important company-specific and legal information."
    )

    # Policy context.

    render_policy_context()

    st.markdown(" ")

    # Clear conversation.

    if st.session_state[HISTORY_KEY]:

        col1, col2 = st.columns([5, 1])

        with col2:

            if st.button(
                "Clear chat",
                key="gpt_clear",
                use_container_width=True
            ):

                st.session_state[HISTORY_KEY] = []

                st.rerun()

    # Show welcome screen only when conversation is empty.

    if not st.session_state[HISTORY_KEY]:

        render_welcome()

        selected_question = render_examples()

    else:

        selected_question = None

    # Display previous messages.

    render_history()

    # Chat input.

    typed_question = st.chat_input(
        "Message your HR assistant..."
    )

    # Determine the submitted question.

    question = selected_question or typed_question

    if question:

        process_question(question)

        st.rerun()