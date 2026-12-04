import re
import textwrap

import streamlit as st
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM


# ============================================================
# CONFIGURATION
# ============================================================

MODEL_NAME = "Qwen/Qwen2.5-0.5B-Instruct"

MAX_NEW_TOKENS = 300
MAX_QUERY_CHARS = 2000
MAX_CONTEXT_CHARS = 6000
MAX_HISTORY_MESSAGES = 6


# ============================================================
# SYSTEM PROMPT
# ============================================================

SYSTEM_PROMPT = textwrap.dedent("""
You are an intelligent HR assistant designed primarily for
Indian workplaces.

YOUR RESPONSIBILITIES:
- Explain HR policies and procedures.
- Answer recruitment-related questions.
- Explain employee benefits.
- Explain leave types and workplace rules.
- Help recruiters evaluate candidates.
- Explain performance management and onboarding.

STRICT ACCURACY RULES:

1. Never invent company-specific policies.
2. Never invent working hours, leave balances or benefits.
3. Never invent legal section numbers or penalties.
4. Indian employment rules depend on state, establishment
   type, employee coverage and applicable legislation.
5. Clearly distinguish legal requirements from company policies.
6. Never claim that all Indian employees have identical
   leave entitlements.
7. Never claim that medical certificates are universally
   compulsory.
8. Never claim that advance approval is universally
   compulsory for sick leave.
9. Never claim that employees can log off whenever they want.
10. If information is unavailable, acknowledge it.

When company policy text is supplied, use that text as
the source for company-specific answers.

Do not mix up different policy sections.

If a supplied policy does not contain the answer, clearly
say that the information is not specified.

Give clear, concise and professional answers.

You provide general HR information, not legal advice.
""").strip()


# ============================================================
# LOAD MODEL
# ============================================================

@st.cache_resource
def load_gpt():

    tokenizer = AutoTokenizer.from_pretrained(
        MODEL_NAME
    )

    model = AutoModelForCausalLM.from_pretrained(
        MODEL_NAME,
        torch_dtype=torch.float32
    )

    model.eval()

    return tokenizer, model


# ============================================================
# TEXT UTILITIES
# ============================================================

def normalize(text):

    return re.sub(
        r"\s+",
        " ",
        (text or "").strip().lower()
    )


def clean_policy_line(line):

    line = line.strip()

    line = re.sub(
        r"^[-*•]\s*",
        "",
        line
    )

    line = re.sub(
        r"^\d+[\.)]\s*",
        "",
        line
    )

    return line.strip()


# ============================================================
# POLICY SECTION EXTRACTION
# ============================================================

def extract_policy_sections(context):

    sections = {}
    current_section = None

    for line in context.splitlines():

        line = line.strip()

        if not line:
            continue

        # Remove Markdown heading symbols
        cleaned_heading = re.sub(r"^#+\s*", "", line).strip()

        # Detect numbered headings such as:
        # 6. Overtime
        # # 6. Overtime
        # ## 6. Overtime
        heading_match = re.match(
            r"^#?\s*\d+[\.)]\s*(.+?)\s*$",
            cleaned_heading
        )

        if heading_match:

            current_section = normalize(
                heading_match.group(1)
            )

            sections[current_section] = []
            continue

        # Detect unnumbered headings
        if (
            len(cleaned_heading) < 65
            and not cleaned_heading.startswith(("-", "*", "•"))
            and cleaned_heading.endswith(":")
        ):

            current_section = normalize(
                cleaned_heading.rstrip(":")
            )

            sections[current_section] = []
            continue

        # Store policy content
        if current_section:

            cleaned = clean_policy_line(line)

            if cleaned:
                sections[current_section].append(cleaned)

    return sections


# ============================================================
# QUESTION INTENT DETECTION
# ============================================================

POLICY_INTENTS = {

    "overtime": [
        "overtime",
        "extra hours",
        "work extra hours",
        "work beyond working hours",
        "work after office hours"
    ],

    "work_from_home": [
        "work from home",
        "wfh",
        "remote work",
        "work remotely"
    ],

    "working_hours": [
        "working hours",
        "office hours",
        "office timing",
        "office timings",
        "log off",
        "log-off",
        "log out",
        "start work",
        "start working",
        "finish work",
        "end working hours",
        "report to work"
    ],

    "casual_leave": [
        "casual leave",
        "casual leaves",
        "cl",
    ],

    "sick_leave": [
        "sick leave",
        "sick leaves",
        "medical leave",
    ],

    "earned_leave": [
        "earned leave",
        "earned leaves",
        "privilege leave",
        "annual leave",
    ],

    "attendance": [
        "attendance",
        "late arrival",
        "late coming",
        "punctuality",
        "mark attendance",
    ],

    "benefits": [
        "employee benefits",
        "health insurance",
        "insurance coverage",
        "performance review",
        "employee bonus",
    ],

    "notice_period": [
        "notice period",
        "resignation",
        "resign",
        "early release",
        "final settlement",
    ]
}


SECTION_KEYWORDS = {

    "overtime": [
        "overtime"
    ],

    "work_from_home": [
        "work from home",
        "wfh",
        "remote work"
    ],

    "working_hours": [
        "working hours",
        "work timings",
        "attendance hours"
    ],

    "casual_leave": [
        "casual leave"
    ],

    "sick_leave": [
        "sick leave"
    ],

    "earned_leave": [
        "earned leave",
        "privilege leave",
        "annual leave"
    ],

    "attendance": [
        "attendance",
        "punctuality"
    ],

    "benefits": [
        "employee benefits",
        "benefits"
    ],

    "notice_period": [
        "notice period",
        "resignation"
    ]
}


def detect_intent(query):

    q = normalize(query)

    for intent, keywords in POLICY_INTENTS.items():

        for keyword in keywords:

            if keyword in q:
                return intent

    return None


# ============================================================
# COMPANY POLICY RETRIEVAL
# ============================================================

def get_policy_answer(query, context):

    if not context or not context.strip():
        return None

    q = normalize(query)

    # Map questions to their corresponding policy sections.
    intent_map = {
        "sick_leave": {
            "questions": [
                "sick leave", "sick leaves", "medical leave"
            ],
            "sections": ["sick leave"]
        },
        "casual_leave": {
            "questions": ["casual leave", "casual leaves"],
            "sections": ["casual leave"]
        },
        "earned_leave": {
            "questions": [
                "earned leave", "privilege leave", "annual leave"
            ],
            "sections": ["earned leave"]
        },
        "overtime": {
            "questions": [
                "overtime", "extra hours", "work extra hours"
            ],
            "sections": ["overtime"]
        },
        "work_from_home": {
            "questions": [
                "work from home", "wfh", "remote work"
            ],
            "sections": ["work from home"]
        },
        "working_hours": {
            "questions": [
                "working hours", "office timings", "log off",
                "log-off", "log out"
            ],
            "sections": ["working hours"]
        },
        "notice_period": {
            "questions": [
                "notice period", "resignation", "resign"
            ],
            "sections": ["resignation and notice period"]
        },
        "attendance": {
            "questions": [
                "attendance", "late arrival", "punctuality"
            ],
            "sections": ["attendance and punctuality"]
        },
        "benefits": {
            "questions": [
                "employee benefits", "health insurance", "insurance"
            ],
            "sections": ["employee benefits"]
        }
    }

    # Identify the relevant question category.
    selected_intent = None

    for intent, data in intent_map.items():

        if any(keyword in q for keyword in data["questions"]):
            selected_intent = intent
            break

    if not selected_intent:
        return None

    # Extract policy sections.
    sections = extract_policy_sections(context)

    target_keywords = intent_map[selected_intent]["sections"]

    # Find the matching section.
    for heading, contents in sections.items():

        if any(keyword in heading for keyword in target_keywords):

            if not contents:
                return (
                    "The relevant section exists, but it "
                    "does not contain sufficient information."
                )

            return (
                "**According to the supplied TechNova HR policy:**\n\n"
                + "\n".join(f"- {item}" for item in contents)
            )

    return (
        "I couldn't find this information in the supplied "
        "company HR policy. Please check with HR."
    )


# ============================================================
# COMPANY-SPECIFIC QUESTION DETECTION
# ============================================================

def is_company_question(query):

    q = normalize(query)

    workplace_keywords = [

        "log off",
        "log out",
        "working hours",
        "office timing",
        "shift timing",
        "overtime",
        "work from home",
        "wfh",
        "casual leave",
        "sick leave",
        "earned leave",
        "leave balance",
        "notice period",
        "attendance",
        "salary",
        "benefits",
        "insurance",
        "company policy"
    ]

    first_person = re.search(
        r"\b(we|our|my|me|i)\b",
        q
    )

    return bool(
        first_person
        and any(
            keyword in q
            for keyword in workplace_keywords
        )
    )


# ============================================================
# GENERAL HR ANSWERS
# ============================================================

def verified_hr_answer(query):

    q = normalize(query)

    # Casual leave entitlement

    if (
        "casual leave" in q
        and any(x in q for x in [
            "how many",
            "entitled",
            "entitlement",
            "days",
            "per year"
        ])
    ):

        return (
            "There is no single casual-leave entitlement "
            "that applies to every employee throughout India.\n\n"
            "The entitlement depends on the applicable state "
            "law, establishment type, employee coverage "
            "and company policy.\n\n"
            "Check your HR handbook or appointment letter "
            "for your exact entitlement."
        )

    # Sick leave without prior approval

    if (
        "sick leave" in q
        and any(x in q for x in [
            "without prior approval",
            "without approval",
            "before approval"
        ])
    ):

        return (
            "An employee who becomes unexpectedly ill may "
            "need to report sick leave without obtaining "
            "advance approval.\n\n"
            "The employee should inform their manager or HR "
            "as soon as reasonably possible and follow the "
            "organisation's absence-reporting procedure.\n\n"
            "Medical documentation may be required depending "
            "on applicable law or company policy."
        )

    # Difference between leave types

    if all(x in q for x in [
        "casual leave",
        "sick leave",
        "earned leave"
    ]):

        return (
            "**Casual Leave:** Used for short-term personal "
            "requirements and urgent matters.\n\n"

            "**Sick Leave:** Used when an employee is ill, "
            "injured or requires medical care.\n\n"

            "**Earned Leave:** Accumulates according to "
            "applicable rules or company policy and is "
            "generally used for planned holidays.\n\n"

            "Exact entitlements, payment, carry-forward "
            "and encashment depend on applicable law "
            "and company policy."
        )

    # General log-off question

    if any(x in q for x in [
        "what time can we log off",
        "when can we log off",
        "what time can i log off"
    ]):

        return (
            "Employees generally log off according to "
            "their assigned working hours and shift schedule.\n\n"
            "The exact timing depends on the employer's "
            "policy and employment agreement."
        )

    return None


# ============================================================
# CHAT HISTORY
# ============================================================

def clean_history(history):

    cleaned = []

    for item in (history or []):

        if (
            isinstance(item, dict)
            and item.get("role") in ["user", "assistant"]
            and isinstance(item.get("content"), str)
            and item["content"].strip()
        ):

            cleaned.append({

                "role": item["role"],

                "content": item["content"].strip()

            })

    return cleaned[-MAX_HISTORY_MESSAGES:]


# ============================================================
# BUILD PROMPT
# ============================================================

def build_prompt(tokenizer, query, context, history):

    system = SYSTEM_PROMPT

    if context:

        system += """

The user supplied company policy information.

Use the supplied policy as the ONLY source for
company-specific information.

Never invent information that is not present.

If the supplied policy does not answer the question,
say that the information is not specified.
"""

    messages = [

        {
            "role": "system",
            "content": system
        }

    ]

    messages.extend(
        clean_history(history)
    )

    messages.append({

        "role": "user",

        "content": query

    })

    while True:

        prompt = tokenizer.apply_chat_template(

            messages,

            tokenize=False,

            add_generation_prompt=True

        )

        token_count = len(
            tokenizer(prompt)["input_ids"]
        )

        if token_count <= 1800 or len(messages) <= 2:
            break

        # Remove oldest conversation turns.

        del messages[1:3]

    return prompt


# ============================================================
# MAIN RESPONSE GENERATION
# ============================================================

def generate_hr_response(
    user_query,
    context="",
    history=None
):

    query = (user_query or "").strip()

    if not query:

        raise ValueError(
            "Please enter a question."
        )

    query = query[:MAX_QUERY_CHARS]

    context = (context or "").strip()[
        :MAX_CONTEXT_CHARS
    ]

    # --------------------------------------------------------
    # PRIORITY 1: SUPPLIED COMPANY POLICY
    # --------------------------------------------------------

    if context:

        policy_answer = get_policy_answer(
            query,
            context
        )

        if policy_answer is not None:

            return policy_answer

        # If the question concerns the company's own policy,
        # do not let Qwen invent an answer.

        if is_company_question(query):

            return (
                "I couldn't find the requested information "
                "in the company policy text you supplied.\n\n"
                "Please check your HR handbook or contact "
                "your HR department."
            )

    # --------------------------------------------------------
    # PRIORITY 2: CONTROLLED GENERAL HR ANSWERS
    # --------------------------------------------------------

    fixed_answer = verified_hr_answer(query)

    if fixed_answer:

        return fixed_answer

    # --------------------------------------------------------
    # PRIORITY 3: QWEN MODEL
    # --------------------------------------------------------

    tokenizer, model = load_gpt()

    prompt = build_prompt(
        tokenizer,
        query,
        context,
        history
    )

    inputs = tokenizer(
        prompt,
        return_tensors="pt",
        truncation=True,
        max_length=1800
    ).to(model.device)

    with torch.no_grad():

        outputs = model.generate(

            **inputs,

            max_new_tokens=MAX_NEW_TOKENS,

            do_sample=False,

            repetition_penalty=1.08,

            pad_token_id=tokenizer.eos_token_id

        )

    generated_tokens = outputs[0][
        inputs["input_ids"].shape[-1]:
    ]

    response = tokenizer.decode(

        generated_tokens,

        skip_special_tokens=True

    ).strip()

    if not response:

        return (
            "I couldn't generate a reliable response. "
            "Please rephrase your question."
        )

    return response