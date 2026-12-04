"""Run from the project root:  python test_gpt.py

Runs the six original questions, the log-off regression question, a leave
question and a follow-up against the real Qwen2.5-0.5B-Instruct model.
The first run downloads the model.

Automatic checks are deliberately simple (they catch the known failure modes).
Read the answers yourself to judge quality.
"""
import re
import time

from modules.gpt_chatbot import generate_hr_response

QUESTIONS = [
    "What is the difference between casual leave, sick leave and earned leave?",
    "How should an HR recruiter evaluate a candidate with strong technical "
    "skills but no professional experience?",
    "What benefits do companies commonly provide to full-time employees?",
    "How should HR handle conflicts between two employees?",
    "What is a Performance Improvement Plan (PIP)?",
    "What is the exact maternity leave policy at TechNova Solutions?",
]
LOG_OFF_QUESTION = "What time can we log off work?"
GENERAL_HOURS_QUESTION = "What are the legal working hours in India?"

NOTICE_MARKER = "don't have access"
# Phrases that signal an invented, unsupported policy about working time.
UNSUPPORTED_HOURS_CLAIMS = ["any time", "anytime", "including weekends", "weekends and holidays"]
UNPAID_LEAVE_CLAIM = re.compile(
    r"\b(?:casual|sick|earned)\s+leaves?\b[^.!?\n]*\bunpaid\b", re.IGNORECASE
)


def ask(label, question, history=None):
    print(f"\n===== {label}: {question}")
    started = time.time()
    answer = generate_hr_response(question, history=history)
    print(answer)
    print(f"[{time.time() - started:.1f}s]")
    return answer


def main():
    failures = []

    for number, question in enumerate(QUESTIONS, start=1):
        answer = ask(f"Q{number}", question)
        if not answer.strip():
            failures.append(f"Q{number}: empty answer")
        if number == 1:
            lowered = answer.lower()
            for word in ("casual", "sick", "earned"):
                if word not in lowered:
                    failures.append(f"Q1: does not mention {word} leave")
            if UNPAID_LEAVE_CLAIM.search(answer):
                failures.append("Q1: describes casual/sick/earned leave as unpaid")
            if "verify" not in lowered:
                failures.append("Q1: missing 'verify' wording for legal details")
        if number == 6 and NOTICE_MARKER not in answer:
            failures.append("Q6: missing no-access notice")

    answer = ask("LOG-OFF", LOG_OFF_QUESTION)
    lowered = answer.lower()
    if NOTICE_MARKER not in lowered:
        failures.append("Log-off: missing no-access notice")
    for phrase in UNSUPPORTED_HOURS_CLAIMS:
        if phrase in lowered.replace("anytime arrangement", ""):
            failures.append(f"Log-off: contains unsupported claim '{phrase}'")
    for required in ("employment agreement", "hr handbook", "hr department"):
        if required not in lowered:
            failures.append(f"Log-off: does not mention '{required}'")
    if "shift" not in lowered:
        failures.append("Log-off: does not mention shift schedules")

    answer = ask("GENERAL HOURS", GENERAL_HOURS_QUESTION)
    if NOTICE_MARKER in answer.lower():
        failures.append("General hours: wrongly treated as company-specific")

    print("\n===== Follow-up (conversation memory) =====")
    first = QUESTIONS[4]
    first_answer = generate_hr_response(first)
    history = [
        {"role": "user", "content": first},
        {"role": "assistant", "content": first_answer},
    ]
    follow_answer = ask(
        "FOLLOW-UP", "Can you give me a short example of when it would be used?", history
    )
    if not follow_answer.strip():
        failures.append("Follow-up: empty answer")

    print("\n===== Summary =====")
    if failures:
        print("FAILED CHECKS:")
        for failure in failures:
            print(" -", failure)
    else:
        print("All automatic checks passed. Now read Q1, Q6 and the log-off answer and")
        print("confirm no company-specific timings, numbers or benefits are stated as fact.")


if __name__ == "__main__":
    main()
