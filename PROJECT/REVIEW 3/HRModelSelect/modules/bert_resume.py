from utils.pdf_extractor import extract_text_from_pdf
import re


SKILL_DATABASE = {
    "Python": ["python"],
    "Java": ["java"],
    "JavaScript": ["javascript"],
    "SQL": ["sql"],
    "HTML": ["html"],
    "CSS": ["css"],
    "ReactJS": ["reactjs", "react"],
    "MongoDB": ["mongodb"],
    "Machine Learning": ["machine learning"],
    "Deep Learning": ["deep learning"],
    "Generative AI": ["generative ai"],
    "BERT": ["bert"],
    "GPT": ["gpt"],
    "T5": ["t5"],
    "Random Forest": ["random forest"],
    "Gradient Boosting": ["gradient boosting", "gradient-boosted trees"],
    "Data Structures and Algorithms": [
        "data structures and algorithms",
        "data structures",
        "dsa"
    ],
    "Git": ["git"],
    "GitHub": ["github"],
    "Linux": ["linux"],
    "Cybersecurity": ["cybersecurity"],
    "Pandas": ["pandas"],
    "NumPy": ["numpy"],
    "Scikit-learn": ["scikit-learn", "sklearn"],
    "TensorFlow": ["tensorflow"],
    "PyTorch": ["pytorch"],
    "AWS": ["aws", "amazon web services"]
}


def extract_skills(text):

    if not text:
        return []

    text = text.lower()
    extracted_skills = []

    for skill, variations in SKILL_DATABASE.items():

        for variation in variations:

            pattern = (
                r"(?<![a-z0-9+#])"
                + re.escape(variation)
                + r"(?![a-z0-9+#])"
            )

            if re.search(pattern, text):
                extracted_skills.append(skill)
                break

    return extracted_skills


def process_resume(uploaded_file):

    resume_text = extract_text_from_pdf(uploaded_file)

    if resume_text:
        return resume_text

    return None


def match_skills(resume_text, job_description):

    candidate_skills = extract_skills(resume_text)
    required_skills = extract_skills(job_description)

    matched_skills = [
        skill for skill in required_skills
        if skill in candidate_skills
    ]

    missing_skills = [
        skill for skill in required_skills
        if skill not in candidate_skills
    ]

    if required_skills:
        matching_percentage = (
            len(matched_skills) / len(required_skills)
        ) * 100
    else:
        matching_percentage = 0

    return {
        "candidate_skills": candidate_skills,
        "required_skills": required_skills,
        "matched_skills": matched_skills,
        "missing_skills": missing_skills,
        "matching_percentage": round(matching_percentage, 2)
    }