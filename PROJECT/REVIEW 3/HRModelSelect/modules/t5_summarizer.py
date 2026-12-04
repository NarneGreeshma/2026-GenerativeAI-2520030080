"""
modules/t5_summarizer.py

Hybrid resume summarisation for HRModelSelect.
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass, field
from functools import lru_cache
from typing import Dict, List, Optional, Tuple

MODEL_NAME = "google/flan-t5-base"
NOT_MENTIONED = "Not Mentioned"
MIN_TEXT_CHARS = 40  # below this we treat the PDF as "no usable text"

# Short on purpose: long instructions make FLAN-T5 Base repeat them.
PROMPT_PREFIX = "Summarize this candidate profile in three sentences: "

# Strict mode: if ANY generated sentence is unsupported/misleading, reject the
# whole AI summary and use the template. Set False to keep only clean sentences.
STRICT_REJECT_ON_ANY_UNSUPPORTED = True

# Hybrid mode: if the T5 sentence for ONE section fails validation, only that
# section uses the rule-based wording (and is reported as rule-based). Set False
# to restore all-or-nothing behaviour.
ALLOW_PARTIAL_SECTION_FALLBACK = True
# Entries (certifications, projects, ...) per generated sentence; longer lists
# are split over several sentences so nothing is dropped.
MAX_ENTRIES_PER_SENTENCE = 5

# (key on ExtractedResume, label shown in the UI)
EXTRACTED_FIELD_LABELS: List[Tuple[str, str]] = [
    ("name", "Candidate Name"),
    ("education", "Educational Qualifications"),
    ("skills", "Technical Skills"),
    ("experience", "Work Experience / Internships"),
    ("projects", "Projects"),
    ("certifications", "Certifications"),
    ("strengths", "Strengths (only if explicitly stated)"),
]


# ======================================================================
# Data containers
# ======================================================================
@dataclass
class ExtractedResume:
    """Facts copied from the resume text (no AI involved)."""

    name: str = ""
    summary: List[str] = field(default_factory=list)  # candidate's own summary
    education: List[str] = field(default_factory=list)
    skills: List[str] = field(default_factory=list)
    experience: List[str] = field(default_factory=list)
    projects: List[str] = field(default_factory=list)
    certifications: List[str] = field(default_factory=list)
    strengths: List[str] = field(default_factory=list)
    additional: List[str] = field(default_factory=list)
    # non-bullet lines per section (usually titles); used by the fallback
    headlines: Dict[str, List[str]] = field(default_factory=dict)
    sections_found: List[str] = field(default_factory=list)

    def is_empty(self) -> bool:
        return not (
            self.name or self.education or self.skills or self.experience
            or self.projects or self.certifications or self.strengths
            or self.summary
        )


@dataclass
class SummaryResult:
    extracted: ExtractedResume
    ai_summary: str = ""
    # "flan-t5-base" | "rule-based template (T5 output rejected)" |
    # "rule-based template (model not used)" | "none"
    summary_source: str = "none"
    raw_model_output: str = ""
    model_input: str = ""
    removed_sentences: List[Tuple[str, List[str]]] = field(default_factory=list)
    unsupported_terms: List[str] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)
    # per-section provenance, e.g. {"education": "flan-t5-base", "projects": "rule-based"}
    section_sources: Dict[str, str] = field(default_factory=dict)

    @property
    def has_summary(self) -> bool:
        return bool(self.ai_summary.strip())

    @property
    def is_model_generated(self) -> bool:
        return self.summary_source.startswith("flan-t5")

    @property
    def has_model_content(self) -> bool:
        """True for pure T5 output AND for the 'hybrid: ...' label."""
        return "flan-t5" in self.summary_source


# ======================================================================
# Text cleaning
# ======================================================================
_BULLET_CHARS = "\u2022\u25cf\u25aa\u25a0\u25e6\u2023\u2043\u00b7\u25ba\u25b6\u27a2\u2713\u2714\u2192*"
_BULLET_RE = re.compile(r"^[\s" + re.escape(_BULLET_CHARS) + r"\-\u2013\u2014]+")
_PRIVATE_USE_RE = re.compile(r"[\uf000-\uf8ff]")  # Wingdings bullets from PDFs
_SPACED_CAPS_RE = re.compile(r"^(?:[A-Za-z] ){3,}[A-Za-z]$")  # "S K I L L S"
_PAGE_MARKER_RE = re.compile(r"^page\s*\d+(\s*(of|/)\s*\d+)?$", re.I)


def clean_text(text: Optional[str]) -> str:
    """Normalise raw PDF text. Returns '' for None / non-text input."""
    if not isinstance(text, str):
        return ""
    text = unicodedata.normalize("NFKC", text)
    text = text.replace("\r\n", "\n").replace("\r", "\n").replace("\f", "\n")
    text = re.sub(r"[\u200b\u200c\u200d\ufeff]", "", text)
    # Wingdings-style private-use glyphs are bullets in practice
    text = _PRIVATE_USE_RE.sub("\u2022", text)
    text = text.replace("\u00a0", " ")
    out_lines = []
    for line in text.split("\n"):
        line = re.sub(r"[ \t]+", " ", line).strip()
        if _SPACED_CAPS_RE.match(line):
            line = line.replace(" ", "")
        out_lines.append(line)
    text = "\n".join(out_lines)
    return re.sub(r"\n{3,}", "\n\n", text).strip()


def _split_bullet(line: str) -> Tuple[str, bool]:
    """Return (text without bullet marker, was_bullet)."""
    stripped = line.strip()
    m = _BULLET_RE.match(stripped)
    was_bullet = bool(m) and bool(m.group(0).strip())
    return (stripped[m.end():].strip() if m else stripped), was_bullet


def _is_noise(line: str) -> bool:
    if not line:
        return True
    if _PAGE_MARKER_RE.match(line):
        return True
    return not re.search(r"[A-Za-z0-9]", line)


# ======================================================================
# Section / heading recognition
# ======================================================================
def _norm_heading(s: str) -> str:
    s = s.strip()
    s = _BULLET_RE.sub("", s)
    s = s.rstrip(" :.-\u2013\u2014_")
    s = s.replace("&", " and ")
    s = re.sub(r"\s*[/|]\s*", " / ", s)
    return re.sub(r"\s+", " ", s).strip().lower()


_SECTION_ALIASES: Dict[str, List[str]] = {
    "summary": [
        "professional summary", "summary", "career summary", "profile",
        "professional profile", "career objective", "objective",
        "about me", "executive summary", "personal statement",
        "summary of qualifications", "profile summary",
    ],
    "skills": [
        "technical skills", "skills", "key skills", "core skills",
        "core competencies", "technical proficiency", "technical expertise",
        "skills and tools", "tools and technologies", "technologies",
        "it skills", "areas of expertise", "technical competencies",
        "skill set", "skillset", "skills summary", "technical skills and tools",
    ],
    "education": [
        "education", "educational qualifications", "educational qualification",
        "academic qualifications", "academic background", "academics",
        "education and training", "educational background",
        "academic details", "education details", "education and qualifications",
    ],
    "experience": [
        "experience", "work experience", "professional experience",
        "internship", "internships", "internship experience",
        "internship / experience", "internships / experience",
        "experience / internship", "experience / internships",
        "work experience / internships", "internship and experience",
        "employment", "employment history", "work history", "career history",
        "industrial experience", "relevant experience", "training and experience",
        "internship / work experience",
    ],
    "projects": [
        "projects", "project experience", "academic projects",
        "personal projects", "key projects", "technical projects",
        "project details", "major projects", "selected projects",
        "project work", "projects undertaken",
    ],
    "certifications": [
        "certifications", "certification", "certificates",
        "licenses and certifications", "courses and certifications",
        "certifications and courses", "professional certifications",
        "training and certifications", "certifications and achievements",
        "achievements and certifications",
    ],
    "strengths": [
        "strengths", "key strengths", "core strengths", "personal strengths",
        "strength",
    ],
    "additional": [
        "additional information", "additional details", "other information",
        "personal details", "personal information", "interests", "hobbies",
        "hobbies and interests", "languages", "languages known",
        "achievements", "awards", "awards and achievements",
        "extracurricular activities", "extra curricular activities",
        "declaration", "references", "publications", "volunteering",
    ],
}

_ALIAS_LOOKUP: Dict[str, str] = {}
for _sec, _names in _SECTION_ALIASES.items():
    for _n in _names:
        _ALIAS_LOOKUP[_norm_heading(_n)] = _sec

# Labels allowed to open a section when followed by content on the same line
# ("Education: B.Tech ..."). Kept strict so labels such as "Technologies:" or
# "Languages:" inside a project/skills block do not hijack the section.
_INLINE_LABELS: Dict[str, str] = {
    "professional summary": "summary", "summary": "summary",
    "career objective": "summary", "objective": "summary",
    "technical skills": "skills", "skills": "skills", "key skills": "skills",
    "core skills": "skills",
    "education": "education", "educational qualifications": "education",
    "academic qualifications": "education",
    "experience": "experience", "work experience": "experience",
    "professional experience": "experience", "internship": "experience",
    "internships": "experience",
    "projects": "projects", "project experience": "projects",
    "academic projects": "projects",
    "certifications": "certifications", "certificates": "certifications",
    "strengths": "strengths", "key strengths": "strengths",
    "core strengths": "strengths", "personal strengths": "strengths",
    "strength": "strengths",
}
_INLINE_RE = re.compile(r"^\s*[" + re.escape(_BULLET_CHARS) + r"\-]?\s*"
                        r"([A-Za-z][A-Za-z &/]{1,40}?)\s*:\s*(\S.*)$")


def _match_standalone_heading(line: str) -> Optional[str]:
    """Return canonical section if the whole line is a section heading."""
    if len(line) > 70:
        return None
    norm = _norm_heading(line)
    if not norm:
        return None
    if norm in _ALIAS_LOOKUP:
        return _ALIAS_LOOKUP[norm]
    # Composite such as "Skills / Tools" or "Education, Certifications":
    # accept only if short and EVERY part is a known heading.
    if len(norm.split()) <= 7:
        parts = [p.strip() for p in re.split(r"\s*/\s*|,", norm) if p.strip()]
        if len(parts) >= 2 and all(p in _ALIAS_LOOKUP for p in parts):
            return _ALIAS_LOOKUP[parts[0]]
    return None


def _match_inline_heading(line: str) -> Optional[Tuple[str, str]]:
    m = _INLINE_RE.match(line)
    if not m:
        return None
    label = _norm_heading(m.group(1))
    section = _INLINE_LABELS.get(label)
    if section:
        return section, m.group(2).strip()
    return None


# ======================================================================
# Name extraction
# ======================================================================
_NAME_STOPWORDS = {
    "resume", "curriculum", "vitae", "cv", "profile", "summary", "objective",
    "contact", "email", "e-mail", "phone", "mobile", "address", "education",
    "skills", "experience", "projects", "declaration", "page", "linkedin",
    "github", "portfolio", "engineer", "developer", "scientist", "analyst",
    "manager", "intern", "student", "fresher", "consultant", "designer",
    "architect", "administrator", "specialist", "officer", "executive",
    "trainee", "graduate", "of", "and", "the",
}
_NAME_PARTICLES = {"de", "da", "van", "von", "bin", "binti", "al", "el", "la",
                   "le", "di", "du", "ibn", "mc", "mac"}
_CONTACT_RE = re.compile(
    r"(\S+@\S+)|(https?://\S+)|((www\.)?(linkedin|github)\.com\S*)"
    r"|(\+?\d[\d\s\-().]{7,}\d)", re.I)
_NAME_WORD_RE = re.compile(r"^[A-Za-z][A-Za-z.'\u2019\-]*$")


def _looks_like_name(s: str, explicit: bool = False) -> bool:
    s = s.strip()
    if not s or len(s) > 45 or re.search(r"\d|@", s):
        return False
    words = s.split()
    if not (1 if explicit else 2) <= len(words) <= 5:
        return False
    for i, w in enumerate(words):
        if not _NAME_WORD_RE.match(w):
            return False
        if w.lower().strip(".") in _NAME_STOPWORDS:
            return False
        if w.lower() in _NAME_PARTICLES and i > 0:
            continue
        if not (w[0].isupper()):
            return False
    if _norm_heading(s) in _ALIAS_LOOKUP:
        return False
    return True


def _tidy_name(s: str) -> str:
    s = s.strip(" ,;:-|")
    if s.isupper() or s.islower():
        s = s.title()
    return re.sub(r"\s+", " ", s)


def extract_name(lines: List[str], header_lines: List[str]) -> str:
    """
    1) explicit "Name: ..." label in the first ~25 lines;
    2) otherwise one of the first 3 non-empty lines before the first heading.
    Returns '' when no reliable name is found (never guesses from e-mail).
    """
    for ln in lines[:25]:
        m = re.match(r"^\s*(?:candidate\s+)?name\s*[:\-]\s*(.+)$", ln, re.I)
        if m:
            cand = _CONTACT_RE.sub(" ", m.group(1)).strip()
            cand = re.split(r"\s*[|\u2022\u00b7;,]\s*", cand)[0]
            if _looks_like_name(cand, explicit=True):
                return _tidy_name(cand)

    for ln in header_lines[:3]:
        cleaned = _CONTACT_RE.sub(" ", ln)
        cleaned = re.sub(r"^(resume of|cv of)\s+", "", cleaned.strip(), flags=re.I)
        parts = [p.strip() for p in re.split(r"[|\u2022\u00b7;,]", cleaned) if p.strip()]
        if not parts:
            continue
        cand = parts[0]
        if _looks_like_name(cand):
            return _tidy_name(cand)
    return ""


# ======================================================================
# Section extraction
# ======================================================================
def _merge_wrapped_lines(items: List[Tuple[str, bool]]) -> List[Tuple[str, bool]]:
    """Join a non-bullet line to the previous one when it is clearly the tail of a
    wrapped sentence: it starts with a lower-case word ('classifier.'), or it is a
    1-3 word fragment ending in '.' after a bullet that had no full stop, or the
    previous line ends with ',' '(' '&', a dash or a dangling word such as 'of'/'and'."""
    out: List[Tuple[str, bool]] = []
    for text, was_bullet in items:
        if out and not was_bullet and text.split():
            prev_text, prev_bullet = out[-1]
            first = text.split()[0].strip(".,;:()")
            lower_start = first.isalpha() and first.islower()
            short_tail = (prev_bullet
                          and not prev_text.rstrip().endswith((".", "!", "?", ":", ";"))
                          and len(text.split()) <= 3 and text.rstrip().endswith("."))
            last = prev_text.rstrip().split()[-1].lower().strip(".,") if prev_text.strip() else ""
            open_end = (prev_text.rstrip().endswith((",", "(", "&", "—", "–", "|"))
                        or last in ("of", "and", "for", "the", "in", "at", "to", "with", "on", "by", "or"))
            if lower_start or short_tail or open_end:
                out[-1] = (prev_text + " " + text, prev_bullet)
                continue
        out.append((text, was_bullet))
    return out


def extract_resume_info(resume_text: Optional[str]) -> ExtractedResume:
    """Rule-based extraction. Content is copied as written in the resume."""
    text = clean_text(resume_text)
    info = ExtractedResume()
    if not text:
        return info

    raw_lines = [ln for ln in text.split("\n")]
    header: List[str] = []
    sections: Dict[str, List[Tuple[str, bool]]] = {}
    order: List[str] = []
    current: Optional[str] = None
    seen_inline = set()
    strengths_inline_open = False

    def open_section(sec: str) -> None:
        sections.setdefault(sec, [])
        if sec not in order:
            order.append(sec)

    for ln in raw_lines:
        s = ln.strip()
        if not s or _is_noise(s):
            continue

        # a bullet right after an inline "Strengths: ..." line continues it
        if strengths_inline_open:
            body, was_bullet = _split_bullet(s)
            if was_bullet and not _match_standalone_heading(s):
                sections["strengths"].append((body, True))
                continue
            strengths_inline_open = False
            current = "additional"
            open_section("additional")

        sec = _match_standalone_heading(s)
        if sec:
            current = sec
            open_section(sec)
            continue

        inline = _match_inline_heading(s)
        if inline:
            sec, rest = inline
            if sec == "strengths":
                open_section("strengths")
                sections["strengths"].append((rest, False))
                strengths_inline_open = True
                continue
            if sec not in seen_inline:
                seen_inline.add(sec)
                current = sec
                open_section(sec)
                sections[sec].append((rest, False))
                continue

        body, was_bullet = _split_bullet(s)
        if current is None:
            header.append(s)
        elif body:
            sections[current].append((body, was_bullet))

    for _sec in list(sections):
        if _sec != "skills":  # skill lines are often lower-case lists; never merge them
            sections[_sec] = _merge_wrapped_lines(sections[_sec])

    def lines_of(sec: str) -> List[str]:
        return [t for t, _ in sections.get(sec, []) if t]

    def heads_of(sec: str) -> List[str]:
        return [t for t, b in sections.get(sec, []) if t and not b]

    info.summary = lines_of("summary")
    info.education = lines_of("education")
    info.skills = lines_of("skills")
    info.experience = lines_of("experience")
    info.projects = lines_of("projects")
    info.certifications = lines_of("certifications")
    info.strengths = lines_of("strengths")
    info.additional = lines_of("additional")
    info.headlines = {s: heads_of(s) for s in sections}
    info.sections_found = [s for s in order if sections.get(s)]
    info.name = extract_name([ln.strip() for ln in raw_lines if ln.strip()], header)
    return info


# ======================================================================
# Small formatting helpers
# ======================================================================
def _cap(text: str, limit: int) -> str:
    text = re.sub(r"\s+", " ", text).strip()
    if len(text) <= limit:
        return text
    return text[:limit].rsplit(" ", 1)[0].rstrip(",;:- ")


def _sentence(text: str) -> str:
    text = text.strip().rstrip(".;:, ")
    return text + "." if text else ""


def skill_items(lines: List[str]) -> List[str]:
    """Flatten 'Category: a, b, c' lines into unique skill items."""
    items: List[str] = []
    seen = set()
    for ln in lines:
        body = ln
        if ":" in ln:
            head, tail = ln.split(":", 1)
            if len(head) <= 40:
                body = tail
        for it in re.split(r"[,;|\u2022\u00b7]", body):
            it = it.strip(" .")
            if it and it.lower() not in seen:
                seen.add(it.lower())
                items.append(it)
    return items


# ======================================================================
# Model input + fallback summary
# ======================================================================
def build_model_input(
    info: ExtractedResume,
    cleaned_text: str
) -> Tuple[str, List[str]]:
    """
    Creates structured candidate facts for FLAN-T5.

    Education, skills, experience, projects and certifications
    are kept in separate categories to reduce semantic confusion.
    """

    warnings: List[str] = []
    parts: List[str] = []

    # Candidate identity
    if info.name:
        parts.append(
            f"CANDIDATE NAME:\n{info.name}"
        )

    # Candidate's own profile
    

    # Education: academic qualifications ONLY
    if info.education:
        parts.append(
            "EDUCATION (ACADEMIC QUALIFICATIONS ONLY):\n"
            + _cap("; ".join(info.education), 250)
        )

    # Technical skills: never treat these as degrees
    if info.skills:
        skills = skill_items(info.skills)

        parts.append(
            "TECHNICAL SKILLS:\n"
            + ", ".join(skills[:20])
        )

    # Work experience
    if info.experience:
        parts.append(
            "WORK EXPERIENCE AND INTERNSHIPS:\n"
            + _cap("; ".join(info.experience), 300)
        )

    # Projects
    if info.projects:
        parts.append(
            "ACADEMIC AND PERSONAL PROJECTS:\n"
            + _cap("; ".join(info.projects), 300)
        )

    # Certifications
    if info.certifications:
        parts.append(
            "CERTIFICATIONS:\n"
            + _cap("; ".join(info.certifications), 200)
        )

    # Explicit strengths only
    if info.strengths:
        parts.append(
            "STRENGTHS EXPLICITLY MENTIONED:\n"
            + _cap("; ".join(info.strengths), 120)
        )

    has_sections = any([
        info.education,
        info.skills,
        info.experience,
        info.projects,
        info.certifications,
        info.summary
    ])

    if not has_sections:
        warnings.append(
            "No recognisable resume sections were found. "
            "The first part of the resume will be used instead."
        )

        return _cap(
            cleaned_text.replace("\n", " "),
            1500
        ), warnings

    # Explicit task instructions
    task = """
TASK:
Write a professional candidate summary in three sentences.

RULES:
1. Use only the facts provided above.
2. Mention academic qualifications ONLY from the EDUCATION section.
3. Mention programming languages, tools and databases ONLY as technical skills.
4. Never describe a technical skill as an academic degree.
5. Do not invent institutions, qualifications, dates or experience.
6. Do not assume missing information.
7. Write in clear third-person language.
"""

    structured_input = "\n\n".join(parts) + "\n\n" + task

    return structured_input, warnings


def build_fallback_summary(info: ExtractedResume) -> str:
    """Deterministic summary made only from extracted text (no AI)."""
    s: List[str] = []
    if info.name:
        s.append(f"This resume belongs to {info.name}.")
    if info.education:
        s.append(_sentence("Education listed: " + _cap("; ".join(_group_entries(info.education)), 500)))
    items = skill_items(info.skills)
    if items:
        s.append(_sentence("Technical skills listed include " + ", ".join(items[:25])))
    exp = info.headlines.get("experience") or info.experience
    if exp:
        s.append(_sentence("Experience / internships listed: " + _cap("; ".join(_tidy_list(exp[:2])), 400)))
    proj = info.headlines.get("projects") or info.projects
    if proj:
        titles = _group_entries(info.projects, info.headlines.get("projects"), True, titles_only=True)
        s.append(_sentence("Projects listed: " + _cap("; ".join(titles or _tidy_list(proj)), 500)))
    if info.certifications:
        s.append(_sentence("Certifications listed: " + _cap("; ".join(_group_entries(info.certifications)), 600)))
    if info.strengths:
        s.append(_sentence("Strengths stated in the resume: " + _cap("; ".join(info.strengths), 150)))
    return " ".join(s)


# ======================================================================
# Validation (heuristic)
# ======================================================================
_TOKEN_RE = re.compile(r"[A-Za-z][A-Za-z0-9+#.\-]*|\d+(?:\.\d+)?%?")

# Degree abbreviations: key -> (level, expansion). Expansion keeps only the
# first word after "of" so it can be compared with "Bachelor of X" phrases.
_ABBR_INFO = {
    "btech": ("bachelor", "bachelor of technology"),
    "be": ("bachelor", "bachelor of engineering"),
    "bsc": ("bachelor", "bachelor of science"),
    "bca": ("bachelor", "bachelor of computer"),
    "mtech": ("master", "master of technology"),
    "me": ("master", "master of engineering"),
    "msc": ("master", "master of science"),
    "mca": ("master", "master of computer"),
    "mba": ("master", "master of business"),
    "phd": ("doctor", "doctor of philosophy"),
}
_ABBR_RE = re.compile(
    r"(?<![A-Za-z])(B\.?\s?Tech|M\.?\s?Tech|B\.\s?E|M\.\s?E|BE|ME|"
    r"B\.?\s?Sc|M\.?\s?Sc|BCA|MCA|MBA|Ph\.?\s?D)(?![A-Za-z])\.?")
_LEVEL_RE = re.compile(r"\b(bachelor|master|doctor)(?:s|ate|al)?\b", re.I)
_DEGREE_PHRASE_RE = re.compile(r"\b(Bachelor|Master|Doctor)s?\s+of\s+([A-Za-z]+)", re.I)

# Words that signal a claim the resume must itself contain.
_RISK_WORDS = {
    "university", "college", "institute", "school", "phd", "doctorate",
    "senior", "lead", "manager", "director", "architect", "principal",
    "patent", "patents", "publication", "publications", "published",
    "award", "awards", "scholarship", "scholarships",
}
# Degree words are validated by the dedicated degree checks, not as plain tokens.
_DEGREE_WORDS = {"bachelor", "bachelors", "master", "masters", "doctor",
                 "doctors", "doctorate", "doctoral"}
_GENERIC_OK = {
    "i", "a", "the", "and", "of", "in", "at", "for", "with", "on", "to", "an",
    "he", "she", "they", "his", "her", "their", "candidate", "resume",
    "english", "internship", "project", "projects", "skills", "education",
    "experience", "certification", "certifications", "strengths", "profile",
    "technical",
}


def _abbr_key(s: str) -> str:
    return re.sub(r"[.\s]", "", s).lower()


def _norm_tok(tok: str) -> str:
    return tok.strip(".-").lower().replace(".", "")


def _num_norm(tok: str) -> str:
    return tok.rstrip("%").rstrip(".")


class _SourceIndex:
    """Everything the summary is allowed to mention, taken from the resume."""

    def __init__(self, text: str):
        self.vocab, self.numbers = set(), set()
        self.abbrs, self.levels, self.phrases = set(), set(), set()
        for tok in _TOKEN_RE.findall(text):
            if tok[0].isdigit():
                self.numbers.add(_num_norm(tok))
                continue
            self.vocab.add(_norm_tok(tok))
            for part in re.split(r"[.\-]", tok.lower()):
                if part:
                    self.vocab.add(part)
        for m in _ABBR_RE.finditer(text):
            key = _abbr_key(m.group(1))
            if key in _ABBR_INFO:
                lvl, phrase = _ABBR_INFO[key]
                self.abbrs.add(key)
                self.levels.add(lvl)
                self.phrases.add(phrase)
        for m in _LEVEL_RE.finditer(text):
            self.levels.add(m.group(1).lower())
        for m in _DEGREE_PHRASE_RE.finditer(text):
            self.phrases.add(f"{m.group(1).lower()} of {m.group(2).lower()}")

    def token_supported(self, tok: str) -> bool:
        if _norm_tok(tok) in self.vocab:
            return True
        parts = [p for p in re.split(r"[.\-]", tok.lower()) if p]
        return len(parts) > 1 and all(p in self.vocab for p in parts)


def find_unsupported_terms(sentence: str, source) -> List[str]:
    """
    Return terms in `sentence` that cannot be found in the resume text.
    `source` is the resume text (str) or a pre-built index.

    Checks: numbers; capitalised / mixed-case words (names, places, tools);
    institution & seniority words; degree abbreviations, degree levels and
    "Bachelor/Master of X" phrases.

    LIMITATIONS: sentence-initial words are only checked against the risk-word
    list, and wrong-but-present words (e.g. swapped skills) are not detected.
    """
    idx = source if isinstance(source, _SourceIndex) else _SourceIndex(source)
    flagged: List[str] = []

    def add(term: str) -> None:
        if term and term not in flagged:
            flagged.append(term)

    # degree-specific checks
    for m in _ABBR_RE.finditer(sentence):
        key = _abbr_key(m.group(1))
        if key in _ABBR_INFO and key not in idx.abbrs \
                and _ABBR_INFO[key][1] not in idx.phrases:
            add(m.group(1))
    for m in _LEVEL_RE.finditer(sentence):
        if m.group(1).lower() not in idx.levels:
            add(m.group(0))
    for m in _DEGREE_PHRASE_RE.finditer(sentence):
        phrase = f"{m.group(1).lower()} of {m.group(2).lower()}"
        if phrase not in idx.phrases:
            add(m.group(0))

    # token-level checks
    tokens = [m.group(0) for m in _TOKEN_RE.finditer(sentence)]
    for i, tok in enumerate(tokens):
        if tok[0].isdigit():
            if _num_norm(tok) not in idx.numbers:
                add(tok)
            continue
        low = tok.lower().strip(".-")
        if low in _DEGREE_WORDS:
            continue
        if low in _RISK_WORDS:
            if not idx.token_supported(tok):
                add(tok.strip(".-"))
            continue
        looks_proper = tok[0].isupper() or any(c.isupper() for c in tok[1:])
        if i > 0 and looks_proper and low not in _GENERIC_OK:
            if not idx.token_supported(tok):
                add(tok.strip(".-"))
    return flagged


def _split_sentences(text: str) -> List[str]:
    text = re.sub(r"\s+", " ", text).strip()
    if not text:
        return []
    return [p.strip() for p in re.split(r"(?<=[.!?])\s+(?=[A-Z0-9])", text) if p.strip()]


_INSTRUCTION_MARKERS = (
    "summarize", "candidate profile", "candidate facts", "third person",
    "do not invent", "never describe", "using only the facts", "three sentences",
)
_FACT_LABEL_RE = re.compile(
    r"^(candidate|profile|education|skills|experience|projects|certifications|strengths)\s*:", re.I)


def _looks_like_echo(raw: str, model_input: str) -> Optional[str]:
    """Detect instructions and copied input instead of genuine summaries."""

    low = raw.lower().strip()
    input_low = model_input.lower().strip()

    if len(raw.split()) < 8:
        return "The model output was too short to be a summary."

    if "summarize" in low or "candidate profile" in low:
        return "The model repeated the instruction instead of summarising."

    if _FACT_LABEL_RE.match(raw):
        return "The model copied the input facts instead of summarising."

    # Detect long copied portions of the model input.
    if len(raw.split()) >= 12 and low in input_low:
        return "The model copied a portion of the input instead of summarising."

    # Detect outputs that are almost as long as the input.
    if len(model_input) > 300 and len(raw) > 0.85 * len(model_input):
        return "The model output was almost as long as its input (copy, not summary)."

    return None


_DEGREE_FIELD_RE = re.compile(
    r"\b(?:degree|bachelor(?:'s)?|master(?:'s)?|b\.?\s?tech|m\.?\s?tech|"
    r"b\.?\s?sc|m\.?\s?sc|mba)\b[^.!?]*?\bin\s+(.+)$", re.I)
_FIELD_END_RE = re.compile(
    r"[,;.!?]|\b(?:with|from|at|who|having|has|have|is|was|"
    r"and\s+(?:has|have|is|was|skills|experience|proficient|skilled))\b", re.I)


def _word_in(needle: str, haystack: str) -> bool:
    return bool(re.search(r"(?<![A-Za-z0-9])" + re.escape(needle) + r"(?![A-Za-z0-9])",
                          haystack))


def find_skill_as_degree(sentence: str, education_text: str, skills: List[str]) -> List[str]:
    """Flag e.g. 'degree in Python' when Python is a listed skill, not in Education."""
    m = _DEGREE_FIELD_RE.search(sentence)
    if not m:
        return []
    field_text = _FIELD_END_RE.split(m.group(1), maxsplit=1)[0].strip().lower()
    edu = education_text.lower()
    hits = []
    for sk in skills:
        sk_l = sk.lower().strip()
        if len(sk_l) < 2:
            continue
        if _word_in(sk_l, field_text) and not _word_in(sk_l, edu):
            hits.append(sk)
    return hits


_CLAIM_RE = re.compile(
    r"\b(graduat\w*|alumn\w*|pursuing|currently|completed|expert\w*|proficien\w*|"
    r"extensive\w*|senior|years?|successfully)\b", re.I)


def find_unsupported_claims(sentence: str, idx: "_SourceIndex") -> List[str]:
    """Flag status / skill-level claims ('graduated', 'expert', ...) that the
    resume itself never makes. Graduation is never assumed."""
    flagged: List[str] = []
    for m in _CLAIM_RE.finditer(sentence):
        word = m.group(1)
        if word.lower() not in idx.vocab and word not in flagged:
            flagged.append(word)
    return flagged


def validate_summary(raw: str, source_text: str, model_input: str,
                     info: Optional[ExtractedResume] = None):
    """
    Returns (kept_sentences, removed, echo_reason); `removed` is a list of
    (sentence, [problems]). Rejects echoes, repeated sentences, terms not found
    in the resume, and skills described as academic degrees.
    """
    echo = _looks_like_echo(raw, model_input)
    if echo:
        return [], [], echo

    idx = _SourceIndex(source_text)
    info = info or extract_resume_info(source_text)
    education_text = " ".join(info.education)
    skills = skill_items(info.skills)

    kept, removed, seen = [], [], set()
    for sent in _split_sentences(raw):
        key = sent.lower()
        if key in seen:
            continue
        seen.add(key)
        bad = find_unsupported_terms(sent, idx)
        for sk in find_skill_as_degree(sent, education_text, skills):
            bad.append(f"'{sk}' is a skill, not a degree field")
        for claim in find_unsupported_claims(sent, idx):
            bad.append(f"'{claim}' is a claim the resume does not make")
        if bad:
            removed.append((sent, bad))
        else:
            kept.append(sent)
    return kept, removed, None


# ======================================================================
# FLAN-T5 wrapper (lazy: torch/transformers are imported only when used)
# ======================================================================
class T5ResumeSummarizer:
    """Thin wrapper around FLAN-T5. It only turns a prompt into text; all
    fact handling (masking, restoring, validating) happens outside the model."""

    def __init__(self, model_name: str = MODEL_NAME):
        self.model_name = model_name
        self._tokenizer = None
        self._model = None
        self._device = "cpu"

    def load(self) -> None:
        if self._model is not None:
            return

        import torch
        from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

        self._device = "cuda" if torch.cuda.is_available() else "cpu"
        self._tokenizer = AutoTokenizer.from_pretrained(self.model_name)
        self._model = AutoModelForSeq2SeqLM.from_pretrained(self.model_name)
        self._model.to(self._device)
        self._model.eval()

    def generate(self, facts_text: str, prefix: str = "", max_new_tokens: int = 96) -> str:
        """
        Generate text for ONE prompt.

        `prefix` is forced as the first words of the answer (decoder prefix), so
        the model cannot echo the instruction, cannot open with "graduated"
        etc., and simply continues the sentence. The returned string includes
        the prefix. Beam search is deterministic; no_repeat_ngram_size and
        repetition_penalty are deliberately NOT used because they would stop
        the model from writing several placeholders such as "EDU1, EDU2".
        """
        import torch

        self.load()
        tok = self._tokenizer

        inputs = tok(
            facts_text,
            return_tensors="pt",
            truncation=True,
            max_length=512,
        ).to(self._device)

        gen_kwargs = dict(
            max_new_tokens=max_new_tokens,
            num_beams=4,
            do_sample=False,
            early_stopping=True,
        )

        if prefix:
            start_id = self._model.config.decoder_start_token_id
            prefix_ids = tok(prefix, add_special_tokens=False, return_tensors="pt").input_ids
            start = torch.full((1, 1), start_id, dtype=prefix_ids.dtype)
            gen_kwargs["decoder_input_ids"] = torch.cat([start, prefix_ids], dim=1).to(self._device)

        with torch.no_grad():
            output_ids = self._model.generate(**inputs, **gen_kwargs)

        return tok.decode(output_ids[0], skip_special_tokens=True).strip()


# ======================================================================
# Hybrid generation: facts are frozen, FLAN-T5 writes the sentence around them
# ======================================================================
# Every protected fact (degree line, institution, dates, CGPA, certification
# title + provider, project line, ...) is replaced by a code such as EDU1 or
# CRT3 BEFORE the model sees anything. The model can therefore neither misspell
# nor invent them. After generation the codes are swapped back for the exact
# text copied from the resume.
_SECTION_ORDER = ["education", "skills", "experience", "projects",
                  "certifications", "strengths"]
_SECTION_CODE = {"education": "EDU", "skills": "SKL", "experience": "EXP",
                 "projects": "PRJ", "certifications": "CRT", "strengths": "STR"}
# key -> (label in the prompt, forced sentence start, forced start of later chunks)
_SECTION_PHRASES = {
    "education": ("education", "education includes", "education also includes"),
    "skills": ("technical skills", "technical skills include", "technical skills also include"),
    "experience": ("experience", "experience includes", "experience also includes"),
    "projects": ("projects", "projects include", "projects also include"),
    "certifications": ("certifications", "certifications include", "certifications also include"),
    "strengths": ("stated strengths", "stated strengths include", "stated strengths also include"),
}
_CODE_RE = re.compile(r"\b(?:NAM|EDU|SKL|EXP|PRJ|CRT|STR)\d+\b")
_WORD_RE = re.compile(r"[A-Za-z]+")
_LEAK_RE = re.compile(r"\b(?:write|sentence|codes?|mention|unchanged|summari[sz]e|instruction)\b", re.I)

# The ONLY words FLAN-T5 may write itself. Everything factual must arrive via a
# code. Any other word (e.g. "focus", "graduated", "Examples") rejects the section.
_GLUE_WORDS = {
    "the", "a", "an", "and", "as", "well", "also", "with", "of", "in", "on", "for",
    "to", "or", "at", "along", "both", "plus", "additionally", "candidate", "s",
    "has", "have", "is", "are", "includes", "include", "including", "such",
    "listed", "lists",
}
for _lab, _p1, _p2 in _SECTION_PHRASES.values():
    _GLUE_WORDS.update(re.findall(r"[a-z]+", f"{_lab} {_p1} {_p2}".lower()))


@dataclass
class SectionPlan:
    key: str                  # education / skills / ...
    slots: Dict[str, str]     # code -> exact text copied from the resume
    prefix: str               # forced start of the sentence (codes only, no facts)
    prompt: str               # what the model reads (codes only, no facts)
    max_new_tokens: int = 96


@dataclass
class HybridOutcome:
    summary: str = ""
    source: str = "none"
    used_ai: bool = False
    reason: str = ""
    section_sources: Dict[str, str] = field(default_factory=dict)
    rejected_sections: List[str] = field(default_factory=list)
    prompts: List[str] = field(default_factory=list)
    raw_outputs: List[str] = field(default_factory=list)
    removed: List[Tuple[str, List[str]]] = field(default_factory=list)
    unsupported: List[str] = field(default_factory=list)


# ---- grouping extracted lines into whole "facts" ----------------------
_NUMBERING_RE = re.compile(r"^\s*\(?\d{1,2}[.)]\s+")
_MONTH = r"(?:jan|feb|mar|apr|may|jun|jul|aug|sep|sept|oct|nov|dec)[a-z]*"
_DETAIL_WORD_RE = re.compile(
    r"(?i)\b(?:cgpa|gpa|percentage|percent|score|grade|marks|class|present|ongoing|"
    r"expected|to|till|until|since|duration|years?|out|of|" + _MONTH + r")\b")


_IRREGULAR_VERBS = {"built", "led", "ran", "wrote", "made", "taught", "drove", "won",
                    "began", "held", "chose", "gave", "took", "sent", "set"}


def _strip_numbering(line: str) -> str:
    return _NUMBERING_RE.sub("", line).strip()


def _clean_piece(text: str) -> str:
    return text.strip().rstrip(".;:, ")


def _is_detail_line(line: str, allow_description: bool = False) -> bool:
    """Date / score lines ('2022-2026, CGPA: 8.4/10') belong to the previous entry."""
    rest = _DETAIL_WORD_RE.sub(" ", line)
    if not re.search(r"[A-Za-z]", rest):
        return True
    if re.search(r"\s[|\u2013\u2014-]\s", line):     # "Title | tech" / "Title - tech" is a title
        return False
    if not allow_description:
        return False
    words = line.split()
    if len(words) >= 5 and re.match(r"^[A-Z][a-z]+(?:ed|ing)\b", line):
        return True                                    # "Assisted with ...", "Developing ..."
    if len(words) >= 5 and words[0].lower() in _IRREGULAR_VERBS:
        return True                                    # "Built ...", "Led ..."
    # a full sentence: starts like one and ends with a full stop (titles rarely do)
    return len(words) >= 8 and line.rstrip().endswith(".") and line[0].isupper()


_TITLE_SEP_RE = re.compile(r"\s[\u2014\u2013|\-]\s")   # " — "  " – "  " | "  " - "


def _tidy_list(lines: List[str]) -> List[str]:
    """Drop list numbering ('1.') and trailing punctuation; text is otherwise exact."""
    return [t for t in (_clean_piece(_strip_numbering(x)) for x in lines) if t]


def _group_entries(lines: List[str], headlines: Optional[List[str]] = None,
                   allow_description: bool = False, titles_only: bool = False) -> List[str]:
    """One string per real-world entry, text copied exactly (details in brackets;
    `titles_only=True` returns just the first line of each entry).

    Where entries have descriptions (experience, projects) a line is a TITLE when it
    contains a separator (' — ', ' | ', ' - ') and is not just a date; every other
    line is a detail of the previous title. This works whether the title or the
    description is the bulleted line. Without separators we fall back to bullet
    structure (headlines) and then to date / sentence heuristics."""
    heads = set(headlines or [])
    cleaned = [(raw, _strip_numbering(raw)) for raw in lines]
    cleaned = [(raw, ln) for raw, ln in cleaned if _clean_piece(ln)]

    def title_like(ln: str) -> bool:
        return bool(_TITLE_SEP_RE.search(ln)) and not _is_detail_line(ln, False)

    sep_mode = False
    if allow_description:
        flags = [title_like(ln) for _, ln in cleaned]
        sep_mode = any(flags) and not all(flags)
    use_heads = (not sep_mode) and bool(heads) and any(raw not in heads for raw, _ in cleaned)

    entries: List[List] = []
    for raw, ln in cleaned:
        if sep_mode:
            detail = not title_like(ln)
        elif use_heads:
            detail = (raw not in heads) or _is_detail_line(ln, False)
        else:
            detail = _is_detail_line(ln, allow_description)
        if detail and entries:
            entries[-1][1].append(_clean_piece(ln))
        else:
            entries.append([_clean_piece(ln), []])
    out, seen = [], set()
    for main, details in entries:
        text = main + (" (" + "; ".join(details) + ")" if details and not titles_only else "")
        if text.lower() not in seen:
            seen.add(text.lower())
            out.append(text)
    return out


def _skill_groups(info: ExtractedResume) -> List[str]:
    """Skills grouped the way the resume groups them (one group per line)."""
    groups, seen = [], set()
    for ln in info.skills:
        items = [i for i in skill_items([ln]) if i.lower() not in seen]
        seen.update(i.lower() for i in items)
        if items:
            groups.append(", ".join(items))
    if len(groups) > 6 or any(g.count(",") >= 8 for g in groups):
        flat = skill_items(info.skills)
        groups = [", ".join(flat[i:i + 5]) for i in range(0, len(flat), 5)]
    return groups


def build_section_plans(info: ExtractedResume) -> List[SectionPlan]:
    """One plan per sentence. Empty sections produce no plan (T5 is never asked)."""
    h = info.headlines or {}
    entries_by_key = {
        "education": _group_entries(info.education),
        "skills": _skill_groups(info),
        "experience": _group_entries(info.experience, h.get("experience"), True),
        "projects": _group_entries(info.projects, h.get("projects"), True),
        "certifications": _group_entries(info.certifications),
        "strengths": _group_entries(info.strengths),
    }
    plans: List[SectionPlan] = []
    name_used = False
    for key in _SECTION_ORDER:
        entries = entries_by_key[key]
        if not entries:
            continue
        label, first_phrase, more_phrase = _SECTION_PHRASES[key]
        code = _SECTION_CODE[key]
        step = max(1, MAX_ENTRIES_PER_SENTENCE)
        for part, start in enumerate(range(0, len(entries), step)):
            chunk = entries[start:start + step]
            slots = {f"{code}{start + i + 1}": t for i, t in enumerate(chunk)}
            codes = list(slots)
            if info.name and not name_used and part == 0:
                subject = "NAM1's"
                slots["NAM1"] = info.name
                name_used = True
            else:
                subject = "The candidate's"
            prefix = f"{subject} {first_phrase if part == 0 else more_phrase}"
            prompt = (
                f"Write one sentence listing the candidate's {label}. "
                f"Mention each of these codes exactly once and keep them unchanged: "
                f"{', '.join(codes)}. Do not add any other information.\n"
                f"{label.capitalize()}: {'; '.join(codes)}\nSentence:"
            )
            plans.append(SectionPlan(key=key, slots=slots, prefix=prefix, prompt=prompt,
                                     max_new_tokens=min(160, 24 + 14 * len(codes))))
    return plans


def _fallback_for_section(info: ExtractedResume, key: str) -> str:
    """Existing rule-based wording, restricted to one section."""
    sub = ExtractedResume()
    setattr(sub, key, list(getattr(info, key)))
    sub.headlines = {key: list((info.headlines or {}).get(key, []))}
    return build_fallback_summary(sub)


# ---- checking one generated sentence ------------------------------------
def check_section_draft(raw: str, plan: SectionPlan, idx: "_SourceIndex",
                        education_text: str, skills: List[str]
                        ) -> Tuple[str, List[str], List[str]]:
    """
    Returns (restored_sentence, problems, offending_terms).
    A sentence is accepted only when `problems` is empty.
    """
    problems: List[str] = []
    terms: List[str] = []
    text = re.sub(r"\s+", " ", raw or "").strip()
    text = re.sub(r"\s+(['\u2019]s)\b", r"\1", text)
    text = re.sub(r"\s+([,.;:])", r"\1", text)
    text = re.sub(r"\b(includes?)\s*:", r"\1", text)
    if not text:
        return "", ["T5 returned an empty sentence."], terms

    # 1) placeholders: all present, none invented, none repeated
    found = _CODE_RE.findall(text)
    for c in dict.fromkeys(found):
        if c not in plan.slots:
            problems.append(f"invented placeholder {c}")
        elif found.count(c) > 1:
            problems.append(f"placeholder {c} repeated")
    for c in plan.slots:
        if c not in found:
            problems.append(f"placeholder {c} missing (a fact was dropped)")

    # 2) everything T5 typed itself must be a neutral connecting word
    typed = re.sub(r"['\u2019]s\b", " ", _CODE_RE.sub(" ", text))
    if _LEAK_RE.search(typed):
        problems.append("prompt text leaked into the output")
    if re.search(r"\d", typed):
        problems.append("T5 typed a number itself")
    for m in _CLAIM_RE.finditer(typed):
        problems.append(f"unsupported claim '{m.group(1)}'")
        terms.append(m.group(1))
    foreign = [w for w in dict.fromkeys(_WORD_RE.findall(typed))
               if w.lower() not in _GLUE_WORDS and w not in terms]
    if foreign:
        problems.append("T5 wrote words that are not part of the resume facts: "
                        + ", ".join(foreign))
        terms.extend(foreign)
    if problems:
        return "", problems, terms

    # 3) restore the exact facts, then run the existing strict term checks
    restored = _CODE_RE.sub(lambda m: plan.slots[m.group(0)], text)
    if not restored.endswith((".", "!", "?")):
        restored += "."
    unsupported = find_unsupported_terms(restored, idx)
    unsupported += [f"{sk} (skill, not a degree field)"
                    for sk in find_skill_as_degree(restored, education_text, skills)]
    if unsupported:
        problems.append("unsupported terms: " + ", ".join(unsupported))
        terms.extend(unsupported)
        return "", problems, terms
    return restored, problems, terms


def generate_hybrid_summary(info: ExtractedResume, source_text: str,
                            summarizer: "T5ResumeSummarizer") -> HybridOutcome:
    out = HybridOutcome()
    plans = build_section_plans(info)
    if not plans:
        out.reason = "There were no extracted sections for T5 to summarise."
        return out

    idx = _SourceIndex(source_text)
    education_text = " ".join(info.education)
    skills = skill_items(info.skills)

    accepted: Dict[str, List[str]] = {}
    failed: List[str] = []
    planned: List[str] = []
    for plan in plans:
        if plan.key not in planned:
            planned.append(plan.key)
        out.prompts.append(f"[{plan.key}] {plan.prompt}")
        raw = summarizer.generate(plan.prompt, prefix=plan.prefix,
                                  max_new_tokens=plan.max_new_tokens)
        out.raw_outputs.append(f"[{plan.key}] {raw}")
        sentence, problems, terms = check_section_draft(raw, plan, idx, education_text, skills)
        if problems:
            if plan.key not in failed:
                failed.append(plan.key)
            out.removed.append((raw, problems))
            for t in terms:
                if t not in out.unsupported:
                    out.unsupported.append(t)
        else:
            accepted.setdefault(plan.key, []).append(sentence)

    ok_keys = [k for k in planned if k not in failed]
    out.rejected_sections = list(failed)
    if not ok_keys:
        out.reason = "Every T5 sentence failed validation."
        return out
    if failed and not ALLOW_PARTIAL_SECTION_FALLBACK:
        out.reason = ("At least one T5 sentence failed validation and partial "
                      "fallback is switched off.")
        return out

    # final gate: the existing validator runs over everything the model wrote
    ai_text = " ".join(s for k in ok_keys for s in accepted[k])
    if len(ai_text.split()) >= 8:
        _, removed, echo = validate_summary(ai_text, source_text, "", info)
        if echo or removed:
            out.removed.extend(removed)
            out.reason = echo or "The final validator rejected the assembled AI text."
            return out

    parts: List[str] = []
    for key in planned:
        if key in failed:
            parts.append(_fallback_for_section(info, key))
            out.section_sources[key] = "rule-based"
        else:
            parts.extend(accepted[key])
            out.section_sources[key] = "flan-t5-base"
    out.summary = " ".join(p for p in parts if p)
    out.used_ai = True
    if failed:
        out.source = ("hybrid: flan-t5-base (" + ", ".join(ok_keys)
                      + ") + rule-based (" + ", ".join(failed) + ")")
    else:
        out.source = "flan-t5-base"
    return out


@lru_cache(maxsize=1)
def get_summarizer() -> T5ResumeSummarizer:
    """Single shared instance, so the model is loaded once per process."""
    return T5ResumeSummarizer()


# ======================================================================
# Public entry point
# ======================================================================
def summarize_resume(
    resume_text: Optional[str],
    use_model: bool = True,
    summarizer: Optional[T5ResumeSummarizer] = None,
) -> SummaryResult:
    text = clean_text(resume_text)

    if len(text) < MIN_TEXT_CHARS:
        res = SummaryResult(extracted=ExtractedResume())
        res.warnings.append(
            "No usable text could be extracted from this PDF. It may be empty, "
            "image-based (scanned) or protected. OCR is not supported, so please "
            "upload a text-based PDF."
        )
        return res

    info = extract_resume_info(text)
    res = SummaryResult(extracted=info)

    for key, label in EXTRACTED_FIELD_LABELS[:-1]:  # strengths handled separately
        if not getattr(info, key):
            res.warnings.append(f"{label}: Not Mentioned (no matching section found in the resume).")

    facts, w = build_model_input(info, text)
    res.warnings.extend(w)
    res.model_input = facts

    fallback_reason = ""
    if use_model:
        try:
            summarizer = summarizer or get_summarizer()
            out = generate_hybrid_summary(info, text, summarizer)
            # show what the model REALLY saw / produced (codes, not facts)
            res.model_input = "\n\n".join(out.prompts) or facts
            res.raw_model_output = "\n".join(out.raw_outputs)
            res.removed_sentences = out.removed
            res.unsupported_terms = out.unsupported
            if out.used_ai:
                res.ai_summary = out.summary
                res.summary_source = out.source
                res.section_sources = dict(out.section_sources)
                if out.rejected_sections:
                    res.warnings.append(
                        "T5 output was rejected for: " + ", ".join(out.rejected_sections)
                        + ". Those sections use the rule-based wording; all other "
                        "sections were written by flan-t5-base and passed validation."
                    )
            else:
                fallback_reason = out.reason
        except Exception as exc:  # model missing, no internet, out of memory...
            fallback_reason = f"The T5 model could not be run ({type(exc).__name__}: {exc})."
    else:
        res.summary_source = "rule-based template (model not used)"

    if use_model and not res.ai_summary:
        res.ai_summary = build_fallback_summary(info)
        res.summary_source = "rule-based template (T5 output rejected)"
        res.section_sources = {k: "rule-based" for k in info.sections_found
                               if k in _SECTION_CODE}
        res.warnings.append(
            fallback_reason + " A template summary built only from extracted resume text is shown instead."
        )
    elif not use_model:
        res.ai_summary = build_fallback_summary(info)

    if not res.ai_summary:
        res.summary_source = "none"
        res.warnings.append("Not enough recognisable information to write a summary.")

    if not info.strengths:
        res.warnings.append(
            "Strengths: Not Mentioned (only reported when the resume states them explicitly)."
        )
    return res
