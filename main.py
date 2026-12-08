
import spacy
import re
from io import BytesIO

import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from nltk.stem import PorterStemmer, WordNetLemmatizer

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from pypdf import PdfReader
from docx import Document

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from sentence_transformers import SentenceTransformer


# DOWNLOAD NLTK DATASETS
nltk.download("punkt_tab", quiet=True)
nltk.download("stopwords", quiet=True)
nltk.download("wordnet", quiet=True)
nltk.download("omw-1.4", quiet=True)


# LOAD NLP MODELS
STOP_WORDS = set(stopwords.words("english"))

nlp = spacy.load("en_core_web_sm")

stemmer = PorterStemmer()
lemmatizer = WordNetLemmatizer()

# Semantic Similarity Model
semantic_model = SentenceTransformer("all-MiniLM-L6-v2")


# FASTAPI APPLICATION
app = FastAPI(title="HireSense AI Backend")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# TECHNICAL SKILLS DATABASE
SKILLS = [
    "python", "java", "c++", "javascript", "dart",
    "sql", "mysql", "mongodb", "django", "flask",
    "fastapi", "rest api", "html", "css",
    "machine learning", "deep learning", "nlp",
    "tensorflow", "pytorch", "scikit-learn",
    "git", "github", "flutter", "react",
    "data analysis", "pandas", "numpy",
]


# STEP 1: TEXT PREPROCESSING
def preprocess_text(text: str) -> str:

    text = text.lower()

    text = re.sub(
        r'https?://\S+|www\.\S+',
        ' ',
        text
    )

    text = re.sub(
        r'\S+@\S+',
        ' ',
        text
    )

    text = re.sub(
        r'[^a-z0-9+#.\s-]',
        ' ',
        text
    )

    text = re.sub(r'\s+', ' ', text).strip()

    return text


# STEP 2: TOKENIZATION
def tokenize_text(text: str) -> list:

    return word_tokenize(text)


# STEP 3: STOP-WORD REMOVAL
def remove_stopwords(tokens: list) -> list:

    return [
        word for word in tokens
        if word not in STOP_WORDS
    ]


# STEP 4A: STEMMING
def stem_tokens(tokens: list) -> list:

    return [
        stemmer.stem(word)
        for word in tokens
    ]


# STEP 4B: LEMMATIZATION
def lemmatize_tokens(tokens: list) -> list:

    lemmatized = []

    for word in tokens:

        word = lemmatizer.lemmatize(word, pos="n")
        word = lemmatizer.lemmatize(word, pos="v")

        lemmatized.append(word)

    return lemmatized


# COMPLETE NLP PROCESSING PIPELINE
def process_text(text: str) -> str:

    cleaned_text = preprocess_text(text)

    tokens = tokenize_text(cleaned_text)

    filtered_tokens = remove_stopwords(tokens)

    processed_tokens = lemmatize_tokens(filtered_tokens)

    return " ".join(processed_tokens)


# EXTRACT TEXT FROM PDF AND DOCX
def extract_text(filename: str, content: bytes) -> str:

    extension = filename.lower().rsplit(".", 1)[-1]

    try:

        if extension == "pdf":

            reader = PdfReader(BytesIO(content))

            return "\n".join(
                page.extract_text() or ""
                for page in reader.pages
            )

        if extension == "docx":

            document = Document(BytesIO(content))

            return "\n".join(
                paragraph.text
                for paragraph in document.paragraphs
            )

        raise ValueError(
            "Only PDF and DOCX files are supported."
        )

    except Exception as error:

        raise ValueError(
            f"Could not read {filename}: {error}"
        )


# SKILL EXTRACTION
def find_skills(text: str) -> set:

    text = text.lower()

    return {
        skill for skill in SKILLS
        if re.search(
            r"(?<!\w)" + re.escape(skill) + r"(?!\w)",
            text
        )
    }


# NAMED ENTITY RECOGNITION
def extract_entities(text: str) -> dict:

    doc = nlp(text)

    technical_skills = find_skills(text)

    education_patterns = [
        r"\bb\.?tech\b", r"\bm\.?tech\b", r"\bb\.?e\b",
        r"\bm\.?e\b", r"\bbca\b", r"\bmca\b",
        r"\bbsc\b", r"\bmsc\b", r"\bmba\b",
        r"\bph\.?d\b", r"\bbachelor(?:'s)?\b",
        r"\bmaster(?:'s)?\b",
    ]

    education = []

    for pattern in education_patterns:

        matches = re.findall(
            pattern,
            text,
            flags=re.IGNORECASE
        )

        education.extend(matches)

    def normalize(value):

        return re.sub(
            r"[^a-z0-9]",
            "",
            value.lower()
        )

    skill_set = {
        normalize(skill)
        for skill in technical_skills
    }

    education_set = {
        normalize(item)
        for item in education
    }

    entities = {
        "persons": [],
        "organizations": [],
        "locations": [],
        "dates": [],
    }

    for ent in doc.ents:

        entity_text = normalize(ent.text)

        if (
            entity_text in skill_set
            or entity_text in education_set
        ):
            continue

        if ent.label_ == "PERSON":

            entities["persons"].append(ent.text)

        elif ent.label_ == "ORG":

            entities["organizations"].append(ent.text)

        elif ent.label_ in ["GPE", "LOC"]:

            entities["locations"].append(ent.text)

        elif ent.label_ == "DATE":

            entities["dates"].append(ent.text)

    for category in entities:

        entities[category] = sorted(
            set(entities[category])
        )

    entities["technical_skills"] = sorted(
        technical_skills
    )

    entities["education"] = sorted(
        set(item.lower() for item in education)
    )

    return entities






def extract_candidate_name(text: str) -> str | None:

    # Step 1: Try identifying the name from the email username
    email_match = re.search(
        r'\b([a-zA-Z][a-zA-Z0-9._+-]*)@',
        text[:5000]
    )

    if email_match:
        username = email_match.group(1)

        parts = re.split(r'[._+-]+', username)

        blocked = {
            "contact", "info", "admin", "support",
            "careers", "jobs", "hello", "hr"
        }

        name_parts = [
            part for part in parts
            if part.isalpha()
            and len(part) > 1
            and part.lower() not in blocked
        ]

        if 2 <= len(name_parts) <= 3:
            return " ".join(
                part.capitalize() for part in name_parts
            )

    # Step 2: Try extracting the name from resume headers
    lines = [
        line.strip()
        for line in text.splitlines()
        if line.strip()
    ]

    role_pattern = re.compile(
        r'\b(?:'
        r'junior|senior|aspiring|entry[- ]level|'
        r'python|backend|frontend|embedded|firmware|'
        r'developer|engineer|intern|software|'
        r'full[- ]stack|data|cloud|devops|'
        r'analyst|architect|sample candidate resume'
        r')\b',
        re.IGNORECASE
    )

    ignored = {
        "contact", "summary", "objective",
        "professional summary", "technical skills",
        "experience", "education", "projects"
    }

    for line in lines[:10]:

        if line.lower() in ignored:
            continue

        # Remove email and contact details
        line = re.sub(r'\S+@\S+', ' ', line)

        # Remove phone numbers
        line = re.sub(r'\+?\d[\d\s()-]{7,}\d', ' ', line)

        # Stop before the job title
        match = role_pattern.search(line)

        if match:
            line = line[:match.start()]

        line = re.sub(r'[^A-Za-z ]', ' ', line)
        words = line.split()

        if 2 <= len(words) <= 3:
            return " ".join(
                word.capitalize() for word in words
            )

    return None





# STEP 5: TF-IDF SIMILARITY
def calculate_tfidf_similarity(
    job_description: str,
    resume_text: str
) -> float:

    processed_job = process_text(job_description)

    processed_resume = process_text(resume_text)

    vectorizer = TfidfVectorizer(
        ngram_range=(1, 2)
    )

    try:

        vectors = vectorizer.fit_transform(
            [processed_job, processed_resume]
        )

        similarity = cosine_similarity(
            vectors[0:1],
            vectors[1:2]
        )[0][0]

    except ValueError:

        similarity = 0.0

    return float(similarity)


# STEP 6: SEMANTIC SIMILARITY
def calculate_semantic_similarity(
    job_description: str,
    resume_text: str
) -> float:

    embeddings = semantic_model.encode(
        [job_description, resume_text],
        convert_to_numpy=True,
        normalize_embeddings=True
    )

    similarity = cosine_similarity(
        embeddings[0:1],
        embeddings[1:2]
    )[0][0]

    # Keep the score between 0 and 1
    similarity = max(0.0, min(1.0, float(similarity)))

    return similarity


# STEP 7: COMPLETE MATCHING ALGORITHM
def calculate_match(job_description: str, resume_text: str):

    # TF-IDF Similarity
    tfidf_similarity = calculate_tfidf_similarity(
        job_description,
        resume_text
    )

    # Semantic Similarity
    semantic_similarity = calculate_semantic_similarity(
        job_description,
        resume_text
    )

    # Technical Skill Matching
    job_skills = find_skills(job_description)

    resume_skills = find_skills(resume_text)

    matched = sorted(
        job_skills & resume_skills
    )

    missing = sorted(
        job_skills - resume_skills
    )

    if job_skills:

        skill_score = len(matched) / len(job_skills)

    else:

        skill_score = 0.0

    # FINAL MATCH SCORE
    score = (
        (tfidf_similarity * 0.30) +
        (semantic_similarity * 0.40) +
        (skill_score * 0.30)
    ) * 100

    return {
        "match_score": round(score, 2),
        "similarity_score": round(
            tfidf_similarity * 100, 2
        ),
        "semantic_score": round(
            semantic_similarity * 100, 2
        ),
        "skill_score": round(
            skill_score * 100, 2
        ),
        "matched_skills": matched,
        "missing_skills": missing,
    }


# HOME API
@app.get("/")
def home():

    return {
        "message": "Welcome to HireSense AI Backend"
    }


# HEALTH API
@app.get("/health")
def health():

    return {
        "status": "healthy"
    }


# RESUME ANALYSIS API
@app.post("/analyze")
async def analyze_resumes(
    job_title: str = Form(...),
    job_description: str = Form(...),
    resumes: list[UploadFile] = File(...)
):

    if not job_title.strip() or not job_description.strip():

        raise HTTPException(
            status_code=400,
            detail="Job title and description are required."
        )

    if not resumes:

        raise HTTPException(
            status_code=400,
            detail="Upload at least one resume."
        )

    results = []

    for resume in resumes:

        content = await resume.read()

        try:

            resume_text = extract_text(
                resume.filename or "resume",
                content
            )

            if not resume_text.strip():

                raise ValueError(
                    "No readable text found. "
                    "This may be a scanned PDF."
                )

            analysis = calculate_match(
                job_description,
                resume_text
            )

            entities = extract_entities(resume_text)

            candidate_name = extract_candidate_name(resume_text)

            results.append({
                "candidate_name": candidate_name or resume.filename,
                "resume_filename": resume.filename,
                **analysis,
                "entities": entities,
            })

        except ValueError as error:

            raise HTTPException(
                status_code=400,
                detail=str(error)
            )

    results.sort(
        key=lambda candidate: candidate["match_score"],
        reverse=True
    )

    for index, candidate in enumerate(results, start=1):

        candidate["rank"] = index

    return {
        "job_title": job_title,
        "total_resumes": len(results),
        "candidates": results,
    }
