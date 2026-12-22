
import json
import re
from typing import Any

from google import genai
from pydantic import BaseModel, Field


# ==========================================
# 1. PYDANTIC MATCH RESULT MODEL
# ==========================================

class MatchResult(BaseModel):

    score: int = Field(ge=0, le=100)

    matched_skills: list[str]

    missing_skills: list[str]

    reasoning: str = Field(min_length=1)


# ==========================================
# 2. NORMALIZE SKILLS
# ==========================================

def normalize_skill(skill: str) -> str:

    skill = skill.lower().strip()

    skill = re.sub(r"[^a-z0-9+#. ]+", " ", skill)

    return re.sub(r"\s+", " ", skill).strip()


# ==========================================
# 3. DETERMINISTIC KEYWORD MATCHING
# ==========================================

def deterministic_keyword_score(
    resume_data: dict,
    job_data: dict
) -> dict:

    resume_skills = {
        normalize_skill(str(skill))
        for skill in resume_data.get("skills", [])
    }

    required_skills = job_data.get("required_skills", [])

    matched = [
        skill for skill in required_skills
        if normalize_skill(skill) in resume_skills
    ]

    missing = [
        skill for skill in required_skills
        if normalize_skill(skill) not in resume_skills
    ]

    score = (
        round(len(matched) / len(required_skills) * 100)
        if required_skills else 0
    )

    return {
        "keyword_score": score,
        "keyword_matched_skills": matched,
        "keyword_missing_skills": missing
    }


# ==========================================
# 4. BUILD MATCHING PROMPT
# ==========================================

def build_matching_prompt(
    resume_data: dict,
    job_data: dict
) -> str:

    prompt = f"""
You are an expert technical recruiter.

Compare the extracted resume data with the job description.

Evaluate only the information provided.

Do not invent qualifications or skills.

Give greater importance to required skills than preferred skills.

Return ONLY valid JSON with these fields:

{{
    "score": 0,
    "matched_skills": [],
    "missing_skills": [],
    "reasoning": ""
}}

Rules:

1. Score must be between 0 and 100.
2. matched_skills must contain skills supported by the resume.
3. missing_skills must contain required skills not evidenced.
4. Reasoning must explain the matching score.
5. Do not consider personal or protected characteristics.
6. Do not penalize employment gaps or different educational paths.

JOB DESCRIPTION:

{json.dumps(job_data, indent=2)}

EXTRACTED RESUME DATA:

{json.dumps(resume_data, indent=2)}
"""

    return prompt


# ==========================================
# 5. LLM JOB MATCHING
# ==========================================

def score_with_llm(
    client: genai.Client,
    model: str,
    resume_data: dict,
    job_data: dict
):

    prompt = build_matching_prompt(
        resume_data,
        job_data
    )

    response = client.models.generate_content(
        model=model,
        contents=prompt,
        config={
            "temperature": 0,
            "response_mime_type": "application/json"
        }
    )

    raw_response = response.text

    # Validate structured JSON
    result = MatchResult.model_validate_json(raw_response)

    # Extract token usage
    usage = response.usage_metadata

    token_usage = 0

    if usage:

        token_usage = (
            getattr(usage, "prompt_token_count", 0) or 0
        ) + (
            getattr(usage, "candidates_token_count", 0) or 0
        ) + (
            getattr(usage, "thoughts_token_count", 0) or 0
        )

    return result, token_usage
