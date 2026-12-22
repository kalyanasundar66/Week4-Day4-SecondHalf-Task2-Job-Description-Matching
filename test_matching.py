
from src.matching import (
    MatchResult,
    deterministic_keyword_score,
    build_matching_prompt
)

resume = {
    "skills": [
        "Python",
        "SQL",
        "Pandas",
        "Git"
    ]
}

job = {
    "title": "Python Developer",
    "required_skills": [
        "Python",
        "SQL",
        "Git",
        "REST API",
        "Testing"
    ],
    "preferred_skills": [
        "Pandas",
        "Docker"
    ]
}

result = deterministic_keyword_score(resume, job)

print("KEYWORD MATCH RESULT")
print(result)

prompt = build_matching_prompt(resume, job)

print("\nPROMPT GENERATED SUCCESSFULLY")
print(prompt[:500])

# Test Pydantic validation
sample = MatchResult(
    score=80,
    matched_skills=["Python", "SQL"],
    missing_skills=["REST API"],
    reasoning="Strong Python and SQL overlap."
)

print("\nPYDANTIC VALIDATION")
print(sample.model_dump())
