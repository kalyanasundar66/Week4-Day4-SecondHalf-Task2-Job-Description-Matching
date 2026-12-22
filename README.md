# Task 2 – Job Description Matching

## 1. Project Overview

The AI Job Description Matching system compares extracted resume information against job descriptions using a Large Language Model (LLM).

The project evaluates candidate-job compatibility, assigns matching scores, identifies matched and missing skills, explains the results, and ranks candidates for each job role.

It also implements deterministic keyword matching to compare traditional skill-based scoring with contextual LLM evaluation.

**Objectives**
- Create two job descriptions: Python Developer and Data Analyst.
- Compare eight extracted resumes against both job descriptions.
- Generate LLM matching scores between 0 and 100.
- Identify matched skills and missing skills.
- Explain matching results using LLM reasoning.
- Run every resume-job pair twice at temperature 0 to evaluate consistency.
- Rank candidates separately for both job roles.
- Compare LLM scores with deterministic keyword scores.
- Document fairness risks in automated resume screening.

## 2. Technologies Used

| Technology | Purpose |
|---|---|
| Python | Core programming language |
| Google Gemini API | LLM-based resume matching |
| Gemini 3.5 Flash-Lite | Language model |
| Pydantic | Structured output validation |
| Pandas | Data processing |
| JSON | Resume and job description storage |
| CSV | Candidate ranking reports |
| Python-dotenv | Environment variable management |

## 3. Project Structure

```text
Job Description Matching/
├── data/
│   ├── extracted_resumes.json
│   └── job_descriptions.json
├── src/
│   ├── __init__.py
│   └── matching.py
├── outputs/
│   ├── candidate_rankings.csv
│   ├── candidate_rankings.json
│   └── attempt_log.json
├── .env
├── .env.example
├── .gitignore
├── main.py
├── requirements.txt
├── README.md
└── test_matching.py
```

## 4. Dataset Description

Eight successfully extracted sample resumes from the previous Resume Input Handling project were used.

| Resume | Candidate Profile | Primary Skills |
|---|---|---|
| resume_01.pdf | Python Developer | Python, SQL, Pandas, NumPy, Git, Flask |
| resume_02.pdf | Data Analyst | Python, SQL, Excel, Power BI, Tableau |
| resume_03.pdf | Machine Learning Engineer | Python, Scikit-learn, TensorFlow, PyTorch |
| resume_04.pdf | Business Analyst | SQL, Excel, Python, Power BI, Statistics |
| resume_05.txt | Data Scientist | Python, Pandas, NumPy, SQL, Power BI |
| resume_06.txt | AI Engineer | Python, TensorFlow, PyTorch, LangChain, LLMs |
| resume_07.txt | Finance Analyst | Excel, SQL, Python, Power BI |
| resume_08.txt | Healthcare Analyst | Excel, SQL, Python, Data Analysis |

**Dataset summary**
- Total resumes: 8
- Successfully extracted resumes: 8
- Failed extraction records excluded: 3
- Total job descriptions: 2
- Total resume-job comparisons: 16

Only successful text extraction records were included in the matching dataset.

## 5. Job Descriptions

### Job 1: Python Developer

**Description:** Develop and maintain Python applications and REST APIs. Write clean, reusable and tested code. Work with SQL databases, Git, debugging and data processing. Collaborate with developers and product teams.

**Required skills:** Python, OOP, SQL, Git, REST API, Debugging, Testing.

**Preferred skills:** FastAPI, Flask, Django, Pandas, Docker, Linux.

### Job 2: Data Analyst

**Description:** Collect, clean, analyze and interpret structured datasets. Build reports and dashboards, identify trends and communicate findings to stakeholders. Use SQL, Excel, Python, statistics and visualization tools.

**Required skills:** SQL, Excel, Python, Data Cleaning, Statistics, Data Visualization, Communication.

**Preferred skills:** Power BI, Tableau, Pandas, NumPy, Jupyter, ETL.

## 6. LLM Matching Methodology

The matching system compares extracted resume data with the corresponding job description.

The prompt instructs Gemini to:
1. Evaluate candidate skills against job requirements.
2. Give greater importance to required skills than preferred skills.
3. Identify matched skills supported by the resume.
4. Identify missing required skills.
5. Generate a matching score between 0 and 100.
6. Explain the score using evidence from the resume.
7. Avoid inventing qualifications or experience.

### Structured Output

The LLM returns the following JSON structure:

```json
{
  "score": 60,
  "matched_skills": ["Python", "SQL", "Git"],
  "missing_skills": ["OOP", "REST API", "Testing"],
  "reasoning": "The resume demonstrates Python, SQL and Git knowledge, but does not provide sufficient evidence for several other required development skills."
}
```

The response is validated using the Pydantic `MatchResult` model.

### Pydantic Validation

The model enforces:
- Score must be an integer between 0 and 100.
- Matched skills must be a list of strings.
- Missing skills must be a list of strings.
- Reasoning must contain a non-empty explanation.

## 7. LLM Consistency Experiment

Each resume-job pair was evaluated twice using Gemini 3.5 Flash-Lite with temperature set to 0.

**Total evaluations:** 8 resumes × 2 jobs × 2 runs = 32 LLM evaluations.

The consistency difference is calculated as:

```python
consistency_delta = abs(run_1_score - run_2_score)
```

### Consistency Results

| Metric | Result |
|---|---:|
| Total resume-job pairs | 16 |
| Complete two-run pairs | 16 |
| Identical scores | 9 |
| Different scores | 7 |
| Average absolute score difference | 2.44 |
| Maximum score difference | 10 |

**Observations**
- Nine pairs produced identical scores across both runs.
- Seven pairs produced different scores.
- The largest variation was 10 points for resume_02 against the Data Analyst role.
- Temperature 0 improved repeatability but did not guarantee identical results.

## 8. Final Candidate Rankings

### Python Developer Ranking

| Rank | Resume | Run 1 | Run 2 | Average LLM Score | Keyword Score |
|---:|---|---:|---:|---:|---:|
| 1 | resume_01.pdf | 60 | 57 | 58.5 | 43 |
| 2 | resume_05.txt | 45 | 45 | 45.0 | 29 |
| 3 | resume_02.pdf | 35 | 40 | 37.5 | 29 |
| 4 | resume_07.txt | 35 | 30 | 32.5 | 29 |
| 5 | resume_08.txt | 30 | 35 | 32.5 | 29 |
| 6 | resume_03.pdf | 30 | 30 | 30.0 | 14 |
| 7 | resume_04.pdf | 30 | 30 | 30.0 | 29 |
| 8 | resume_06.txt | 15 | 15 | 15.0 | 14 |

**Observation:** resume_01.pdf achieved the highest Python Developer matching score of 58.5. The resume contains Python, SQL, Git and Flask, providing evidence of relevant development skills.

### Data Analyst Ranking

| Rank | Resume | Run 1 | Run 2 | Average LLM Score | Keyword Score |
|---:|---|---:|---:|---:|---:|
| 1 | resume_04.pdf | 75 | 75 | 75.0 | 57 |
| 2 | resume_02.pdf | 75 | 65 | 70.0 | 43 |
| 3 | resume_07.txt | 65 | 65 | 65.0 | 43 |
| 4 | resume_05.txt | 65 | 60 | 62.5 | 29 |
| 5 | resume_08.txt | 60 | 60 | 60.0 | 43 |
| 6 | resume_01.pdf | 50 | 50 | 50.0 | 29 |
| 7 | resume_03.pdf | 40 | 40 | 40.0 | 14 |
| 8 | resume_06.txt | 20 | 14 | 17.0 | 14 |

**Observation:** resume_04.pdf achieved the highest Data Analyst matching score of 75.0. The resume demonstrates SQL, Excel, Python and Statistics skills, along with Power BI.

**Ties:** candidates with equal scores are listed in input file order, so their relative rank does not indicate a better match.

## 9. Bonus Challenge – Deterministic Keyword Matching

A deterministic keyword matching system was implemented to calculate required-skill coverage independently of the LLM.

### Formula

$$
\text{Score} = \frac{\text{Number of Matched Required Skills}}{\text{Total Required Skills}} \times 100
$$

### Example

Suppose a Python Developer job requires five skills:

```python
required_skills = [
    "Python", "SQL", "Git", "REST API", "Testing"
]
```

The resume contains:

```python
resume_skills = ["Python", "SQL", "Git", "Pandas"]
```

Three out of five required skills match.

$$
\frac{3}{5} \times 100 = 60
$$

Therefore, the deterministic keyword matching score is 60/100.

### Comparison

| Feature | LLM Matching | Keyword Matching |
|---|---|---|
| Contextual understanding | Yes | No |
| Exact skill matching | Yes | Yes |
| Identifies missing skills | Yes | Yes |
| Generates reasoning | Yes | No |
| Repeatability | May vary | Deterministic |
| Understands synonyms | Can | Not in current implementation |
| API dependency | Yes | No |

**Key observation:** LLM and keyword scores can differ because the LLM considers contextual information and project descriptions, while the deterministic method checks exact normalized skill names in the extracted skills list. Neither score should independently determine hiring decisions.

### Observed Differences

- The LLM average was higher than the keyword score in all 16 pairs.
- Both methods ranked the same candidate first for each job (resume_01 for Python Developer, resume_04 for Data Analyst).
- The largest gap was resume_05 for Data Analyst (LLM 62.5, keyword 29). The LLM credited Statistics and Data Visualization, which appear in the summary but not in the skills list.

## 10. API Execution and Token Usage

The project uses Gemini 3.5 Flash-Lite through the Google GenAI SDK.

The execution includes retry handling for temporary API errors.

### Final Execution Statistics

| Metric | Result |
|---|---:|
| Total resume-job pairs | 16 |
| Planned LLM evaluations | 32 |
| Successful LLM evaluations | 32 |
| Failed initial API attempts | 4 |
| Total API attempts | 36 |
| Final incomplete evaluations | 0 |
| Successful evaluation tokens | 19,209 |

Four initial API attempts encountered temporary 503 UNAVAILABLE errors. All four were successfully completed after retrying.

The project records API attempt status, score, token usage, duration and error information.

## 11. Generated Output Files

The project generates three output files inside the `outputs/` directory.

### candidate_rankings.csv

Contains:
- Candidate resume filename
- Job title
- First LLM score
- Second LLM score
- Average LLM score
- Consistency difference
- LLM rank
- Keyword score
- Keyword rank
- Matched skills
- Missing skills
- Reasoning

### candidate_rankings.json

Stores detailed structured matching results for all 16 resume-job comparisons.

### attempt_log.json

Stores every API attempt, including:
- Resume filename
- Job title
- Evaluation run
- API attempt number
- Success or failure status
- Score
- Token usage
- Execution duration
- Error message, if any

## 12. Fairness Risks and Responsible AI

1. Automated resume scoring may reproduce biases in training data and disadvantage candidates with nontraditional education, career gaps, or different resume-writing styles.
2. Protected characteristics such as age, gender, ethnicity, religion and disability must not influence candidate scores.
3. Keyword matching may overlook transferable skills, equivalent experience and synonyms, while LLM scoring may produce inconsistent or unsupported judgments.
4. Human recruiters must verify resume evidence, review potential bias, consider the candidate's complete profile, and never make rejection decisions solely from automated scores.

## 13. How to Run the Project

### Step 1: Clone the Repository

```bash
git clone https://github.com/kalyanasundar66/Week4-Day4-SecondHalf-Task2-Job-Description-Matching.git
cd Week4-Day4-SecondHalf-Task2-Job-Description-Matching
```

### Step 2: Create Virtual Environment

```bash
python -m venv .venv
```

Activate on Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

### Step 3: Install Dependencies

```bash
pip install -r requirements.txt
```

### Step 4: Configure Environment Variables

Create a `.env` file in the project root.

```env
GEMINI_API_KEY=your_gemini_api_key
GEMINI_MODEL=gemini-3.5-flash-lite
```

Never commit your actual API key to GitHub.

### Step 5: Prepare Input Data

Ensure the following files exist:

```text
data/
├── extracted_resumes.json
└── job_descriptions.json
```

The extracted resume file must contain eight successful extraction records.

### Step 6: Run the Application

```bash
python main.py
```

### Step 7: Check Results

After successful execution, verify:

```text
outputs/
├── candidate_rankings.csv
├── candidate_rankings.json
└── attempt_log.json
```

## 14. Key Learnings

Through this project, the following concepts were practised:

- LLM-based job description matching.
- Prompt engineering for structured evaluation.
- Pydantic validation of LLM JSON responses.
- Temperature and consistency experiments.
- Candidate ranking using matching scores.
- Deterministic keyword matching.
- Comparison of contextual and rule-based scoring.
- API retry handling and token usage tracking.
- Responsible AI and fairness considerations.

## 15. Conclusion

The AI Job Description Matching project successfully evaluated eight extracted resumes against two job descriptions using Gemini 3.5 Flash-Lite.

All 16 resume-job pairs completed two LLM evaluation runs, resulting in 32 successful evaluations.

The project also implemented deterministic keyword scoring and compared it with contextual LLM matching.

The results demonstrate how LLMs can assist with resume screening by identifying relevant skills, missing qualifications and potential job compatibility.

However, automated matching scores should support human recruitment decisions rather than replace human judgment.

---

**Project Status:** Completed

**Task:** Week 4 – Day 4 – Second Half – Task 2

**Concepts:** LLM Scoring, Reasoning Output, Consistency, Deterministic Keyword Matching and Responsible AI.