import csv
import json
import os
import re
import time
from pathlib import Path

from dotenv import load_dotenv
from google import genai

from src.matching import (
    score_with_llm,
    deterministic_keyword_score,
)


# ============================================================
# 1. PROJECT PATHS AND CONFIGURATION
# ============================================================

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
OUTPUT_DIR = BASE_DIR / "outputs"

RESUME_FILE = DATA_DIR / "extracted_resumes.json"
JOB_FILE = DATA_DIR / "job_descriptions.json"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Gemini free-tier request limit in the supplied log was 5 requests/minute.
# 15 seconds between calls keeps the script below that observed limit.
MIN_SECONDS_BETWEEN_REQUESTS = 15
MAX_API_ATTEMPTS = 3


# ============================================================
# 2. JSON HELPERS
# ============================================================

def load_json(file_path: Path):
    """Load and return JSON data with a useful error message."""
    try:
        with file_path.open("r", encoding="utf-8") as file:
            return json.load(file)
    except json.JSONDecodeError as error:
        raise ValueError(
            f"Invalid JSON in {file_path}: {error}"
        ) from error


def save_json(file_path: Path, data):
    """Write JSON output safely and consistently."""
    with file_path.open("w", encoding="utf-8") as file:
        json.dump(data, file, indent=4, ensure_ascii=False)


def extract_resume_data(record: dict) -> dict:
    """Support both direct extraction data and Task 1 success wrappers."""
    if not isinstance(record, dict):
        raise ValueError("Each resume record must be a JSON object.")

    data = record.get("data", record)

    if isinstance(data, dict) and data.get("status") == "success":
        data = data.get("data", {})

    if not isinstance(data, dict):
        raise ValueError("Invalid resume extraction data.")

    if not isinstance(data.get("skills"), list):
        raise ValueError(
            f"Resume {record.get('filename', 'unknown')} "
            "must contain a skills list."
        )

    return data


# ============================================================
# 3. API RETRY HELPERS
# ============================================================

def get_retry_wait_seconds(error_message: str, attempt: int) -> int:
    """
    Calculate a conservative wait for transient Gemini errors.

    For 429, use a retry delay mentioned by the API when available.
    For 503, use increasing backoff.
    """
    if "429" in error_message or "RESOURCE_EXHAUSTED" in error_message:
        matches = re.findall(
            r"(?:retry in|retryDelay['\": ]+)(\d+(?:\.\d+)?)\s*s?",
            error_message,
            flags=re.IGNORECASE,
        )
        api_wait = int(float(matches[-1])) + 2 if matches else 60
        return max(MIN_SECONDS_BETWEEN_REQUESTS, api_wait)

    if "503" in error_message or "UNAVAILABLE" in error_message:
        return 15 * attempt

    return 0


def evaluate_candidate(client, model, resume, job, filename, run_number):
    """
    Evaluate one resume-job pair.

    Returns:
        result: validated Pydantic result, or None
        tokens: token count, or 0
        retry_logs: one log record for every actual API attempt
    """
    retry_logs = []

    for attempt in range(1, MAX_API_ATTEMPTS + 1):
        started_at = time.time()

        try:
            result, tokens = score_with_llm(
                client=client,
                model=model,
                resume_data=resume,
                job_data=job,
            )

            retry_logs.append({
                "filename": filename,
                "job_title": job["title"],
                "evaluation_run": run_number,
                "api_attempt": attempt,
                "status": "success",
                "score": result.score,
                "token_usage": tokens,
                "duration_seconds": round(time.time() - started_at, 2),
                "error": None,
            })

            return result, tokens, retry_logs

        except Exception as error:
            error_message = str(error)

            retry_logs.append({
                "filename": filename,
                "job_title": job["title"],
                "evaluation_run": run_number,
                "api_attempt": attempt,
                "status": "failed",
                "score": None,
                "token_usage": 0,
                "duration_seconds": round(time.time() - started_at, 2),
                "error": error_message,
            })

            wait_seconds = get_retry_wait_seconds(
                error_message,
                attempt,
            )

            # Do not retry non-transient errors.
            if wait_seconds == 0 or attempt == MAX_API_ATTEMPTS:
                return None, 0, retry_logs

            print(
                f"  API attempt {attempt} failed. "
                f"Retrying after {wait_seconds} seconds."
            )
            time.sleep(wait_seconds)

    return None, 0, retry_logs


# ============================================================
# 4. RANKING HELPERS
# ============================================================

def assign_ranks(ranking_results, jobs):
    """
    Rank only pairs with two successful LLM runs.
    Incomplete LLM evaluations remain unranked.
    Keyword ranking is independent and includes all candidates.
    """
    for job in jobs:
        job_title = job["title"]

        candidates = [
            item for item in ranking_results
            if item["job_title"] == job_title
        ]

        complete_candidates = [
            item for item in candidates
            if item["llm_run_1"] is not None
            and item["llm_run_2"] is not None
        ]

        complete_candidates.sort(
            key=lambda item: item["llm_average_score"],
            reverse=True,
        )

        for rank, candidate in enumerate(complete_candidates, start=1):
            candidate["llm_rank"] = rank

        for candidate in candidates:
            if candidate not in complete_candidates:
                candidate["llm_rank"] = None

        keyword_candidates = sorted(
            candidates,
            key=lambda item: item["keyword_score"],
            reverse=True,
        )

        for rank, candidate in enumerate(keyword_candidates, start=1):
            candidate["keyword_rank"] = rank


# ============================================================
# 5. SAVE RESULTS
# ============================================================

def save_results(ranking_results, attempt_logs):
    """Save CSV ranking, JSON ranking and detailed API attempt logs."""
    csv_file = OUTPUT_DIR / "candidate_rankings.csv"
    json_file = OUTPUT_DIR / "candidate_rankings.json"
    log_file = OUTPUT_DIR / "attempt_log.json"

    fieldnames = [
        "filename",
        "job_title",
        "llm_status",
        "llm_run_1",
        "llm_run_2",
        "llm_average_score",
        "consistency_delta",
        "llm_rank",
        "keyword_score",
        "keyword_rank",
        "matched_skills",
        "missing_skills",
        "reasoning",
        "keyword_matched_skills",
        "keyword_missing_skills",
    ]

    with csv_file.open(
        "w",
        newline="",
        encoding="utf-8-sig",
    ) as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()

        for item in ranking_results:
            row = item.copy()

            for key in (
                "matched_skills",
                "missing_skills",
                "keyword_matched_skills",
                "keyword_missing_skills",
            ):
                row[key] = ", ".join(row.get(key, []))

            writer.writerow(row)

    save_json(json_file, ranking_results)
    save_json(log_file, attempt_logs)

    return csv_file, json_file, log_file


# ============================================================
# 6. MAIN EXECUTION
# ============================================================

def main():
    load_dotenv(BASE_DIR / ".env")

    api_key = os.getenv("GEMINI_API_KEY")
    model = os.getenv("GEMINI_MODEL", "gemini-3.6-flash")

    if not api_key or api_key == "your_gemini_api_key":
        raise ValueError(
            "Set your actual GEMINI_API_KEY in the .env file."
        )

    if not RESUME_FILE.exists():
        raise FileNotFoundError(
            f"Missing input file: {RESUME_FILE}"
        )

    if not JOB_FILE.exists():
        raise FileNotFoundError(
            f"Missing input file: {JOB_FILE}"
        )

    resumes = load_json(RESUME_FILE)
    jobs = load_json(JOB_FILE)

    if not isinstance(resumes, list) or len(resumes) != 8:
        raise ValueError(
            f"Expected exactly 8 resume records; found "
            f"{len(resumes) if isinstance(resumes, list) else 'invalid data'}."
        )

    if not isinstance(jobs, list) or len(jobs) != 2:
        raise ValueError(
            f"Expected exactly 2 job descriptions; found "
            f"{len(jobs) if isinstance(jobs, list) else 'invalid data'}."
        )

    for job in jobs:
        if not isinstance(job, dict) or not job.get("title"):
            raise ValueError(
                "Each job description must be an object with a title."
            )

    client = genai.Client(api_key=api_key)

    ranking_results = []
    attempt_logs = []

    total_pairs = len(resumes) * len(jobs)
    total_evaluations = total_pairs * 2

    print("\n" + "=" * 68)
    print("             AI JOB DESCRIPTION MATCHING SYSTEM")
    print("=" * 68)
    print(f"Total resumes        : {len(resumes)}")
    print(f"Total job roles      : {len(jobs)}")
    print(f"Resume-job pairs     : {total_pairs}")
    print(f"LLM evaluation runs  : {total_evaluations}")
    print(f"Model                : {model}")
    print(f"Minimum call spacing : {MIN_SECONDS_BETWEEN_REQUESTS} seconds")
    print("=" * 68)

    # Each resume is compared against both job descriptions.
    for resume_index, record in enumerate(resumes, start=1):
        filename = record.get(
            "filename",
            f"resume_{resume_index}",
        )
        resume_data = extract_resume_data(record)

        print(f"\nProcessing: {filename}")

        for job in jobs:
            job_title = job["title"]
            print(f"\nJob Role: {job_title}")

            run_scores = {1: None, 2: None}
            successful_details = []

            # Two separate runs are required for consistency checking.
            for run_number in (1, 2):
                print(f"  Evaluation run {run_number}...")

                result, tokens, logs = evaluate_candidate(
                    client=client,
                    model=model,
                    resume=resume_data,
                    job=job,
                    filename=filename,
                    run_number=run_number,
                )

                attempt_logs.extend(logs)

                if result is not None:
                    run_scores[run_number] = result.score
                    successful_details.append(result.model_dump())

                    print(
                        f"  Run {run_number}: {result.score}/100 "
                        f"| Tokens: {tokens}"
                    )
                else:
                    print(f"  Run {run_number}: FAILED after retries")

                # Keep spacing between logical evaluations as well.
                if not (
                    filename == resumes[-1].get("filename")
                    and job is jobs[-1]
                    and run_number == 2
                ):
                    time.sleep(MIN_SECONDS_BETWEEN_REQUESTS)

            # Only calculate a consistency delta when both runs succeeded.
            average_score = (
                round((run_scores[1] + run_scores[2]) / 2, 2)
                if run_scores[1] is not None
                and run_scores[2] is not None
                else None
            )

            consistency_delta = (
                abs(run_scores[1] - run_scores[2])
                if run_scores[1] is not None
                and run_scores[2] is not None
                else None
            )

            keyword_result = deterministic_keyword_score(
                resume_data,
                job,
            )

            # Use the first successful result, even if run 1 failed.
            first_result = (
                successful_details[0]
                if successful_details
                else {}
            )

            successful_runs = sum(
                score is not None for score in run_scores.values()
            )

            if successful_runs == 2:
                llm_status = "complete"
            elif successful_runs == 1:
                llm_status = "partial"
            else:
                llm_status = "failed"

            ranking_results.append({
                "filename": filename,
                "job_title": job_title,
                "llm_status": llm_status,
                "llm_run_1": run_scores[1],
                "llm_run_2": run_scores[2],
                "llm_average_score": average_score,
                "consistency_delta": consistency_delta,
                "llm_rank": None,
                "keyword_score": keyword_result["keyword_score"],
                "keyword_rank": None,
                "matched_skills": first_result.get(
                    "matched_skills", []
                ),
                "missing_skills": first_result.get(
                    "missing_skills", []
                ),
                "reasoning": first_result.get(
                    "reasoning",
                    "LLM evaluation unavailable; see attempt_log.json.",
                ),
                "keyword_matched_skills": keyword_result[
                    "keyword_matched_skills"
                ],
                "keyword_missing_skills": keyword_result[
                    "keyword_missing_skills"
                ],
            })

            # Save progress after each resume-job pair so completed results
            # are retained if the process is interrupted.
            assign_ranks(ranking_results, jobs)
            save_results(ranking_results, attempt_logs)

    # Final rank assignment and save.
    assign_ranks(ranking_results, jobs)
    csv_file, json_file, log_file = save_results(
        ranking_results,
        attempt_logs,
    )

    successful_api_attempts = sum(
        log["status"] == "success"
        for log in attempt_logs
    )
    failed_api_attempts = sum(
        log["status"] == "failed"
        for log in attempt_logs
    )

    complete_pairs = sum(
        item["llm_status"] == "complete"
        for item in ranking_results
    )
    partial_pairs = sum(
        item["llm_status"] == "partial"
        for item in ranking_results
    )
    failed_pairs = sum(
        item["llm_status"] == "failed"
        for item in ranking_results
    )

    print("\n" + "=" * 68)
    print("                       FINAL SUMMARY")
    print("=" * 68)
    print(f"Resume-job pairs             : {len(ranking_results)}")
    print(f"Complete two-run pairs       : {complete_pairs}")
    print(f"Partial pairs                : {partial_pairs}")
    print(f"Pairs with no LLM result     : {failed_pairs}")
    print(f"Successful API attempts      : {successful_api_attempts}")
    print(f"Failed API attempts          : {failed_api_attempts}")

    print("\nOUTPUT FILES")
    print(f"1. {csv_file}")
    print(f"2. {json_file}")
    print(f"3. {log_file}")

    print("\nJOB-WISE RANKINGS")
    for job in jobs:
        print(f"\n{job['title']}")

        candidates = [
            item for item in ranking_results
            if item["job_title"] == job["title"]
        ]

        candidates.sort(
            key=lambda item: (
                item["llm_rank"] is None,
                item["llm_rank"] if item["llm_rank"] is not None else 999,
            )
        )

        for item in candidates:
            rank_text = (
                str(item["llm_rank"])
                if item["llm_rank"] is not None
                else "Unranked"
            )
            score_text = (
                str(item["llm_average_score"])
                if item["llm_average_score"] is not None
                else "N/A"
            )

            print(
                f"LLM Rank: {rank_text:8} | "
                f"{item['filename']:16} | "
                f"LLM: {score_text:6} | "
                f"Keyword: {item['keyword_score']:3} | "
                f"Status: {item['llm_status']}"
            )

    print("\n" + "=" * 68)
    print("JOB MATCHING EXECUTION FINISHED")
    print("=" * 68)


if __name__ == "__main__":
    main()
