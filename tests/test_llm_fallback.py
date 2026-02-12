import unittest

from pydantic import ValidationError

from job_parser.llm_fallback import LLMJobsResult


class LLMFallbackValidationTests(unittest.TestCase):
    def test_missing_title_fails_validation(self) -> None:
        payload = {
            "jobs": [
                {
                    "time": {"posted_date": None, "employment_type": "Full-time"},
                    "description": "Build backend APIs.",
                    "confidence": 0.8,
                }
            ]
        }
        with self.assertRaises(ValidationError):
            LLMJobsResult.model_validate(payload)

    def test_confidence_out_of_range_fails_validation(self) -> None:
        payload = {
            "jobs": [
                {
                    "title": "Software Engineer",
                    "time": {"posted_date": None, "employment_type": None},
                    "description": "Develop and maintain services.",
                    "confidence": 1.4,
                }
            ]
        }
        with self.assertRaises(ValidationError):
            LLMJobsResult.model_validate(payload)


if __name__ == "__main__":
    unittest.main()
