import json
import unittest
from unittest.mock import Mock, patch

import pandas as pd
import requests

import config
from src.rag_qa import INSUFFICIENT_EVIDENCE_MESSAGE, NO_REVIEWS_MESSAGE, ProductQA


class ProductQATest(unittest.TestCase):
    def setUp(self):
        self.reviews = [
            {
                "parent_asin": "target",
                "review_text": "However, it is extremely thick and sticky and it doesn't absorb very well.",
            },
            {
                "parent_asin": "target",
                "review_text": "The flavor is supposed to be vanilla, but I don't really smell or taste it."
                "<br />Product is made in Korea.",
            },
            {
                "parent_asin": "target",
                "review_text": "This one has a light vanilla scent that can be used by anyone.",
            },
        ]
        self.qa = ProductQA(pd.DataFrame(self.reviews))

    @patch("src.rag_qa.requests.post")
    def test_compound_answer_quotes_conflicting_evidence_and_preserves_negation(self, post):
        scent_response = Mock()
        scent_response.json.return_value = {
            "response": json.dumps({"evidence_ids": [2, 4], "answer": "Yes, it smells like vanilla."})
        }
        texture_response = Mock()
        texture_response.json.return_value = {"response": '{"evidence_ids":[1]}'}
        post.side_effect = [scent_response, texture_response]
        question = "Does it smell like vanilla, and is it sticky?"
        with patch.object(self.qa, "retrieve_reviews", return_value=self.reviews):
            result = self.qa.answer_question("target", question)

        self.assertEqual(result, {
            "answer": '\n'.join([
                'Does it smell like vanilla?',
                '- [2] "The flavor is supposed to be vanilla, but I don\'t really smell or taste it."',
                '- [3] "This one has a light vanilla scent that can be used by anyone."',
                '',
                'Is it sticky?',
                '- [1] "However, it is extremely thick and sticky and it doesn\'t absorb very well."',
            ]),
            "reviews": self.reviews,
        })
        self.assertEqual(post.call_count, 2)
        for call, part in zip(post.call_args_list, ('Does it smell like vanilla?', 'Is it sticky?')):
            payload = call.kwargs["json"]
            self.assertIn(part, payload["prompt"])
            self.assertIn("[2] The flavor is supposed to be vanilla, but", payload["prompt"])
            self.assertIn("[4] This one has a light vanilla scent", payload["prompt"])
            self.assertEqual(payload["format"]["required"], ["evidence_ids"])
            self.assertEqual(call.kwargs["timeout"], config.OLLAMA_TIMEOUT)

    @patch.object(ProductQA, "call_ollama", side_effect=['{"evidence_ids":[1]}', '{"evidence_ids":[]}'])
    def test_compound_answer_explicitly_marks_a_part_without_evidence(self, call_ollama):
        question = "Is it sticky, and what is the package weight?"
        with patch.object(self.qa, "retrieve_reviews", return_value=self.reviews):
            result = self.qa.answer_question("target", question)
        self.assertEqual(result["answer"], (
            f'Is it sticky?\n- [1] "{self.reviews[0]["review_text"]}"\n\n'
            f"What is the package weight?\n{INSUFFICIENT_EVIDENCE_MESSAGE}"
        ))

    @patch.object(ProductQA, "call_ollama")
    def test_missing_or_invalid_evidence_does_not_show_model_text(self, call_ollama):
        responses = (
            '{"evidence_ids":[]}',
            '{"evidence_ids":[true,-1,"2",99]}',
            '{"evidence_ids":"1"}',
            'Yes, it smells like vanilla. [2]',
        )
        for response in responses:
            with self.subTest(response=response):
                call_ollama.return_value = response
                result = self.qa.answer_question("target", "What is the package weight?")
                self.assertEqual(result["answer"], INSUFFICIENT_EVIDENCE_MESSAGE)

    @patch.object(ProductQA, "call_ollama", return_value='{"evidence_ids":[1,1,0,99]}')
    def test_duplicate_or_unknown_ids_do_not_add_citations(self, call_ollama):
        with patch.object(self.qa, "retrieve_reviews", return_value=self.reviews):
            result = self.qa.answer_question("target", "Is it sticky?")
        self.assertEqual(result["answer"], f'- [1] "{self.reviews[0]["review_text"]}"')

    @patch("src.rag_qa.requests.post")
    def test_no_reviews_does_not_call_ollama(self, post):
        result = self.qa.answer_question("missing", "Is it sticky?")
        self.assertEqual(result, {"answer": NO_REVIEWS_MESSAGE, "reviews": []})
        post.assert_not_called()

    @patch("src.rag_qa.requests.post")
    def test_ollama_errors_preserve_the_answer_contract(self, post):
        errors = (
            (requests.exceptions.Timeout(), "Error: Ollama did not reply within"),
            (requests.exceptions.ConnectionError("offline"), "Error: could not reach Ollama."),
        )
        for error, message in errors:
            with self.subTest(error=error):
                post.side_effect = error
                result = self.qa.answer_question("target", "Is it sticky?")
                self.assertTrue(result["answer"].startswith(message))
                self.assertEqual(len(result["reviews"]), len(self.reviews))


if __name__ == "__main__":
    unittest.main()
