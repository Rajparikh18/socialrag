import unittest

from loader import validate_posts


def _valid_post():
    return {
        "id": "p1",
        "author": "writer",
        "date": "2026-01-02",
        "likes": 12,
        "shares": 3,
        "hashtags": ["camera"],
        "text": "A post about a camera",
        "comments": [{
            "id": "c1",
            "author": "reader",
            "text": "Nice",
            "likes": 1,
        }],
    }


class ValidatePostsTests(unittest.TestCase):
    def test_valid_dataset_has_no_errors(self):
        self.assertEqual(validate_posts([_valid_post()]), [])
        self.assertEqual(validate_posts([]), [])

    def test_dataset_and_post_entries_must_be_lists_and_objects(self):
        self.assertEqual(validate_posts({"id": "p1"}), ["Dataset must be a list of posts"])
        self.assertIn("Post at index 0 must be an object", validate_posts([None]))

    def test_missing_required_post_and_comment_fields_are_reported(self):
        post = _valid_post()
        for field in ("id", "author", "date", "likes", "shares", "hashtags", "text", "comments"):
            post.pop(field)
        post["comments"] = [{}]

        errors = validate_posts([post])

        for field in ("id", "author", "date", "likes", "shares", "hashtags", "text"):
            self.assertTrue(any(f"missing required field '{field}'" in error for error in errors), field)
        for field in ("id", "author", "text", "likes"):
            self.assertTrue(any("Comment" in error and f"missing required field '{field}'" in error
                                for error in errors), field)

    def test_ids_authors_and_text_must_be_nonempty_strings(self):
        post = _valid_post()
        post.update({"id": 4, "author": " ", "text": None})
        post["comments"] = [{"id": "", "author": 9, "text": " ", "likes": 1}]

        errors = validate_posts([post])

        self.assertTrue(any("field 'id' must be a non-empty string" in error for error in errors))
        self.assertTrue(any("field 'author' must be a non-empty string" in error for error in errors))
        self.assertTrue(any("field 'text' must be a non-empty string" in error for error in errors))
        self.assertTrue(any("Comment ''" in error and "field 'id'" in error for error in errors))

    def test_metrics_and_hashtags_validate_types_and_constraints(self):
        post = _valid_post()
        post.update({"likes": True, "shares": -1, "hashtags": ["ok", 3]})
        post["comments"][0]["likes"] = "one"

        errors = validate_posts([post])

        self.assertTrue(any("field 'likes' must be a finite non-negative number" in error for error in errors))
        self.assertTrue(any("field 'shares' must be a finite non-negative number" in error for error in errors))
        self.assertTrue(any("hashtag at index 1 must be a string" in error for error in errors))
        self.assertTrue(any("field 'likes' must be a finite non-negative number" in error
                            and "Comment" in error for error in errors))

    def test_invalid_dates_are_rejected(self):
        for invalid_date in ("2026-02-30", "20260102", "2026-01-02T00:00:00", 20260102):
            with self.subTest(date=invalid_date):
                post = _valid_post()
                post["date"] = invalid_date
                self.assertTrue(validate_posts([post]))

    def test_malformed_nested_comments_are_reported_without_raising(self):
        post = _valid_post()
        post["comments"] = [None, "not-an-object", {"id": "c3", "author": "reader"}]

        errors = validate_posts([post])

        self.assertTrue(any("Comment at index 0" in error and "must be an object" in error
                            for error in errors))
        self.assertTrue(any("Comment at index 1" in error and "must be an object" in error
                            for error in errors))
        self.assertTrue(any("Comment 'c3'" in error and "missing required field 'text'" in error
                            for error in errors))
        self.assertTrue(any("Comment 'c3'" in error and "missing required field 'likes'" in error
                            for error in errors))

    def test_nonlist_comments_and_hashtags_are_rejected(self):
        post = _valid_post()
        post["comments"] = {"id": "c1"}
        post["hashtags"] = "camera"

        errors = validate_posts([post])

        self.assertTrue(any("field 'comments' must be a list" in error for error in errors))
        self.assertTrue(any("field 'hashtags' must be a list of strings" in error for error in errors))

    def test_numeric_validation_handles_nonfinite_values(self):
        post = _valid_post()
        post["likes"] = float("inf")
        post["shares"] = float("nan")

        errors = validate_posts([post])

        self.assertEqual(len(errors), 2)


if __name__ == "__main__":
    unittest.main()