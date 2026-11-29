import json
import math
from datetime import date


def load_posts(path="data/posts.json"):
    with open(path, "r", encoding="utf-8") as f:
        posts = json.load(f)
    return posts


REQUIRED_POST_FIELDS = [
    "id", "author", "date", "likes", "shares", "hashtags", "text", "comments",
]
REQUIRED_COMMENT_FIELDS = ["id", "author", "text", "likes"]


def _validate_string(errors, label, record, field):
    value = record.get(field)
    if not isinstance(value, str) or not value.strip():
        errors.append(f"{label} field '{field}' must be a non-empty string")


def _validate_metric(errors, label, record, field):
    value = record.get(field)
    if (isinstance(value, bool) or not isinstance(value, (int, float))
            or value < 0 or isinstance(value, float) and not math.isfinite(value)):
        errors.append(f"{label} field '{field}' must be a finite non-negative number")


def validate_posts(posts):
    errors = []
    if not isinstance(posts, list):
        return ["Dataset must be a list of posts"]

    for post_index, post in enumerate(posts):
        if not isinstance(post, dict):
            errors.append(f"Post at index {post_index} must be an object")
            continue

        post_id = post.get("id", "?")
        label = f"Post {post_id!r}"
        for field in REQUIRED_POST_FIELDS:
            if field not in post:
                errors.append(f"{label} missing required field '{field}'")

        for field in ("id", "author", "text"):
            if field in post:
                _validate_string(errors, label, post, field)
        if "date" in post:
            value = post["date"]
            if not isinstance(value, str):
                errors.append(f"{label} field 'date' must be a valid YYYY-MM-DD string")
            else:
                try:
                    parsed_date = date.fromisoformat(value)
                except ValueError:
                    errors.append(f"{label} field 'date' must be a valid YYYY-MM-DD date")
                else:
                    if parsed_date.isoformat() != value:
                        errors.append(f"{label} field 'date' must use YYYY-MM-DD format")

        for field in ("likes", "shares"):
            if field in post:
                _validate_metric(errors, label, post, field)

        if "hashtags" in post:
            hashtags = post["hashtags"]
            if not isinstance(hashtags, list):
                errors.append(f"{label} field 'hashtags' must be a list of strings")
            else:
                for hashtag_index, hashtag in enumerate(hashtags):
                    if not isinstance(hashtag, str):
                        errors.append(
                            f"{label} hashtag at index {hashtag_index} must be a string"
                        )

        comments = post.get("comments")
        if not isinstance(comments, list):
            if "comments" in post:
                errors.append(f"{label} field 'comments' must be a list")
            continue

        for comment_index, comment in enumerate(comments):
            if not isinstance(comment, dict):
                errors.append(
                    f"Comment at index {comment_index} in {label} must be an object"
                )
                continue

            comment_id = comment.get("id", "?")
            comment_label = f"Comment {comment_id!r} in {label}"
            for field in REQUIRED_COMMENT_FIELDS:
                if field not in comment:
                    errors.append(f"{comment_label} missing required field '{field}'")
            for field in ("id", "author", "text"):
                if field in comment:
                    _validate_string(errors, comment_label, comment, field)
            if "likes" in comment:
                _validate_metric(errors, comment_label, comment, "likes")
    return errors


if __name__ == "__main__":
    posts = load_posts()
    problems = validate_posts(posts)
    print(f"Loaded {len(posts)} posts")
    print("Problems:", problems if problems else "none")