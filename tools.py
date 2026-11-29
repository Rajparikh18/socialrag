#Section 1: setup and field check
NUMERIC_FIELDS = ["likes", "shares"]
MAX_COMMENTS_PER_RESULT = 20
MAX_COMMENT_TEXT_CHARS = 1000

def _check_field(posts, field):
    if field not in NUMERIC_FIELDS:
        return {"error": f"Unknown field '{field}'. Allowed: {NUMERIC_FIELDS}"}
    return None

#Section 2: average and max
def average(posts, field):
    err = _check_field(posts, field)
    if err:
        return err
    if not posts:
        return {"error": "No posts to average"}
    total = sum(p[field] for p in posts)
    print(f"Average of {field} over {len(posts)} posts: {total / len(posts):.2f}")
    return {"field": field, "average": round(total / len(posts), 2)}

def max_by(posts, field):
    err = _check_field(posts, field)
    if err:
        return err
    if not posts:
        return {"error": "No posts available"}
    return max(posts, key=lambda p: p[field])

#Section 3: top-k
def top_k(posts, field, k=3):
    err = _check_field(posts, field)
    if err:
        return err
    return sorted(posts, key=lambda p: p[field], reverse=True)[:k]

#Section 4: filtering
def filter_posts(posts, min_likes=None, start_date=None, end_date=None, author=None, hashtag=None):
    result = posts
    if min_likes is not None:
        result = [p for p in result if p["likes"] >= min_likes]
    if start_date:
        result = [p for p in result if p["date"] >= start_date]
    if end_date:
        result = [p for p in result if p["date"] <= end_date]
    if author:
        result = [p for p in result if p["author"] == author]
    if hashtag:
        result = [p for p in result if hashtag in p.get("hashtags", [])]
    return result

def get_comments(posts, post_id):
    for post in posts:
        if post["id"] == post_id:
            all_comments = post.get("comments", [])
            comments = []
            text_truncated = False
            for comment in all_comments[:MAX_COMMENTS_PER_RESULT]:
                text = comment["text"]
                if len(text) > MAX_COMMENT_TEXT_CHARS:
                    text = text[:MAX_COMMENT_TEXT_CHARS]
                    text_truncated = True
                comments.append({"text": text, "likes": comment["likes"]})
            result = {"post_id": post_id, "count": len(all_comments), "comments": comments}
            if text_truncated or len(all_comments) > MAX_COMMENTS_PER_RESULT:
                result["truncated"] = True
            return result
    return {"error": f"No post with id {post_id}"}
#Section 5: main test