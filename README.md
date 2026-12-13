# SocialRAG

Ask questions about a social media dataset from the command line. SocialRAG searches posts and comments by meaning and uses Python functions to calculate engagement metrics.

**Why use two approaches?** A question like “What are people saying about remote work?” needs relevant text. “What is the average number of likes per post?” needs every post. Averaging a handful of search results would answer a different question.

## Example questions

| Ask | How SocialRAG can answer |
| --- | --- |
| Which three posts received the most shares? | Rank posts by shares with `top_k`. |
| What is the average number of likes per post? | Run `average` over the loaded posts. |
| How many posts have at least 100 likes? | Use `filter_posts` to count matches and return a preview. |
| Find comments about remote work. | Search comment embeddings directly. |
| Find a post about remote work and summarize its replies. | Search posts, then fetch comments for a post returned by that search. |

These examples illustrate supported queries. Results depend on the loaded dataset.

## How it works

1. **Load and validate.** The CLI checks the dataset before indexing. If validation fails, it reports the errors and skips indexing.
2. **Index posts and comments separately.** Sentence Transformers (`all-MiniLM-L6-v2`) generates 384-dimensional embeddings stored in Qdrant. Each comment retains its parent post ID, so a reply can match a query even when the original post covers a different topic.
3. **Choose a tool.** The agent sends the question and tool definitions to `openai/gpt-oss-120b` through Groq. The model proposes a tool call, and Python checks the tool name and arguments before execution.
4. **Use the results.** The agent can request another tool call or summarize the evidence. Python handles numeric operations such as ranking and averaging.

## Tool reference

| Tool | Scope |
| --- | --- |
| `semantic_search` | Retrieve relevant posts or comments by meaning. |
| `get_comments` | Fetch replies for a post authorized by a search in the same request. |
| `filter_posts` | Filter by minimum likes, date range, author or hashtag. Return the match count and up to 10 posts. |
| `average` | Calculate mean likes or shares across all loaded posts. |
| `max_by` | Find the post with the most likes or shares. |
| `top_k` | Rank posts by likes or shares. |

## Run locally

Start in the project directory containing `agent.py`, `loader.py`, `tools.py` and `vector_store.py`. Place the dataset at the path expected by `load_posts()` in `loader.py`. You will also need a Groq API key.

### 1. Create a virtual environment

```bash
python -m venv .venv
```

Activate it with `.venv\Scripts\Activate.ps1` in Windows PowerShell or `source .venv/bin/activate` on macOS and Linux.

### 2. Install dependencies

Use the repository's dependency file if available. For a manual setup, start with these core packages.

```bash
python -m pip install groq python-dotenv sentence-transformers qdrant-client
```

### 3. Configure the environment

Create a local `.env` file and exclude it from version control.

```dotenv
GROQ_API_KEY=your_groq_api_key
SOCIALRAG_MIN_RELEVANCE_SCORE=0.37
SOCIALRAG_MAX_QUESTION_LENGTH=2000
```

The last two settings are optional. The values shown are the defaults.

### 4. Start the CLI

```bash
python agent.py
```

After indexing, try **Which three posts have the most likes?** Compare the result with the three highest like counts in your dataset. Type `exit` or `quit` to close the session.

## Safeguards and limitations

- **Comment access** is scoped to one question. Supplying a post ID alone does not authorize access. A ranking result alone also does not grant access to replies.
- **Execution limits** cap tool requests at 10 results for tools that accept `k`. The agent defaults to 5 steps, with a hard cap of 10 and a total budget of 20 data items per question.
- **Aggregation scope** matters. The current aggregation tools operate on all loaded posts. A filter call does not automatically restrict subsequent averages or rankings.
- **Retrieval quality** depends on the corpus. The initial relevance threshold of 0.37 was chosen using 8 relevant and 8 unrelated queries on a 40-post dataset. Recheck it when changing datasets or embedding models.
- **Privacy** matters when using hosted inference. Questions and tool results can be sent to Groq. Use data you have permission to share with the provider.

