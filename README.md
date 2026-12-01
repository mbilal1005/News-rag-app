# News-rag-app

An AI news overview. Fetches articles from RSS feeds, writes a short summary and picks a category for each one with an LLM, and lets you ask questions about the news with a RAG (Retrieval-Augmented Generation) pipeline. Every summary and every answer links back to the original article.

## How it works

```
RSS feeds (BBC, NYT)
       ↓
New article? → LLM writes a 2-sentence summary + picks a category
       ↓
Store article, summary and category in PostgreSQL
       ↓
Split into chunks → embed with OpenAI → store embeddings in PostgreSQL
       ↓
Load embeddings into FAISS for semantic search
       ↓
POST /ask → find the 4 closest chunks → LLM answers from them → answer + sources
```

Articles that are already in the database are skipped, so a refresh only costs API calls for new articles. Embeddings live in PostgreSQL, so the search index is rebuilt on startup without calling OpenAI again.

Categories: World, Politics, Business, Technology, Science, Health, Climate, Sports, Culture, Other.

## Stack

- **FastAPI** for the REST API
- **LangChain + OpenAI** for summaries, categories, embeddings and answers
- **FAISS** for in-memory semantic search
- **PostgreSQL** for articles, summaries and embeddings
- **Docker + docker-compose** for running it all

## Quick start

```bash
git clone https://github.com/mbilal1005/News-rag-app
cd News-rag-app

export OPENAI_API_KEY="sk-..."
docker compose up --build
```

The API runs at `http://localhost:8000`. The models can be changed with `OPENAI_MODEL` (default `gpt-4o-mini`) and `OPENAI_EMBED_MODEL` (default `text-embedding-3-small`).

## Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| GET | `/articles` | Latest articles with summary, category and link. Filter with `?category=Technology` |
| GET | `/categories` | Number of articles per category |
| POST | `/ask` | Ask a question about the news |
| POST | `/refresh` | Fetch new articles, summarize, categorize and index them |

## Examples

```bash
curl "http://localhost:8000/articles?category=Climate"
```

```json
[
  {
    "title": "...",
    "summary": "Two sentence summary written by the model.",
    "category": "Climate",
    "url": "https://www.bbc.co.uk/news/...",
    "source": "BBC News",
    "fetched_at": "2026-12-01T17:40:12"
  }
]
```

```bash
curl -X POST http://localhost:8000/ask \
  -H "Content-Type: application/json" \
  -d '{"question": "What is happening in Ukraine?"}'
```

```json
{
  "answer": "According to recent articles...",
  "sources": [{"title": "...", "url": "https://www.bbc.co.uk/news/..."}]
}
```

## Tests

The tests run against a real PostgreSQL database with fake LLM and embedding models, so they don't need an OpenAI key.

```bash
pip install -r requirements-dev.txt
TEST_DATABASE_URL=postgresql://user:password@localhost:5432/newsdb pytest
```
