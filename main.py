"""
AI-drevet nyhetsoversikt
FastAPI + LangChain + PostgreSQL + FAISS + Docker
"""

import os
from contextlib import asynccontextmanager, contextmanager
from typing import Literal

import feedparser
import psycopg2
from fastapi import FastAPI, HTTPException
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pydantic import BaseModel, Field

DB_URL = os.environ.get("DATABASE_URL", "postgresql://user:password@db:5432/newsdb")
CHAT_MODEL = os.environ.get("OPENAI_MODEL", "gpt-4o-mini")
EMBED_MODEL = os.environ.get("OPENAI_EMBED_MODEL", "text-embedding-3-small")

NEWS_FEEDS = [
    "https://feeds.bbci.co.uk/news/world/rss.xml",
    "https://rss.nytimes.com/services/xml/rss/nyt/World.xml",
]
ARTICLES_PER_FEED = 10

CATEGORIES = ["World", "Politics", "Business", "Technology", "Science",
              "Health", "Climate", "Sports", "Culture", "Other"]

vectorstore = None


# --- Database ---

@contextmanager
def db():
    conn = psycopg2.connect(DB_URL)
    try:
        with conn, conn.cursor() as cur:
            yield cur
    finally:
        conn.close()


def init_db():
    with db() as cur:
        cur.execute("""
            CREATE TABLE IF NOT EXISTS articles (
                id SERIAL PRIMARY KEY,
                title TEXT NOT NULL,
                summary TEXT,
                url TEXT UNIQUE,
                source TEXT,
                fetched_at TIMESTAMP DEFAULT NOW()
            )
        """)
        # columns added after the first version, so older databases get them too
        cur.execute("ALTER TABLE articles ADD COLUMN IF NOT EXISTS ai_summary TEXT")
        cur.execute("ALTER TABLE articles ADD COLUMN IF NOT EXISTS category TEXT")
        cur.execute("""
            CREATE TABLE IF NOT EXISTS chunks (
                id SERIAL PRIMARY KEY,
                article_id INTEGER REFERENCES articles(id) ON DELETE CASCADE,
                content TEXT NOT NULL,
                embedding DOUBLE PRECISION[] NOT NULL
            )
        """)


def article_exists(url):
    with db() as cur:
        cur.execute("SELECT 1 FROM articles WHERE url = %s", (url,))
        return cur.fetchone() is not None


def save_article(a):
    with db() as cur:
        cur.execute(
            """INSERT INTO articles (title, summary, url, source, ai_summary, category)
               VALUES (%s, %s, %s, %s, %s, %s)
               ON CONFLICT (url) DO NOTHING
               RETURNING id""",
            (a["title"], a["summary"], a["url"], a["source"], a["ai_summary"], a["category"]),
        )
        row = cur.fetchone()
        return row[0] if row else None


def save_chunks(article_id, chunks, vectors):
    with db() as cur:
        for text, vec in zip(chunks, vectors):
            cur.execute(
                "INSERT INTO chunks (article_id, content, embedding) VALUES (%s, %s, %s)",
                (article_id, text, [float(x) for x in vec]),
            )


def load_chunks():
    with db() as cur:
        cur.execute("""
            SELECT c.content, c.embedding, a.title, a.url, a.source
            FROM chunks c JOIN articles a ON a.id = c.article_id
        """)
        return cur.fetchall()


def get_articles(category=None, limit=100):
    sql = "SELECT title, ai_summary, category, url, source, fetched_at FROM articles"
    params = []
    if category:
        sql += " WHERE LOWER(category) = LOWER(%s)"
        params.append(category)
    sql += " ORDER BY fetched_at DESC LIMIT %s"
    params.append(limit)
    with db() as cur:
        cur.execute(sql, params)
        rows = cur.fetchall()
    return [
        {"title": r[0], "summary": r[1], "category": r[2], "url": r[3],
         "source": r[4], "fetched_at": r[5].isoformat() if r[5] else None}
        for r in rows
    ]


def get_category_counts():
    with db() as cur:
        cur.execute("""
            SELECT COALESCE(category, 'Other'), COUNT(*)
            FROM articles GROUP BY 1 ORDER BY 2 DESC
        """)
        return {name: n for name, n in cur.fetchall()}


# --- LLM steps ---

class ArticleInfo(BaseModel):
    summary: str = Field(description="Two short sentences in plain English, only facts from the article")
    category: Literal[tuple(CATEGORIES)] = Field(description="The best matching category")


def get_llm():
    return ChatOpenAI(model=CHAT_MODEL, temperature=0)


def get_embeddings():
    return OpenAIEmbeddings(model=EMBED_MODEL)


def summarize_and_categorize(llm, title, text):
    structured = llm.with_structured_output(ArticleInfo)
    info = structured.invoke(
        "Summarize this news article and pick one category from: "
        + ", ".join(CATEGORIES) + ".\n\n"
        f"Title: {title}\n\n{text}"
    )
    return info.summary, info.category


# --- News fetching ---

def fetch_feeds():
    items = []
    for feed_url in NEWS_FEEDS:
        feed = feedparser.parse(feed_url)
        source = feed.feed.get("title", feed_url)
        for entry in feed.entries[:ARTICLES_PER_FEED]:
            items.append({
                "title": entry.get("title", ""),
                "summary": entry.get("summary", ""),
                "url": entry.get("link", ""),
                "source": source,
            })
    return items


def process_new_articles(items, llm, embeddings):
    """Summarize, categorize and embed articles we haven't seen before."""
    splitter = RecursiveCharacterTextSplitter(chunk_size=300, chunk_overlap=30)
    added = 0
    for a in items:
        if not a["url"] or article_exists(a["url"]):
            continue
        text = a["summary"] or a["title"]
        a["ai_summary"], a["category"] = summarize_and_categorize(llm, a["title"], text)
        article_id = save_article(a)
        if article_id is None:
            continue
        chunks = splitter.split_text(f"{a['title']}. {text}")
        save_chunks(article_id, chunks, embeddings.embed_documents(chunks))
        added += 1
    return added


# --- RAG ---

def build_vectorstore(embeddings):
    rows = load_chunks()
    if not rows:
        return None
    pairs = [(content, list(vec)) for content, vec, *_ in rows]
    metas = [{"title": t, "url": u, "source": s} for _, _, t, u, s in rows]
    return FAISS.from_embeddings(pairs, embeddings, metadatas=metas)


def ask_question(question, llm=None):
    if vectorstore is None:
        raise HTTPException(status_code=503, detail="No articles indexed yet. Call /refresh first.")
    docs = vectorstore.similarity_search(question, k=4)
    context = "\n\n".join(f"[{i + 1}] {d.metadata['title']}: {d.page_content}" for i, d in enumerate(docs))
    prompt = (
        "Answer the question using only the news excerpts below. "
        "If they don't contain the answer, say so.\n\n"
        f"{context}\n\nQuestion: {question}"
    )
    answer = (llm or get_llm()).invoke(prompt).content

    sources, seen = [], set()
    for d in docs:
        if d.metadata["url"] not in seen:
            seen.add(d.metadata["url"])
            sources.append({"title": d.metadata["title"], "url": d.metadata["url"]})
    return {"answer": answer, "sources": sources}


def refresh_all():
    global vectorstore
    llm, embeddings = get_llm(), get_embeddings()
    added = process_new_articles(fetch_feeds(), llm, embeddings)
    vectorstore = build_vectorstore(embeddings)
    return added


# --- App ---

@asynccontextmanager
async def lifespan(app: FastAPI):
    init_db()
    refresh_all()
    yield


app = FastAPI(title="AI News RAG", lifespan=lifespan)


class QuestionRequest(BaseModel):
    question: str


@app.get("/")
def root():
    return {"status": "running", "endpoints": ["/articles", "/categories", "/ask", "/refresh"]}


@app.get("/articles")
def list_articles(category: str | None = None, limit: int = 100):
    return get_articles(category, min(limit, 500))


@app.get("/categories")
def list_categories():
    return get_category_counts()


@app.post("/ask")
def ask(req: QuestionRequest):
    return ask_question(req.question)


@app.post("/refresh")
def refresh():
    added = refresh_all()
    return {"message": f"Added {added} new articles"}
