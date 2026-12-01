# Runs against a real Postgres with fake LLM and embeddings, so no OpenAI key is needed.
#   TEST_DATABASE_URL=postgresql://user:password@localhost:5432/newsdb pytest
import os, sys
import pytest

if "TEST_DATABASE_URL" not in os.environ:
    pytest.skip("set TEST_DATABASE_URL to run these tests", allow_module_level=True)
os.environ["DATABASE_URL"] = os.environ["TEST_DATABASE_URL"]
os.environ.setdefault("OPENAI_API_KEY", "test")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import main
from langchain_core.embeddings import FakeEmbeddings
from langchain_core.messages import AIMessage

class FakeStructured:
    def __init__(self, cats): self.cats=cats; self.i=0
    def invoke(self, prompt):
        c=self.cats[self.i % len(self.cats)]; self.i+=1
        return main.ArticleInfo(summary="Short summary of: "+prompt.split("Title: ")[1].split("\n")[0], category=c)

class FakeLLM:
    def __init__(self): self.prompts=[]; self.s=FakeStructured(["World","Technology","Climate"])
    def with_structured_output(self, schema): return self.s
    def invoke(self, prompt): self.prompts.append(prompt); return AIMessage(content="Fake answer")

ITEMS=[{"title":f"Story {i}","summary":f"Body text number {i} about topic {i%3}.","url":f"https://example.com/{i}","source":"BBC"} for i in range(6)]

def test_full_flow():
    with main.db() as cur:
        cur.execute("DROP TABLE IF EXISTS chunks; DROP TABLE IF EXISTS articles")
    main.init_db()
    main.init_db()  # safe to run twice
    llm, emb = FakeLLM(), FakeEmbeddings(size=16)
    assert main.process_new_articles(ITEMS, llm, emb) == 6
    assert main.process_new_articles(ITEMS, llm, emb) == 0   # no duplicates
    arts = main.get_articles()
    assert len(arts)==6 and all(a["summary"].startswith("Short summary") for a in arts)
    assert set(main.get_category_counts()) == {"World","Technology","Climate"}
    assert all(a["category"]=="Climate" for a in main.get_articles("climate"))
    main.vectorstore = main.build_vectorstore(emb)
    r = main.ask_question("What about topic 1?", llm=llm)
    assert r["answer"]=="Fake answer" and 1 <= len(r["sources"]) <= 4
    assert all(set(s)=={"title","url"} for s in r["sources"])
    assert "Question: What about topic 1?" in llm.prompts[-1]

def test_api_routes():
    from fastapi.testclient import TestClient
    main.refresh_all = lambda: 0
    with TestClient(main.app) as c:
        assert c.get("/").status_code==200
        assert len(c.get("/articles?category=World").json())==2
        assert c.get("/categories").json()["Technology"]==2
        assert c.post("/refresh").json()["message"]=="Added 0 new articles"

def test_legacy_table_gets_new_columns():
    with main.db() as cur:
        cur.execute("DROP TABLE IF EXISTS chunks; DROP TABLE IF EXISTS articles")
        cur.execute("CREATE TABLE articles (id SERIAL PRIMARY KEY, title TEXT NOT NULL, summary TEXT, url TEXT UNIQUE, source TEXT, fetched_at TIMESTAMP DEFAULT NOW())")
        cur.execute("INSERT INTO articles (title,url) VALUES ('old','https://old')")
    main.init_db()
    assert main.get_articles()[0]["category"] is None
