def upload(api, name, text):
    return api.post("/upload", files={"file": (name, text.encode())})


def ask(api, question, **options):
    return api.post("/ask", json={"question": question, **options}).json()


def test_health(api):
    assert api.get("/health").status_code == 200


def test_upload_then_ask_cites_the_source(api):

    assert upload(api, "pizza.md", "pizza originated in italy").status_code == 200

    body = ask(api, "pizza originated in")

    assert body["answer"] == "ok"
    assert body["citations"] == [{"source": "pizza.md", "chunk_number": 0}]
    assert "pizza originated in italy" in api.generator.prompts[0]
    assert api.get("/stats").json()["chunks"] == 1


def test_unrelated_question_does_not_call_the_model(api):

    upload(api, "pizza.md", "pizza originated in italy")

    assert ask(api, "quantum computing")["retrieved_chunk_count"] == 0
    assert api.generator.prompts == []


def test_repeated_question_is_served_from_cache(api):

    upload(api, "pizza.md", "pizza originated in italy")

    ask(api, "pizza originated in")
    ask(api, "Pizza originated in ")

    assert len(api.generator.prompts) == 1


def test_failed_generation_is_not_cached(api):

    upload(api, "pizza.md", "pizza originated in italy")

    api.generator.fail = True
    ask(api, "pizza originated in")
    api.generator.fail = False

    assert ask(api, "pizza originated in")["answer"] == "ok"


def test_source_filter_accepts_quotes(api):

    upload(api, "chef's.md", "pizza originated in italy")
    upload(api, "other.md", "pizza originated in italy long ago")

    body = ask(api, "pizza originated in", source="chef's.md")

    assert {c["source"] for c in body["citations"]} == {"chef's.md"}


def test_source_filter_cannot_be_bypassed(api):

    upload(api, "pizza.md", "pizza originated in italy")

    body = ask(api, "pizza originated in", source="x' OR '1'='1")

    assert body["retrieved_chunk_count"] == 0


def test_delete_removes_document_and_cached_answers(api):

    upload(api, "pizza.md", "pizza originated in italy")
    ask(api, "pizza originated in")

    assert api.delete("/documents/pizza.md").json()["deleted_chunks"] == 1
    assert ask(api, "pizza originated in")["retrieved_chunk_count"] == 0


def test_upload_cannot_escape_the_folder(api):

    upload(api, "..\\..\\evil.md", "hello there")

    assert [p.name for p in api.docs.iterdir()] == ["evil.md"]


def test_upload_rejects_other_file_types(api):
    assert upload(api, "run.exe", "x").status_code == 400
