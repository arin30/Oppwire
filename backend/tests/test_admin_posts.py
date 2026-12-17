from sqlalchemy import select

from conftest import make_post
from oppwire.db import utcnow
from oppwire.models import Classification


def _seed(client, dev, n=5):
    posts = [make_post(i, source="x" if i % 2 else "linkedin", text=f"hello world {i}") for i in range(n)]
    client.post("/ingest", json={"posts": posts}, headers=dev)


def test_admin_only(client, dev):
    assert client.get("/admin/posts").status_code == 401
    assert client.get("/admin/posts", headers=dev).status_code == 401
    assert client.get("/admin/extensions", headers=dev).status_code == 401


def test_keyset_pagination_covers_everything_once(client, dev, admin):
    for i in range(7):  # separate requests -> distinct ingested_at
        client.post("/ingest", json={"posts": [make_post(i)]}, headers=dev)
    client.post("/ingest", json={"posts": [make_post(i) for i in range(10, 16)]}, headers=dev)  # same-timestamp batch
    seen, cursor = [], None
    while True:
        r = client.get("/admin/posts", params={"limit": 4, **({"cursor": cursor} if cursor else {})}, headers=admin).json()
        seen += [p["id"] for p in r["items"]]
        cursor = r["next_cursor"]
        if not cursor:
            break
    assert len(seen) == len(set(seen)) == 13


def test_filters(client, dev, admin, app):
    _seed(client, dev)
    assert len(client.get("/admin/posts", params={"source": "linkedin"}, headers=admin).json()["items"]) == 3
    assert len(client.get("/admin/posts", params={"q": "world 3"}, headers=admin).json()["items"]) == 1
    assert client.get("/admin/posts", params={"q": "%"}, headers=admin).json()["items"] == []  # LIKE wildcard escaped
    items = client.get("/admin/posts", headers=admin).json()["items"]
    with app.state.session_factory() as s:
        s.add(Classification(post_id=items[0]["id"], provider="builtin", category="event", priority=4,
                             summary="s", tags=[], confidence=0.9, created_at=utcnow(), is_current=True))
        s.commit()
    got = client.get("/admin/posts", params={"category": "event", "min_priority": 4}, headers=admin).json()["items"]
    assert [p["id"] for p in got] == [items[0]["id"]] and got[0]["classification"]["category"] == "event"
    assert client.get("/admin/posts", params={"min_priority": 5}, headers=admin).json()["items"] == []
    assert client.get("/admin/posts", params={"min_priority": 9}, headers=admin).status_code == 422
    assert client.get("/admin/posts", params={"cursor": "garbage"}, headers=admin).status_code == 400


def test_priority_filter_matches_displayed_feedback_and_taste(client, dev, admin, app):
    from oppwire.models import Feedback, Post

    cases = [
        ("noise", 1, "opportunity", 0),  # feedback raises priority
        ("event", 5, "noise", 4),        # corrected noise ignores learned taste
        ("event", 4, None, -3),           # learned taste lowers priority
        ("news", 2, None, 2),             # learned taste raises priority
        ("opportunity", 5, "news", 2),  # correction never lowers a non-noise base
        ("event", 5, None, 4),            # clamp at five
        ("news", 2, None, -4),            # clamp at one
        ("noise", 1, "noise", 4),        # unchanged noise also ignores taste
    ]
    client.post("/ingest", json={"posts": [make_post(i) for i in range(len(cases) + 1)]}, headers=dev)
    items = client.get("/admin/posts", headers=admin).json()["items"]
    with app.state.session_factory() as s:
        for post, (category, priority, correction, taste) in zip(items, cases):
            s.add(Classification(post_id=post["id"], provider="builtin", category=category,
                                 priority=priority, summary="s", tags=[], confidence=0.9,
                                 created_at=utcnow(), is_current=True))
            s.get(Post, post["id"]).taste = taste
            if correction is not None:
                s.add(Feedback(post_id=post["id"], category=correction))
        s.commit()
    displayed = client.get("/admin/posts", headers=admin).json()["items"]
    for threshold in range(1, 6):
        expected = [post["id"] for post in displayed
                    if post["classification"] and post["classification"]["priority"] >= threshold]
        seen, cursor = [], None
        while True:
            params = {"min_priority": threshold, "limit": 1}
            if cursor:
                params["cursor"] = cursor
            response = client.get("/admin/posts", params=params, headers=admin)
            assert response.status_code == 200
            page = response.json()
            seen.extend(post["id"] for post in page["items"])
            cursor = page["next_cursor"]
            if cursor is None:
                break
        assert seen == expected
