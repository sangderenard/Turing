"""A participant may acknowledge only comments on the specified review."""
import sqlite3
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "examples"))
from meowdoku import branch_review, comments, review_attention  # noqa: E402


@pytest.fixture
def db():
    connection = sqlite3.connect(":memory:", isolation_level=None)
    connection.execute("CREATE TABLE users (id INTEGER PRIMARY KEY, username TEXT UNIQUE NOT NULL)")
    connection.executemany("INSERT INTO users VALUES (?,?)", [(1, "ann"), (2, "bob"), (3, "opal")])
    connection.execute("CREATE TABLE account_roles (user_id INTEGER PRIMARY KEY, role TEXT NOT NULL)")
    yield connection
    connection.close()


def test_private_review_cursors(db):
    def submit(branch, head):
        return branch_review.submit(db, user_id=1, username="ann", repository="work", branch=branch,
                                    base="main", head=head, timeout_s=60, delete_branch=True, known=["work"])["id"]

    review = submit("feature", "a" * 40)
    other = submit("other", "b" * 40)

    def post(ref, body):
        return comments.post(db, "review", ref, user_id=2, username="bob", body=body)["id"]

    first = post(review, "first")
    second = post(review, "arrived before acknowledgment")
    wrong = post(other, "another thread")
    before = branch_review.get(db, review)
    thread = comments.thread(db, "review", review)

    def ack(value, user=1, name="ann"):
        return review_attention.acknowledge(db, review, value, user_id=user, username=name)

    with pytest.raises(branch_review.ReviewError) as denied:
        ack(first, 3, "opal")
    assert denied.value.status == 403
    with pytest.raises(branch_review.ReviewError) as mismatch:
        ack(first, 3, "ann")
    assert mismatch.value.status == 403
    with pytest.raises(branch_review.ReviewError) as unsigned:
        ack(first, None, None)
    assert unsigned.value.status == 401
    for invalid in (None, True, 0, -1, "1", 1.0, 2**63, wrong, wrong + 1):
        with pytest.raises(branch_review.ReviewError):
            ack(invalid)
    assert review_attention.acknowledged(db, username="ann") == {}
    ack(first)
    assert review_attention.acknowledged(db, username="ann") == {review: first}
    ack(second)
    ack(second)
    ack(first)
    assert review_attention.acknowledged(db, username="ann") == {review: second}
    assert review_attention.acknowledged(db, username="bob") == {}
    ack(first, 2, "bob")
    assert review_attention.acknowledged(db, username="bob") == {review: first}
    assert review_attention.acknowledged(db, username="ann") == {review: second}
    assert comments.thread(db, "review", review) == thread
    assert branch_review.get(db, review) == before
