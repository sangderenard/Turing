"""Private review attention cursors. Acknowledging a comment never writes to the thread."""

from meowdoku import branch_review


def ensure(db):
    db.execute("CREATE TABLE IF NOT EXISTS branch_review_attention (user_id INTEGER NOT NULL, "
               "review_id TEXT NOT NULL, through_id INTEGER NOT NULL, PRIMARY KEY(user_id, review_id))")


def acknowledged(db, *, username) -> dict:
    """Return the through-ID by review for the account named by branch_review.attention."""
    ensure(db)
    return dict(db.execute("SELECT a.review_id, a.through_id FROM branch_review_attention a "
                           "JOIN users u ON u.id = a.user_id WHERE u.username = ?", (username,)))


def acknowledge(db, review_id, through_id, *, user_id, username) -> dict:
    """Use the authenticated caller and the explicit comment ID, never the current thread tail."""
    branch_review._account(user_id)
    record = branch_review.get(db, review_id)
    account = db.execute("SELECT username FROM users WHERE id = ?", (user_id,)).fetchone()
    if not account or account[0] != username or username not in branch_review.participants(db, record):
        raise branch_review.ReviewError("only a participant can acknowledge a review thread", 403)
    if type(through_id) is not int or not 0 < through_id < 2**63:
        raise branch_review.ReviewError("through_id must be a positive comment id")
    if db.execute("SELECT 1 FROM cm_comments WHERE kind = ? AND ref = ? AND id = ?",
                  (branch_review.THREAD_KIND, record["id"], through_id)).fetchone() is None:
        raise branch_review.ReviewError("comment not found on this review", 404)
    ensure(db)
    db.execute("INSERT INTO branch_review_attention (user_id, review_id, through_id) VALUES (?,?,?) "
               "ON CONFLICT(user_id, review_id) DO UPDATE SET through_id = MAX(through_id, excluded.through_id)",
               (user_id, record["id"], through_id))
    return {"id": record["id"], "acknowledged": through_id}
