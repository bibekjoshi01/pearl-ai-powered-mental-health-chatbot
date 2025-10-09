from src.database import SessionLocal, ChatMessage, ChatSummary


# Database Utilities
# -------------------------
def add_message(role: str, message: str, session_id: str = "default"):
    """Add a chat message to DB"""
    db = SessionLocal()
    chat_msg = ChatMessage(role=role, message=message, session_id=session_id)
    db.add(chat_msg)
    db.commit()
    db.refresh(chat_msg)
    db.close()
    return chat_msg


def get_conversation(limit: int = 20, session_id: str = "default"):
    """Return last N messages in order for a session"""
    db = SessionLocal()
    messages = (
        db.query(ChatMessage)
        .filter(ChatMessage.session_id == session_id)
        .order_by(ChatMessage.timestamp.asc())
        .limit(limit)
        .all()
    )
    db.close()
    return [{"role": m.role, "message": m.message} for m in messages]


def save_summary(session_id: str, text: str):
    db = SessionLocal()
    summary = db.query(ChatSummary).filter(ChatSummary.session_id == session_id).first()
    if summary:
        summary.summary_text = text
    else:
        summary = ChatSummary(session_id=session_id, summary_text=text)
        db.add(summary)
    db.commit()
    db.close()


def load_summary(session_id: str):
    db = SessionLocal()
    summary = db.query(ChatSummary).filter(ChatSummary.session_id == session_id).first()
    db.close()
    return summary.summary_text if summary else ""
