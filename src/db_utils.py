from src.database import SessionLocal, ChatMessage, ChatSummary


# Database Utilities
# -------------------------
def add_message(role: str, message: str):
    """Add a chat message to DB"""
    db = SessionLocal()
    chat_msg = ChatMessage(role=role, message=message)
    db.add(chat_msg)
    db.commit()
    db.refresh(chat_msg)
    db.close()
    return chat_msg


def get_conversation(limit: int = 20):
    """Return last N messages in order for a session"""
    db = SessionLocal()
    messages = (
        db.query(ChatMessage).order_by(ChatMessage.timestamp.asc()).limit(limit).all()
    )
    db.close()
    return [
        {"id": m.id, "role": m.role, "content": m.message, "createdAt": m.timestamp}
        for m in messages
    ]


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
