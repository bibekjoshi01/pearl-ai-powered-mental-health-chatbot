from .database import SessionLocal, ChatMessage


def add_message(role: str, message: str):
    """Add a message to the database"""
    db = SessionLocal()
    chat_msg = ChatMessage(role=role, message=message)
    db.add(chat_msg)
    db.commit()
    db.refresh(chat_msg)
    db.close()
    return chat_msg


def get_conversation(limit: int = 20):
    """Return last N messages in order"""
    db = SessionLocal()
    messages = (
        db.query(ChatMessage).order_by(ChatMessage.timestamp.asc()).limit(limit).all()
    )
    db.close()
    return [{"role": m.role, "message": m.message} for m in messages]
