from pydantic import BaseModel
from typing import Optional
from datetime import datetime

class ReminderCreate(BaseModel):
    title: str
    description: Optional[str] = None
    reminder_type: str
    date_str: str
    time_str: str
    repeat_frequency: Optional[str] = "once"
    icon: Optional[str] = "pill"
    voice_message: str

class ReminderUpdate(BaseModel):
    title: Optional[str] = None
    description: Optional[str] = None
    reminder_type: Optional[str] = None
    date_str: Optional[str] = None
    time_str: Optional[str] = None
    repeat_frequency: Optional[str] = None
    icon: Optional[str] = None
    voice_message: Optional[str] = None
    is_enabled: Optional[bool] = None

class SnoozeRequest(BaseModel):
    minutes: int = 10
