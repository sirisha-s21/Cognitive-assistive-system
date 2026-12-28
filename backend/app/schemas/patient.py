from pydantic import BaseModel
from typing import Optional, List

class PatientProfile(BaseModel):
    id: str
    name: str
    preferred_name: str
    age: int
    condition: str
    emergency_contact_name: str
    emergency_contact_relation: str
    emergency_contact_phone: str
    doctor_name: str
    doctor_phone: str
    home_address: str
    notes: Optional[str] = None

class NextItemSummary(BaseModel):
    type: str  # 'reminder', 'activity', 'medication'
    title: str
    time_display: str
    icon: str

class DashboardSummary(BaseModel):
    patient_name: str
    greeting: str
    date_display: str
    next_item: Optional[NextItemSummary] = None
    active_reminders_count: int
    emergency_contact_phone: str
