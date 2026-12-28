from pydantic import BaseModel, Field
from typing import Optional, List, Any
from datetime import datetime

class UserRegister(BaseModel):
    name: str
    email: str
    password: str
    confirm_password: Optional[str] = None
    role: str # 'patient' or 'caregiver'
    preferred_name: Optional[str] = None
    date_of_birth: Optional[str] = None
    gender: Optional[str] = None
    age: Optional[int] = None
    phone: Optional[str] = None
    home_address: Optional[str] = None
    address: Optional[str] = None
    relationship_type: Optional[str] = None
    link_patient_identifier: Optional[str] = None
    emergency_contact_name: Optional[str] = None
    emergency_contact_phone: Optional[str] = None
    emergency_contact_relationship: Optional[str] = None

class UserLogin(BaseModel):
    email: Optional[str] = None
    username: Optional[str] = None
    user: Optional[str] = None
    password: str

class UserResponse(BaseModel):
    id: int
    name: str
    email: str
    role: str
    created_at: Optional[str] = None
    patient_profile_id: Optional[int] = None
    caregiver_profile_id: Optional[int] = None

class AuthResponse(BaseModel):
    token: str
    access_token: str
    user: dict
    role: str
    patient_profile: Optional[dict] = None
    caregiver_profile: Optional[dict] = None
    link_info: Optional[dict] = None

class LinkPatientRequest(BaseModel):
    patient_identifier: str
    relationship_type: Optional[str] = "Primary Caregiver"
    notes: Optional[str] = None

class LinkResponseRequest(BaseModel):
    action: str # 'approve' or 'reject'
