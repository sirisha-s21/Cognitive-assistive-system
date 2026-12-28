import re
from datetime import datetime, timedelta, timezone, date
from typing import Optional, Dict, Any, List
import jwt
from functools import wraps
from flask import request, jsonify, g
from werkzeug.security import generate_password_hash, check_password_hash
from sqlalchemy.orm import Session

from app.config import Config
from app.database.models import User, PatientProfile, CaregiverProfile, PatientCaregiver, EmergencyContact
from app.database.db import get_db_session

EMAIL_REGEX = re.compile(r"^[\w\.\+\-]+@[a-zA-Z0-9\-]+(\.[a-zA-Z0-9\-]+)+$")

class AuthService:
    SECRET_KEY = Config.SECRET_KEY
    ALGORITHM = "HS256"
    TOKEN_EXPIRE_HOURS = 168  # 7 days

    @staticmethod
    def hash_password(password: str) -> str:
        """Hashes plaintext password using secure PBKDF2:SHA256."""
        return generate_password_hash(password, method="pbkdf2:sha256")

    @staticmethod
    def verify_password(password: str, password_hash: str) -> bool:
        """Verifies plaintext password against stored hash."""
        return check_password_hash(password_hash, password)

    @classmethod
    def generate_token(cls, user: User) -> str:
        """Generates a signed JWT Bearer token containing user ID, email, and role."""
        payload = {
            "sub": str(user.id),
            "user_id": user.id,
            "email": user.email,
            "role": user.role,
            "name": user.name,
            "exp": datetime.now(timezone.utc) + timedelta(hours=cls.TOKEN_EXPIRE_HOURS)
        }
        return jwt.encode(payload, cls.SECRET_KEY, algorithm=cls.ALGORITHM)

    @classmethod
    def decode_token(cls, token: str) -> Optional[Dict[str, Any]]:
        """Decodes and validates a JWT token."""
        try:
            return jwt.decode(token, cls.SECRET_KEY, algorithms=[cls.ALGORITHM])
        except (jwt.ExpiredSignatureError, jwt.InvalidTokenError):
            return None

    @classmethod
    def register_user(cls, db: Session, data: dict) -> Dict[str, Any]:
        """Registers a new User and creates their corresponding Patient or Caregiver profile."""
        # 1. Validate full name
        name = (data.get("name") or "").strip()
        if not name:
            raise ValueError("Full name is required")

        # 2. Validate email
        email = (data.get("email") or "").strip().lower()
        if not email:
            raise ValueError("Email address is required")
        if not EMAIL_REGEX.match(email):
            raise ValueError("Please provide a valid email address (e.g., user@example.com)")

        existing = db.query(User).filter(User.email == email).first()
        if existing:
            raise ValueError("An account with this email address already exists")

        # 3. Validate role strictly
        role = (data.get("role") or "patient").strip().lower()
        if role not in ["patient", "caregiver"]:
            raise ValueError("Invalid role. Registration only allows 'patient' or 'caregiver'.")

        # 4. Validate password and confirmation
        password = data.get("password", "")
        if not password or len(password) < 6:
            raise ValueError("Password must be at least 6 characters long")

        confirm_password = data.get("confirm_password")
        if confirm_password is not None and password != confirm_password:
            raise ValueError("Password and confirm password do not match")

        # 5. Create core User
        password_hash = cls.hash_password(password)
        user = User(
            name=name,
            email=email,
            password_hash=password_hash,
            role=role
        )
        db.add(user)
        db.commit()
        db.refresh(user)

        link_info = None

        # 6. Create Profile based on role
        if role == "patient":
            preferred_name = (data.get("preferred_name") or "").strip() or name.split()[0]
            dob = (data.get("date_of_birth") or data.get("dob") or "").strip() or None
            
            age = data.get("age")
            if age is not None:
                try:
                    age = int(age)
                except (ValueError, TypeError):
                    age = None

            if dob and age is None:
                try:
                    dob_dt = datetime.strptime(dob, "%Y-%m-%d").date()
                    today = date.today()
                    age = today.year - dob_dt.year - ((today.month, today.day) < (dob_dt.month, dob_dt.day))
                except Exception:
                    pass

            gender = (data.get("gender") or "").strip() or None
            phone = (data.get("phone") or "").strip() or None
            home_address = (data.get("home_address") or data.get("address") or "").strip() or "742 Evergreen Terrace, Springfield"

            patient_profile = PatientProfile(
                user_id=user.id,
                preferred_name=preferred_name,
                age=age if age is not None else 72,
                home_address=home_address,
                date_of_birth=dob,
                gender=gender,
                phone=phone,
                emergency_active=False
            )
            db.add(patient_profile)
            db.commit()
            db.refresh(patient_profile)

            # Optional emergency contact registration
            em_name = (data.get("emergency_contact_name") or "").strip()
            em_phone = (data.get("emergency_contact_phone") or "").strip()
            if em_name and em_phone:
                em_rel = (data.get("emergency_contact_relationship") or "Emergency Contact").strip()
                em_contact = EmergencyContact(
                    patient_id=patient_profile.id,
                    name=em_name,
                    relationship_name=em_rel,
                    phone_number=em_phone,
                    is_primary=True
                )
                db.add(em_contact)
                db.commit()

        else: # caregiver
            phone = (data.get("phone") or "").strip() or "+1 (555) 000-0000"
            address = (data.get("address") or data.get("home_address") or "").strip() or None

            caregiver_profile = CaregiverProfile(
                user_id=user.id,
                phone=phone,
                address=address
            )
            db.add(caregiver_profile)
            db.commit()
            db.refresh(caregiver_profile)

            # Handle optional link to patient
            patient_ident = (data.get("link_patient_identifier") or data.get("patient_identifier") or data.get("patient_email") or "").strip()
            rel_type = (data.get("relationship_type") or "Primary Caregiver").strip() or "Primary Caregiver"

            if patient_ident:
                target_patient = None
                if "@" in patient_ident:
                    u = db.query(User).filter(User.email == patient_ident.lower(), User.role == "patient").first()
                    if u and u.patient_profile:
                        target_patient = u.patient_profile
                elif patient_ident.isdigit():
                    target_patient = db.query(PatientProfile).filter(PatientProfile.id == int(patient_ident)).first()

                if target_patient:
                    link = PatientCaregiver(
                        patient_id=target_patient.id,
                        caregiver_id=caregiver_profile.id,
                        relationship_type=rel_type,
                        status="pending",
                        notes="Link requested during caregiver registration"
                    )
                    db.add(link)
                    db.commit()
                    db.refresh(link)
                    link_info = {
                        "status": "pending",
                        "message": f"Link request submitted for patient. Awaiting patient approval.",
                        "patient_name": target_patient.preferred_name,
                        "link_id": link.id
                    }
                else:
                    link_info = {
                        "status": "not_found",
                        "message": "Caregiver account created, but patient was not found. You can link your patient later from your dashboard."
                    }
            else:
                link_info = {
                    "status": "none",
                    "message": "Caregiver account created without linking a patient. You can link a patient anytime."
                }

        db.refresh(user)
        token = cls.generate_token(user)

        return {
            "token": token,
            "access_token": token,
            "user": user.to_dict(),
            "role": user.role,
            "patient_profile": user.patient_profile.to_dict() if user.patient_profile else None,
            "caregiver_profile": user.caregiver_profile.to_dict() if user.caregiver_profile else None,
            "link_info": link_info
        }

    @classmethod
    def login_user(cls, db: Session, identifier: str, password: str) -> Dict[str, Any]:
        """Authenticates user by exact email (ambiguous prefix matching disabled by default)."""
        clean_id = (identifier or "").strip().lower()
        if not clean_id:
            raise ValueError("Email address is required")

        user = db.query(User).filter(User.email == clean_id).first()
        if not user and Config.ALLOW_LEGACY_PREFIX_LOGIN:
            matches = db.query(User).filter(
                (User.email.ilike(f"{clean_id}@%")) |
                (User.name.ilike(f"{clean_id}%"))
            ).all()
            if len(matches) == 1:
                user = matches[0]

        if not user or not cls.verify_password(password, user.password_hash):
            raise ValueError("Invalid email or password")

        token = cls.generate_token(user)
        return {
            "token": token,
            "access_token": token,
            "user": user.to_dict(),
            "role": user.role,
            "patient_profile": user.patient_profile.to_dict() if user.patient_profile else None,
            "caregiver_profile": user.caregiver_profile.to_dict() if user.caregiver_profile else None
        }

    @classmethod
    def get_user_from_token(cls, token: str, db: Session) -> Optional[User]:
        """Retrieves active User object from validated JWT token."""
        payload = cls.decode_token(token)
        if not payload:
            return None
        user_id = payload.get("user_id") or payload.get("sub")
        if not user_id:
            return None
        try:
            return db.query(User).filter(User.id == int(user_id)).first()
        except (ValueError, TypeError):
            return None

    @classmethod
    def check_patient_access(cls, user: User, patient_id: int, db: Session) -> bool:
        """
        Verifies if the user is authorized to access the given patient_id:
        - If user is PATIENT: allowed only if their own patient_profile.id == patient_id
        - If user is CAREGIVER: allowed only if an APPROVED PatientCaregiver link exists between them
        """
        if not user:
            return False

        if user.role == "patient":
            return bool(user.patient_profile and user.patient_profile.id == patient_id)

        if user.role == "caregiver":
            if not user.caregiver_profile:
                return False
            link = db.query(PatientCaregiver).filter(
                PatientCaregiver.caregiver_id == user.caregiver_profile.id,
                PatientCaregiver.patient_id == patient_id,
                PatientCaregiver.status == "approved"
            ).first()
            return link is not None

        return False

def get_token_from_header() -> Optional[str]:
    """Extracts Bearer token from HTTP Authorization header."""
    auth_header = request.headers.get("Authorization", "")
    if auth_header.startswith("Bearer "):
        return auth_header[7:].strip()
    return None

def require_auth(f):
    """Decorator that requires a valid JWT Bearer token."""
    @wraps(f)
    def decorated(*args, **kwargs):
        token = get_token_from_header()
        if not token:
            return jsonify({"detail": "Authentication required. Missing Bearer token."}), 401
        
        db = get_db_session()
        try:
            user = AuthService.get_user_from_token(token, db)
            if not user:
                return jsonify({"detail": "Invalid or expired authentication token."}), 401
            g.current_user = user
            g.db = db
            return f(*args, **kwargs)
        finally:
            db.close()
    return decorated

def require_role(allowed_roles: List[str]):
    """Decorator that enforces role-based access control (RBAC)."""
    def decorator(f):
        @wraps(f)
        def decorated(*args, **kwargs):
            token = get_token_from_header()
            if not token:
                return jsonify({"detail": "Authentication required. Missing Bearer token."}), 401
            
            db = get_db_session()
            try:
                user = AuthService.get_user_from_token(token, db)
                if not user:
                    return jsonify({"detail": "Invalid or expired authentication token."}), 401
                
                if user.role not in allowed_roles:
                    return jsonify({
                        "detail": f"Access forbidden for role '{user.role}'. Allowed: {allowed_roles}"
                    }), 403

                g.current_user = user
                g.db = db
                return f(*args, **kwargs)
            finally:
                db.close()
        return decorated
    return decorator

def require_patient_access(patient_id_param: str = "patient_id"):
    """Decorator that verifies the user has permission to access the target patient_id."""
    def decorator(f):
        @wraps(f)
        def decorated(*args, **kwargs):
            target_patient_id = kwargs.get(patient_id_param)
            if target_patient_id is None:
                target_patient_id = request.args.get("patient_id", type=int) or (request.get_json(silent=True) or {}).get("patient_id")
            
            if target_patient_id is None:
                return jsonify({"detail": "Missing required patient_id parameter."}), 400

            token = get_token_from_header()
            if not token:
                return jsonify({"detail": "Authentication required."}), 401
            
            db = get_db_session()
            try:
                user = AuthService.get_user_from_token(token, db)
                if not user:
                    return jsonify({"detail": "Invalid or expired token."}), 401
                
                has_access = AuthService.check_patient_access(user, int(target_patient_id), db)
                if not has_access:
                    return jsonify({
                        "detail": f"Access forbidden: You do not have authorization for Patient ID {target_patient_id}."
                    }), 403

                g.current_user = user
                g.db = db
                return f(*args, **kwargs)
            finally:
                db.close()
        return decorated
    return decorator

