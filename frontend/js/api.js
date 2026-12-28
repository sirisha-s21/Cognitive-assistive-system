/**
 * API Service for Cognitive Assistive System
 * Handles JWT Authentication and Role-Based Patient vs Caregiver APIs
 */

const API_BASE_URL = 'http://127.0.0.1:8000/api';

// --- Auth Token & Session State Management ---

function getAuthToken() {
    return localStorage.getItem('auth_token');
}

function setAuthSession(data) {
    if (data.access_token || data.token) {
        localStorage.setItem('auth_token', data.access_token || data.token);
    }
    if (data.user) {
        localStorage.setItem('auth_user', JSON.stringify(data.user));
    }
    if (data.role) {
        localStorage.setItem('auth_role', data.role);
    }
    if (data.patient_profile) {
        localStorage.setItem('auth_patient_profile', JSON.stringify(data.patient_profile));
    }
    if (data.caregiver_profile) {
        localStorage.setItem('auth_caregiver_profile', JSON.stringify(data.caregiver_profile));
    }
}

function getAuthUser() {
    const raw = localStorage.getItem('auth_user');
    try {
        return raw ? JSON.parse(raw) : null;
    } catch (e) {
        return null;
    }
}

function getAuthRole() {
    return localStorage.getItem('auth_role') || 'patient';
}

function clearAuthSession() {
    localStorage.removeItem('auth_token');
    localStorage.removeItem('auth_user');
    localStorage.removeItem('auth_role');
    localStorage.removeItem('auth_patient_profile');
    localStorage.removeItem('auth_caregiver_profile');
    localStorage.removeItem('selected_patient_id');
}

function getSelectedPatientId() {
    return localStorage.getItem('selected_patient_id');
}

function setSelectedPatientId(patientId) {
    localStorage.setItem('selected_patient_id', patientId);
}

// Authenticated fetch helper
async function authFetch(endpoint, options = {}) {
    const token = getAuthToken();
    const headers = options.headers ? { ...options.headers } : {};
    
    if (token) {
        headers['Authorization'] = `Bearer ${token}`;
    }
    if (!headers['Content-Type'] && !(options.body instanceof FormData)) {
        headers['Content-Type'] = 'application/json';
    }

    const response = await fetch(`${API_BASE_URL}${endpoint}`, {
        ...options,
        headers
    });

    if (response.status === 401) {
        console.warn('Session expired or unauthorized. Token cleared.');
    }

    return response;
}

// ==========================================
// 1. AUTHENTICATION APIS
// ==========================================

async function loginUser(email, password) {
    const response = await fetch(`${API_BASE_URL}/auth/login`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ email, password })
    });
    const data = await response.json();
    if (!response.ok) {
        throw new Error(data.detail || data.error || 'Login failed');
    }
    setAuthSession(data);
    return data;
}

async function registerUser(userData) {
    const response = await fetch(`${API_BASE_URL}/auth/register`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(userData)
    });
    const data = await response.json();
    if (!response.ok) {
        throw new Error(data.detail || data.error || 'Registration failed');
    }
    setAuthSession(data);
    return data;
}

async function registerPatient(patientData) {
    return await registerUser({ ...patientData, role: 'patient' });
}

async function registerCaregiver(caregiverData) {
    return await registerUser({ ...caregiverData, role: 'caregiver' });
}

// Caregiver-Patient Linking APIs
async function fetchPatientCaregivers() {
    try {
        const response = await authFetch('/patient/caregivers');
        if (!response.ok) throw new Error('Failed to fetch caregivers');
        return await response.json();
    } catch (e) {
        console.warn('Error fetching patient caregivers:', e);
        return [];
    }
}

async function respondPatientCaregiverRequest(linkId, action) {
    const response = await authFetch(`/patient/caregivers/${linkId}/respond`, {
        method: 'POST',
        body: JSON.stringify({ action })
    });
    const data = await response.json();
    if (!response.ok) throw new Error(data.detail || 'Failed to update caregiver link');
    return data;
}

async function revokePatientCaregiver(linkId) {
    const response = await authFetch(`/patient/caregivers/${linkId}/revoke`, {
        method: 'POST'
    });
    const data = await response.json();
    if (!response.ok) throw new Error(data.detail || 'Failed to revoke caregiver access');
    return data;
}

async function fetchCaregiverLinks() {
    try {
        const response = await authFetch('/caregiver/links');
        if (!response.ok) throw new Error('Failed to fetch caregiver links');
        return await response.json();
    } catch (e) {
        console.warn('Error fetching caregiver links:', e);
        return [];
    }
}

async function requestCaregiverLinkPatient(patientIdentifier, relationshipType = 'Primary Caregiver', notes = '') {
    const response = await authFetch('/caregiver/link-patient', {
        method: 'POST',
        body: JSON.stringify({
            patient_identifier: patientIdentifier,
            relationship_type: relationshipType,
            notes: notes
        })
    });
    const data = await response.json();
    if (!response.ok) throw new Error(data.detail || 'Failed to link patient');
    return data;
}

async function cancelCaregiverLink(linkId) {
    const response = await authFetch(`/caregiver/links/${linkId}`, {
        method: 'DELETE'
    });
    const data = await response.json();
    if (!response.ok) throw new Error(data.detail || 'Failed to cancel link request');
    return data;
}

async function fetchCurrentUser() {
    try {
        const response = await authFetch('/auth/me');
        if (!response.ok) return null;
        return await response.json();
    } catch (e) {
        return null;
    }
}

async function fetchHealth() {
    try {
        const response = await fetch(`${API_BASE_URL}/health`);
        if (!response.ok) throw new Error('Health check failed');
        return await response.json();
    } catch (error) {
        return { status: 'offline' };
    }
}

// ==========================================
// 2. PATIENT-FACING APIS (/api/patient/...)
// ==========================================

async function fetchPatientDashboard() {
    try {
        const response = await authFetch('/patient/dashboard');
        if (!response.ok) throw new Error('Failed to load patient dashboard');
        return await response.json();
    } catch (error) {
        console.warn('Error loading patient dashboard:', error.message);
        return {
            patient_name: "Friend",
            greeting: "Good Day!",
            date_display: new Date().toLocaleDateString('en-US', { weekday: 'long', month: 'long', day: 'numeric' }),
            next_item: { type: "routine", title: "Morning Rest & Hydration", time_display: "09:00", icon: "💧" },
            active_reminders_count: 0,
            emergency_contact_phone: "911"
        };
    }
}

async function fetchPatientProfile() {
    try {
        const response = await authFetch('/patient/profile');
        if (!response.ok) throw new Error('Failed to load profile');
        return await response.json();
    } catch (error) {
        console.warn('Error loading patient profile:', error.message);
        return null;
    }
}

async function fetchPatientReminders() {
    try {
        const response = await authFetch('/patient/reminders');
        if (!response.ok) throw new Error('Failed to load reminders');
        return await response.json();
    } catch (error) {
        console.warn('Error loading patient reminders:', error.message);
        return [];
    }
}

async function fetchPatientDueReminders() {
    try {
        const response = await authFetch('/patient/reminders/due');
        if (!response.ok) throw new Error('Failed to load due reminders');
        return await response.json();
    } catch (error) {
        return [];
    }
}

async function acknowledgePatientReminder(reminderId) {
    const response = await authFetch(`/patient/reminders/${reminderId}/acknowledge`, { method: 'POST' });
    if (!response.ok) throw new Error('Failed to acknowledge reminder');
    return await response.json();
}

async function completePatientReminder(reminderId) {
    const response = await authFetch(`/patient/reminders/${reminderId}/complete`, { method: 'POST' });
    if (!response.ok) throw new Error('Failed to complete reminder');
    return await response.json();
}

async function snoozePatientReminder(reminderId, minutes = 10) {
    const response = await authFetch(`/patient/reminders/${reminderId}/snooze`, {
        method: 'POST',
        body: JSON.stringify({ minutes })
    });
    if (!response.ok) throw new Error('Failed to snooze reminder');
    return await response.json();
}

async function ignorePatientReminder(reminderId) {
    const response = await authFetch(`/patient/reminders/${reminderId}/ignore`, { method: 'POST' });
    if (!response.ok) throw new Error('Failed to ignore reminder');
    return await response.json();
}

async function fetchPatientActivities() {
    try {
        const response = await authFetch('/patient/activities');
        if (!response.ok) throw new Error('Failed to load activities');
        return await response.json();
    } catch (error) {
        console.warn('Error loading patient activities:', error.message);
        return [];
    }
}

async function completePatientActivity(activityId, durationSeconds = 0) {
    const response = await authFetch(`/patient/activities/${activityId}/complete`, {
        method: 'POST',
        body: JSON.stringify({ duration_seconds: durationSeconds })
    });
    if (!response.ok) throw new Error('Failed to complete activity');
    return await response.json();
}

async function fetchPatientMemories() {
    try {
        const response = await authFetch('/patient/memories');
        if (!response.ok) throw new Error('Failed to load loved ones');
        return await response.json();
    } catch (error) {
        console.warn('Error loading patient memories:', error.message);
        return [];
    }
}

async function postPatientVoiceQuery(queryText) {
    try {
        const response = await authFetch('/patient/voice/query', {
            method: 'POST',
            body: JSON.stringify({ query: queryText, transcript: queryText })
        });
        if (!response.ok) throw new Error('Voice query failed');
        return await response.json();
    } catch (error) {
        console.error('Error posting voice query:', error.message);
        return {
            intent: "UNKNOWN",
            spoken_response: "I am having trouble answering right now, please try again in a moment.",
            transcript: queryText
        };
    }
}

async function fetchPatientEmergencyContacts() {
    try {
        const response = await authFetch('/patient/emergency/contacts');
        if (!response.ok) throw new Error('Failed to load contacts');
        return await response.json();
    } catch (error) {
        return [];
    }
}

async function triggerPatientEmergency(data = {}) {
    const response = await authFetch('/patient/emergency/trigger', {
        method: 'POST',
        body: JSON.stringify(data)
    });
    if (!response.ok) throw new Error('Failed to trigger emergency');
    return await response.json();
}

// ==========================================
// 3. CAREGIVER-FACING APIS (/api/caregiver/...)
// ==========================================

async function fetchCaregiverPatients() {
    try {
        const response = await authFetch('/caregiver/patients');
        if (!response.ok) throw new Error('Failed to load assigned patients');
        return await response.json();
    } catch (error) {
        console.warn('Error fetching caregiver patients:', error.message);
        return [];
    }
}

async function fetchCaregiverPatientOverview(patientId) {
    const response = await authFetch(`/caregiver/patients/${patientId}/overview`);
    if (!response.ok) throw new Error('Failed to load patient overview');
    return await response.json();
}

async function fetchCaregiverReminders(patientId) {
    try {
        const response = await authFetch(`/caregiver/patients/${patientId}/reminders`);
        if (!response.ok) throw new Error('Failed to load patient reminders');
        return await response.json();
    } catch (error) {
        console.warn('Error loading caregiver reminders:', error.message);
        return [];
    }
}

async function createCaregiverReminder(patientId, reminderData) {
    const response = await authFetch(`/caregiver/patients/${patientId}/reminders`, {
        method: 'POST',
        body: JSON.stringify(reminderData)
    });
    if (!response.ok) {
        const err = await response.json();
        throw new Error(err.detail || err.error || 'Failed to create reminder');
    }
    return await response.json();
}

async function updateCaregiverReminder(patientId, reminderId, reminderData) {
    const response = await authFetch(`/caregiver/patients/${patientId}/reminders/${reminderId}`, {
        method: 'PUT',
        body: JSON.stringify(reminderData)
    });
    if (!response.ok) throw new Error('Failed to update reminder');
    return await response.json();
}

async function deleteCaregiverReminder(patientId, reminderId) {
    const response = await authFetch(`/caregiver/patients/${patientId}/reminders/${reminderId}`, {
        method: 'DELETE'
    });
    if (!response.ok) throw new Error('Failed to delete reminder');
    return await response.json();
}

async function toggleCaregiverReminder(patientId, reminderId) {
    const response = await authFetch(`/caregiver/patients/${patientId}/reminders/${reminderId}/toggle`, {
        method: 'POST'
    });
    if (!response.ok) throw new Error('Failed to toggle reminder');
    return await response.json();
}

async function fetchCaregiverActivities(patientId) {
    try {
        const response = await authFetch(`/caregiver/patients/${patientId}/activities`);
        if (!response.ok) throw new Error('Failed to load patient activities');
        return await response.json();
    } catch (error) {
        return [];
    }
}

async function createCaregiverActivity(patientId, activityData) {
    const response = await authFetch(`/caregiver/patients/${patientId}/activities`, {
        method: 'POST',
        body: JSON.stringify(activityData)
    });
    if (!response.ok) {
        const err = await response.json();
        throw new Error(err.detail || err.error || 'Failed to create routine');
    }
    return await response.json();
}

async function updateCaregiverActivity(patientId, activityId, activityData) {
    const response = await authFetch(`/caregiver/patients/${patientId}/activities/${activityId}`, {
        method: 'PUT',
        body: JSON.stringify(activityData)
    });
    if (!response.ok) {
        const err = await response.json();
        throw new Error(err.detail || err.error || 'Failed to update routine');
    }
    return await response.json();
}

async function deleteCaregiverActivity(patientId, activityId) {
    const response = await authFetch(`/caregiver/patients/${patientId}/activities/${activityId}`, {
        method: 'DELETE'
    });
    if (!response.ok) throw new Error('Failed to delete routine');
    return await response.json();
}

async function fetchCaregiverMemories(patientId) {
    try {
        const response = await authFetch(`/caregiver/patients/${patientId}/memories`);
        if (!response.ok) throw new Error('Failed to load patient loved ones');
        return await response.json();
    } catch (error) {
        return [];
    }
}

async function createCaregiverMemory(patientId, memoryData) {
    const response = await authFetch(`/caregiver/patients/${patientId}/memories`, {
        method: 'POST',
        body: JSON.stringify(memoryData)
    });
    if (!response.ok) throw new Error('Failed to save loved one');
    return await response.json();
}

async function updateCaregiverMemory(patientId, memoryId, memoryData) {
    const response = await authFetch(`/caregiver/patients/${patientId}/memories/${memoryId}`, {
        method: 'PUT',
        body: JSON.stringify(memoryData)
    });
    if (!response.ok) throw new Error('Failed to update loved one');
    return await response.json();
}

async function deleteCaregiverMemory(patientId, memoryId) {
    const response = await authFetch(`/caregiver/patients/${patientId}/memories/${memoryId}`, {
        method: 'DELETE'
    });
    if (!response.ok) throw new Error('Failed to delete loved one');
    return await response.json();
}

async function fetchCaregiverEmergencyContacts(patientId) {
    try {
        const response = await authFetch(`/caregiver/patients/${patientId}/emergency/contacts`);
        if (!response.ok) throw new Error('Failed to load contacts');
        return await response.json();
    } catch (error) {
        return [];
    }
}

async function createCaregiverEmergencyContact(patientId, contactData) {
    const response = await authFetch(`/caregiver/patients/${patientId}/emergency/contacts`, {
        method: 'POST',
        body: JSON.stringify(contactData)
    });
    if (!response.ok) throw new Error('Failed to create emergency contact');
    return await response.json();
}

async function updateCaregiverEmergencyContact(patientId, contactId, contactData) {
    const response = await authFetch(`/caregiver/patients/${patientId}/emergency/contacts/${contactId}`, {
        method: 'PUT',
        body: JSON.stringify(contactData)
    });
    if (!response.ok) throw new Error('Failed to update emergency contact');
    return await response.json();
}

async function deleteCaregiverEmergencyContact(patientId, contactId) {
    const response = await authFetch(`/caregiver/patients/${patientId}/emergency/contacts/${contactId}`, {
        method: 'DELETE'
    });
    if (!response.ok) throw new Error('Failed to delete emergency contact');
    return await response.json();
}

async function fetchCaregiverEmergencyHistory(patientId) {
    try {
        const response = await authFetch(`/caregiver/patients/${patientId}/emergency/history`);
        if (!response.ok) throw new Error('Failed to load emergency history');
        return await response.json();
    } catch (error) {
        return [];
    }
}

async function resolveCaregiverEmergencyAlert(patientId, alertId, notes = "") {
    const response = await authFetch(`/caregiver/patients/${patientId}/emergency/resolve/${alertId}`, {
        method: 'POST',
        body: JSON.stringify({ notes })
    });
    if (!response.ok) throw new Error('Failed to resolve alert');
    return await response.json();
}

async function fetchCaregiverActiveEmergencies() {
    try {
        const response = await authFetch('/caregiver/emergency/active');
        if (!response.ok) return { active_emergencies: [], count: 0 };
        return await response.json();
    } catch (error) {
        return { active_emergencies: [], count: 0 };
    }
}

async function fetchCaregiverAnalyticsOverview(patientId) {
    try {
        const response = await authFetch(`/caregiver/patients/${patientId}/analytics/overview`);
        if (!response.ok) throw new Error('Failed to load analytics');
        return await response.json();
    } catch (error) {
        return {
            stability_score: null,
            stability_label: "Unavailable",
            stability_color: "var(--text-muted)",
            adherence_rate: null,
            total_reminders_tracked: 0,
            total_routines_completed: 0,
            avg_routine_duration_seconds: null,
            avg_routine_duration_formatted: "No data",
            emergency_incidents_count: 0,
            weekly_trends: [],
            category_breakdown: [],
            data_status: "unavailable"
        };
    }
}

async function fetchCaregiverActivityMetrics(patientId) {
    try {
        const response = await authFetch(`/caregiver/patients/${patientId}/analytics/activities`);
        if (!response.ok) throw new Error('Failed to load activity metrics');
        return await response.json();
    } catch (error) {
        return [];
    }
}

async function fetchCaregiverAIInsights(patientId) {
    try {
        const response = await authFetch(`/caregiver/patients/${patientId}/analytics/insights`);
        if (!response.ok) throw new Error('Failed to load insights');
        return await response.json();
    } catch (error) {
        return [];
    }
}

async function fetchCaregiverBehavioralMonitoring(patientId, baselineDays = 30, recentDays = 7) {
    try {
        const response = await authFetch(`/caregiver/patients/${patientId}/behavioral/monitoring?baseline_window_days=${baselineDays}&recent_window_days=${recentDays}`);
        if (!response.ok) throw new Error('Failed to load behavioral monitoring');
        return await response.json();
    } catch (error) {
        return null;
    }
}

// Backward compatibility fallbacks
const fetchDashboardSummary = fetchPatientDashboard;
const fetchReminders = fetchPatientReminders;
const fetchActivities = fetchPatientActivities;
const fetchMemories = fetchPatientMemories;
const fetchEmergencyContacts = fetchPatientEmergencyContacts;
