/**
 * Cognitive Assistive System - Frontend Controller
 * Powers Role-Based Patient vs Caregiver Dashboard Experiences
 */

// Global State
let voiceEnabled = true;
let currentRole = 'patient';
let activePatientId = null;
let currentActivityGuide = null;
let currentStepIndex = 0;
let caregiverPatientsList = [];

// Speech Recognition & Alarm State
let speechRecognition = null;
let isListening = false;
let lastVoiceSpokenText = '';
let dueAlarmMonitorInterval = null;
let activeDueReminder = null;
let firedReminderCycles = new Set(); // Key: `${reminder_id}_${date_str}_${normalized_time}`

// Caregiver Real-Time SOS Monitoring State
let caregiverEmergencyPollInterval = null;
let caregiverSosAlarmInterval = null;
let isCaregiverSosSilenced = false;
let activeCaregiverEmergencies = [];

// Cross-Tab SOS BroadcastChannel
let sosBroadcastChannel = null;
try {
    if ('BroadcastChannel' in window) {
        sosBroadcastChannel = new BroadcastChannel('dementia_care_sos_channel');
        sosBroadcastChannel.onmessage = (event) => {
            if (event.data && (event.data.type === 'SOS_TRIGGERED' || event.data.type === 'SOS_RESOLVED')) {
                if (currentRole === 'caregiver') {
                    checkCaregiverActiveEmergencies();
                }
            }
        };
    }
} catch (e) {
    console.warn('BroadcastChannel initialization error:', e);
}

// Global Browser Audio & Speech Synthesis Unlock
let isAudioContextUnlocked = false;
function unlockBrowserAudio() {
    if (isAudioContextUnlocked) return;
    try {
        const AudioCtx = window.AudioContext || window.webkitAudioContext;
        if (AudioCtx) {
            const ctx = new AudioCtx();
            if (ctx.state === 'suspended') {
                ctx.resume();
            }
        }
        if ('speechSynthesis' in window) {
            const silent = new SpeechSynthesisUtterance(' ');
            silent.volume = 0.01;
            window.speechSynthesis.speak(silent);
        }
        isAudioContextUnlocked = true;
    } catch (e) {
        console.warn('Audio unlock error:', e);
    }
}
document.addEventListener('click', unlockBrowserAudio, { passive: true });
document.addEventListener('keydown', unlockBrowserAudio, { passive: true });
document.addEventListener('touchstart', unlockBrowserAudio, { passive: true });

// Cache for Caregiver Entities
let cachedCaregiverReminders = [];
let cachedCaregiverActivities = [];
let cachedCaregiverMemories = [];
let cachedCaregiverContacts = [];

document.addEventListener('DOMContentLoaded', async () => {
    window.addEventListener('hashchange', handleHashChange);
    initSpeechRecognition();
    await initAppSession();
});

async function initAppSession() {
    const token = getAuthToken();
    if (token) {
        try {
            const me = await fetchCurrentUser();
            if (me && me.user && me.user.id) {
                await refreshUserRoleView();
                return;
            }
        } catch (err) {
            console.warn('Session verification failed:', err);
        }
    }
    
    // Unauthenticated state: explicitly clear and show login view
    clearAuthSession();
    showLoginView();
}

async function handleHashChange() {
    const token = getAuthToken();
    const hash = window.location.hash;
    if (!token) {
        showLoginView();
        return;
    }
    const role = getAuthRole();
    if (role === 'patient' && hash.includes('caregiver')) {
        updateRoute('patient');
    } else if (role === 'caregiver' && hash.includes('patient')) {
        updateRoute('caregiver');
    }
}

function updateRoute(role) {
    if (!role) {
        if (window.location.hash !== '#/login') {
            try { history.replaceState(null, '', '#/login'); } catch (e) {}
        }
    } else if (role === 'patient') {
        if (window.location.hash !== '#/patient/dashboard') {
            try { history.replaceState(null, '', '#/patient/dashboard'); } catch (e) {}
        }
    } else if (role === 'caregiver') {
        if (window.location.hash !== '#/caregiver/dashboard') {
            try { history.replaceState(null, '', '#/caregiver/dashboard'); } catch (e) {}
        }
    }
}

// ==========================================
// 1. AUTHENTICATION & ROLE SWITCHING
// ==========================================
// 1. AUTHENTICATION & ROLE SWITCHING
// ==========================================

function hideAllAuthViews() {
    const loginView = document.getElementById('login-view');
    const roleView = document.getElementById('register-role-view');
    const patRegView = document.getElementById('register-patient-view');
    const cgRegView = document.getElementById('register-caregiver-view');
    if (loginView) loginView.style.display = 'none';
    if (roleView) roleView.style.display = 'none';
    if (patRegView) patRegView.style.display = 'none';
    if (cgRegView) cgRegView.style.display = 'none';
}

function showLoginView() {
    stopDueReminderAlarmMonitor();
    stopCaregiverEmergencyMonitor();
    updateRoute(null);
    hideAllAuthViews();

    const loginView = document.getElementById('login-view');
    const patientView = document.getElementById('patient-view');
    const caregiverView = document.getElementById('caregiver-view');
    const navBar = document.getElementById('app-nav-bar');

    if (loginView) loginView.style.display = 'flex';
    if (patientView) {
        patientView.style.display = 'none';
        patientView.classList.remove('active');
    }
    if (caregiverView) {
        caregiverView.style.display = 'none';
        caregiverView.classList.remove('active');
    }
    if (navBar) navBar.style.display = 'none';
}

function showRoleSelectionView() {
    stopDueReminderAlarmMonitor();
    stopCaregiverEmergencyMonitor();
    updateRoute(null);
    hideAllAuthViews();
    const roleView = document.getElementById('register-role-view');
    if (roleView) roleView.style.display = 'flex';
}

function showPatientRegisterView() {
    stopDueReminderAlarmMonitor();
    stopCaregiverEmergencyMonitor();
    updateRoute(null);
    hideAllAuthViews();
    const patRegView = document.getElementById('register-patient-view');
    if (patRegView) patRegView.style.display = 'flex';
    const errBox = document.getElementById('pat-reg-error');
    if (errBox) errBox.style.display = 'none';
}

function showCaregiverRegisterView() {
    stopDueReminderAlarmMonitor();
    stopCaregiverEmergencyMonitor();
    updateRoute(null);
    hideAllAuthViews();
    const cgRegView = document.getElementById('register-caregiver-view');
    if (cgRegView) cgRegView.style.display = 'flex';
    const errBox = document.getElementById('cg-reg-error');
    if (errBox) errBox.style.display = 'none';
}

async function refreshUserRoleView() {
    const user = getAuthUser();
    currentRole = getAuthRole();
    const token = getAuthToken();

    if (!token || !user) {
        showLoginView();
        return;
    }

    hideAllAuthViews();
    const patientView = document.getElementById('patient-view');
    const caregiverView = document.getElementById('caregiver-view');
    const navBar = document.getElementById('app-nav-bar');
    const roleBadge = document.getElementById('current-user-display');

    if (navBar) navBar.style.display = 'flex';

    if (currentRole === 'patient') {
        stopCaregiverEmergencyMonitor();
        updateRoute('patient');
        const patProfile = user ? (user.patient_profile || {}) : {};
        const patName = patProfile.preferred_name || (user ? user.name : 'Patient');
        
        if (roleBadge) {
            roleBadge.className = 'role-badge role-badge-patient';
            roleBadge.innerHTML = `👤 ${patName} (Patient)`;
        }

        if (caregiverView) {
            caregiverView.style.display = 'none';
            caregiverView.classList.remove('active');
        }
        if (patientView) {
            patientView.style.display = 'flex';
            patientView.classList.add('active');
        }

        await loadPatientDashboardData();
        startDueReminderAlarmMonitor();
    } else {
        stopDueReminderAlarmMonitor();
        updateRoute('caregiver');
        const cgName = user ? user.name : 'Caregiver';
        if (roleBadge) {
            roleBadge.className = 'role-badge role-badge-caregiver';
            roleBadge.innerHTML = `👩‍⚕️ ${cgName} (Caregiver)`;
        }

        if (patientView) {
            patientView.style.display = 'none';
            patientView.classList.remove('active');
        }
        if (caregiverView) {
            caregiverView.style.display = 'flex';
            caregiverView.classList.add('active');
        }

        await initCaregiverWorkspace();
        startCaregiverEmergencyMonitor();
    }
}

async function handleLoginSubmit(e) {
    if (e) e.preventDefault();
    unlockBrowserAudio();
    const identifierInput = document.getElementById('login-identifier');
    const passwordInput = document.getElementById('login-password');
    const errBox = document.getElementById('login-error');

    const identifier = identifierInput ? identifierInput.value.trim() : '';
    const password = passwordInput ? passwordInput.value : '';

    if (!identifier || !password) {
        if (errBox) {
            errBox.textContent = 'Please enter your username/email and password.';
            errBox.style.display = 'block';
        }
        return;
    }

    try {
        if (errBox) errBox.style.display = 'none';
        await loginUser(identifier, password);
        await refreshUserRoleView();
        showNotification('Login successful', 'success');
    } catch (err) {
        if (errBox) {
            errBox.textContent = err.message || 'Invalid username or password';
            errBox.style.display = 'block';
        }
    }
}

async function handlePatientRegisterSubmit(e) {
    if (e) e.preventDefault();
    unlockBrowserAudio();
    const errBox = document.getElementById('pat-reg-error');
    if (errBox) errBox.style.display = 'none';

    const name = (document.getElementById('pat-reg-name') ? document.getElementById('pat-reg-name').value.trim() : '');
    const email = (document.getElementById('pat-reg-email') ? document.getElementById('pat-reg-email').value.trim() : '');
    const password = (document.getElementById('pat-reg-password') ? document.getElementById('pat-reg-password').value : '');
    const confirmPassword = (document.getElementById('pat-reg-confirm-password') ? document.getElementById('pat-reg-confirm-password').value : '');
    const dob = (document.getElementById('pat-reg-dob') ? document.getElementById('pat-reg-dob').value : '');
    const gender = (document.getElementById('pat-reg-gender') ? document.getElementById('pat-reg-gender').value : '');
    const phone = (document.getElementById('pat-reg-phone') ? document.getElementById('pat-reg-phone').value.trim() : '');
    const preferredName = (document.getElementById('pat-reg-preferred-name') ? document.getElementById('pat-reg-preferred-name').value.trim() : '');
    const address = (document.getElementById('pat-reg-address') ? document.getElementById('pat-reg-address').value.trim() : '');
    const emName = (document.getElementById('pat-reg-em-name') ? document.getElementById('pat-reg-em-name').value.trim() : '');
    const emPhone = (document.getElementById('pat-reg-em-phone') ? document.getElementById('pat-reg-em-phone').value.trim() : '');

    if (!name || !email || !password || !confirmPassword) {
        if (errBox) {
            errBox.textContent = 'Please fill out all required fields (Name, Email, Password, Confirm Password).';
            errBox.style.display = 'block';
        }
        return;
    }

    if (password.length < 6) {
        if (errBox) {
            errBox.textContent = 'Password must be at least 6 characters long.';
            errBox.style.display = 'block';
        }
        return;
    }

    if (password !== confirmPassword) {
        if (errBox) {
            errBox.textContent = 'Password and Confirm Password do not match.';
            errBox.style.display = 'block';
        }
        return;
    }

    const payload = {
        name,
        email,
        password,
        confirm_password: confirmPassword,
        role: 'patient',
        preferred_name: preferredName || undefined,
        date_of_birth: dob || undefined,
        gender: gender || undefined,
        phone: phone || undefined,
        home_address: address || undefined,
        emergency_contact_name: emName || undefined,
        emergency_contact_phone: emPhone || undefined
    };

    const submitBtn = document.getElementById('btn-patient-register-submit');
    if (submitBtn) {
        submitBtn.disabled = true;
        submitBtn.textContent = 'Creating Account...';
    }

    try {
        await registerPatient(payload);
        showNotification('Patient account created successfully!', 'success');
        await refreshUserRoleView();
    } catch (err) {
        if (errBox) {
            errBox.textContent = err.message || 'Registration failed. Please try again.';
            errBox.style.display = 'block';
        }
    } finally {
        if (submitBtn) {
            submitBtn.disabled = false;
            submitBtn.textContent = 'Create Patient Account';
        }
    }
}

async function handleCaregiverRegisterSubmit(e) {
    if (e) e.preventDefault();
    unlockBrowserAudio();
    const errBox = document.getElementById('cg-reg-error');
    if (errBox) errBox.style.display = 'none';

    const name = (document.getElementById('cg-reg-name') ? document.getElementById('cg-reg-name').value.trim() : '');
    const email = (document.getElementById('cg-reg-email') ? document.getElementById('cg-reg-email').value.trim() : '');
    const password = (document.getElementById('cg-reg-password') ? document.getElementById('cg-reg-password').value : '');
    const confirmPassword = (document.getElementById('cg-reg-confirm-password') ? document.getElementById('cg-reg-confirm-password').value : '');
    const phone = (document.getElementById('cg-reg-phone') ? document.getElementById('cg-reg-phone').value.trim() : '');
    const relation = (document.getElementById('cg-reg-relation') ? document.getElementById('cg-reg-relation').value : 'Primary Caregiver');
    const address = (document.getElementById('cg-reg-address') ? document.getElementById('cg-reg-address').value.trim() : '');
    const linkPatient = (document.getElementById('cg-reg-link-patient') ? document.getElementById('cg-reg-link-patient').value.trim() : '');

    if (!name || !email || !password || !confirmPassword) {
        if (errBox) {
            errBox.textContent = 'Please fill out all required fields (Name, Email, Password, Confirm Password).';
            errBox.style.display = 'block';
        }
        return;
    }

    if (password.length < 6) {
        if (errBox) {
            errBox.textContent = 'Password must be at least 6 characters long.';
            errBox.style.display = 'block';
        }
        return;
    }

    if (password !== confirmPassword) {
        if (errBox) {
            errBox.textContent = 'Password and Confirm Password do not match.';
            errBox.style.display = 'block';
        }
        return;
    }

    const payload = {
        name,
        email,
        password,
        confirm_password: confirmPassword,
        role: 'caregiver',
        phone: phone || undefined,
        relationship_type: relation || undefined,
        address: address || undefined,
        link_patient_identifier: linkPatient || undefined
    };

    const submitBtn = document.getElementById('btn-caregiver-register-submit');
    if (submitBtn) {
        submitBtn.disabled = true;
        submitBtn.textContent = 'Creating Account...';
    }

    try {
        const res = await registerCaregiver(payload);
        showNotification('Caregiver account created successfully!', 'success');
        await refreshUserRoleView();
        if (res.link_info && res.link_info.message) {
            setTimeout(() => {
                showNotification(res.link_info.message, res.link_info.status === 'not_found' ? 'warning' : 'info');
            }, 500);
        }
    } catch (err) {
        if (errBox) {
            errBox.textContent = err.message || 'Registration failed. Please try again.';
            errBox.style.display = 'block';
        }
    } finally {
        if (submitBtn) {
            submitBtn.disabled = false;
            submitBtn.textContent = 'Create Caregiver Account';
        }
    }
}

async function quickLoginDemo(email, password) {
    unlockBrowserAudio();
    const errBox = document.getElementById('login-error');
    try {
        if (errBox) errBox.style.display = 'none';
        await loginUser(email, password);
        await refreshUserRoleView();
        showNotification(`Logged in as ${email}`, 'success');
    } catch (err) {
        if (errBox) {
            errBox.textContent = err.message || 'Login failed';
            errBox.style.display = 'block';
        }
    }
}

function handleLogout() {
    stopDueReminderAlarmMonitor();
    stopCaregiverEmergencyMonitor();
    clearAuthSession();
    showLoginView();
    showNotification('You have been logged out.', 'info');
}

// ==========================================
// 2. PATIENT DASHBOARD LOGIC
// ==========================================

function switchPatientTab(tabId) {
    unlockBrowserAudio();
    document.querySelectorAll('#patient-view .nav-tab-btn').forEach(btn => {
        btn.classList.toggle('active', btn.getAttribute('data-tab') === tabId);
    });
    document.querySelectorAll('#patient-view .tab-content-panel').forEach(panel => {
        panel.classList.toggle('active', panel.id === tabId);
    });
}

async function loadPatientDashboardData() {
    try {
        // 1. Dashboard summary
        const summary = await fetchPatientDashboard();
        const greetingEl = document.getElementById('patient-greeting-text');
        const dateEl = document.getElementById('patient-date-text');
        if (greetingEl) greetingEl.textContent = summary.greeting || `Good Day, ${summary.patient_name}!`;
        if (dateEl) dateEl.textContent = summary.date_display || new Date().toLocaleDateString('en-US', { weekday: 'long', month: 'long', day: 'numeric' });

        // Next item
        if (summary.next_item) {
            const nIcon = document.getElementById('patient-next-icon');
            const nTitle = document.getElementById('patient-next-title');
            const nTime = document.getElementById('patient-next-time');
            if (nIcon) nIcon.textContent = summary.next_item.icon || '💊';
            if (nTitle) nTitle.textContent = summary.next_item.title || 'Scheduled Item';
            if (nTime) nTime.textContent = summary.next_item.time_display ? `Scheduled for ${summary.next_item.time_display}` : 'Today';
        }

        // 2. Reminders
        await renderPatientReminders();

        // 3. Daily Routines
        await renderPatientActivities();

        // 4. Loved Ones
        await renderPatientMemories();

        // 5. Check pending caregiver connection requests
        try {
            const cgs = await fetchPatientCaregivers();
            const pendingCgs = (cgs || []).filter(c => c.status === 'pending');
            const alertBanner = document.getElementById('patient-caregiver-alert-banner');
            const alertText = document.getElementById('patient-caregiver-alert-text');
            if (alertBanner) {
                if (pendingCgs.length > 0) {
                    alertBanner.style.display = 'flex';
                    if (alertText) {
                        alertText.textContent = `${pendingCgs[0].caregiver_name} (${pendingCgs[0].relationship_type}) has requested to connect with your care account.`;
                    }
                } else {
                    alertBanner.style.display = 'none';
                }
            }
        } catch (cgErr) {
            console.warn('Error checking patient caregivers:', cgErr);
        }

    } catch (e) {
        console.warn('Error loading patient data:', e.message);
    }
}

async function renderPatientReminders() {
    const container = document.getElementById('patient-reminders-list');
    if (!container) return;

    const reminders = await fetchPatientReminders();
    if (!reminders || reminders.length === 0) {
        container.innerHTML = `<p style="color: var(--text-muted); padding: 12px 0;">No active reminders scheduled for today. Rest and stay hydrated!</p>`;
        return;
    }

    container.innerHTML = reminders.map(r => {
        const isDone = r.status === 'completed';
        const isAck = r.status === 'acknowledged';
        const isSnoozed = r.status === 'snoozed';
        
        let statusBadge = `<span class="badge badge-ready">Upcoming</span>`;
        if (isDone) statusBadge = `<span class="badge" style="background:#dcfce7; color:#15803d;">✓ Completed</span>`;
        else if (isAck) statusBadge = `<span class="badge" style="background:#e0f2fe; color:#0369a1;">✓ Acknowledged</span>`;
        else if (isSnoozed) statusBadge = `<span class="badge" style="background:#fef3c7; color:#b45309;">⏰ Snoozed</span>`;

        return `
        <div class="reminder-card ${isDone ? 'completed' : ''}" style="margin-bottom: 12px;">
          <div class="reminder-info-col">
            <div class="reminder-header-row">
              <span class="reminder-time-badge">⏰ ${r.time_str}</span>
              ${statusBadge}
            </div>
            <h3 class="reminder-title-text">${r.title}</h3>
            ${r.description ? `<p class="reminder-desc-text">${r.description}</p>` : ''}
          </div>
          <div class="reminder-actions-col">
            <button class="btn btn-secondary" style="padding: 8px 12px; font-size: 0.85rem;" onclick="speakVoiceMessage('${escapeQuotes(r.voice_message || r.title)}')">
              🔊 Speak
            </button>
            ${!isDone ? `
              <button class="btn btn-secondary" style="padding: 8px 12px; font-size: 0.85rem;" onclick="handlePatientAcknowledgeReminder(${r.id})">
                👁️ Acknowledge
              </button>
              <button class="btn btn-secondary" style="padding: 8px 12px; font-size: 0.85rem;" onclick="handlePatientSnoozeReminder(${r.id})">
                ⏰ Snooze 10m
              </button>
              <button class="btn btn-primary" style="padding: 8px 14px; font-size: 0.85rem;" onclick="handlePatientCompleteReminder(${r.id})">
                ✓ Done
              </button>
            ` : ''}
          </div>
        </div>
        `;
    }).join('');
}

async function handlePatientAcknowledgeReminder(id) {
    unlockBrowserAudio();
    try {
        await acknowledgePatientReminder(id);
        await renderPatientReminders();
        showNotification('Reminder acknowledged. Thank you!', 'success');
    } catch (e) {
        showNotification(e.message, 'danger');
    }
}

async function handlePatientCompleteReminder(id) {
    unlockBrowserAudio();
    try {
        await completePatientReminder(id);
        await renderPatientReminders();
        showNotification('Marked completed! Great job.', 'success');
    } catch (e) {
        showNotification(e.message, 'danger');
    }
}

async function handlePatientSnoozeReminder(id) {
    unlockBrowserAudio();
    try {
        await snoozePatientReminder(id, 10);
        await renderPatientReminders();
        showNotification('Reminder snoozed for 10 minutes.', 'info');
    } catch (e) {
        showNotification(e.message, 'danger');
    }
}

async function renderPatientActivities() {
    const gallery = document.getElementById('patient-activity-gallery');
    if (!gallery) return;

    const activities = await fetchPatientActivities();
    if (!activities || activities.length === 0) {
        gallery.innerHTML = `<p style="color: var(--text-muted);">No guided daily routines assigned.</p>`;
        return;
    }

    gallery.innerHTML = activities.map(act => `
      <div class="activity-card" onclick="openActivityPlayerModal(${act.id})" style="cursor: pointer;">
        <div class="activity-icon-badge">${act.icon || '📋'}</div>
        <div style="flex: 1;">
          <h3 style="font-size: 1.1rem; font-weight: 700; color: var(--text-primary); margin-bottom: 4px;">${act.title}</h3>
          <p style="font-size: 0.9rem; color: var(--text-secondary); margin-bottom: 8px;">${act.description || 'Guided step-by-step instructions.'}</p>
          <span class="badge badge-ready" style="font-size: 0.8rem;">${(act.steps || []).length} Guided Steps</span>
        </div>
      </div>
    `).join('');
}

async function renderPatientMemories() {
    const gallery = document.getElementById('patient-family-gallery');
    if (!gallery) return;

    const people = await fetchPatientMemories();
    if (!people || people.length === 0) {
        gallery.innerHTML = `<p style="color: var(--text-muted);">No loved ones registered yet.</p>`;
        return;
    }

    gallery.innerHTML = people.map(p => `
      <div class="family-card" onclick="speakVoiceMessage('${escapeQuotes(p.name)}, your ${escapeQuotes(p.relationship_name)}. ${escapeQuotes(p.notes || '')}')" style="cursor: pointer;">
        <img src="${p.photo_url || 'https://images.unsplash.com/photo-1544005313-94ddf0286df2?auto=format&fit=crop&w=300&q=80'}" alt="${p.name}" class="family-photo">
        <div class="family-info">
          <h3 class="family-name">${p.name}</h3>
          <span class="family-relation-badge">${p.relationship_name}</span>
          ${p.notes ? `<p class="family-notes">${p.notes}</p>` : ''}
          ${p.phone_number ? `<p style="font-size: 0.8rem; color: var(--accent-primary); margin-top: 4px;">📞 ${p.phone_number}</p>` : ''}
        </div>
      </div>
    `).join('');
}

async function handlePatientEmergencyPress() {
    unlockBrowserAudio();
    if (!confirm("Are you sure you want to send an emergency alert to your caregiver?")) return;

    try {
        const result = await triggerPatientEmergency({ 
            notes: "Patient triggered SOS Emergency Help Button on dashboard.",
            location_address: "742 Evergreen Terrace, Springfield (Home)"
        });
        
        // Broadcast cross-tab instant emergency event
        if (sosBroadcastChannel) {
            sosBroadcastChannel.postMessage({
                type: 'SOS_TRIGGERED',
                timestamp: new Date().toISOString()
            });
        }

        speakVoiceMessage("Emergency alert dispatched. Your caregiver has been alerted immediately.");
        showNotification("🚨 Emergency Alert Dispatched to Caregiver!", "danger");
    } catch (e) {
        showNotification(e.message, "danger");
    }
}

// ==========================================
// SPEECH RECOGNITION & VOICE ASSISTANT
// ==========================================

function initSpeechRecognition() {
    const SpeechRecognition = window.SpeechRecognition || window.webkitSpeechRecognition;
    if (!SpeechRecognition) {
        console.info('Web Speech API recognition is not supported in this browser.');
        return;
    }

    try {
        speechRecognition = new SpeechRecognition();
        speechRecognition.continuous = false;
        speechRecognition.interimResults = false;
        speechRecognition.lang = 'en-US';

        speechRecognition.onstart = () => {
            isListening = true;
            updateVoiceMicUI(true);
        };

        speechRecognition.onresult = async (event) => {
            if (event.results && event.results.length > 0) {
                const transcript = event.results[0][0].transcript;
                const input = document.getElementById('patient-voice-input');
                if (input) input.value = transcript;
                await sendQuickPatientVoiceQuery(transcript);
            }
        };

        speechRecognition.onerror = (event) => {
            console.warn('Speech recognition error:', event.error);
            isListening = false;
            updateVoiceMicUI(false);
            if (event.error === 'not-allowed') {
                showNotification('Microphone access denied. Please allow microphone permissions.', 'danger');
            } else if (event.error !== 'no-speech') {
                showNotification(`Voice input error: ${event.error}`, 'danger');
            }
        };

        speechRecognition.onend = () => {
            isListening = false;
            updateVoiceMicUI(false);
        };
    } catch (err) {
        console.warn('Could not initialize SpeechRecognition:', err);
    }
}

function toggleSpeechRecognition() {
    unlockBrowserAudio();
    const SpeechRecognition = window.SpeechRecognition || window.webkitSpeechRecognition;
    if (!SpeechRecognition) {
        showNotification('Speech recognition is not supported in this browser. Please type your question.', 'info');
        const input = document.getElementById('patient-voice-input');
        if (input) input.focus();
        return;
    }

    if (!speechRecognition) {
        initSpeechRecognition();
    }

    if (!speechRecognition) {
        showNotification('Microphone input could not be started.', 'danger');
        return;
    }

    if (isListening) {
        try { speechRecognition.stop(); } catch (e) {}
        isListening = false;
        updateVoiceMicUI(false);
    } else {
        try {
            speechRecognition.start();
        } catch (err) {
            console.warn('Recognition start exception:', err);
            isListening = false;
            updateVoiceMicUI(false);
        }
    }
}

function updateVoiceMicUI(listening) {
    const btn = document.getElementById('btn-voice-mic');
    const icon = document.getElementById('voice-mic-icon');
    const text = document.getElementById('voice-mic-text');
    const status = document.getElementById('voice-status-indicator');

    if (listening) {
        if (btn) btn.classList.add('listening');
        if (icon) icon.textContent = '🔴';
        if (text) text.textContent = 'Listening... Speak Now';
        if (status) {
            status.textContent = 'Listening to your voice... Speak clearly into your microphone';
            status.style.color = '#dc2626';
        }
    } else {
        if (btn) btn.classList.remove('listening');
        if (icon) icon.textContent = '🎙️';
        if (text) text.textContent = 'Tap to Speak';
        if (status) {
            status.textContent = 'Click the microphone to speak your question';
            status.style.color = 'var(--text-muted)';
        }
    }
}

async function handlePatientVoiceSubmit() {
    unlockBrowserAudio();
    const input = document.getElementById('patient-voice-input');
    if (!input) return;
    const query = input.value.trim();
    if (!query) {
        showNotification('Please type or speak a question first.', 'info');
        input.focus();
        return;
    }
    input.value = '';
    await sendQuickPatientVoiceQuery(query);
}

async function sendQuickPatientVoiceQuery(query) {
    unlockBrowserAudio();
    const box = document.getElementById('patient-voice-response-box');
    const textEl = document.getElementById('patient-voice-response-text');
    if (box) box.style.display = 'block';
    if (textEl) textEl.textContent = 'Thinking...';

    try {
        const resp = await postPatientVoiceQuery(query);
        const spoken = resp.spoken_response || resp.message || "I am here with you.";
        lastVoiceSpokenText = spoken;
        if (textEl) textEl.textContent = spoken;
        speakVoiceMessage(spoken);
    } catch (err) {
        const errMsg = "Sorry, I had trouble answering that. Please try again.";
        lastVoiceSpokenText = errMsg;
        if (textEl) textEl.textContent = errMsg;
        speakVoiceMessage(errMsg);
    }
}

function replayLastVoiceResponse() {
    unlockBrowserAudio();
    if (lastVoiceSpokenText) {
        speakVoiceMessage(lastVoiceSpokenText);
    }
}

// ==========================================
// TIME NORMALIZATION & ACCURATE ALARM TIMING
// ==========================================

function normalizeTime(timeStr) {
    if (!timeStr) return '';
    timeStr = timeStr.trim();
    
    // Check "HH:mm:ss" or "H:mm:ss" -> convert to "HH:mm"
    if (/^\d{1,2}:\d{2}:\d{2}/.test(timeStr)) {
        const parts = timeStr.split(':');
        return `${parts[0].padStart(2, '0')}:${parts[1].padStart(2, '0')}`;
    }
    // Check "H:mm" or "HH:mm" -> convert to "HH:mm"
    if (/^\d{1,2}:\d{2}$/.test(timeStr)) {
        const parts = timeStr.split(':');
        return `${parts[0].padStart(2, '0')}:${parts[1].padStart(2, '0')}`;
    }
    // Check "H:mm AM/PM" or "HH:mm AM/PM"
    const match = timeStr.match(/^(\d{1,2}):(\d{2})\s*(AM|PM)?$/i);
    if (match) {
        let h = parseInt(match[1], 10);
        const m = match[2].padStart(2, '0');
        const ampm = match[3] ? match[3].toUpperCase() : null;
        if (ampm === 'PM' && h < 12) h += 12;
        if (ampm === 'AM' && h === 12) h = 0;
        return `${String(h).padStart(2, '0')}:${m}`;
    }
    return timeStr;
}

function playReminderAlarmChime() {
    try {
        const AudioCtx = window.AudioContext || window.webkitAudioContext;
        if (!AudioCtx) return;
        const ctx = new AudioCtx();
        if (ctx.state === 'suspended') {
            ctx.resume();
        }

        // 4-Tone Ascending Melodic Chime (C5, E5, G5, C6)
        const notes = [523.25, 659.25, 783.99, 1046.5];
        notes.forEach((freq, idx) => {
            const osc = ctx.createOscillator();
            const gain = ctx.createGain();

            osc.type = 'sine';
            osc.frequency.setValueAtTime(freq, ctx.currentTime + (idx * 0.18));

            gain.gain.setValueAtTime(0.001, ctx.currentTime + (idx * 0.18));
            gain.gain.exponentialRampToValueAtTime(0.3, ctx.currentTime + (idx * 0.18) + 0.04);
            gain.gain.exponentialRampToValueAtTime(0.001, ctx.currentTime + (idx * 0.18) + 0.35);

            osc.connect(gain);
            gain.connect(ctx.destination);

            osc.start(ctx.currentTime + (idx * 0.18));
            osc.stop(ctx.currentTime + (idx * 0.18) + 0.4);
        });
    } catch (e) {
        console.warn('Audio chime playback error:', e);
    }
}

function startDueReminderAlarmMonitor() {
    stopDueReminderAlarmMonitor();
    checkDuePatientReminders();
    // High-precision interval checking every 5 seconds to eliminate minute lag
    dueAlarmMonitorInterval = setInterval(checkDuePatientReminders, 5000);
}

function stopDueReminderAlarmMonitor() {
    if (dueAlarmMonitorInterval) {
        clearInterval(dueAlarmMonitorInterval);
        dueAlarmMonitorInterval = null;
    }
}

async function checkDuePatientReminders() {
    if (currentRole !== 'patient') return;

    try {
        const reminders = await fetchPatientReminders();
        if (!reminders || !Array.isArray(reminders)) return;

        const now = new Date();
        const currentHH = String(now.getHours()).padStart(2, '0');
        const currentMM = String(now.getMinutes()).padStart(2, '0');
        const currentTimeStr = `${currentHH}:${currentMM}`;
        
        const currentYYYY = now.getFullYear();
        const currentMonth = String(now.getMonth() + 1).padStart(2, '0');
        const currentDay = String(now.getDate()).padStart(2, '0');
        const todayStr = `${currentYYYY}-${currentMonth}-${currentDay}`;

        for (const r of reminders) {
            if (!r.is_enabled) continue;
            if (r.status === 'completed' || r.status === 'ignored') continue;

            // Check repeat / date validity
            const isDaily = (r.repeat_frequency === 'daily');
            const isOnceToday = (r.repeat_frequency === 'once' && r.date_str === todayStr);
            const isMatchingDate = isDaily || isOnceToday || (r.date_str === todayStr);

            if (!isMatchingDate) continue;

            const isPendingOrActive = (r.status === 'pending' || r.status === 'active');
            const isSnoozed = (r.status === 'snoozed');

            const normalizedReminderTime = normalizeTime(r.time_str);

            // Exact scheduled minute match or snooze arrival
            const isExactMinuteMatch = isPendingOrActive && (normalizedReminderTime === currentTimeStr);
            const isSnoozeDue = isSnoozed && r.snoozed_until && (now >= new Date(r.snoozed_until));

            if (isExactMinuteMatch || isSnoozeDue) {
                const cycleKey = `${r.id}_${todayStr}_${normalizedReminderTime}_${isSnoozeDue ? 'snooze_' + r.snoozed_until : 'scheduled'}`;
                if (!firedReminderCycles.has(cycleKey)) {
                    firedReminderCycles.add(cycleKey);
                    triggerDueReminderAlert(r);
                    break;
                }
            }
        }
    } catch (err) {
        console.warn('Due reminders monitor error:', err);
    }
}

function triggerDueReminderAlert(reminder) {
    activeDueReminder = reminder;
    playReminderAlarmChime();

    const modal = document.getElementById('due-reminder-modal');
    const titleEl = document.getElementById('due-modal-title');
    const timeEl = document.getElementById('due-modal-time');
    const descEl = document.getElementById('due-modal-desc');

    if (titleEl) titleEl.textContent = reminder.title;
    if (timeEl) timeEl.textContent = `Scheduled for ${reminder.time_str}`;
    if (descEl) descEl.textContent = reminder.voice_message || reminder.description || 'Please complete this reminder now.';

    if (modal) modal.classList.add('active');

    const voiceUtterance = reminder.voice_message || `Reminder: ${reminder.title}. ${reminder.description || ''}`;
    setTimeout(() => {
        speakVoiceMessage(voiceUtterance);
    }, 500);
}

async function handleDueModalAcknowledge() {
    unlockBrowserAudio();
    const modal = document.getElementById('due-reminder-modal');
    if (modal) modal.classList.remove('active');

    if (activeDueReminder) {
        try {
            await acknowledgePatientReminder(activeDueReminder.id);
            await renderPatientReminders();
            speakVoiceMessage("Thank you for acknowledging your reminder.");
            showNotification("Reminder acknowledged.", "success");
        } catch (e) {
            showNotification(e.message, "danger");
        }
        activeDueReminder = null;
    }
}

async function handleDueModalSnooze() {
    unlockBrowserAudio();
    const modal = document.getElementById('due-reminder-modal');
    if (modal) modal.classList.remove('active');

    if (activeDueReminder) {
        try {
            await snoozePatientReminder(activeDueReminder.id, 10);
            await renderPatientReminders();
            speakVoiceMessage("Reminder snoozed for 10 minutes.");
            showNotification("Snoozed for 10 minutes.", "info");
        } catch (e) {
            showNotification(e.message, "danger");
        }
        activeDueReminder = null;
    }
}

async function handleDueModalDone() {
    unlockBrowserAudio();
    const modal = document.getElementById('due-reminder-modal');
    if (modal) modal.classList.remove('active');

    if (activeDueReminder) {
        try {
            await completePatientReminder(activeDueReminder.id);
            await renderPatientReminders();
            speakVoiceMessage("Great job completing your reminder!");
            showNotification("Marked completed! Well done.", "success");
        } catch (e) {
            showNotification(e.message, "danger");
        }
        activeDueReminder = null;
    }
}

// Activity Player
async function openActivityPlayerModal(activityId) {
    unlockBrowserAudio();
    const activities = await fetchPatientActivities();
    const act = activities.find(a => a.id === activityId);
    if (!act || !act.steps || act.steps.length === 0) {
        showNotification("No steps found for this routine.", "info");
        return;
    }
    currentActivityGuide = act;
    currentStepIndex = 0;

    const modal = document.getElementById('activity-player-modal');
    if (modal) modal.classList.add('active');
    renderCurrentActivityStep();
}

function closeActivityPlayerModal() {
    const modal = document.getElementById('activity-player-modal');
    if (modal) modal.classList.remove('active');
    currentActivityGuide = null;
}

function renderCurrentActivityStep() {
    if (!currentActivityGuide) return;
    const step = currentActivityGuide.steps[currentStepIndex];
    const total = currentActivityGuide.steps.length;

    document.getElementById('player-activity-title').textContent = currentActivityGuide.title;
    document.getElementById('player-step-badge').textContent = `Step ${currentStepIndex + 1} of ${total}`;
    document.getElementById('player-step-title').textContent = step.title || `Step ${step.step_number}`;
    document.getElementById('player-step-instruction').textContent = step.instruction;

    const img = document.getElementById('player-step-image');
    if (step.image_url) {
        img.src = step.image_url;
        img.style.display = 'block';
    } else {
        img.style.display = 'none';
    }

    const prevBtn = document.getElementById('btn-player-prev');
    const nextBtn = document.getElementById('btn-player-next');
    if (prevBtn) prevBtn.disabled = (currentStepIndex === 0);
    if (nextBtn) nextBtn.textContent = (currentStepIndex === total - 1) ? 'Finish Routine ✓' : 'Next Step ➡';

    playerSpeakCurrentStep();
}

function playerPreviousStep() {
    unlockBrowserAudio();
    if (currentStepIndex > 0) {
        currentStepIndex--;
        renderCurrentActivityStep();
    }
}

async function playerNextStep() {
    unlockBrowserAudio();
    if (!currentActivityGuide) return;
    const total = currentActivityGuide.steps.length;
    if (currentStepIndex < total - 1) {
        currentStepIndex++;
        renderCurrentActivityStep();
    } else {
        // Complete activity
        try {
            await completePatientActivity(currentActivityGuide.id, 120);
            speakVoiceMessage("Great job! You have finished this routine.");
            showNotification("Routine completed successfully!", "success");
            closeActivityPlayerModal();
        } catch (e) {
            closeActivityPlayerModal();
        }
    }
}

function playerSpeakCurrentStep() {
    if (!currentActivityGuide) return;
    const step = currentActivityGuide.steps[currentStepIndex];
    const prompt = step.voice_instruction || step.instruction;
    speakVoiceMessage(prompt);
}

// Patient Profile Modal
async function openPatientProfileModal() {
    unlockBrowserAudio();
    const profile = await fetchPatientProfile();
    const modal = document.getElementById('patient-profile-modal');
    const body = document.getElementById('patient-profile-details');
    if (!body || !profile) return;

    // Fetch caregivers linked to this patient
    let caregivers = [];
    try {
        caregivers = await fetchPatientCaregivers();
    } catch (e) {
        console.warn('Error fetching patient caregivers for profile modal:', e);
    }

    const pendingRequests = caregivers.filter(c => c.status === 'pending');
    const approvedCaregivers = caregivers.filter(c => c.status === 'approved');

    let pendingHtml = '';
    if (pendingRequests.length > 0) {
        pendingHtml = `
          <div style="margin-top: 16px; padding: 14px; background: #fef3c7; border: 1.5px solid #fde68a; border-radius: var(--radius-sm);">
            <div style="font-weight: 700; color: #b45309; font-size: 0.95rem; margin-bottom: 8px;">
              📬 Caregiver Connection Requests Pending (${pendingRequests.length})
            </div>
            <div style="display: flex; flex-direction: column; gap: 10px;">
              ${pendingRequests.map(c => `
                <div style="background: #ffffff; padding: 10px 12px; border-radius: 6px; border: 1px solid #fde68a;">
                  <div style="display: flex; justify-content: space-between; align-items: flex-start; gap: 8px;">
                    <div>
                      <strong style="color: var(--text-primary); font-size: 0.95rem;">${c.caregiver_name}</strong>
                      <div style="font-size: 0.85rem; color: var(--text-secondary);">${c.relationship_type || 'Caregiver'} · ${c.caregiver_email || 'No email'}</div>
                      ${c.notes ? `<div style="font-size: 0.8rem; color: var(--text-muted); font-style: italic; margin-top: 3px;">"${c.notes}"</div>` : ''}
                    </div>
                    <div style="display: flex; gap: 6px;">
                      <button class="btn btn-primary" style="padding: 6px 12px; font-size: 0.8rem;" onclick="handlePatientApproveCaregiver(${c.id})">✓ Approve</button>
                      <button class="btn btn-secondary" style="padding: 6px 10px; font-size: 0.8rem;" onclick="handlePatientRejectCaregiver(${c.id})">✕ Decline</button>
                    </div>
                  </div>
                </div>
              `).join('')}
            </div>
          </div>
        `;
    }

    let approvedHtml = '';
    if (approvedCaregivers.length > 0) {
        approvedHtml = `
          <div style="margin-top: 14px;">
            <div style="font-weight: 700; color: var(--text-primary); font-size: 0.95rem; margin-bottom: 8px;">
              👩‍⚕️ Authorized Caregivers (${approvedCaregivers.length})
            </div>
            <div style="display: flex; flex-direction: column; gap: 8px;">
              ${approvedCaregivers.map(c => `
                <div style="display: flex; justify-content: space-between; align-items: center; padding: 10px 12px; background: #f8fafc; border: 1px solid var(--border-color); border-radius: 6px;">
                  <div>
                    <strong style="color: var(--text-primary); font-size: 0.9rem;">${c.caregiver_name}</strong>
                    <div style="font-size: 0.8rem; color: var(--text-secondary);">${c.relationship_type || 'Caregiver'} · ${c.caregiver_email || ''}</div>
                  </div>
                  <button class="btn btn-secondary" style="padding: 4px 10px; font-size: 0.75rem; color: var(--danger-color); border-color: #fecaca;" onclick="handlePatientRevokeCaregiver(${c.id})">Revoke Access</button>
                </div>
              `).join('')}
            </div>
          </div>
        `;
    } else {
        approvedHtml = `
          <div style="margin-top: 14px; font-size: 0.85rem; color: var(--text-muted);">
            No caregivers linked yet. Caregivers can send a link request using your email address: <strong>${profile.email || 'your email'}</strong>
          </div>
        `;
    }

    body.innerHTML = `
      <div style="display: flex; flex-direction: column; gap: 14px; font-size: 0.95rem;">
        <div style="padding-bottom: 12px; border-bottom: 1px solid var(--border-color); display: grid; grid-template-columns: 1fr 1fr; gap: 10px;">
          <div><strong>Full Name:</strong><br><span style="color: var(--text-secondary);">${profile.preferred_name || profile.name}</span></div>
          <div><strong>Age:</strong><br><span style="color: var(--text-secondary);">${profile.age ? profile.age + ' years old' : 'Not set'}</span></div>
          <div><strong>Account Email:</strong><br><span style="color: var(--text-secondary);">${profile.email || 'patient@care.org'}</span></div>
          <div><strong>Phone:</strong><br><span style="color: var(--text-secondary);">${profile.phone || 'Not set'}</span></div>
          <div style="grid-column: span 2;"><strong>Home Address:</strong><br><span style="color: var(--text-secondary);">${profile.home_address || '742 Evergreen Terrace, Springfield'}</span></div>
        </div>

        ${pendingHtml}
        ${approvedHtml}
      </div>
    `;
    if (modal) modal.classList.add('active');
}

function closePatientProfileModal() {
    const modal = document.getElementById('patient-profile-modal');
    if (modal) modal.classList.remove('active');
}

async function handlePatientApproveCaregiver(linkId) {
    try {
        await respondPatientCaregiverRequest(linkId, 'approve');
        showNotification('Caregiver access approved!', 'success');
        await loadPatientDashboardData();
        await openPatientProfileModal();
    } catch (e) {
        showNotification(e.message || 'Error approving caregiver.', 'danger');
    }
}

async function handlePatientRejectCaregiver(linkId) {
    try {
        await respondPatientCaregiverRequest(linkId, 'reject');
        showNotification('Caregiver request declined.', 'info');
        await loadPatientDashboardData();
        await openPatientProfileModal();
    } catch (e) {
        showNotification(e.message || 'Error declining caregiver request.', 'danger');
    }
}

async function handlePatientRevokeCaregiver(linkId) {
    if (!confirm('Are you sure you want to revoke this caregiver\'s access to your health dashboard?')) return;
    try {
        await revokePatientCaregiver(linkId);
        showNotification('Caregiver access revoked.', 'info');
        await loadPatientDashboardData();
        await openPatientProfileModal();
    } catch (e) {
        showNotification(e.message || 'Error revoking caregiver access.', 'danger');
    }
}

// ==========================================
// 3. CAREGIVER WORKSPACE & REAL-TIME SOS
// ==========================================

async function initCaregiverWorkspace() {
    caregiverPatientsList = await fetchCaregiverPatients();
    const select = document.getElementById('caregiver-patient-select');
    const switcherBar = document.getElementById('caregiver-patient-switcher-bar');
    const emptyBox = document.getElementById('caregiver-empty-patients-box');

    if (!caregiverPatientsList || caregiverPatientsList.length === 0) {
        if (select) select.innerHTML = `<option value="">No patients linked</option>`;
        if (switcherBar) switcherBar.style.display = 'none';
        if (emptyBox) emptyBox.style.display = 'block';
        activePatientId = null;
        clearCaregiverDashboardData();
        return;
    }

    if (switcherBar) switcherBar.style.display = 'flex';
    if (emptyBox) emptyBox.style.display = 'none';

    if (select) {
        select.innerHTML = caregiverPatientsList.map(p => {
          const pid = p.id || p.patient_id;
          return `<option value="${pid}">${p.preferred_name} (${p.age ? p.age + 'y' : 'Patient'})</option>`;
        }).join('');
    }

    // Check if previous selected patient ID exists
    let savedPatId = getSelectedPatientId();
    if (savedPatId && caregiverPatientsList.some(p => (p.id || p.patient_id) == savedPatId)) {
        if (select) select.value = savedPatId;
        activePatientId = parseInt(savedPatId);
    } else {
        const first = caregiverPatientsList[0];
        activePatientId = first.id || first.patient_id;
        setSelectedPatientId(activePatientId);
        if (select) select.value = activePatientId;
    }

    await loadCaregiverDashboardData();
}

function clearCaregiverDashboardData() {
    const kpiStability = document.getElementById('cg-kpi-stability-score');
    const kpiAdherence = document.getElementById('cg-kpi-adherence-pct');
    const kpiDuration = document.getElementById('cg-kpi-avg-duration');
    const kpiEmergency = document.getElementById('cg-kpi-emergency-count');
    if (kpiStability) kpiStability.textContent = '--';
    if (kpiAdherence) kpiAdherence.textContent = '--%';
    if (kpiDuration) kpiDuration.textContent = '--';
    if (kpiEmergency) kpiEmergency.textContent = '0';

    const remTable = document.getElementById('cg-reminders-table-container');
    if (remTable) remTable.innerHTML = `<p style="color: var(--text-muted); padding: 16px 0;">No active patient selected. Link a patient to view and manage their reminders.</p>`;

    const actTable = document.getElementById('cg-activities-table-container');
    if (actTable) actTable.innerHTML = `<p style="color: var(--text-muted); padding: 16px 0;">No active patient selected.</p>`;

    const memTable = document.getElementById('cg-memories-table-container');
    if (memTable) memTable.innerHTML = `<p style="color: var(--text-muted); padding: 16px 0;">No active patient selected.</p>`;

    const conTable = document.getElementById('cg-contacts-table-container');
    if (conTable) conTable.innerHTML = `<p style="color: var(--text-muted); padding: 16px 0;">No active patient selected.</p>`;

    const histTable = document.getElementById('cg-emergency-history-table-container');
    if (histTable) histTable.innerHTML = `<p style="color: var(--text-muted); padding: 16px 0;">No active patient selected.</p>`;
}

// Caregiver Patient Linking Modal Functions
async function openCaregiverLinkModal() {
    unlockBrowserAudio();
    const modal = document.getElementById('cg-link-modal');
    const errBox = document.getElementById('cg-link-error');
    const succBox = document.getElementById('cg-link-success');
    if (errBox) errBox.style.display = 'none';
    if (succBox) succBox.style.display = 'none';

    if (modal) modal.classList.add('active');
    await loadCaregiverLinksList();
}

function closeCaregiverLinkModal() {
    const modal = document.getElementById('cg-link-modal');
    if (modal) modal.classList.remove('active');
}

async function loadCaregiverLinksList() {
    const container = document.getElementById('cg-linking-requests-list');
    if (!container) return;

    try {
        const links = await fetchCaregiverLinks();
        if (!links || links.length === 0) {
            container.innerHTML = `<p style="color: var(--text-muted);">No connection requests submitted yet.</p>`;
            return;
        }

        container.innerHTML = `
          <div style="display: flex; flex-direction: column; gap: 8px;">
            ${links.map(l => {
                let badgeClass = 'link-status-pending';
                if (l.status === 'approved') badgeClass = 'link-status-approved';
                else if (l.status === 'rejected') badgeClass = 'link-status-rejected';
                else if (l.status === 'revoked') badgeClass = 'link-status-revoked';

                return `
                  <div style="display: flex; justify-content: space-between; align-items: center; padding: 8px 12px; background: #f8fafc; border: 1px solid var(--border-color); border-radius: 6px;">
                    <div>
                      <strong style="color: var(--text-primary);">${l.patient_name || 'Patient'}</strong>
                      <span class="link-status-badge ${badgeClass}" style="margin-left: 6px;">${l.status}</span>
                      <div style="font-size: 0.8rem; color: var(--text-secondary); margin-top: 2px;">
                        Role: ${l.relationship_type || 'Caregiver'} ${l.patient_email ? '· ' + l.patient_email : ''}
                      </div>
                    </div>
                    <div>
                      ${l.status === 'pending' ? `<button class="btn btn-secondary" style="padding: 4px 8px; font-size: 0.75rem;" onclick="handleCancelCaregiverLink(${l.id})">Cancel</button>` : ''}
                    </div>
                  </div>
                `;
            }).join('')}
          </div>
        `;
    } catch (e) {
        container.innerHTML = `<p style="color: var(--danger-color);">Error loading link requests.</p>`;
    }
}

async function handleCaregiverLinkSubmit(e) {
    if (e) e.preventDefault();
    const identInput = document.getElementById('cg-link-patient-ident');
    const relInput = document.getElementById('cg-link-relation');
    const notesInput = document.getElementById('cg-link-notes');
    const errBox = document.getElementById('cg-link-error');
    const succBox = document.getElementById('cg-link-success');
    const submitBtn = document.getElementById('btn-submit-cg-link');

    if (errBox) errBox.style.display = 'none';
    if (succBox) succBox.style.display = 'none';

    const patientIdent = identInput ? identInput.value.trim() : '';
    const relationship = relInput ? relInput.value : 'Primary Caregiver';
    const notes = notesInput ? notesInput.value.trim() : '';

    if (!patientIdent) {
        if (errBox) {
            errBox.textContent = 'Please enter a patient email address or patient ID.';
            errBox.style.display = 'block';
        }
        return;
    }

    if (submitBtn) {
        submitBtn.disabled = true;
        submitBtn.textContent = 'Submitting...';
    }

    try {
        const res = await requestCaregiverLinkPatient(patientIdent, relationship, notes);
        if (succBox) {
            succBox.textContent = res.message || 'Link request submitted! The patient must approve before you can view their records.';
            succBox.style.display = 'block';
        }
        if (identInput) identInput.value = '';
        if (notesInput) notesInput.value = '';
        await loadCaregiverLinksList();
        await initCaregiverWorkspace();
    } catch (err) {
        if (errBox) {
            errBox.textContent = err.message || 'Failed to link patient.';
            errBox.style.display = 'block';
        }
    } finally {
        if (submitBtn) {
            submitBtn.disabled = false;
            submitBtn.textContent = 'Send Link Request';
        }
    }
}

async function handleCancelCaregiverLink(linkId) {
    if (!confirm('Are you sure you want to cancel this link request?')) return;
    try {
        await cancelCaregiverLink(linkId);
        showNotification('Link request cancelled.', 'info');
        await loadCaregiverLinksList();
        await initCaregiverWorkspace();
    } catch (e) {
        showNotification(e.message || 'Failed to cancel link.', 'danger');
    }
}

async function handleCaregiverPatientChange(patientId) {
    if (!patientId) return;
    activePatientId = parseInt(patientId);
    setSelectedPatientId(activePatientId);
    await loadCaregiverDashboardData();
}

function switchCaregiverTab(tabId) {
    unlockBrowserAudio();
    document.querySelectorAll('#caregiver-view .nav-tab-btn').forEach(btn => {
        btn.classList.toggle('active', btn.getAttribute('data-tab') === tabId);
    });
    document.querySelectorAll('#caregiver-view .tab-content-panel').forEach(panel => {
        panel.classList.toggle('active', panel.id === tabId);
    });
}

async function loadCaregiverDashboardData() {
    if (!activePatientId) return;

    try {
        // 1. Patient metadata & overview
        const overview = await fetchCaregiverPatientOverview(activePatientId);
        const metaEl = document.getElementById('caregiver-patient-meta');
        if (metaEl && overview.patient) {
            metaEl.innerHTML = `📍 ${overview.patient.home_address || 'Address'} | 🎂 Age ${overview.patient.age || '--'} | 🔗 ${overview.relationship_with_caregiver || 'Caregiver'}`;
        }

        // 2. Overview & Analytics
        await renderCaregiverAnalytics();
        await renderCaregiverBehavioralMonitoring();

        // 3. Reminders Table
        await renderCaregiverRemindersTable();

        // 4. Activities Table
        await renderCaregiverActivitiesTable();

        // 5. Loved Ones Table
        await renderCaregiverMemoriesTable();

        // 6. Emergency Contacts & Audit History
        await renderCaregiverEmergencyTable();

    } catch (e) {
        console.warn('Error loading caregiver patient data:', e.message);
    }
}

// ------------------------------------------
// Real-Time Caregiver SOS Monitoring & Siren
// ------------------------------------------

function startCaregiverEmergencyMonitor() {
    stopCaregiverEmergencyMonitor();
    checkCaregiverActiveEmergencies();
    // Fast 2-second polling loop for real-time cross-tab & cross-device emergency detection
    caregiverEmergencyPollInterval = setInterval(checkCaregiverActiveEmergencies, 2000);
}

function stopCaregiverEmergencyMonitor() {
    if (caregiverEmergencyPollInterval) {
        clearInterval(caregiverEmergencyPollInterval);
        caregiverEmergencyPollInterval = null;
    }
    stopCaregiverSosAudioAlarm();
}

async function checkCaregiverActiveEmergencies() {
    if (currentRole !== 'caregiver') return;

    try {
        const resp = await fetchCaregiverActiveEmergencies();
        const activeList = (resp && resp.active_emergencies) ? resp.active_emergencies : [];
        activeCaregiverEmergencies = activeList;

        const banner = document.getElementById('caregiver-sos-banner');
        const titleEl = document.getElementById('caregiver-sos-title');
        const detailsEl = document.getElementById('caregiver-sos-details');

        if (activeList.length > 0) {
            const latest = activeList[0];
            if (banner) banner.style.display = 'block';
            if (titleEl) {
                titleEl.textContent = `🚨 EMERGENCY ALERT: ${latest.patient_name} needs immediate assistance!`;
            }
            if (detailsEl) {
                const timeStr = latest.triggered_at ? new Date(latest.triggered_at).toLocaleTimeString() : 'Just now';
                detailsEl.textContent = `📍 Live Location: ${latest.location_address || 'Home'} | Triggered: ${timeStr} | Reason: ${latest.notes || 'Emergency Help Requested'}`;
            }

            if (!isCaregiverSosSilenced && !caregiverSosAlarmInterval) {
                startCaregiverSosAudioAlarm();
            }
        } else {
            if (banner) banner.style.display = 'none';
            stopCaregiverSosAudioAlarm();
            isCaregiverSosSilenced = false;
        }
    } catch (err) {
        console.warn('Error checking caregiver active emergencies:', err);
    }
}

function startCaregiverSosAudioAlarm() {
    stopCaregiverSosAudioAlarm();
    playCaregiverSirenChime();
    caregiverSosAlarmInterval = setInterval(playCaregiverSirenChime, 1500);
}

function stopCaregiverSosAudioAlarm() {
    if (caregiverSosAlarmInterval) {
        clearInterval(caregiverSosAlarmInterval);
        caregiverSosAlarmInterval = null;
    }
}

function playCaregiverSirenChime() {
    try {
        const AudioCtx = window.AudioContext || window.webkitAudioContext;
        if (!AudioCtx) return;
        const ctx = new AudioCtx();
        if (ctx.state === 'suspended') {
            ctx.resume();
        }

        // Dual-Tone High-Urgency Siren (880Hz -> 660Hz)
        const osc = ctx.createOscillator();
        const gain = ctx.createGain();

        osc.type = 'sawtooth';
        osc.frequency.setValueAtTime(880, ctx.currentTime);
        osc.frequency.linearRampToValueAtTime(660, ctx.currentTime + 0.35);
        osc.frequency.linearRampToValueAtTime(880, ctx.currentTime + 0.7);

        gain.gain.setValueAtTime(0.001, ctx.currentTime);
        gain.gain.exponentialRampToValueAtTime(0.35, ctx.currentTime + 0.05);
        gain.gain.exponentialRampToValueAtTime(0.001, ctx.currentTime + 0.85);

        osc.connect(gain);
        gain.connect(ctx.destination);

        osc.start(ctx.currentTime);
        osc.stop(ctx.currentTime + 0.9);
    } catch (e) {
        console.warn('Audio playback error:', e);
    }
}

function silenceCaregiverSosAlarm() {
    isCaregiverSosSilenced = true;
    stopCaregiverSosAudioAlarm();
    showNotification('Audible emergency alarm silenced.', 'info');
}

async function handleCaregiverQuickResolveSos() {
    unlockBrowserAudio();
    if (!activeCaregiverEmergencies || activeCaregiverEmergencies.length === 0) {
        showNotification('No active emergencies found.', 'info');
        return;
    }

    const latest = activeCaregiverEmergencies[0];
    const notes = prompt(`Enter resolution notes for ${latest.patient_name}'s emergency:`, "Caregiver verified patient safety.");
    if (notes === null) return;

    try {
        await resolveCaregiverEmergencyAlert(latest.patient_id, latest.id, notes);
        
        // Broadcast cross-tab resolution event
        if (sosBroadcastChannel) {
            sosBroadcastChannel.postMessage({
                type: 'SOS_RESOLVED',
                patient_id: latest.patient_id,
                timestamp: new Date().toISOString()
            });
        }

        showNotification(`Emergency for ${latest.patient_name} marked resolved.`, 'success');
        stopCaregiverSosAudioAlarm();
        isCaregiverSosSilenced = false;
        await checkCaregiverActiveEmergencies();
        await renderCaregiverEmergencyTable();
    } catch (err) {
        showNotification(err.message, 'danger');
    }
}

// ------------------------------------------
// Caregiver Analytics & Overview
// ------------------------------------------

async function renderCaregiverAnalytics() {
    if (!activePatientId) return;
    const data = await fetchCaregiverAnalyticsOverview(activePatientId);

    const scoreEl = document.getElementById('cg-kpi-stability-score');
    const badgeEl = document.getElementById('cg-kpi-stability-badge');
    const adhEl = document.getElementById('cg-kpi-adherence-pct');
    const durEl = document.getElementById('cg-kpi-avg-duration');
    const emEl = document.getElementById('cg-kpi-emergency-count');

    if (scoreEl) {
        scoreEl.textContent = (data.stability_score !== null && data.stability_score !== undefined)
            ? `${data.stability_score}/100`
            : 'No data';
    }
    if (badgeEl) {
        badgeEl.textContent = data.stability_label || 'Insufficient Data';
        badgeEl.style.color = data.stability_color || 'var(--text-muted)';
    }
    if (adhEl) {
        adhEl.textContent = (data.adherence_rate !== null && data.adherence_rate !== undefined)
            ? `${data.adherence_rate}%`
            : 'No data';
    }
    if (durEl) durEl.textContent = data.avg_routine_duration_formatted || 'No data';
    if (emEl) emEl.textContent = (data.emergency_incidents_count !== undefined && data.emergency_incidents_count !== null)
        ? String(data.emergency_incidents_count)
        : '0';

    // Render 7-day adherence chart bars (honest missing-data rendering)
    const chart = document.getElementById('cg-analytics-bar-chart');
    if (chart && data.weekly_trends) {
        chart.innerHTML = data.weekly_trends.map(d => {
            const label = d.day_label || d.day_name || d.date_str || '';
            const hasData = d.adherence_rate !== null && d.adherence_rate !== undefined;
            const valueText = hasData ? `${d.adherence_rate}%` : '—';
            const barHeight = hasData ? Math.max(10, d.adherence_rate) : 0;
            return `
          <div class="chart-col" style="display: flex; flex-direction: column; align-items: center; gap: 4px;" title="${hasData ? `${d.date_str}: ${d.adherence_rate}%` : `${d.date_str}: No recorded log`}">
            <div style="font-size: 0.75rem; color: var(--text-muted);">${valueText}</div>
            <div style="height: 100px; width: 32px; background: #e2e8f0; border-radius: 4px; display: flex; align-items: flex-end;">
              <div style="height: ${barHeight}%; width: 100%; background: var(--accent-primary); border-radius: 4px;"></div>
            </div>
            <div style="font-size: 0.75rem; font-weight: 600;">${label}</div>
          </div>
        `;
        }).join('');
    }

    // AI / Heuristic Insights
    const insightsList = await fetchCaregiverAIInsights(activePatientId);
    const insightsContainer = document.getElementById('cg-ai-insights-list');
    if (insightsContainer) {
        if (!insightsList || insightsList.length === 0) {
            insightsContainer.innerHTML = `<p style="color: var(--text-muted);">No recorded observations available yet.</p>`;
        } else {
            insightsContainer.innerHTML = insightsList.map(ins => {
                const rawType = ins.type || ins.severity || 'info';
                const badgeLabel = rawType.charAt(0).toUpperCase() + rawType.slice(1);
                return `
              <div style="background: #f8fafc; border: 1px solid var(--border-color); border-radius: var(--radius-sm); padding: 12px 14px;">
                <div style="display: flex; justify-content: space-between; margin-bottom: 4px;">
                  <strong style="color: var(--text-primary); font-size: 0.9rem;">${ins.title}</strong>
                  <span class="badge badge-ready" style="font-size: 0.75rem;">${badgeLabel}</span>
                </div>
                <p style="font-size: 0.85rem; color: var(--text-secondary); margin-bottom: 4px;">${ins.observation}</p>
                <div style="font-size: 0.8rem; color: var(--accent-primary); font-weight: 600;">💡 Recommendation: ${ins.recommendation}</div>
              </div>
            `;
            }).join('');
        }
    }
}

function _bmEscapeHtml(str) {
    return String(str ?? '')
        .replace(/&/g, '&amp;')
        .replace(/</g, '&lt;')
        .replace(/>/g, '&gt;')
        .replace(/"/g, '&quot;')
        .replace(/'/g, '&#39;');
}

function _bmFormatMetric(val, unit) {
    if (val === null || val === undefined) return '—';
    if (unit === 'rate') return `${Math.round(val * 100)}%`;
    if (unit === 'seconds') return Math.abs(val) >= 60 ? `${(val / 60).toFixed(1)} min` : `${Math.round(val)} sec`;
    if (unit === 'snoozes_per_reminder') return `${Number(val).toFixed(2)}/rem`;
    if (unit === 'count') return `${Number(val).toFixed(1)}/day`;
    return String(val);
}

async function renderCaregiverBehavioralMonitoring() {
    if (!activePatientId) return;
    const badgeEl = document.getElementById('cg-bm-status-badge');
    const windowsEl = document.getElementById('cg-bm-windows');
    const summaryEl = document.getElementById('cg-bm-summary');
    const featEl = document.getElementById('cg-bm-features-container');
    const limEl = document.getElementById('cg-bm-limitations');
    if (!badgeEl || !summaryEl) return;

    const data = await fetchCaregiverBehavioralMonitoring(activePatientId, 30, 7);
    if (!data) {
        badgeEl.textContent = 'Unavailable';
        badgeEl.style.background = '#f1f5f9';
        badgeEl.style.color = 'var(--text-muted)';
        summaryEl.textContent = 'Routine deviation monitoring is currently unavailable.';
        if (windowsEl) windowsEl.textContent = '';
        if (featEl) featEl.innerHTML = '';
        if (limEl) limEl.textContent = '';
        return;
    }

    const statusMeta = {
        normal: { label: 'Within Baseline', bg: '#dcfce7', color: '#166534' },
        mild_deviation: { label: 'Mild Deviation', bg: '#fef3c7', color: '#92400e' },
        significant_deviation: { label: 'Significant Deviation', bg: '#fee2e2', color: '#991b1b' },
        insufficient_data: { label: 'Insufficient Data', bg: '#f1f5f9', color: '#475569' }
    };
    const meta = statusMeta[data.status] || statusMeta.insufficient_data;
    badgeEl.textContent = meta.label;
    badgeEl.style.background = meta.bg;
    badgeEl.style.color = meta.color;

    if (windowsEl) {
        const bw = data.baseline_window || {};
        const ew = data.evaluation_window || {};
        const baseRange = (bw.start && bw.end) ? `${bw.start} to ${bw.end}` : 'none';
        const evalRange = (ew.start && ew.end) ? `${ew.start} to ${ew.end}` : 'none';
        windowsEl.textContent = `Baseline: ${baseRange} (${bw.observed_days || 0} observed days) | Recent window: ${evalRange} (${ew.observed_days || 0} observed days) | Data quality: ${(data.data_quality && data.data_quality.quality_status) || 'unknown'}`;
    }

    const expl = data.explanations || {};
    summaryEl.textContent = expl.summary || '';

    if (featEl) {
        const items = expl.feature_explanations || [];
        if (items.length === 0) {
            featEl.innerHTML = expl.multivariate_note
                ? `<p style="font-size: 0.84rem; color: var(--text-secondary); margin: 0;">${_bmEscapeHtml(expl.multivariate_note)}</p>`
                : '';
        } else {
            featEl.innerHTML = `
              <div style="overflow-x: auto; -webkit-overflow-scrolling: touch;">
                <table class="caregiver-table" style="font-size: 0.82rem; min-width: 600px;">
                  <thead>
                    <tr>
                      <th>Indicator</th>
                      <th style="white-space: nowrap;">Recent</th>
                      <th style="white-space: nowrap;">Personal Baseline</th>
                      <th style="white-space: nowrap;">Observed Days</th>
                      <th style="min-width: 240px;">Explanation</th>
                    </tr>
                  </thead>
                  <tbody>
                    ${items.map(it => `
                      <tr>
                        <td><strong>${_bmEscapeHtml(it.display_name)}</strong></td>
                        <td style="white-space: nowrap;">${_bmEscapeHtml(_bmFormatMetric(it.observed_value, it.unit))}</td>
                        <td style="white-space: nowrap;">${_bmEscapeHtml(_bmFormatMetric(it.baseline_median, it.unit))}</td>
                        <td style="white-space: nowrap;">${_bmEscapeHtml(String(it.flagged_recent_days))} flagged / ${_bmEscapeHtml(String(it.recent_valid_days))}</td>
                        <td style="min-width: 240px; line-height: 1.45;">${_bmEscapeHtml(it.explanation)}</td>
                      </tr>
                    `).join('')}
                  </tbody>
                </table>
              </div>
              ${expl.multivariate_note ? `<p style="font-size: 0.8rem; color: var(--text-secondary); margin: 8px 0 0 0;">${_bmEscapeHtml(expl.multivariate_note)}</p>` : ''}
            `;
        }
    }

    if (limEl) {
        const lims = expl.limitations || [];
        limEl.innerHTML = lims.map(l => `<div>• ${_bmEscapeHtml(l)}</div>`).join('');
    }
}

// ------------------------------------------
// Caregiver Reminders Management (CRUD)
// ------------------------------------------

async function renderCaregiverRemindersTable() {
    if (!activePatientId) return;
    const container = document.getElementById('cg-reminders-table-container');
    if (!container) return;

    cachedCaregiverReminders = await fetchCaregiverReminders(activePatientId);
    if (!cachedCaregiverReminders || cachedCaregiverReminders.length === 0) {
        container.innerHTML = `<p style="color: var(--text-muted); padding: 10px 0;">No reminders created for this patient yet.</p>`;
        return;
    }

    container.innerHTML = `
      <table class="caregiver-table">
        <thead>
          <tr>
            <th>Time</th>
            <th>Title & Type</th>
            <th>Frequency</th>
            <th>Live Status</th>
            <th>Enabled</th>
            <th>Actions</th>
          </tr>
        </thead>
        <tbody>
          ${cachedCaregiverReminders.map(r => `
            <tr>
              <td><strong>⏰ ${r.time_str}</strong></td>
              <td>
                <div style="font-weight: 600; color: var(--text-primary);">${r.title}</div>
                <div style="font-size: 0.8rem; color: var(--text-muted);">${r.reminder_type} | ${r.description || 'No notes'}</div>
              </td>
              <td>${r.repeat_frequency}</td>
              <td>
                <span class="badge ${r.status === 'completed' ? 'badge-ready' : 'badge-pending'}">
                  ${r.status}
                </span>
              </td>
              <td>
                <input type="checkbox" ${r.is_enabled ? 'checked' : ''} onchange="handleCaregiverToggleReminder(${r.id})">
              </td>
              <td>
                <div style="display: flex; gap: 6px;">
                  <button class="btn btn-secondary" style="padding: 4px 8px; font-size: 0.75rem;" onclick="openCaregiverEditReminderModal(${r.id})">
                    ✏️ Edit
                  </button>
                  <button class="btn btn-secondary" style="padding: 4px 8px; font-size: 0.75rem; color: var(--danger-color);" onclick="handleCaregiverDeleteReminder(${r.id})">
                    🗑️ Delete
                  </button>
                </div>
              </td>
            </tr>
          `).join('')}
        </tbody>
      </table>
    `;
}

async function handleCaregiverToggleReminder(remId) {
    unlockBrowserAudio();
    if (!activePatientId) return;
    try {
        await toggleCaregiverReminder(activePatientId, remId);
        await renderCaregiverRemindersTable();
        showNotification("Reminder toggled", "success");
    } catch (e) {
        showNotification(e.message, "danger");
    }
}

async function handleCaregiverDeleteReminder(remId) {
    unlockBrowserAudio();
    if (!activePatientId) return;
    if (!confirm("Are you sure you want to delete this reminder?")) return;
    try {
        await deleteCaregiverReminder(activePatientId, remId);
        await renderCaregiverRemindersTable();
        showNotification("Reminder deleted", "success");
    } catch (e) {
        showNotification(e.message, "danger");
    }
}

function openCaregiverAddReminderModal() {
    unlockBrowserAudio();
    const modal = document.getElementById('cg-reminder-modal');
    document.getElementById('cg-reminder-id').value = '';
    document.getElementById('cg-reminder-modal-title').textContent = 'Create Remote Reminder';
    document.getElementById('btn-save-cg-rem').textContent = 'Save Reminder';
    
    document.getElementById('cg-rem-title').value = '';
    document.getElementById('cg-rem-type').value = 'medication';
    document.getElementById('cg-rem-date').value = new Date().toISOString().split('T')[0];
    document.getElementById('cg-rem-time').value = '10:00';
    document.getElementById('cg-rem-repeat').value = 'daily';
    document.getElementById('cg-rem-voice').value = '';
    document.getElementById('cg-rem-desc').value = '';

    if (modal) modal.classList.add('active');
}

function openCaregiverEditReminderModal(remId) {
    unlockBrowserAudio();
    const rem = cachedCaregiverReminders.find(r => r.id === remId);
    if (!rem) return;

    const modal = document.getElementById('cg-reminder-modal');
    document.getElementById('cg-reminder-id').value = rem.id;
    document.getElementById('cg-reminder-modal-title').textContent = 'Edit Patient Reminder';
    document.getElementById('btn-save-cg-rem').textContent = 'Update Reminder';

    document.getElementById('cg-rem-title').value = rem.title || '';
    document.getElementById('cg-rem-type').value = rem.reminder_type || 'medication';
    document.getElementById('cg-rem-date').value = rem.date_str || new Date().toISOString().split('T')[0];
    document.getElementById('cg-rem-time').value = rem.time_str || '10:00';
    document.getElementById('cg-rem-repeat').value = rem.repeat_frequency || 'daily';
    document.getElementById('cg-rem-voice').value = rem.voice_message || '';
    document.getElementById('cg-rem-desc').value = rem.description || '';

    if (modal) modal.classList.add('active');
}

function closeCaregiverReminderModal() {
    const modal = document.getElementById('cg-reminder-modal');
    if (modal) modal.classList.remove('active');
}

async function handleSaveCaregiverReminder(e) {
    e.preventDefault();
    unlockBrowserAudio();
    if (!activePatientId) return;

    const remId = document.getElementById('cg-reminder-id').value;
    const data = {
        title: document.getElementById('cg-rem-title').value,
        reminder_type: document.getElementById('cg-rem-type').value,
        date_str: document.getElementById('cg-rem-date').value,
        time_str: document.getElementById('cg-rem-time').value,
        repeat_frequency: document.getElementById('cg-rem-repeat').value,
        voice_message: document.getElementById('cg-rem-voice').value || document.getElementById('cg-rem-title').value,
        description: document.getElementById('cg-rem-desc').value,
        icon: 'pill'
    };

    try {
        if (remId) {
            await updateCaregiverReminder(activePatientId, remId, data);
            showNotification("Reminder updated successfully", "success");
        } else {
            await createCaregiverReminder(activePatientId, data);
            showNotification("Reminder created for patient", "success");
        }
        closeCaregiverReminderModal();
        await renderCaregiverRemindersTable();
    } catch (err) {
        showNotification(err.message, "danger");
    }
}

// ------------------------------------------
// Caregiver Guided Routines (CRUD + Dynamic Steps)
// ------------------------------------------

async function renderCaregiverActivitiesTable() {
    if (!activePatientId) return;
    const container = document.getElementById('cg-activities-table-container');
    if (!container) return;

    cachedCaregiverActivities = await fetchCaregiverActivities(activePatientId);
    if (!cachedCaregiverActivities || cachedCaregiverActivities.length === 0) {
        container.innerHTML = `<p style="color: var(--text-muted); padding: 10px 0;">No guided routines configured for this patient.</p>`;
        return;
    }

    container.innerHTML = `
      <table class="caregiver-table">
        <thead>
          <tr>
            <th>Routine Title</th>
            <th>Category</th>
            <th>Steps Count</th>
            <th>Actions</th>
          </tr>
        </thead>
        <tbody>
          ${cachedCaregiverActivities.map(act => `
            <tr>
              <td><strong>${act.icon || '📋'} ${act.title}</strong></td>
              <td>${act.category}</td>
              <td>${(act.steps || []).length} steps</td>
              <td>
                <div style="display: flex; gap: 6px;">
                  <button class="btn btn-secondary" style="padding: 4px 8px; font-size: 0.75rem;" onclick="openCaregiverEditActivityModal(${act.id})">
                    ✏️ Edit
                  </button>
                  <button class="btn btn-secondary" style="padding: 4px 8px; font-size: 0.75rem; color: var(--danger-color);" onclick="handleCaregiverDeleteActivity(${act.id})">
                    🗑️ Delete
                  </button>
                </div>
              </td>
            </tr>
          `).join('')}
        </tbody>
      </table>
    `;
}

function addActivityStepRow(instruction = '', voiceInstruction = '') {
    const container = document.getElementById('cg-act-steps-container');
    if (!container) return;

    const stepNum = container.children.length + 1;
    const row = document.createElement('div');
    row.className = 'step-row-item';
    row.style.cssText = 'background: #f8fafc; border: 1px solid var(--border-color); border-radius: var(--radius-sm); padding: 10px; display: flex; flex-direction: column; gap: 6px; margin-bottom: 8px;';
    
    row.innerHTML = `
      <div style="display: flex; justify-content: space-between; align-items: center;">
        <span class="step-num-badge" style="font-weight: 700; font-size: 0.85rem; color: var(--accent-primary);">Step ${stepNum}</span>
        <button type="button" class="btn btn-secondary" style="padding: 2px 6px; font-size: 0.75rem; color: var(--danger-color);" onclick="removeActivityStepRow(this)">🗑️ Remove</button>
      </div>
      <input type="text" class="form-control act-step-instruction" required placeholder="Step instruction (e.g. Turn on the kettle)" value="${escapeQuotes(instruction)}" style="font-size: 0.9rem;">
      <input type="text" class="form-control act-step-voice" placeholder="Optional voice instruction spoken aloud" value="${escapeQuotes(voiceInstruction)}" style="font-size: 0.85rem;">
    `;

    container.appendChild(row);
    reindexActivityStepRows();
}

function removeActivityStepRow(btn) {
    const row = btn.closest('.step-row-item');
    if (row) {
        row.remove();
        reindexActivityStepRows();
    }
}

function reindexActivityStepRows() {
    const container = document.getElementById('cg-act-steps-container');
    if (!container) return;
    const rows = container.querySelectorAll('.step-row-item');
    rows.forEach((row, idx) => {
        const badge = row.querySelector('.step-num-badge');
        if (badge) badge.textContent = `Step ${idx + 1}`;
    });
}

function openCaregiverAddActivityModal() {
    unlockBrowserAudio();
    const modal = document.getElementById('cg-activity-modal');
    document.getElementById('cg-act-id').value = '';
    document.getElementById('cg-act-modal-title').textContent = 'Create Guided Daily Routine';
    document.getElementById('btn-save-cg-act').textContent = 'Save Routine';

    document.getElementById('cg-act-title').value = '';
    document.getElementById('cg-act-category').value = 'routine';
    document.getElementById('cg-act-desc').value = '';

    const container = document.getElementById('cg-act-steps-container');
    if (container) {
        container.innerHTML = '';
        addActivityStepRow('Step 1 instruction', '');
        addActivityStepRow('Step 2 instruction', '');
        addActivityStepRow('Step 3 instruction', '');
    }

    if (modal) modal.classList.add('active');
}

function openCaregiverEditActivityModal(actId) {
    unlockBrowserAudio();
    const act = cachedCaregiverActivities.find(a => a.id === actId);
    if (!act) return;

    const modal = document.getElementById('cg-activity-modal');
    document.getElementById('cg-act-id').value = act.id;
    document.getElementById('cg-act-modal-title').textContent = 'Edit Guided Daily Routine';
    document.getElementById('btn-save-cg-act').textContent = 'Update Routine';

    document.getElementById('cg-act-title').value = act.title || '';
    document.getElementById('cg-act-category').value = act.category || 'routine';
    document.getElementById('cg-act-desc').value = act.description || '';

    const container = document.getElementById('cg-act-steps-container');
    if (container) {
        container.innerHTML = '';
        const steps = act.steps || [];
        if (steps.length > 0) {
            steps.forEach(s => addActivityStepRow(s.instruction || '', s.voice_instruction || ''));
        } else {
            addActivityStepRow('Step 1 instruction', '');
        }
    }

    if (modal) modal.classList.add('active');
}

function closeCaregiverActivityModal() {
    const modal = document.getElementById('cg-activity-modal');
    if (modal) modal.classList.remove('active');
}

async function handleSaveCaregiverActivity(e) {
    e.preventDefault();
    unlockBrowserAudio();
    if (!activePatientId) return;

    const actId = document.getElementById('cg-act-id').value;
    const container = document.getElementById('cg-act-steps-container');
    const rows = container ? container.querySelectorAll('.step-row-item') : [];
    
    const steps = Array.from(rows).map((row, idx) => {
        const inst = row.querySelector('.act-step-instruction') ? row.querySelector('.act-step-instruction').value : '';
        const voice = row.querySelector('.act-step-voice') ? row.querySelector('.act-step-voice').value : '';
        return {
            step_number: idx + 1,
            title: `Step ${idx + 1}`,
            instruction: inst,
            voice_instruction: voice || inst
        };
    });

    const data = {
        title: document.getElementById('cg-act-title').value,
        category: document.getElementById('cg-act-category').value,
        description: document.getElementById('cg-act-desc').value,
        steps: steps,
        icon: 'coffee'
    };

    try {
        if (actId) {
            await updateCaregiverActivity(activePatientId, actId, data);
            showNotification("Routine updated successfully", "success");
        } else {
            await createCaregiverActivity(activePatientId, data);
            showNotification("Guided routine created", "success");
        }
        closeCaregiverActivityModal();
        await renderCaregiverActivitiesTable();
    } catch (err) {
        showNotification(err.message, "danger");
    }
}

async function handleCaregiverDeleteActivity(actId) {
    unlockBrowserAudio();
    if (!activePatientId) return;
    if (!confirm("Are you sure you want to delete this routine?")) return;
    try {
        await deleteCaregiverActivity(activePatientId, actId);
        await renderCaregiverActivitiesTable();
        showNotification("Routine deleted", "success");
    } catch (e) {
        showNotification(e.message, "danger");
    }
}

// ------------------------------------------
// Caregiver Loved Ones / Memories (CRUD)
// ------------------------------------------

async function renderCaregiverMemoriesTable() {
    if (!activePatientId) return;
    const container = document.getElementById('cg-memories-table-container');
    if (!container) return;

    cachedCaregiverMemories = await fetchCaregiverMemories(activePatientId);
    if (!cachedCaregiverMemories || cachedCaregiverMemories.length === 0) {
        container.innerHTML = `<p style="color: var(--text-muted); padding: 10px 0;">No family members registered for this patient.</p>`;
        return;
    }

    container.innerHTML = `
      <table class="caregiver-table">
        <thead>
          <tr>
            <th>Name & Photo</th>
            <th>Relationship</th>
            <th>Phone</th>
            <th>Notes</th>
            <th>Actions</th>
          </tr>
        </thead>
        <tbody>
          ${cachedCaregiverMemories.map(p => `
            <tr>
              <td>
                <div style="display: flex; align-items: center; gap: 8px;">
                  <img src="${p.photo_url || 'https://images.unsplash.com/photo-1544005313-94ddf0286df2?auto=format&fit=crop&w=80&q=80'}" style="width: 32px; height: 32px; border-radius: 50%; object-fit: cover;">
                  <strong>${p.name}</strong>
                </div>
              </td>
              <td>${p.relationship_name}</td>
              <td>${p.phone_number || '--'}</td>
              <td>${p.notes || '--'}</td>
              <td>
                <div style="display: flex; gap: 6px;">
                  <button class="btn btn-secondary" style="padding: 4px 8px; font-size: 0.75rem;" onclick="openCaregiverEditMemoryModal(${p.id})">
                    ✏️ Edit
                  </button>
                  <button class="btn btn-secondary" style="padding: 4px 8px; font-size: 0.75rem; color: var(--danger-color);" onclick="handleCaregiverDeleteMemory(${p.id})">
                    🗑️ Delete
                  </button>
                </div>
              </td>
            </tr>
          `).join('')}
        </tbody>
      </table>
    `;
}

function openCaregiverAddMemoryModal() {
    unlockBrowserAudio();
    const modal = document.getElementById('cg-memory-modal');
    document.getElementById('cg-mem-id').value = '';
    document.getElementById('cg-mem-modal-title').textContent = 'Add Loved One / Family Member';
    document.getElementById('btn-save-cg-mem').textContent = 'Save Loved One';

    document.getElementById('cg-mem-name').value = '';
    document.getElementById('cg-mem-relation').value = '';
    document.getElementById('cg-mem-photo').value = '';
    document.getElementById('cg-mem-phone').value = '';
    document.getElementById('cg-mem-notes').value = '';

    if (modal) modal.classList.add('active');
}

function openCaregiverEditMemoryModal(memId) {
    unlockBrowserAudio();
    const mem = cachedCaregiverMemories.find(m => m.id === memId);
    if (!mem) return;

    const modal = document.getElementById('cg-memory-modal');
    document.getElementById('cg-mem-id').value = mem.id;
    document.getElementById('cg-mem-modal-title').textContent = 'Edit Loved One / Family Member';
    document.getElementById('btn-save-cg-mem').textContent = 'Update Loved One';

    document.getElementById('cg-mem-name').value = mem.name || '';
    document.getElementById('cg-mem-relation').value = mem.relationship_name || '';
    document.getElementById('cg-mem-photo').value = mem.photo_url || '';
    document.getElementById('cg-mem-phone').value = mem.phone_number || '';
    document.getElementById('cg-mem-notes').value = mem.notes || '';

    if (modal) modal.classList.add('active');
}

function closeCaregiverMemoryModal() {
    const modal = document.getElementById('cg-memory-modal');
    if (modal) modal.classList.remove('active');
}

async function handleSaveCaregiverMemory(e) {
    e.preventDefault();
    unlockBrowserAudio();
    if (!activePatientId) return;

    const memId = document.getElementById('cg-mem-id').value;
    const data = {
        name: document.getElementById('cg-mem-name').value,
        relationship_name: document.getElementById('cg-mem-relation').value,
        photo_url: document.getElementById('cg-mem-photo').value,
        phone_number: document.getElementById('cg-mem-phone').value,
        notes: document.getElementById('cg-mem-notes').value
    };

    try {
        if (memId) {
            await updateCaregiverMemory(activePatientId, memId, data);
            showNotification("Loved one details updated", "success");
        } else {
            await createCaregiverMemory(activePatientId, data);
            showNotification("Loved one added", "success");
        }
        closeCaregiverMemoryModal();
        await renderCaregiverMemoriesTable();
    } catch (err) {
        showNotification(err.message, "danger");
    }
}

async function handleCaregiverDeleteMemory(memId) {
    unlockBrowserAudio();
    if (!activePatientId) return;
    if (!confirm("Are you sure you want to delete this loved one record?")) return;
    try {
        await deleteCaregiverMemory(activePatientId, memId);
        await renderCaregiverMemoriesTable();
        showNotification("Record deleted", "success");
    } catch (e) {
        showNotification(e.message, "danger");
    }
}

// ------------------------------------------
// Caregiver Emergency Contacts & SOS Center (CRUD)
// ------------------------------------------

async function renderCaregiverEmergencyTable() {
    if (!activePatientId) return;

    // Contacts
    cachedCaregiverContacts = await fetchCaregiverEmergencyContacts(activePatientId);
    const contactsContainer = document.getElementById('cg-contacts-table-container');
    if (contactsContainer) {
        if (!cachedCaregiverContacts || cachedCaregiverContacts.length === 0) {
            contactsContainer.innerHTML = `<p style="color: var(--text-muted); padding: 8px 0;">No emergency contacts configured.</p>`;
        } else {
            contactsContainer.innerHTML = `
              <table class="caregiver-table">
                <thead>
                  <tr>
                    <th>Name</th>
                    <th>Relationship</th>
                    <th>Phone</th>
                    <th>Primary</th>
                    <th>Actions</th>
                  </tr>
                </thead>
                <tbody>
                  ${cachedCaregiverContacts.map(c => `
                    <tr>
                      <td><strong>${c.name}</strong></td>
                      <td>${c.relationship || c.relationship_name}</td>
                      <td>${c.phone_number}</td>
                      <td>${c.is_primary ? '⭐ Primary' : 'Secondary'}</td>
                      <td>
                        <div style="display: flex; gap: 6px;">
                          <button class="btn btn-secondary" style="padding: 4px 8px; font-size: 0.75rem;" onclick="openCaregiverEditContactModal(${c.id})">
                            ✏️ Edit
                          </button>
                          <button class="btn btn-secondary" style="padding: 4px 8px; font-size: 0.75rem; color: var(--danger-color);" onclick="handleCaregiverDeleteContact(${c.id})">
                            🗑️ Delete
                          </button>
                        </div>
                      </td>
                    </tr>
                  `).join('')}
                </tbody>
              </table>
            `;
        }
    }

    // Emergency Alerts Audit Log
    const history = await fetchCaregiverEmergencyHistory(activePatientId);
    const historyContainer = document.getElementById('cg-emergency-history-table-container');
    if (historyContainer) {
        if (!history || history.length === 0) {
            historyContainer.innerHTML = `<p style="color: var(--text-muted); padding: 8px 0;">No emergency alerts recorded. All systems normal.</p>`;
        } else {
            historyContainer.innerHTML = `
              <table class="caregiver-table">
                <thead>
                  <tr>
                    <th>Timestamp</th>
                    <th>Location</th>
                    <th>Status</th>
                    <th>Notes</th>
                    <th>Action</th>
                  </tr>
                </thead>
                <tbody>
                  ${history.map(h => `
                    <tr>
                      <td>${h.triggered_at ? new Date(h.triggered_at).toLocaleString() : '--'}</td>
                      <td>${h.location_address || 'Home'}</td>
                      <td>
                        <span class="badge ${h.status === 'active' ? 'badge-emergency' : 'badge-ready'}">
                          ${h.status}
                        </span>
                      </td>
                      <td>${h.notes || '--'}</td>
                      <td>
                        ${h.status === 'active' ? `
                          <button class="btn btn-secondary" style="padding: 4px 8px; font-size: 0.75rem;" onclick="handleCaregiverResolveAlert(${h.id})">
                            ✓ Resolve
                          </button>
                        ` : '<span style="color: var(--text-muted); font-size: 0.8rem;">Resolved</span>'}
                      </td>
                    </tr>
                  `).join('')}
                </tbody>
              </table>
            `;
        }
    }
}

function openCaregiverAddContactModal() {
    unlockBrowserAudio();
    const modal = document.getElementById('cg-contact-modal');
    document.getElementById('cg-con-id').value = '';
    document.getElementById('cg-con-modal-title').textContent = 'Add Emergency Contact';
    document.getElementById('btn-save-cg-con').textContent = 'Save Contact';

    document.getElementById('cg-con-name').value = '';
    document.getElementById('cg-con-relation').value = '';
    document.getElementById('cg-con-phone').value = '';
    document.getElementById('cg-con-email').value = '';
    document.getElementById('cg-con-primary').checked = false;

    if (modal) modal.classList.add('active');
}

function openCaregiverEditContactModal(conId) {
    unlockBrowserAudio();
    const con = cachedCaregiverContacts.find(c => c.id === conId);
    if (!con) return;

    const modal = document.getElementById('cg-contact-modal');
    document.getElementById('cg-con-id').value = con.id;
    document.getElementById('cg-con-modal-title').textContent = 'Edit Emergency Contact';
    document.getElementById('btn-save-cg-con').textContent = 'Update Contact';

    document.getElementById('cg-con-name').value = con.name || '';
    document.getElementById('cg-con-relation').value = con.relationship || con.relationship_name || '';
    document.getElementById('cg-con-phone').value = con.phone_number || '';
    document.getElementById('cg-con-email').value = con.email || '';
    document.getElementById('cg-con-primary').checked = !!con.is_primary;

    if (modal) modal.classList.add('active');
}

function closeCaregiverContactModal() {
    const modal = document.getElementById('cg-contact-modal');
    if (modal) modal.classList.remove('active');
}

async function handleSaveCaregiverContact(e) {
    e.preventDefault();
    unlockBrowserAudio();
    if (!activePatientId) return;

    const conId = document.getElementById('cg-con-id').value;
    const data = {
        name: document.getElementById('cg-con-name').value,
        relationship: document.getElementById('cg-con-relation').value,
        phone_number: document.getElementById('cg-con-phone').value,
        email: document.getElementById('cg-con-email').value,
        is_primary: document.getElementById('cg-con-primary').checked
    };

    try {
        if (conId) {
            await updateCaregiverEmergencyContact(activePatientId, conId, data);
            showNotification("Emergency contact updated", "success");
        } else {
            await createCaregiverEmergencyContact(activePatientId, data);
            showNotification("Emergency contact added", "success");
        }
        closeCaregiverContactModal();
        await renderCaregiverEmergencyTable();
    } catch (err) {
        showNotification(err.message, "danger");
    }
}

async function handleCaregiverDeleteContact(contactId) {
    unlockBrowserAudio();
    if (!activePatientId) return;
    if (!confirm("Are you sure you want to delete this contact?")) return;
    try {
        await deleteCaregiverEmergencyContact(activePatientId, contactId);
        await renderCaregiverEmergencyTable();
        showNotification("Contact removed", "success");
    } catch (e) {
        showNotification(e.message, "danger");
    }
}

async function handleCaregiverResolveAlert(alertId) {
    unlockBrowserAudio();
    if (!activePatientId) return;
    const notes = prompt("Enter resolution notes:", "Caregiver verified patient safety.");
    if (notes === null) return;
    try {
        await resolveCaregiverEmergencyAlert(activePatientId, alertId, notes);
        
        // Broadcast cross-tab resolution event
        if (sosBroadcastChannel) {
            sosBroadcastChannel.postMessage({
                type: 'SOS_RESOLVED',
                patient_id: activePatientId,
                timestamp: new Date().toISOString()
            });
        }

        await renderCaregiverEmergencyTable();
        await checkCaregiverActiveEmergencies();
        showNotification("Alert marked resolved", "success");
    } catch (e) {
        showNotification(e.message, "danger");
    }
}

// ==========================================
// 4. UTILITIES & VOICE SPEECH SYNTHESIS
// ==========================================

function toggleVoiceFeedback() {
    unlockBrowserAudio();
    voiceEnabled = !voiceEnabled;
    const btn = document.getElementById('btn-voice-toggle');
    if (btn) {
        btn.innerHTML = voiceEnabled ? `<span>🔊 Voice On</span>` : `<span>🔇 Voice Off</span>`;
    }
    showNotification(voiceEnabled ? 'Voice feedback enabled' : 'Voice feedback muted', 'info');
}

function speakVoiceMessage(text) {
    if (!voiceEnabled || !text || !('speechSynthesis' in window)) return;
    try {
        window.speechSynthesis.cancel();
        const utterance = new SpeechSynthesisUtterance(text);
        utterance.rate = 0.9;
        utterance.pitch = 1.0;
        window.speechSynthesis.speak(utterance);
    } catch (e) {
        console.warn('Speech synthesis error:', e.message);
    }
}

function escapeQuotes(str) {
    return (str || '').replace(/'/g, "\\'").replace(/"/g, '&quot;');
}

function showNotification(message, type = 'info') {
    let container = document.getElementById('notification-toast-container');
    if (!container) {
        container = document.createElement('div');
        container.id = 'notification-toast-container';
        container.style.cssText = 'position: fixed; bottom: 20px; right: 20px; z-index: 99999; display: flex; flex-direction: column; gap: 8px; pointer-events: none;';
        document.body.appendChild(container);
    }

    const toast = document.createElement('div');
    toast.style.cssText = `
      background: ${type === 'danger' ? '#ef4444' : type === 'success' ? '#16a34a' : '#2563eb'};
      color: #ffffff;
      padding: 10px 16px;
      border-radius: 8px;
      font-size: 0.9rem;
      font-weight: 600;
      box-shadow: 0 4px 6px -1px rgba(0,0,0,0.1);
      pointer-events: auto;
      transition: all 0.3s ease;
    `;
    toast.textContent = message;
    container.appendChild(toast);

    setTimeout(() => {
        toast.style.opacity = '0';
        toast.style.transform = 'translateY(10px)';
        setTimeout(() => toast.remove(), 300);
    }, 3000);
}

// Global listener to close active modals on ESC key or clicking outside modal-card
document.addEventListener('keydown', (e) => {
    if (e.key === 'Escape') {
        document.querySelectorAll('.modal-overlay.active').forEach(modal => {
            modal.classList.remove('active');
        });
    }
});

document.addEventListener('click', (e) => {
    if (e.target.classList.contains('modal-overlay') && e.target.classList.contains('active')) {
        e.target.classList.remove('active');
    }
});
