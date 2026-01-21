import streamlit as st
from streamlit_autorefresh import st_autorefresh
import sqlite3
import hashlib
import time
import os
from datetime import datetime
import pytz
from transformers import AutoTokenizer, AutoModelForSequenceClassification
import torch
import matplotlib.pyplot as plt
import html

# ===========================================================
# BASIC CONFIG
# ===========================================================
st.set_page_config(page_title="Spam-SAFE Email System", page_icon="📧", layout="wide")

ATTACH_DIR = "attachments"
os.makedirs(ATTACH_DIR, exist_ok=True)

# Indian timezone
IST = pytz.timezone('Asia/Kolkata')

def get_ist_time():
    """Get current time in IST"""
    return datetime.now(IST).strftime('%Y-%m-%d %H:%M:%S')

# ===========================================================
# THEME TOGGLE
# ===========================================================
if "theme" not in st.session_state:
    st.session_state.theme = "dark"

def toggle_theme():
    st.session_state.theme = "light" if st.session_state.theme == "dark" else "dark"

theme = st.session_state.theme

# Global UI CSS
base_css = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

* {
    font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;
}

.block-container {
    padding-top: 2rem;
    padding-bottom: 3rem;
    max-width: 1400px;
    position: relative;
    z-index: 1;
    margin-left: 320px !important;
}

.stApp {
    transition: background 0.3s ease, color 0.3s ease;
}

.main {
    transition: background 0.3s ease, color 0.3s ease;
}

.app-header {
    width: 100%;
    padding: 24px 32px;
    border-radius: 16px;
    margin-bottom: 24px;
    display: flex;
    align-items: center;
    justify-content: space-between;
}

.app-title {
    font-size: 32px;
    font-weight: 800;
    letter-spacing: -0.5px;
}

.app-subtitle {
    font-size: 14px;
    opacity: 0.9;
    font-weight: 500;
    margin-top: 4px;
}

.badge-pill {
    padding: 8px 16px;
    border-radius: 999px;
    font-size: 12px;
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 0.5px;
}

.avatar-wrapper {
    width: 48px;
    height: 48px;
    border-radius: 50%;
    padding: 2px;
    background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
}

.avatar-inner {
    width: 100%;
    height: 100%;
    border-radius: 50%;
    display: flex;
    align-items: center;
    justify-content: center;
    font-weight: 800;
    font-size: 20px;
    color: white;
    background: linear-gradient(135deg, #667eea, #764ba2);
}

.stButton>button {
    border-radius: 14px;
    padding: 0.6rem 1.8rem;
    font-weight: 600;
    border: none;
    cursor: pointer;
    transition: all 0.3s ease;
}

.stButton>button:hover {
    transform: translateY(-2px);
}

.stTextInput>div>div>input, .stTextArea textarea {
    border-radius: 14px !important;
    padding: 12px 16px !important;
    font-size: 14px !important;
}

[data-testid="stSidebar"] {
    border-right: none !important;
    padding-top: 2rem;
    position: fixed !important;
    left: 0 !important;
    top: 0 !important;
    height: 100vh !important;
    width: 300px !important;
    z-index: 999999 !important;
    display: block !important;
    visibility: visible !important;
}

[data-testid="collapsedControl"] {
    display: none !important;
}

.main .block-container {
    margin-left: 320px !important;
    max-width: calc(100% - 340px) !important;
}

#MainMenu {visibility: hidden;}
footer {visibility: hidden;}
header {visibility: hidden;}

.info-card {
    padding: 16px 20px;
    border-radius: 16px;
    margin-bottom: 12px;
}
</style>
"""

light_theme_css = """
<style>
.stApp, .main, body {
    background: #ffffff !important;
    color: #000000 !important;
}

.app-header {
    background: #2563eb !important;
    color: #ffffff !important;
    border-radius: 16px;
    border: none !important;
    box-shadow: 0 8px 18px rgba(0,0,0,0.12);
}

.badge-pill {
    background: #f1f5f9 !important; /* Light grey */
    color: #000000 !important;      /* Black text */
    border: 1px solid rgba(0,0,0,0.15);
}

[data-testid="stSidebar"] {
    background: #f7f7f7 !important;
    color: #000000 !important;
    border-right: 1px solid rgba(0,0,0,0.12);
}

[data-testid="stSidebar"] * {
    color: #000000 !important;
}

.info-card {
    background: #ffffff !important;
    border: 1px solid rgba(0,0,0,0.12);
    box-shadow: 0px 4px 10px rgba(0,0,0,0.05);
}

.stButton>button {
    background: #2563eb !important;
    color: #ffffff !important;
}

.stDownloadButton > button {
    background: #ffffff !important;
    color: #000000 !important;
    border: 1px solid rgba(0,0,0,0.25) !important;
    border-radius: 10px !important;
    padding: 10px 14px !important;
    font-weight: 500 !important;
    box-shadow: none !important;
}

.stDownloadButton > button:hover {
    background: #f2f2f2 !important;
    color: #000000 !important;
    border: 1px solid rgba(0,0,0,0.35) !important;
}
/* Fix expander header turning black in light mode */
.streamlit-expanderHeader {
    background-color: #ffffff !important;
    color: #000000 !important;
    border: 1px solid rgba(0,0,0,0.1) !important;
    border-radius: 10px !important;
}
.streamlit-expanderContent {
    background-color: #ffffff !important;
    color: #000000 !important;
}

.stTextInput>div>div>input, .stTextArea textarea {
    background: #ffffff !important;
    color: #000000 !important;
    border: 1px solid rgba(0,0,0,0.3) !important;
}

hr {
    border-top: 1px solid rgba(0,0,0,0.1) !important;
}
</style>
"""
dark_theme_css = """
<style>
.stApp {
    background: linear-gradient(135deg, #0f172a 0%, #1e293b 100%) !important;
    color: #e2e8f0;
}

.main {
    background: transparent !important;
}

body {
    background: linear-gradient(135deg, #0f172a 0%, #1e293b 100%);
    color: #e2e8f0;
}

.app-header {
    background: linear-gradient(135deg, rgba(15,23,42,0.95), rgba(30,41,59,0.95));
    color: #e2e8f0;
    border: 1px solid rgba(148,163,184,0.15);
}

.badge-pill {
    background: rgba(102,126,234,0.2);
    color: #a5b4fc;
}

[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #0f172a 0%, #1e293b 100%);
    color: #e2e8f0;
}

[data-testid="stSidebar"] * {
    color: #e2e8f0 !important;
}

.info-card {
    background: rgba(15,23,42,0.4);
    color: #cbd5e1;
}

.stButton>button {
    background: linear-gradient(135deg, #667eea, #764ba2);
    color: white;
}

.stTextInput>div>div>input, .stTextArea textarea {
    background: rgba(15,23,42,0.5) !important;
    color: #e2e8f0 !important;
}
</style>
"""

st.markdown(base_css, unsafe_allow_html=True)
if theme == "dark":
    st.markdown(dark_theme_css, unsafe_allow_html=True)
else:
    st.markdown(light_theme_css, unsafe_allow_html=True)

# ===========================================================
# DATABASE
# ===========================================================
@st.cache_resource
def init_db():
    conn = sqlite3.connect("emails.db", check_same_thread=False)
    c = conn.cursor()
    c.execute("""
        CREATE TABLE IF NOT EXISTS users (
            username TEXT PRIMARY KEY,
            password_hash TEXT NOT NULL
        )
    """)
    c.execute("""
        CREATE TABLE IF NOT EXISTS emails (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            sender TEXT,
            receiver TEXT,
            subject TEXT,
            body TEXT,
            is_spam INTEGER,
            timestamp DATETIME DEFAULT CURRENT_TIMESTAMP,
            is_read INTEGER DEFAULT 0,
            is_starred INTEGER DEFAULT 0,
            is_draft INTEGER DEFAULT 0
        )
    """)
    c.execute("""
        CREATE TABLE IF NOT EXISTS attachments (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            email_id INTEGER,
            filename TEXT,
            stored_path TEXT
        )
    """)
    c.execute("""
        CREATE TABLE IF NOT EXISTS spam_corrections (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            email_id INTEGER,
            original_text TEXT,
            original_prediction INTEGER,
            corrected_label INTEGER,
            corrected_by TEXT,
            timestamp DATETIME DEFAULT CURRENT_TIMESTAMP,
            FOREIGN KEY (email_id) REFERENCES emails(id)
        )
    """)
    conn.commit()
    
    # MIGRATION: Add missing columns if they don't exist
    c.execute("PRAGMA table_info(emails)")
    columns = [column[1] for column in c.fetchall()]
    
    if 'is_draft' not in columns:
        c.execute("ALTER TABLE emails ADD COLUMN is_draft INTEGER DEFAULT 0")
        conn.commit()
    
    if 'is_read' not in columns:
        c.execute("ALTER TABLE emails ADD COLUMN is_read INTEGER DEFAULT 0")
        conn.commit()
    
    if 'is_starred' not in columns:
        c.execute("ALTER TABLE emails ADD COLUMN is_starred INTEGER DEFAULT 0")
        conn.commit()
    
    return conn

conn = init_db()
cur = conn.cursor()
# ===========================================================
# LOAD BERT MODEL
# ===========================================================
@st.cache_resource
def load_spam_model():
    model_path = "./bert_finetuned"
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    model = AutoModelForSequenceClassification.from_pretrained(model_path)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    model.eval()
    return tokenizer, model, device

tokenizer, spam_model, device = load_spam_model()

def predict_spam(text, threshold: float = 0.90) -> bool:
    with torch.no_grad():
        tokens = tokenizer(text, return_tensors="pt", padding=True, truncation=True, max_length=128).to(device)
        outputs = spam_model(**tokens)
        probs = torch.softmax(outputs.logits, dim=1)
        return probs[0][1].item() >= threshold

def get_spam_prob(text: str) -> float:
    try:
        with torch.no_grad():
            tokens = tokenizer(text, return_tensors="pt", padding=True, truncation=True, max_length=128).to(device)
            outputs = spam_model(**tokens)
            probs = torch.softmax(outputs.logits, dim=1)
            return float(probs[0][1].item())
    except:
        return 0.0

# ===========================================================
# CORRECTION FUNCTIONS
# ===========================================================
def mark_not_spam(email_id, user):
    """Mark an email as not spam and store the correction"""
    cur.execute("SELECT subject, body, is_spam FROM emails WHERE id=?", (email_id,))
    row = cur.fetchone()
    if row:
        subject, body, original_spam = row
        original_text = f"{subject} {body}"
        
        # Store correction for future model improvement
        cur.execute("""
            INSERT INTO spam_corrections 
            (email_id, original_text, original_prediction, corrected_label, corrected_by)
            VALUES (?, ?, ?, ?, ?)
        """, (email_id, original_text, original_spam, 0, user))
        
        # Update email to move it to inbox
        cur.execute("UPDATE emails SET is_spam=0 WHERE id=?", (email_id,))
        conn.commit()
        return True
    return False

def mark_as_spam(email_id, user):
    """Mark an email as spam and store the correction"""
    cur.execute("SELECT subject, body, is_spam FROM emails WHERE id=?", (email_id,))
    row = cur.fetchone()
    if row:
        subject, body, original_spam = row
        original_text = f"{subject} {body}"
        
        # Store correction
        cur.execute("""
            INSERT INTO spam_corrections 
            (email_id, original_text, original_prediction, corrected_label, corrected_by)
            VALUES (?, ?, ?, ?, ?)
        """, (email_id, original_text, original_spam, 1, user))
        
        # Update email to move it to spam folder
        cur.execute("UPDATE emails SET is_spam=1 WHERE id=?", (email_id,))
        conn.commit()
        return True
    return False

def get_correction_stats():
    """Get statistics about spam corrections"""
    cur.execute("""
        SELECT 
            COUNT(*) as total_corrections,
            SUM(CASE WHEN original_prediction = 1 AND corrected_label = 0 THEN 1 ELSE 0 END) as false_positives,
            SUM(CASE WHEN original_prediction = 0 AND corrected_label = 1 THEN 1 ELSE 0 END) as false_negatives
        FROM spam_corrections
    """)
    return cur.fetchone()

def export_corrections_for_training():
    """Export corrections in a format suitable for model retraining"""
    cur.execute("""
        SELECT original_text, corrected_label, timestamp
        FROM spam_corrections
        ORDER BY timestamp DESC
    """)
    return cur.fetchall()

# ===========================================================
# HELPERS
# ===========================================================
def sanitize(text: str) -> str:
    if text is None:
        return ""
    return html.escape(str(text))

if "user" not in st.session_state:
    st.session_state.user = None

def hash_pwd(p: str) -> str:
    return hashlib.sha256(p.encode("utf-8")).hexdigest()

def register(username, password) -> bool:
    try:
        cur.execute("INSERT INTO users (username, password_hash) VALUES (?, ?)", (username, hash_pwd(password)))
        conn.commit()
        return True
    except sqlite3.IntegrityError:
        return False

def login(username, password) -> bool:
    cur.execute("SELECT password_hash FROM users WHERE username=?", (username,))
    row = cur.fetchone()
    return bool(row and row[0] == hash_pwd(password))

def get_all_users():
    cur.execute("SELECT username FROM users")
    return [u[0] for u in cur.fetchall()]

def send_email(sender, receiver, subject, body, uploaded_file):
    spam = predict_spam(subject + " " + body)
    ist_time = get_ist_time()
    # NEW: Set is_read=0 (unread) for all new emails
    cur.execute("INSERT INTO emails (sender, receiver, subject, body, is_spam, is_read, timestamp) VALUES (?,?,?,?,?,?,?)",
                (sender, receiver, subject, body, int(spam), 0, ist_time))
    email_id = cur.lastrowid
    if uploaded_file is not None:
        safe_name = f"{int(time.time())}_{uploaded_file.name}"
        save_path = os.path.join(ATTACH_DIR, safe_name)
        with open(save_path, "wb") as f:
            f.write(uploaded_file.getbuffer())
        cur.execute("INSERT INTO attachments (email_id, filename, stored_path) VALUES (?,?,?)",
                    (email_id, uploaded_file.name, save_path))
    conn.commit()
    return spam

def save_draft(sender, receiver, subject, body, uploaded_file):
    """Save email as draft"""
    ist_time = get_ist_time()
    cur.execute("INSERT INTO emails (sender, receiver, subject, body, is_spam, is_read, is_draft, timestamp) VALUES (?,?,?,?,?,?,?,?)",
                (sender, receiver or "", subject, body, 0, 0, 1, ist_time))
    email_id = cur.lastrowid
    if uploaded_file is not None:
        safe_name = f"{int(time.time())}_{uploaded_file.name}"
        save_path = os.path.join(ATTACH_DIR, safe_name)
        with open(save_path, "wb") as f:
            f.write(uploaded_file.getbuffer())
        cur.execute("INSERT INTO attachments (email_id, filename, stored_path) VALUES (?,?,?)",
                    (email_id, uploaded_file.name, save_path))
    conn.commit()
    return email_id

def update_draft(email_id, receiver, subject, body):
    """Update an existing draft"""
    ist_time = get_ist_time()
    cur.execute("UPDATE emails SET receiver=?, subject=?, body=?, timestamp=? WHERE id=?",
                (receiver or "", subject, body, ist_time, email_id))
    conn.commit()

def send_from_draft(email_id):
    """Convert draft to sent email"""
    cur.execute("SELECT subject, body FROM emails WHERE id=?", (email_id,))
    row = cur.fetchone()
    if row:
        subject, body = row
        spam = predict_spam(subject + " " + body)
        ist_time = get_ist_time()
        cur.execute("UPDATE emails SET is_draft=0, is_spam=?, timestamp=? WHERE id=?", 
                   (int(spam), ist_time, email_id))
        conn.commit()
        return spam
    return False

def get_emails(folder, user, search_text=None):
    params = []
    if folder == "Inbox":
        query = "SELECT * FROM emails WHERE receiver=? AND is_spam=0 AND is_draft=0"
        params.append(user)
    elif folder == "Sent":
        query = "SELECT * FROM emails WHERE sender=? AND is_draft=0"
        params.append(user)
    elif folder == "Starred":
        query = "SELECT * FROM emails WHERE (sender=? OR receiver=?) AND is_starred=1 AND is_draft=0"
        params.extend([user, user])
    else:  # Spam
        query = "SELECT * FROM emails WHERE receiver=? AND is_spam=1 AND is_draft=0"
        params.append(user)
    if search_text:
        query += " AND (subject LIKE ? OR body LIKE ? OR sender LIKE ? OR receiver LIKE ?)"
        like = f"%{search_text}%"
        params.extend([like, like, like, like])
    query += " ORDER BY id DESC"
    cur.execute(query, tuple(params))
    return cur.fetchall()

def mark_as_read(email_id):
    cur.execute("UPDATE emails SET is_read=1 WHERE id=?", (email_id,))
    conn.commit()

def mark_as_unread(email_id):
    cur.execute("UPDATE emails SET is_read=0 WHERE id=?", (email_id,))
    conn.commit()

def toggle_star(email_id):
    """Toggle starred status of an email"""
    cur.execute("SELECT is_starred FROM emails WHERE id=?", (email_id,))
    row = cur.fetchone()
    if row:
        new_status = 0 if row[0] == 1 else 1
        cur.execute("UPDATE emails SET is_starred=? WHERE id=?", (new_status, email_id))
        conn.commit()
        return new_status
    return 0

def delete_email(email_id):
    """Delete an email and its attachments"""
    cur.execute("SELECT stored_path FROM attachments WHERE email_id=?", (email_id,))
    paths = cur.fetchall()
    for (path,) in paths:
        try:
            if os.path.exists(path):
                os.remove(path)
        except:
            pass
    
    cur.execute("DELETE FROM attachments WHERE email_id=?", (email_id,))
    cur.execute("DELETE FROM emails WHERE id=?", (email_id,))
    conn.commit()

def get_attachments(email_id):
    cur.execute("SELECT filename, stored_path FROM attachments WHERE email_id=?", (email_id,))
    return cur.fetchall()

# ===========================================================
# LOGIN SCREEN
# ===========================================================
if not st.session_state.user:
    st.markdown("""
        <div class="app-header">
            <div>
                <div class="app-title">📧 Spam-SAFE Mail</div>
                <div class="app-subtitle">Enterprise-grade email security powered by BERT AI</div>
            </div>
            <div class="badge-pill">🔒 AI-Powered</div>
        </div>
        """, unsafe_allow_html=True)

    col_left, col_right = st.columns([1.3, 1])

    with col_left:
        st.markdown("### 👋 Welcome to Spam-SAFE")
        st.info("✨ AI-powered spam detection • 🔒 Secure authentication • 📎 File attachments • 🎨 Beautiful interface")

    with col_right:
        tab_login, tab_register = st.tabs(["🔐 Login", "✨ Register"])

        with tab_login:
            st.markdown("#### Sign in to your account")
            username = st.text_input("Username", key="login_user")
            password = st.text_input("Password", type="password", key="login_pass")
            if st.button("🚀 Sign In", use_container_width=True):
                if login(username, password):
                    st.session_state.user = username
                    st.success("✅ Login successful!")
                    time.sleep(0.7)
                    st.rerun()
                else:
                    st.error("❌ Invalid credentials")

        with tab_register:
            st.markdown("#### Create your account")
            new_user = st.text_input("Username", key="reg_user")
            new_pass = st.text_input("Password", type="password", key="reg_pass")
            new_pass2 = st.text_input("Confirm Password", type="password", key="reg_pass2")
            if st.button("✨ Create Account", use_container_width=True):
                if not new_user or not new_pass:
                    st.warning("⚠️ Please fill all fields")
                elif new_pass != new_pass2:
                    st.error("❌ Passwords don't match")
                elif register(new_user, new_pass):
                    st.success("✅ Account created!")
                else:
                    st.error("❌ Username exists")
    st.stop()

# ===========================================================
# SIDEBAR
# ===========================================================
st.sidebar.markdown("### 📧 Spam-SAFE Mail")
st.sidebar.markdown("---")

view = st.sidebar.radio("Navigation", [
    "📥 Inbox", 
    "✉️ Compose", 
    "📤 Sent", 
    "⭐ Starred",
    "🗑️ Spam Folder", 
    "📊 Analytics"
], label_visibility="collapsed")
view = view.split(" ", 1)[1] if " " in view else view

st.sidebar.markdown("---")
col1, col2 = st.sidebar.columns(2)
with col1:
    if st.button(f"{'🌙 Dark' if theme == 'light' else '☀️ Light'}", use_container_width=True):
        toggle_theme()
        st.rerun()
with col2:
    if st.button("🚪 Logout", use_container_width=True):
        st.session_state.user = None
        st.rerun()

st.sidebar.markdown("---")
st.sidebar.markdown(f"**👤 {st.session_state.user}**")

st_autorefresh(interval=5000, key="refresh")
user = st.session_state.user

# ===========================================================
# HEADER
# ===========================================================
st.markdown(f"""
    <div class="app-header">
        <div>
            <div class="app-title">📧 Spam-SAFE Mail</div>
            <div class="app-subtitle">Welcome back, <strong>{sanitize(user)}</strong> • Your secure mailbox with AI protection</div>
        </div>
        <div class="badge-pill">🛡️ Protected</div>
    </div>
    """, unsafe_allow_html=True)

# ===========================================================
# PAGES
# ===========================================================
if view in ["Inbox", "Sent", "Spam Folder", "Starred"]:
    col_left, col_right = st.columns([2.5, 1])

    with col_left:
        # Set icon based on folder
        folder_icons = {
            "Inbox": "📥",
            "Sent": "📤", 
            "Spam Folder": "🗑️",
            "Starred": "⭐"
        }
        st.subheader(f"{folder_icons.get(view, '📧')} {view}")
        search_text = st.text_input("🔍 Search", key=f"search_{view}_{user}", placeholder="Search emails...")

        folder_key = view if view in ["Inbox", "Sent", "Starred"] else "Spam"
        emails = get_emails(folder_key, user, search_text if search_text else None)

        if not emails:
            st.info(f"🔭 No emails in {view}")
        else:
            # Replace the email display section in your Inbox/Sent/Starred/Spam views
            for e in emails:
                email_id, s, r, sub, bod, is_spam, ts, is_read, is_starred, is_draft = e
                spam_prob = get_spam_prob(f"{sub} {bod}")
                
                with st.container():
                    col1, col2 = st.columns([0.08, 0.92])
                    
                    with col1:
                        initial = s[:1].upper() if s else "?"
                        st.markdown(f'<div class="avatar-wrapper"><div class="avatar-inner">{initial}</div></div>', unsafe_allow_html=True)
                    
                    with col2:
                        # Show star indicator if email is starred
                        unread_indicator = "🔵 " if is_read == 0 else ""
                        star_indicator = "⭐ " if is_starred == 1 else ""
                        st.markdown(f"{unread_indicator}{star_indicator}**{sanitize(sub)}** {'🚨' if is_spam else ''}")
                        st.markdown(f"<small>From: {sanitize(s)} • To: {sanitize(r or 'Not specified')}</small>", unsafe_allow_html=True)
                        
                        # Star button - placed prominently before the expander
                        star_label = "⭐ Star" if is_starred == 0 else "⭐ Unstar"
                        if st.button(star_label, key=f"star_{email_id}", use_container_width=False):
                            toggle_star(email_id)
                            time.sleep(0.3)
                            st.rerun()
                        
                        # Expander for reading email content
                        if "opened_emails" not in st.session_state:
                            st.session_state.opened_emails = set()
                        
                        with st.expander("📖 Read email", expanded=False):
                            # Mark as read when opened
                            if is_read == 0 and email_id not in st.session_state.opened_emails:
                                mark_as_read(email_id)
                                st.session_state.opened_emails.add(email_id)
                                st.rerun()
                            
                            # Show email body
                            st.markdown(f"<div style='padding:10px;'>{sanitize(bod)}</div>", unsafe_allow_html=True)
                            
                            # Other action buttons inside expander
                            if view == "Spam Folder":
                                col_btn1, col_btn2, col_btn3 = st.columns([1.2, 1, 1.8])
                                with col_btn1:
                                    if st.button("✅ Not Spam", key=f"notspam_{email_id}"):
                                        if mark_not_spam(email_id, user):
                                            st.success("✅ Moved to Inbox!")
                                            time.sleep(0.5)
                                            st.rerun()
                                with col_btn2:
                                    if st.button("📖 Mark Read", key=f"read_{email_id}"):
                                        mark_as_read(email_id)
                                        st.rerun()
                                with col_btn3:
                                    if st.button("🗑️ Delete", key=f"delete_{email_id}"):
                                        delete_email(email_id)
                                        st.success("✅ Email deleted!")
                                        time.sleep(0.5)
                                        st.rerun()
                            else:
                                # Inbox/Sent/Starred: show regular buttons
                                col_btn1, col_btn2, col_btn3, col_btn4 = st.columns([1, 1.1, 1.1, 1])
                                with col_btn1:
                                    if st.button("✅ Read", key=f"read_{email_id}"):
                                        mark_as_read(email_id)
                                        st.rerun()
                                with col_btn2:
                                    if st.button("🔭 Unread", key=f"unread_{email_id}"):
                                        mark_as_unread(email_id)
                                        st.rerun()
                                with col_btn3:
                                    if st.button("🚨 Mark Spam", key=f"spam_{email_id}"):
                                        if mark_as_spam(email_id, user):
                                            st.success("✅ Moved to Spam!")
                                            time.sleep(0.5)
                                            st.rerun()
                                with col_btn4:
                                    if st.button("🗑️ Delete", key=f"delete_{email_id}"):
                                        delete_email(email_id)
                                        st.success("✅ Email deleted!")
                                        time.sleep(0.5)
                                        st.rerun()
                        
                        # Show spam probability bar
                        bar_color = "#ef4444" if spam_prob >= 0.6 else "#22c55e"
                        st.markdown(f"""
                        <div style="background:rgba(0,0,0,0.05);padding:8px;border-radius:8px;margin:6px 0;">
                            <small><strong>Spam:</strong> {spam_prob*100:.1f}%</small>
                            <div style="width:100%;height:6px;background:rgba(0,0,0,0.1);border-radius:3px;margin-top:4px;">
                                <div style="width:{spam_prob*100}%;height:6px;background:{bar_color};border-radius:3px;"></div>
                            </div>
                        </div>
                        <small style="opacity:0.6;">📅 {ts}</small>
                        """, unsafe_allow_html=True)
                    
                    atts = get_attachments(email_id)
                    if atts:
                        st.markdown("📎 **Attachments:**")
                        for fname, path in atts:
                            try:
                                with open(path, "rb") as f:
                                    st.download_button(f"⬇️ {fname}", f.read(), fname, key=f"a_{email_id}_{fname}")
                            except:
                                st.warning(f"Missing: {fname}")
                
                st.markdown("<hr style='border:none;border-top:2px solid rgba(148,163,184,0.2);margin:20px 0;'>", unsafe_allow_html=True)
    with col_right:
        st.markdown("### ℹ️ Quick Info")
        if view == "Starred":
            st.info("⭐ Your favorite emails\n\n📌 Important messages\n\n🔍 Quick access")
        else:
            st.info("🔍 Search emails\n\n🤖 AI spam filter\n\n📎 Secure attachments\n\n✅ Report errors")

elif view == "Compose":
    col_main, col_tips = st.columns([2.5, 1])
    with col_main:
        st.subheader("✉️ Compose New Email")
        all_users = [u for u in get_all_users() if u != user]
        if not all_users:
            st.info("No users yet")
        else:
            receiver = st.selectbox("To", all_users)
            subject = st.text_input("Subject")
            body = st.text_area("Message", height=200)
            uploaded_file = st.file_uploader("Attachment")
            if st.button("🚀 Send", use_container_width=True):
                if subject and body:
                    is_spam = send_email(user, receiver, subject, body, uploaded_file)
                    if is_spam:
                        st.warning("⚠️ Sent but marked as spam")
                    else:
                        st.success("✅ Email sent!")
                    time.sleep(1)
                    st.rerun()
                else:
                    st.warning("Fill all fields")
    with col_tips:
        st.markdown("### 💡 Tips")
        st.info("✅ Clear subjects\n\n❌ Avoid spam words\n\n✏️ Professional tone")

elif view == "Analytics":
    st.subheader("📊 Analytics & Model Performance")
    
    # Email statistics
    cur.execute("SELECT is_spam FROM emails WHERE sender=?", (user,))
    rows = cur.fetchall()
    ham = sum(1 for r in rows if r[0] == 0)
    spam = sum(1 for r in rows if r[0] == 1)
    total = ham + spam
    
    col1, col2, col3 = st.columns(3)
    col1.metric("Total Sent", total)
    col2.metric("✅ Ham", ham)
    col3.metric("🚨 Spam", spam)
    
    if total > 0:
        fig, ax = plt.subplots(figsize=(8, 5))
        ax.bar(["Ham", "Spam"], [ham, spam], color=['#22c55e', '#ef4444'])
        ax.set_ylabel("Count")
        ax.set_title("Email Distribution")
        st.pyplot(fig)
    
    st.markdown("---")
    
    # Correction statistics
    st.subheader("🎯 Model Accuracy & Corrections")
    correction_stats = get_correction_stats()
    
    if correction_stats and correction_stats[0] > 0:
        total_corrections, false_positives, false_negatives = correction_stats
        
        col1, col2, col3 = st.columns(3)
        col1.metric("Total Corrections", total_corrections)
        col2.metric("False Positives", false_positives, help="Emails incorrectly marked as spam")
        col3.metric("False Negatives", false_negatives, help="Spam emails missed by filter")
        
        st.info("""
        💡 **What this means:**
        - **False Positives**: Legitimate emails that were incorrectly flagged as spam
        - **False Negatives**: Spam emails that weren't caught by the filter
        - Your feedback helps improve the AI model over time!
        """)
        
        # Show correction trends
        st.markdown("### 📈 Correction History")
        corrections_data = export_corrections_for_training()
        
        if corrections_data:
            st.markdown(f"**{len(corrections_data)} corrections** recorded for model improvement")
            
            # Chart showing corrections over time
            fig2, ax2 = plt.subplots(figsize=(8, 4))
            spam_corrections = sum(1 for _, label, _ in corrections_data if label == 1)
            ham_corrections = sum(1 for _, label, _ in corrections_data if label == 0)
            ax2.bar(["Marked as Ham", "Marked as Spam"], [ham_corrections, spam_corrections], 
                   color=['#22c55e', '#ef4444'])
            ax2.set_ylabel("Count")
            ax2.set_title("User Corrections Distribution")
            st.pyplot(fig2)
            
            # Export functionality
            st.markdown("### 💾 Export Corrections")
            if st.button("📥 Download Corrections for Retraining"):
                import csv
                from io import StringIO
                
                output = StringIO()
                writer = csv.writer(output)
                writer.writerow(["text", "label", "timestamp"])
                for text, label, timestamp in corrections_data:
                    writer.writerow([text, label, timestamp])
                
                st.download_button(
                    label="⬇️ Download CSV",
                    data=output.getvalue(),
                    file_name=f"spam_corrections_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
                    mime="text/csv"
                )
                st.success("✅ Ready to download! Use this data to retrain your BERT model.")
        else:
            st.info("No corrections yet. Start marking emails to improve the model!")
    else:
        st.info("📊 No corrections recorded yet. Mark emails as spam/not spam to start improving the model!")
        st.markdown("""
        ### How to help improve the AI:
        1. 📥 Check your **Inbox** for any spam that wasn't caught
        2. 🗑️ Check your **Spam Folder** for legitimate emails
        3. ✅ Use **"Mark as Spam"** or **"Not Spam"** buttons
        4. 🎯 Your feedback trains the model to be more accurate!
        """)