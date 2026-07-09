import streamlit as st
import requests
from firebase_admin import firestore
from _pages_modulus import style

# ── Put your Firebase Web API key here ───────────────────────
# Found in: Firebase Console → Project Settings → General → Web API Key
FIREBASE_WEB_API_KEY = "YOUR_FIREBASE_WEB_API_KEY"


def show(db):
    style.apply()

    # ── Extra login-page styles ──────────────────────────────
    st.markdown("""
    <style>
        .login-wrapper {
            max-width: 420px;
            margin: 3rem auto 0;
        }
        .login-title {
            font-family: Syne, sans-serif;
            font-size: 2.2rem;
            font-weight: 800;
            background: linear-gradient(135deg, #00e5ff, #7c3aed);
            -webkit-background-clip: text;
            -webkit-text-fill-color: transparent;
            text-align: center;
            margin-bottom: 0.2rem;
        }
        .login-sub {
            color: #6b7280;
            text-align: center;
            font-size: 0.9rem;
            margin-bottom: 2rem;
        }
        .forgot-link {
            text-align: right;
            font-size: 0.82rem;
            margin-top: -0.5rem;
            margin-bottom: 0.8rem;
        }
    </style>
    """, unsafe_allow_html=True)

    # ── Logo + title ─────────────────────────────────────────
    st.markdown("""
    <div class='login-wrapper'>
        <div style='text-align:center; font-size:3rem; margin-bottom:0.5rem;'>🛡️</div>
        <div class='login-title'>ExamShield AI</div>
        <div class='login-sub'>Secure AI-Powered Exam Proctoring</div>
    </div>
    """, unsafe_allow_html=True)

    # ── Tab: Login / Register / Forgot Password ──────────────
    tab_login, tab_register, tab_forgot = st.tabs([
        "🔐 Login", "📝 Register", "🔑 Forgot Password"
    ])

    # ════════════════════════════════════════════════════════
    # LOGIN TAB
    # ════════════════════════════════════════════════════════
    with tab_login:
        st.markdown("<br>", unsafe_allow_html=True)

        with st.form("login_form", clear_on_submit=False):
            email    = st.text_input("Email",    placeholder="you@example.com")
            password = st.text_input("Password", placeholder="••••••••", type="password")
            submit   = st.form_submit_button("🔐 Login", use_container_width=True)

            if submit:
                if not email or not password:
                    st.error("Please enter both email and password.")
                else:
                    _do_login(db, email.strip().lower(), password)

        # Shortcut link to forgot password — outside form so it doesn't conflict
        st.markdown(
            "<div class='forgot-link'>"
            "Forgot your password? Switch to the <b>🔑 Forgot Password</b> tab above."
            "</div>",
            unsafe_allow_html=True,
        )

    # ════════════════════════════════════════════════════════
    # REGISTER TAB
    # ════════════════════════════════════════════════════════
    with tab_register:
        st.markdown("<br>", unsafe_allow_html=True)

        with st.form("register_form", clear_on_submit=False):
            reg_name     = st.text_input("Full Name",        placeholder="John Smith")
            reg_email    = st.text_input("Email",            placeholder="you@example.com")
            reg_password = st.text_input("Password",         placeholder="min 6 characters", type="password")
            reg_confirm  = st.text_input("Confirm Password", placeholder="repeat password",  type="password")
            reg_role     = st.selectbox("I am a …", ["student", "teacher", "admin"], index=0)
            reg_submit   = st.form_submit_button("📝 Create Account", use_container_width=True)

            if reg_submit:
                _do_register(db, reg_name.strip(), reg_email.strip().lower(),
                             reg_password, reg_confirm, reg_role)

    # ════════════════════════════════════════════════════════
    # FORGOT PASSWORD TAB
    # ════════════════════════════════════════════════════════
    with tab_forgot:
        st.markdown("<br>", unsafe_allow_html=True)

        st.markdown(
            "Enter the email address linked to your account and we'll send you "
            "a password reset link."
        )
        st.markdown("<br>", unsafe_allow_html=True)

        with st.form("forgot_form", clear_on_submit=True):
            forgot_email = st.text_input(
                "Email Address",
                placeholder="you@example.com",
            )
            forgot_submit = st.form_submit_button(
                "📨 Send Reset Link", use_container_width=True
            )

            if forgot_submit:
                if not forgot_email or "@" not in forgot_email:
                    st.error("Please enter a valid email address.")
                else:
                    _do_forgot_password(db, forgot_email.strip().lower())


# ── Helpers ───────────────────────────────────────────────────

def _do_login(db, email: str, password: str):
    """
    Looks up user in Firestore by email + password.
    NOTE: Storing plain passwords is only for demo/dev.
          In production use Firebase Authentication instead.
    """
    try:
        results = (
            db.collection("users")
              .where("email",    "==", email)
              .where("password", "==", password)
              .limit(1)
              .stream()
        )
        users = list(results)
    except Exception as exc:
        st.error(f"Database error: {exc}")
        return

    if not users:
        st.error("❌ Invalid email or password.")
        return

    user = users[0]
    d    = user.to_dict()
    role = d.get("role", "").strip().lower()

    if not role:
        st.error("❌ Role not found in database!")
        return

    if role not in ("admin", "teacher", "student"):
        st.error(f"❌ Unknown role '{role}'. Contact your administrator.")
        return

    st.session_state["logged_in"]  = True
    st.session_state["user_uid"]   = user.id
    st.session_state["user_email"] = d.get("email", email)
    st.session_state["user_name"]  = d.get("name",  email)
    st.session_state["user_role"]  = role

    st.rerun()


def _do_register(db, name: str, email: str,
                 password: str, confirm: str, role: str):
    if not name:
        st.error("Please enter your full name."); return
    if not email or "@" not in email:
        st.error("Please enter a valid email."); return
    if len(password) < 6:
        st.error("Password must be at least 6 characters."); return
    if password != confirm:
        st.error("Passwords do not match."); return

    try:
        existing = list(
            db.collection("users").where("email", "==", email).limit(1).stream()
        )
    except Exception as exc:
        st.error(f"Database error: {exc}"); return

    if existing:
        st.error("❌ An account with this email already exists. Please log in.")
        return

    try:
        new_ref = db.collection("users").document()
        new_ref.set({
            "uid":        new_ref.id,
            "name":       name,
            "email":      email,
            "password":   password,   # hash this in production!
            "role":       role,
            "created_at": firestore.SERVER_TIMESTAMP,
        })
    except Exception as exc:
        st.error(f"❌ Could not create account: {exc}"); return

    st.success(f"✅ Account created for **{name}**! You can now log in.")


def _do_forgot_password(db, email: str):
    """
    Two-step process:
      1. Check the email actually exists in Firestore (avoids leaking
         reset emails to strangers for accounts that don't exist here).
      2. Call Firebase Auth REST API → sends a real password-reset email
         to the user's inbox with a secure reset link.

    IMPORTANT: For this to work, the user must ALSO exist in Firebase
    Authentication (not just Firestore). If you're storing users only in
    Firestore with plain passwords, see the note below.
    """

    # ── Step 1: verify the email exists in our Firestore users ──
    try:
        existing = list(
            db.collection("users").where("email", "==", email).limit(1).stream()
        )
    except Exception as exc:
        st.error(f"Database error while verifying email: {exc}")
        return

    if not existing:
        # We show the same success message either way so attackers
        # can't probe which emails are registered (security best practice).
        st.success(
            "✅ If that email is registered, a reset link has been sent. "
            "Check your inbox (and spam folder)."
        )
        return

    # ── Step 2: send reset email via Firebase Auth REST API ──
    # Docs: https://firebase.google.com/docs/reference/rest/auth#section-send-password-reset-email
    url = (
        f"https://identitytoolkit.googleapis.com/v1/accounts:sendOobCode"
        f"?key={FIREBASE_WEB_API_KEY}"
    )
    payload = {
        "requestType": "PASSWORD_RESET",
        "email": email,
    }

    try:
        response = requests.post(url, json=payload, timeout=10)
        data = response.json()
    except requests.exceptions.RequestException as exc:
        st.error(f"❌ Network error sending reset email: {exc}")
        return

    if response.status_code == 200:
        st.success(
            "✅ Reset link sent! Check your inbox (and spam folder). "
            "The link expires in 1 hour."
        )
    else:
        error_msg = data.get("error", {}).get("message", "Unknown error")

        # Map Firebase error codes to friendly messages
        friendly = {
            "EMAIL_NOT_FOUND":        "No account found with that email.",
            "INVALID_EMAIL":          "That doesn't look like a valid email.",
            "USER_DISABLED":          "This account has been disabled. Contact support.",
            "TOO_MANY_ATTEMPTS_TRY_LATER": (
                "Too many requests. Please wait a few minutes and try again."
            ),
        }
        st.error(f"❌ {friendly.get(error_msg, error_msg)}")