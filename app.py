import os
import sys
import asyncio
import json

if sys.platform == "win32":
    asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

import streamlit as st
import firebase_admin
from firebase_admin import credentials, auth as firebase_auth
# ── Direct Firestore client (NOT via firebase_admin) ──────────────────────
# firebase_admin.firestore.client() is a SINGLETON — it always returns the
# same internal instance sharing one gRPC channel. When that channel dies
# you get "I/O operation on closed file" and no amount of reinit fixes it.
# google.cloud.firestore.Client() creates a truly independent client with
# its own channel on every call, so it ne
# ver goes stale.
from google.cloud import firestore as gc_firestore
from google.oauth2 import service_account
import importlib
import traceback

KEY_PATH = os.path.join(BASE_DIR, "serviceAccountKey.json")

st.set_page_config(
    page_title="ExamShield AI",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.markdown("""
    <style>
        [data-testid="stSidebarNav"] { display: none !important; }
    </style>
""", unsafe_allow_html=True)

# ─────────────────────────────────────────────
# FIREBASE ADMIN — initialised once for Auth only
# ─────────────────────────────────────────────
@st.cache_resource(show_spinner="🔌 Initialising Firebase…")
def _init_firebase_app():
    if firebase_admin._apps:
        return None
    if not os.path.exists(KEY_PATH):
        return f"serviceAccountKey.json not found at: {KEY_PATH}"
    try:
        cred = credentials.Certificate(KEY_PATH)
        firebase_admin.initialize_app(cred)
        return None
    except Exception as exc:
        return f"Firebase init failed: {exc}"

_fb_err = _init_firebase_app()
if _fb_err:
    st.error(f"❌ {_fb_err}")
    st.stop()

# ─────────────────────────────────────────────
# FIRESTORE CLIENT — fresh independent instance every rerun
#
# WHY NOT firebase_admin.firestore.client():
#   It is a singleton. Every call returns the SAME Python object
#   backed by the SAME gRPC channel. When that channel closes
#   (idle timeout, OS cleanup, etc.) ALL calls fail with
#   "I/O operation on closed file", and reinitialising firebase_admin
#   does NOT help because google-cloud-firestore caches the channel
#   below the firebase-admin layer.
#
# WHY google.cloud.firestore.Client() works:
#   Each call constructs a NEW client object with a NEW gRPC channel.
#   It reads credentials fresh from the service account file so it
#   is always authenticated, and it never shares state with previous
#   clients or with firebase_admin's internal singleton.
# ─────────────────────────────────────────────
def get_db() -> gc_firestore.Client:
    """
    Return a fresh, independent Firestore client for this rerun.
    Never stale — each call opens its own gRPC channel.
    """
    if not os.path.exists(KEY_PATH):
        st.error(f"❌ serviceAccountKey.json not found at: {KEY_PATH}")
        st.stop()
    try:
        with open(KEY_PATH, "r", encoding="utf-8") as f:
            key_info = json.load(f)

        creds   = service_account.Credentials.from_service_account_info(key_info)
        project = key_info.get("project_id")

        return gc_firestore.Client(project=project, credentials=creds)

    except Exception as exc:
        st.error(f"❌ Firestore connection failed: {exc}")
        st.stop()


db = get_db()

# ─────────────────────────────────────────────
# SESSION-STATE DEFAULTS
# ─────────────────────────────────────────────
_SESSION_DEFAULTS: dict = {
    "logged_in":  False,
    "user_email": "",
    "user_role":  "",
    "user_uid":   "",
    "user_name":  "",
}
for _key, _default in _SESSION_DEFAULTS.items():
    if _key not in st.session_state:
        st.session_state[_key] = _default

# ─────────────────────────────────────────────
# LAZY PAGE LOADER
# ─────────────────────────────────────────────
@st.cache_resource(show_spinner=False)
def _load_page(module_name: str):
    try:
        return importlib.import_module(f"_pages_modulus.{module_name}"), None
    except Exception as exc:
        return None, (
            f"Failed to load `_pages_modulus/{module_name}.py`\n\n"
            f"**{type(exc).__name__}:** {exc}\n\n"
            f"```\n{traceback.format_exc()}\n```"
        )


def _get_page(module_name: str):
    module, err = _load_page(module_name)
    if err:
        st.error(f"❌ {err}")
        st.stop()
    return module

# ─────────────────────────────────────────────
# ROUTING
# ─────────────────────────────────────────────
ROLE_MODULE_MAP = {
    "admin":   "admin_page",
    "teacher": "teacher_page",
    "student": "student_page",
}

if not st.session_state.get("logged_in", False):
    login_page = _get_page("login_page")
    login_page.show(db)
else:
    role        = st.session_state.get("user_role", "")
    module_name = ROLE_MODULE_MAP.get(role)

    if module_name:
        page_module = _get_page(module_name)
        page_module.show(db)
    else:
        st.error(f"❌ Unknown role `{role!r}`. Please contact your administrator.")
        if st.button("🔄 Back to Login"):
            st.session_state.clear()
            st.rerun()