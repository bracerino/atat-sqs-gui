"""Short feedback questionnaire, opened from the header and e-mailed via Gmail SMTP.

Credentials are read from st.secrets (never from the repository):

    [email]
    sender = "sender@gmail.com"          # Gmail account owning the App Password
    app_password = "xxxx xxxx xxxx xxxx"  # Google Account -> App passwords
    recipient = "inbox@example.com"       # where responses are delivered

Locally they live in .streamlit/secrets.toml (git-ignored); on Streamlit
Community Cloud in the app's Settings -> Secrets.
"""

import re
import smtplib
from datetime import datetime, timezone
from email.message import EmailMessage

import streamlit as st

USAGE_ATAT = "Preparing input files to create SQS with ATAT"
USAGE_OTHER = "Other"

MAX_SHORT = 200
MAX_TEXT = 3000
OPTIONAL = ":orange-badge[optional]"
EMAIL_RE = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")


REQUIRED_KEYS = ("sender", "app_password", "recipient")


def _email_config_problem():
    """Why the e-mail secrets are unusable (names only, never values), or None."""
    try:
        top_level = list(st.secrets.keys())
    except Exception as exc:
        return ("no secrets were found for this app, or the Secrets box contains a "
                f"syntax error ({type(exc).__name__})")
    if "email" not in top_level:
        found = ", ".join(top_level) if top_level else "none"
        return f"no [email] section found (top-level entries found: {found})"
    cfg = st.secrets["email"]
    if not hasattr(cfg, "get"):
        return "'email' is not a section: start the block with the line [email]"
    missing = [k for k in REQUIRED_KEYS if not cfg.get(k)]
    if missing:
        return "missing or empty in [email]: " + ", ".join(missing)
    return None


def _email_config():
    return None if _email_config_problem() else st.secrets["email"]


def _send(answers: dict, reply_to: str | None):
    cfg = _email_config()
    msg = EmailMessage()
    msg["Subject"] = "SimplySQS feedback: " + (answers.get("Name") or "anonymous")
    msg["From"] = cfg["sender"]
    msg["To"] = cfg["recipient"]
    if reply_to:
        msg["Reply-To"] = reply_to
    body = "\n".join(f"{k}:\n  {v or '-'}\n" for k, v in answers.items())
    msg.set_content(body)
    with smtplib.SMTP_SSL("smtp.gmail.com", 465, timeout=20) as server:
        server.login(cfg["sender"], cfg["app_password"])
        server.send_message(msg)


@st.dialog("📝 Help us improve SimplySQS")
def _feedback_dialog():
    if st.session_state.get("feedback_sent"):
        st.success("Thank you, your feedback was already sent! 🙏")
        return

    st.markdown(
        "Your feedback **will help us a lot** to learn who uses SimplySQS "
        "and how to improve it. 🙏"
    )

    name_col, email_col = st.columns(2)
    with name_col:
        name = st.text_input("Name *", max_chars=MAX_SHORT, key="fb_name")
    with email_col:
        email = st.text_input(f"E-mail {OPTIONAL}", max_chars=MAX_SHORT, key="fb_email")
    institution = st.text_input("Institution *", max_chars=MAX_SHORT,
                                key="fb_institution")
    usage = st.radio(
        "How do you use the app?",
        [USAGE_ATAT, USAGE_OTHER],
        index=0,
        key="fb_usage",
    )
    comments = st.text_area(
        "Please describe how you use it" if usage == USAGE_OTHER
        else f"Comments, ideas or feature requests {OPTIONAL}",
        max_chars=MAX_TEXT,
        key="fb_comments",
    )

    if st.button("Send", type="primary", width="stretch"):
        email = email.strip()
        if not name.strip() or not institution.strip():
            st.warning("Please fill in your name and institution.")
            return
        if usage == USAGE_OTHER and not comments.strip():
            st.warning("Please briefly describe how you use the app.")
            return
        if email and not EMAIL_RE.match(email):
            st.warning("The e-mail address does not look valid.")
            return
        problem = _email_config_problem()
        if problem:
            st.error(f"Feedback sending is not configured on this installation: {problem}.")
            return

        answers = {
            "Name": name.strip(),
            "Institution": institution.strip(),
            "Usage": usage,
            "Comments": comments.strip(),
            "E-mail": email,
            "Submitted (UTC)": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M"),
        }
        try:
            with st.spinner("Sending..."):
                _send(answers, reply_to=email or None)
        except Exception:
            st.error("Sorry, sending failed. Please try again later.")
            return
        st.session_state.feedback_sent = True
        st.success("Thank you for your feedback! 🙏")


_BUTTON_CSS = """
<style>
/* a glow about once every 15 s, still the rest of the time */
@keyframes fb-pulse {
    0%   { box-shadow: 0 0 0 0 rgba(37, 99, 235, 0.7); }
    7%   { box-shadow: 0 0 0 14px rgba(37, 99, 235, 0); }
    100% { box-shadow: 0 0 0 0 rgba(37, 99, 235, 0); }
}
.st-key-__KEY__ button {
    background: linear-gradient(135deg, #2E86C1, #1E3D7B) !important;
    border: 1px solid #dbe3f0 !important;
    color: #ffffff !important;
    border-radius: 999px !important;
    padding: 0.45rem 1.2rem !important;
    animation: fb-pulse 15s ease-out infinite;
}
.st-key-__KEY__ button:hover {
    background: linear-gradient(135deg, #1E3D7B, #142954) !important;
}
.st-key-__KEY__ button p {
    font-size: 1.02rem !important;
    font-weight: 700 !important;
}
</style>
"""


def render_feedback_button(key: str = "open_feedback"):
    sent = st.session_state.get("feedback_sent")
    if not sent:
        st.html(_BUTTON_CSS.replace("__KEY__", key))
    label = "✅ Feedback sent, thank you!" if sent else "📝 Give us your feedback"
    if st.button(label, key=key, type="primary"):
        _feedback_dialog()
