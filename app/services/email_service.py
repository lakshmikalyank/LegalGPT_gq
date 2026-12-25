"""
app/services/email_service.py

Sends emails with an optional PDF attachment.

Two delivery methods:
  1. Brevo HTTPS API  - used when the BREVO_API_KEY environment variable is
     set. Required on Render's free plan, which blocks SMTP ports
     25/465/587.
  2. SMTP (Gmail etc.) - used when BREVO_API_KEY is not set (fine locally).
"""

import base64
import json
import logging
import os
import re
import smtplib
import urllib.error
import urllib.request
from email.mime.application import MIMEApplication
from email.mime.multipart import MIMEMultipart
from email.mime.text import MIMEText
from email.utils import parseaddr

from flask import current_app

logger = logging.getLogger(__name__)

BREVO_API_URL = "https://api.brevo.com/v3/smtp/email"


def _read_attachment(attachment_path):
    with open(attachment_path, "rb") as f:
        return f.read()


def _redact_secret(text, secret, limit=300):
    """Trim provider error text and make sure an API key can never leak."""
    cleaned = " ".join(str(text or "").split())
    if secret:
        cleaned = cleaned.replace(secret, "[redacted]")
    return cleaned[:limit]


def _parse_brevo_error(exc):
    """Return (raw_detail, provider_message, provider_code) from an HTTPError."""
    raw = exc.read().decode("utf-8", "replace")
    message = ""
    code = ""
    try:
        payload = json.loads(raw)
        if isinstance(payload, dict):
            message = str(payload.get("message") or "")
            code = str(payload.get("code") or "")
    except (TypeError, ValueError):
        message = raw.strip()
    return raw[:1000], message, code


def _extract_ip(message):
    match = re.search(r"IP address\s+([0-9a-fA-F:.]+)", message or "", re.I)
    return match.group(1).rstrip(".,;") if match else None


def _brevo_user_message(status, provider_message, provider_code=""):
    """Map a Brevo API error to an actionable message without leaking secrets."""
    message = provider_message or ""
    lower = message.lower()

    if (
        "authorised_ips" in lower
        or "authorized_ips" in lower
        or "unrecognised ip" in lower
        or "unrecognized ip" in lower
        or (
            "ip address" in lower
            and any(
                marker in lower
                for marker in ("not authori", "not allowed", "whitelist", "allowlist")
            )
        )
    ):
        ip = _extract_ip(message)
        where = f" ({ip})" if ip else ""
        return (
            f"Brevo rejected this server's IP address{where}. Add this IP under "
            "Brevo > Security > Authorised IPs (or turn off IP restriction), "
            "then try again."
        )

    if status == 401:
        return "Brevo rejected the API key. Check BREVO_API_KEY in the server's .env file."

    if "sender" in lower and any(
        marker in lower
        for marker in (
            "not valid", "invalid", "not verified", "unverified",
            "not associated", "not allowed",
        )
    ):
        return (
            "Brevo rejected the sender address. Verify MAIL_DEFAULT_SENDER in "
            "Brevo (Senders & Domains) before sending."
        )

    if status == 403:
        return (
            "Brevo denied the request (HTTP 403). Check the API key permissions "
            "and that MAIL_DEFAULT_SENDER is a verified sender."
        )
    if status == 429:
        return "Brevo rate limit reached. Please wait a moment and try again."
    if status >= 500:
        return f"Brevo is temporarily unavailable (HTTP {status}). Please try again later."
    if message:
        return f"Brevo rejected the email (HTTP {status}): {message[:200]}"
    return (
        "Brevo rejected the email. Check the API key, account status and "
        "verified sender configuration."
    )


def _brevo_sender(sender):
    """Build Brevo's sender object, supporting 'Name <email>' or a plain email."""
    raw = str(sender or "").strip()
    name, address = parseaddr(raw)
    email = (address or raw).strip()
    sender_obj = {"email": email}
    if name.strip():
        sender_obj["name"] = name.strip()
    return sender_obj


def _send_via_brevo(api_key, sender, to_email, subject, body, attachment_bytes, attachment_name):
    payload = {
        "sender": _brevo_sender(sender),
        "to": [{"email": to_email}],
        "subject": subject,
        "textContent": body,
    }
    if attachment_bytes is not None:
        payload["attachment"] = [
            {
                "name": attachment_name or "document.pdf",
                "content": base64.b64encode(attachment_bytes).decode("ascii"),
            }
        ]
    request = urllib.request.Request(
        BREVO_API_URL,
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "api-key": api_key,
            "accept": "application/json",
            "content-type": "application/json",
        },
        method="POST",
    )
    with urllib.request.urlopen(request, timeout=30) as response:
        response.read()


def send_email_with_attachment(to_email, subject, body, attachment_path=None, attachment_name=None):
    """
    Send an email, optionally with a single file attachment.

    Args:
        to_email (str): Recipient email address.
        subject (str): Email subject line.
        body (str): Plain-text email body.
        attachment_path (str, optional): Path to a file to attach.
        attachment_name (str, optional): Filename to use for the attachment.

    Returns:
        tuple[bool, str]: (success, message)
    """
    config = current_app.config

    attachment_bytes = None
    if attachment_path:
        try:
            attachment_bytes = _read_attachment(attachment_path)
        except OSError:
            logger.exception("Failed to read attachment at %s", attachment_path)
            return False, "Could not read the attachment file."

    api_key = (os.environ.get("BREVO_API_KEY") or "").strip()
    if api_key:
        try:
            _send_via_brevo(
                api_key, config["MAIL_DEFAULT_SENDER"], to_email, subject,
                body, attachment_bytes, attachment_name,
            )
        except urllib.error.HTTPError as exc:
            raw_detail, provider_message, provider_code = _parse_brevo_error(exc)
            safe_detail = _redact_secret(raw_detail, api_key)
            safe_message = _redact_secret(provider_message, api_key, limit=300)
            logger.error(
                "Brevo API error %s (%s): %s",
                exc.code, provider_code, safe_detail,
            )
            return False, _brevo_user_message(exc.code, safe_message, provider_code)
        except Exception:
            logger.exception("Failed to send email via Brevo to %s", to_email)
            return False, "Failed to send email. Could not reach the email service."
        logger.info("Email sent via Brevo to %s", to_email)
        return True, "Email sent successfully."

    msg = MIMEMultipart()
    msg["From"] = config["MAIL_DEFAULT_SENDER"]
    msg["To"] = to_email
    msg["Subject"] = subject
    msg.attach(MIMEText(body, "plain"))
    if attachment_bytes is not None:
        name = attachment_name or "document.pdf"
        part = MIMEApplication(attachment_bytes, Name=name)
        part["Content-Disposition"] = f'attachment; filename="{name}"'
        msg.attach(part)

    try:
        # Timeout so an unreachable/blocked SMTP server surfaces as a clean
        # error to the UI instead of hanging the request indefinitely.
        with smtplib.SMTP(config["MAIL_SERVER"], config["MAIL_PORT"], timeout=15) as server:
            if config["MAIL_USE_TLS"]:
                server.starttls()
            server.login(config["MAIL_USERNAME"], config["MAIL_PASSWORD"])
            server.sendmail(config["MAIL_DEFAULT_SENDER"], to_email, msg.as_string())
    except Exception:
        logger.exception("Failed to send email to %s", to_email)
        return False, "Failed to send email. Please check SMTP configuration."

    logger.info("Email sent to %s", to_email)
    return True, "Email sent successfully."


def send_plain_email(to_email, subject, body):
    """Send a plain-text email using the existing SMTP configuration."""
    import smtplib
    from email.mime.text import MIMEText
    from flask import current_app

    config = current_app.config

    try:
        message = MIMEText(body, "plain", "utf-8")
        message["From"] = config["MAIL_DEFAULT_SENDER"]
        message["To"] = to_email
        message["Subject"] = subject

        with smtplib.SMTP(config["MAIL_SERVER"], config["MAIL_PORT"], timeout=15) as server:
            if config["MAIL_USE_TLS"]:
                server.starttls()

            server.login(config["MAIL_USERNAME"], config["MAIL_PASSWORD"])
            server.sendmail(
                config["MAIL_DEFAULT_SENDER"],
                [to_email],
                message.as_string(),
            )

        return True, "Email sent successfully."

    except Exception:
        current_app.logger.exception("Failed to send email.")
        return False, "Failed to send email."
