
"""
app/routes/auth.py

Authentication blueprint: registration, login, logout, profile,
and password reset.
"""

import os
import re
import logging
import hashlib
import hmac

from flask import (
    Blueprint,
    render_template,
    redirect,
    url_for,
    flash,
    request,
    current_app,
)
from flask_login import (
    login_user,
    logout_user,
    login_required,
    current_user,
)
from itsdangerous import URLSafeTimedSerializer, SignatureExpired, BadSignature

from app import db
from app.models import User
from app.services.email_service import send_email_with_attachment


auth_bp = Blueprint("auth", __name__)
logger = logging.getLogger(__name__)

EMAIL_REGEX = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")


# ---------------------------------------------------------
# Password reset helpers
# ---------------------------------------------------------

def get_password_reset_serializer():
    return URLSafeTimedSerializer(
        current_app.config["SECRET_KEY"],
        salt="legalgpt-password-reset",
    )


def _password_fingerprint(user):
    """Return a fingerprint that changes when the password changes."""
    return hashlib.sha256(
        user.password_hash.encode("utf-8")
    ).hexdigest()


def _make_reset_token(user):
    """Create a signed password-reset token."""
    return get_password_reset_serializer().dumps({
        "user_id": user.id,
        "password_fingerprint": _password_fingerprint(user),
    })


def _user_from_reset_token(token):
    """Validate the token and return its user, or None."""
    try:
        data = get_password_reset_serializer().loads(
            token,
            max_age=current_app.config.get(
                "PASSWORD_RESET_TOKEN_MAX_AGE", 1800
            ),
        )
    except (SignatureExpired, BadSignature, TypeError, ValueError):
        return None

    if not isinstance(data, dict):
        return None

    user_id = data.get("user_id")
    fingerprint = data.get("password_fingerprint")

    if user_id is None or not isinstance(fingerprint, str):
        return None

    user = db.session.get(User, user_id)

    if user is None:
        return None

    if not hmac.compare_digest(
        fingerprint,
        _password_fingerprint(user),
    ):
        return None

    return user


# ---------------------------------------------------------
# Home
# ---------------------------------------------------------

@auth_bp.route("/", methods=["GET"])
def index():
    """Render the public landing page."""
    if current_user.is_authenticated:
        return redirect(url_for("legal.dashboard"))

    return render_template("index.html")


# ---------------------------------------------------------
# Registration
# ---------------------------------------------------------

@auth_bp.route("/register", methods=["GET", "POST"])
def register():
    """Handle new user registration."""
    if current_user.is_authenticated:
        return redirect(url_for("legal.dashboard"))

    if request.method == "POST":
        username = request.form.get("username", "").strip()
        email = request.form.get("email", "").strip().lower()
        password = request.form.get("password", "")
        confirm_password = request.form.get("confirm_password", "")

        if not username or not email or not password:
            flash("All fields are required.", "danger")
            return render_template("register.html")

        if len(username) < 3:
            flash(
                "Username must be at least 3 characters long.",
                "danger",
            )
            return render_template("register.html")

        if not EMAIL_REGEX.match(email):
            flash("Please enter a valid email address.", "danger")
            return render_template("register.html")

        if len(password) < 6:
            flash(
                "Password must be at least 6 characters long.",
                "danger",
            )
            return render_template("register.html")

        if password != confirm_password:
            flash("Passwords do not match.", "danger")
            return render_template("register.html")

        if User.query.filter_by(username=username).first():
            flash("Username already taken.", "danger")
            return render_template("register.html")

        if User.query.filter_by(email=email).first():
            flash("Email already registered.", "danger")
            return render_template("register.html")

        user = User(username=username, email=email)
        user.set_password(password)

        # First registered user becomes admin automatically.
        if User.query.count() == 0:
            user.is_admin = True

        db.session.add(user)
        db.session.commit()

        logger.info("New user registered: %s", username)
        flash("Registration successful. Please log in.", "success")

        return redirect(url_for("auth.login"))

    return render_template("register.html")


# ---------------------------------------------------------
# Login
# ---------------------------------------------------------

@auth_bp.route("/login", methods=["GET", "POST"])
def login():
    """Handle user login."""
    if current_user.is_authenticated:
        return redirect(url_for("legal.dashboard"))

    if request.method == "POST":
        username = request.form.get("username", "").strip()
        password = request.form.get("password", "")
        remember = bool(request.form.get("remember"))

        user = User.query.filter(
            (User.username == username)
            | (User.email == username.lower())
        ).first()

        if user is None or not user.check_password(password):
            logger.warning("Failed login attempt for '%s'", username)
            flash("Invalid username or password.", "danger")
            return render_template("login.html")

        if not user.is_active:
            # Deactivated by an admin: credentials may be valid, but the
            # account is suspended. Do not create a session for it.
            logger.warning("Login blocked for deactivated account '%s'", username)
            flash(
                "This account has been deactivated. Please contact an administrator.",
                "danger",
            )
            return render_template("login.html")

        login_user(user, remember=remember)
        logger.info("User logged in: %s", user.username)

        next_page = request.args.get("next")
        return redirect(next_page or url_for("legal.dashboard"))

    return render_template("login.html")


# ---------------------------------------------------------
# Admin registration + admin login
# ---------------------------------------------------------

def _admin_secret_ok(submitted):
    """Constant-time check against ADMIN_SECRET_KEY (unset key never matches)."""
    expected = os.environ.get("ADMIN_SECRET_KEY", "")
    if not expected or not submitted:
        return False
    return hmac.compare_digest(submitted.encode("utf-8"), expected.encode("utf-8"))


@auth_bp.route("/admin/register", methods=["GET", "POST"])
def admin_register():
    """Create an admin account; requires the server-side admin secret key."""
    if current_user.is_authenticated:
        return redirect(url_for("legal.dashboard"))

    if request.method == "POST":
        full_name = request.form.get("full_name", "").strip()
        email = request.form.get("email", "").strip().lower()
        password = request.form.get("password", "")
        confirm_password = request.form.get("confirm_password", "")
        secret = request.form.get("admin_secret_key", "")

        def back(message, status=400):
            flash(message, "danger")
            return render_template("admin_register.html", form=request.form), status

        if not _admin_secret_ok(secret):
            logger.warning("Admin registration rejected: bad secret key (%s)", email)
            return back("Invalid admin secret key.", 403)
        if len(full_name) < 3:
            return back("Full name must be at least 3 characters long.")
        if not EMAIL_REGEX.match(email):
            return back("Please enter a valid email address.")
        if len(password) < 6:
            return back("Password must be at least 6 characters long.")
        if password != confirm_password:
            return back("Passwords do not match.")
        if User.query.filter_by(email=email).first():
            return back("Email already registered.", 409)
        if User.query.filter_by(username=full_name).first():
            return back("That name is already taken. Add a middle initial or number.", 409)

        user = User(username=full_name, email=email)
        user.set_password(password)  # hashed, never stored in plain text
        user.is_admin = True
        db.session.add(user)
        db.session.commit()

        logger.info("Admin account created: %s", email)
        flash("Admin account created. Please log in.", "success")
        return redirect(url_for("auth.admin_login"))

    return render_template("admin_register.html", form={})


@auth_bp.route("/admin/login", methods=["GET", "POST"])
def admin_login():
    """Log in; only accounts with is_admin=True are accepted here."""
    if current_user.is_authenticated:
        return redirect(url_for("legal.dashboard"))

    if request.method == "POST":
        email = request.form.get("email", "").strip().lower()
        password = request.form.get("password", "")
        user = User.query.filter_by(email=email).first()

        if (user is None or not user.is_admin
                or not user.check_password(password)):
            logger.warning("Failed admin login for '%s'", email)
            flash("Invalid admin email or password.", "danger")
            return render_template("admin_login.html"), 401

        if not user.is_active:
            flash("This account has been deactivated.", "danger")
            return render_template("admin_login.html"), 403

        login_user(user)
        logger.info("Admin logged in: %s", user.username)
        return redirect(url_for("legal.admin_panel"))

    return render_template("admin_login.html")


# ---------------------------------------------------------
# Forgot password
# ---------------------------------------------------------

@auth_bp.route("/forgot-password", methods=["GET", "POST"])
def forgot_password():
    """Send a password-reset link to the registered email."""
    if current_user.is_authenticated:
        return redirect(url_for("legal.dashboard"))

    if request.method == "POST":
        email = request.form.get("email", "").strip().lower()
        user = User.query.filter_by(email=email).first()

        # Use the same response whether or not the account exists.
        if user:
            token = _make_reset_token(user)

            reset_path = url_for("auth.reset_password", token=token)
            reset_url = f"{current_app.config['APP_BASE_URL']}{reset_path}"
            body = (
                f"Hello {user.username},\n\n"
                "We received a request to reset your LegalGPT password.\n\n"
                f"Reset your password using this link:\n{reset_url}\n\n"
                "This link expires in 30 minutes and can only be used once.\n"
                "If you did not request this, you can ignore this email."
            )

            sent, _message = send_email_with_attachment(
                user.email,
                "LegalGPT - Password Reset",
                body,
            )

            if not sent:
                logger.error(
                    "Could not send password-reset email for user ID %s",
                    user.id,
                )

        flash(
            "If an account exists for that email, a password "
            "reset link has been sent.",
            "info",
        )
        return redirect(url_for("auth.login"))

    return render_template("forgot_password.html")


# ---------------------------------------------------------
# Reset password
# ---------------------------------------------------------

@auth_bp.route("/reset-password/<token>", methods=["GET", "POST"])
def reset_password(token):
    """Set a new password using a valid, unexpired reset link."""
    if current_user.is_authenticated:
        return redirect(url_for("legal.dashboard"))

    user = _user_from_reset_token(token)

    if user is None:
        flash(
            "This reset link is invalid, expired, or already used. "
            "Please request a new one.",
            "danger",
        )
        return redirect(url_for("auth.forgot_password"))

    if request.method == "POST":
        password = request.form.get("password", "")
        confirm_password = request.form.get("confirm_password", "")

        if len(password) < 6:
            flash(
                "Password must be at least 6 characters long.",
                "danger",
            )
            return render_template("reset_password.html")

        if password != confirm_password:
            flash("Passwords do not match.", "danger")
            return render_template("reset_password.html")

        user.set_password(password)
        db.session.commit()

        logger.info("Password reset successfully for user ID %s", user.id)
        flash(
            "Your password has been reset successfully. Please log in.",
            "success",
        )
        return redirect(url_for("auth.login"))

    return render_template("reset_password.html")


# ---------------------------------------------------------
# Logout
# ---------------------------------------------------------

@auth_bp.route("/logout")
@login_required
def logout():
    """Log the current user out."""
    logger.info("User logged out: %s", current_user.username)

    logout_user()
    flash("You have been logged out.", "info")

    return redirect(url_for("auth.login"))


# ---------------------------------------------------------
# Profile and change password
# ---------------------------------------------------------

@auth_bp.route("/profile", methods=["GET", "POST"])
@login_required
def profile():
    """Display account details and handle password changes."""
    if request.method == "POST":
        current_password = request.form.get("current_password", "")
        new_password = request.form.get("new_password", "")
        confirm_new_password = request.form.get(
            "confirm_new_password", ""
        )

        if not current_user.check_password(current_password):
            flash("Current password is incorrect.", "danger")
            return redirect(url_for("auth.profile"))

        if len(new_password) < 6:
            flash(
                "New password must be at least 6 characters long.",
                "danger",
            )
            return redirect(url_for("auth.profile"))

        if new_password != confirm_new_password:
            flash("New passwords do not match.", "danger")
            return redirect(url_for("auth.profile"))

        current_user.set_password(new_password)
        db.session.commit()

        logger.info(
            "Password changed for user: %s",
            current_user.username,
        )
        flash("Password updated successfully.", "success")

        return redirect(url_for("auth.profile"))

    return render_template("profile.html")
