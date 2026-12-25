"""
tests/test_admin.py

Admin management coverage: account activation/deactivation (login block +
live session invalidation), last-admin safeguards, server-side
permission enforcement, audit-trail rows, and user search.
"""

from app import db
from app.models import AdminLog, User
from app.routes.legal import _would_leave_no_active_admin


def _register(client, username, email):
    return client.post(
        "/register",
        data={
            "username": username,
            "email": email,
            "password": "password123",
            "confirm_password": "password123",
        },
    )


def _login(client, username):
    return client.post(
        "/login", data={"username": username, "password": "password123"}
    )


def _admin_client(app, username="admin1", email="admin1@example.com"):
    """A separate client for a freshly registered, logged-in admin.

    The first user registered in a fresh test database becomes admin
    automatically (auth.py bootstrap).
    """
    admin = app.test_client()
    _register(admin, username, email)
    _login(admin, username)
    return admin


def _user_id(app, username):
    with app.app_context():
        return User.query.filter_by(username=username).first().id


def _make_second_user_client(app, username, email):
    """A separate client for a newly registered, logged-in user."""
    other = app.test_client()
    _register(other, username, email)
    _login(other, username)
    return other


# ---------------------------------------------------------------------------
# Deactivation: login block
# ---------------------------------------------------------------------------

def test_deactivated_user_cannot_log_in(app):
    admin = _admin_client(app)  # first user -> admin

    target = app.test_client()
    _register(target, "bob", "bob@example.com")
    target.get("/logout")

    bob_id = _user_id(app, "bob")
    response = admin.post(f"/admin/users/{bob_id}/toggle-status")
    assert response.status_code == 200
    assert response.get_json()["active"] is False

    # Correct password is no longer enough — the account is suspended.
    login = _login(target, "bob")
    assert login.status_code == 200
    assert b"deactivated" in login.data.lower()

    # And they are still logged out.
    assert target.get("/dashboard").status_code == 302


def test_reactivation_restores_login(app):
    admin = _admin_client(app)

    target = app.test_client()
    _register(target, "carol", "carol@example.com")
    target.get("/logout")

    carol_id = _user_id(app, "carol")
    assert admin.post(f"/admin/users/{carol_id}/toggle-status").get_json()["active"] is False
    assert b"deactivated" in _login(target, "carol").data.lower()

    assert admin.post(f"/admin/users/{carol_id}/toggle-status").get_json()["active"] is True
    _login(target, "carol")
    assert target.get("/dashboard").status_code == 200


# ---------------------------------------------------------------------------
# Deactivation: existing session is invalidated immediately
# ---------------------------------------------------------------------------

def test_deactivating_user_invalidates_their_live_session(app):
    admin = _admin_client(app)

    user_client = _make_second_user_client(app, "dave", "dave@example.com")
    assert user_client.get("/dashboard").status_code == 200  # session works

    dave_id = _user_id(app, "dave")
    assert admin.post(f"/admin/users/{dave_id}/toggle-status").status_code == 200

    # The cookie is still present, but the user loader resolves it to
    # None, so protected routes treat the request as anonymous.
    follow_up = user_client.get("/dashboard")
    assert follow_up.status_code == 302
    assert "/login" in follow_up.headers["Location"]

    # Reactivation brings the very same session back without re-login.
    admin.post(f"/admin/users/{dave_id}/toggle-status")
    assert user_client.get("/dashboard").status_code == 200


def test_deactivated_admin_loses_admin_access(app):
    admin = _admin_client(app)

    second_admin = _make_second_user_client(app, "admin2", "admin2@example.com")
    with app.app_context():
        admin2_id = User.query.filter_by(username="admin2").first().id
        user = db.session.get(User, admin2_id)
        user.is_admin = True
        db.session.commit()

    assert second_admin.get("/admin").status_code == 200

    admin.post(f"/admin/users/{admin2_id}/toggle-status")
    assert second_admin.get("/admin").status_code == 302


# ---------------------------------------------------------------------------
# Toggle-status validation
# ---------------------------------------------------------------------------

def test_admin_cannot_deactivate_own_account(app):
    client = _admin_client(app)
    admin_id = _user_id(app, "admin1")

    response = client.post(f"/admin/users/{admin_id}/toggle-status")
    assert response.status_code == 400
    assert b"own account" in response.data


def test_toggle_status_unknown_user_returns_404(app):
    client = _admin_client(app)

    response = client.post("/admin/users/999999/toggle-status")
    assert response.status_code == 404


def test_toggle_status_requires_admin(app):
    admin = _admin_client(app)
    regular = _make_second_user_client(app, "eve", "eve@example.com")
    eve_id = _user_id(app, "eve")

    assert regular.post(f"/admin/users/{eve_id}/toggle-status").status_code == 403
    assert regular.get("/admin").status_code == 403
    assert regular.get("/api/admin/chat-history").status_code == 403


# ---------------------------------------------------------------------------
# Last-admin safeguards
# ---------------------------------------------------------------------------

def test_last_admin_guard_helper_logic(app):
    """Direct unit coverage of the guard the routes rely on."""
    with app.app_context():
        a = User(username="a", email="a@x.com", password_hash="h",
                 is_admin=True, active=True)
        b = User(username="b", email="b@x.com", password_hash="h",
                 is_admin=True, active=True)
        db.session.add_all([a, b])
        db.session.commit()

        # Another active admin (a) would remain -> safe.
        assert _would_leave_no_active_admin(b.id, b) is False

        # Deactivating the other admin makes b the last active admin.
        a.active = False
        db.session.commit()
        assert _would_leave_no_active_admin(b.id, b) is True

        # A regular user is never protected by this guard.
        b.is_admin = False
        db.session.commit()
        assert _would_leave_no_active_admin(b.id, b) is False


def test_cannot_demote_the_only_active_admin(app):
    """The self-block stops the sole active admin from removing their
    own admin status (the route-level last-admin guard's HTTP-reachable
    protection)."""
    client = _admin_client(app)
    admin_id = _user_id(app, "admin1")

    response = client.post(f"/admin/users/{admin_id}/toggle-admin")
    assert response.status_code == 400

    with app.app_context():
        assert db.session.get(User, admin_id).is_admin is True


def test_second_admin_can_be_demoted_while_first_remains(app):
    admin = _admin_client(app)
    _make_second_user_client(app, "admin2", "admin2@example.com")

    with app.app_context():
        admin2_id = User.query.filter_by(username="admin2").first().id
        user = db.session.get(User, admin2_id)
        user.is_admin = True
        db.session.commit()

    response = admin.post(f"/admin/users/{admin2_id}/toggle-admin")
    assert response.status_code == 200
    assert response.get_json()["is_admin"] is False

    with app.app_context():
        assert db.session.get(User, admin2_id).is_admin is False


# ---------------------------------------------------------------------------
# Audit trail
# ---------------------------------------------------------------------------

def test_role_change_writes_audit_row(app):
    admin = _admin_client(app)
    _make_second_user_client(app, "frank", "frank@example.com")

    with app.app_context():
        frank_id = User.query.filter_by(username="frank").first().id

    admin.post(f"/admin/users/{frank_id}/toggle-admin")

    with app.app_context():
        log = AdminLog.query.filter_by(action="user.role_change").first()
        assert log is not None
        assert log.admin_username == "admin1"
        assert log.target == "frank"
        assert "user -> admin" in (log.detail or "")


def test_status_change_and_delete_write_audit_rows(app):
    admin = _admin_client(app)
    _make_second_user_client(app, "grace", "grace@example.com")
    _make_second_user_client(app, "heidi", "heidi@example.com")

    with app.app_context():
        grace_id = User.query.filter_by(username="grace").first().id
        heidi_id = User.query.filter_by(username="heidi").first().id

    admin.post(f"/admin/users/{grace_id}/toggle-status")
    admin.post(f"/admin/users/{grace_id}/toggle-status")  # reactivate
    admin.post(f"/admin/users/{heidi_id}/delete")

    with app.app_context():
        status_logs = AdminLog.query.filter_by(
            action="user.status_change", target="grace"
        ).all()
        assert len(status_logs) == 2
        assert status_logs[0].detail == "active -> inactive"
        assert status_logs[1].detail == "inactive -> active"

        delete_log = AdminLog.query.filter_by(
            action="user.delete", target="heidi"
        ).first()
        assert delete_log is not None


def test_advocate_crud_and_chat_view_write_audit_rows(app):
    admin = _admin_client(app)

    created = admin.post(
        "/admin/advocates",
        data={
            "name": "Audit Test Advocate",
            "city": "Pune",
            "specialization": "Tax Law",
            "experience_years": "5",
            "rating": "4.0",
        },
    )
    advocate_id = created.get_json()["id"]

    admin.post(
        f"/admin/advocates/{advocate_id}/update",
        data={
            "name": "Audit Test Advocate",
            "city": "Pune",
            "specialization": "Tax Law",
            "experience_years": "6",
            "rating": "4.2",
        },
    )
    admin.post(f"/admin/advocates/{advocate_id}/delete")
    admin.get("/api/admin/chat-history")

    with app.app_context():
        actions = [log.action for log in AdminLog.query.all()]
        assert "advocate.create" in actions
        assert "advocate.update" in actions
        assert "advocate.delete" in actions
        assert "chat_history.view" in actions


def test_failed_validation_writes_no_audit_row(app):
    admin = _admin_client(app)
    _make_second_user_client(app, "ivan", "ivan@example.com")

    with app.app_context():
        ivan_id = User.query.filter_by(username="ivan").first().id

    # Missing required advocate fields -> 400, nothing logged.
    admin.post("/admin/advocates", data={"name": "X"})

    with app.app_context():
        assert AdminLog.query.filter_by(action="advocate.create").count() == 0
        assert AdminLog.query.filter_by(action="user.status_change").count() == 0
        assert ivan_id  # ivan untouched


# ---------------------------------------------------------------------------
# User search + panel content
# ---------------------------------------------------------------------------

def test_admin_search_filters_users(app):
    admin = _admin_client(app)

    with app.app_context():
        db.session.add_all(
            [
                User(username="charlie", email="charlie@example.com",
                     password_hash="x", is_admin=False, active=True),
                User(username="david", email="other@domain.com",
                     password_hash="x", is_admin=False, active=True),
            ]
        )
        db.session.commit()

    by_username = admin.get("/admin?q=char").get_data(as_text=True)
    assert "charlie" in by_username
    assert "david" not in by_username

    # Case-insensitive substring match over email too.
    by_email = admin.get("/admin?q=OTHER@Domain").get_data(as_text=True)
    assert "david" in by_email
    assert "charlie" not in by_email

    # No match -> friendly empty state, not an error.
    empty = admin.get("/admin?q=zzz_no_such_user").get_data(as_text=True)
    assert "No users match" in empty

    # Clearing the filter shows everyone again.
    everything = admin.get("/admin").get_data(as_text=True)
    assert "charlie" in everything and "david" in everything


def test_admin_panel_shows_status_and_audit_sections(app):
    admin = _admin_client(app)
    _make_second_user_client(app, "judy", "judy@example.com")

    with app.app_context():
        judy_id = User.query.filter_by(username="judy").first().id
    admin.post(f"/admin/users/{judy_id}/toggle-status")

    html = admin.get("/admin").get_data(as_text=True)
    assert "Recent Admin Activity" in html
    assert "user.status_change" in html
    assert "Inactive" in html  # judy's status badge
    assert "toggle-status-btn" in html
