"""
scripts/smoke_groq_problem_solver.py

REAL-API smoke test for the Problem Solver's optional Groq provider.

Run only when a Groq API key is configured in the environment/.env:

    venv\\Scripts\\python.exe scripts\\smoke_groq_problem_solver.py

It NEVER prints the API key. It reports:
  1. whether Groq is configured for the Problem Solver;
  2. the model that ends up being used (from account listing when
     GROQ_MODEL is empty);
  3. streaming behaviour against the live API (incremental chunks);
  4. the final normalized plan (categories, steps, links), parsed and
     persisted exactly like a browser request.
"""
import json
import sqlite3
import sys

sys.path.insert(0, ".")

from app import create_app
from app.services import problem_service  # noqa: E402
from config import Config  # noqa: E402


def main():
    configured = (
        Config.PROBLEM_SOLVER_PROVIDER == "groq"
        and bool((Config.GROQ_API_KEY or "").strip())
    )
    print("Groq configured for Problem Solver:", configured)
    if not configured:
        print(
            "SKIPPED: PROBLEM_SOLVER_PROVIDER=groq and GROQ_API_KEY must be set. "
            "This smoke test is interactive-only, never part of pytest."
        )
        return 0  # nothing to test without a key

    print("GROQ_MODEL setting:", Config.GROQ_MODEL or "(auto-select)")
    print("provider:", Config.PROBLEM_SOLVER_PROVIDER)

    events = {"start": 0, "token": 0, "error": 0, "done": 0}
    chars = 0
    first_token_at = None
    solved_plan = None
    error_message = None
    solve_id = None

    import re
    import time

    app = create_app()
    client = app.test_client()

    # Register a throwaway user like the browser flow would (real CSRF dance).
    def form_token(path):
        page = client.get(path)
        m = re.search(r'name="csrf_token"[^>]*value="([^"]+)"', page.get_data(as_text=True))
        return m.group(1) if m else None

    username = "groq_smoke_user"
    client.post("/register", data={
        "username": username,
        "email": "groq_smoke@example.com",
        "password": "SmokeTest123",
        "confirm_password": "SmokeTest123",
        "csrf_token": form_token("/register"),
    })
    client.post("/login", data={
        "username": username,
        "password": "SmokeTest123",
        "csrf_token": form_token("/login"),
    })
    page = client.get("/problem-solver")
    token = re.search(r'name="csrf-token" content="([^"]+)"',
                      page.get_data(as_text=True)).group(1)

    payload = {
        "category": "consumer",
        "description": (
            "I ordered a microwave online on 3 March 2026 for Rs 9,400. It arrived "
            "with a cracked door and the vendor refuses to take it back, saying "
            "'damaged on delivery is not covered'. I have photos from the same day "
            "and the courier's delivery scan. I want a refund."
        ),
        "state": "Telangana",
        "key_dates": "delivered 6 Mar 2026",
        "goal": "refund, not replacement",
    }

    t0 = time.time()
    response = client.post(
        "/problem-solver/solve/stream",
        data=json.dumps(payload),
        content_type="application/json",
        headers={"X-CSRFToken": token},
    )
    print("HTTP status:", response.status_code, "| mimetype:", response.mimetype)

    for raw in response.response:
        line = (raw.decode("utf-8") if isinstance(raw, bytes) else raw).strip()
        if not line:
            continue
        try:
            evt = json.loads(line)
        except json.JSONDecodeError:
            print("UNPARSEABLE event line:", line[:200])
            continue
        events[evt["event"]] = events.get(evt["event"], 0) + 1
        if evt["event"] == "token":
            if first_token_at is None:
                first_token_at = time.time() - t0
            chars += len(evt.get("data") or "")
        elif evt["event"] == "done":
            solved_plan = evt["result"]
            solve_id = evt.get("solve_id")
        elif evt["event"] == "error":
            error_message = evt.get("message")

    elapsed = time.time() - t0
    print("elapsed %.1fs | time-to-first-token %.2fs" % (
        elapsed, first_token_at if first_token_at is not None else -1))
    print("events:", events, "| streamed chars:", chars)

    if error_message:
        print("FAILURE MESSAGE:", error_message)
        return 2

    if solved_plan:
        print("category_label:", solved_plan.get("category_label"))
        print("verified_links:", [l["url"] for l in solved_plan.get("verified_links", [])])
        print("situation_overview:", (solved_plan.get("situation_overview") or "")[:160])
        print("steps:", len(solved_plan.get("recommended_steps", [])),
              "| laws:", len(solved_plan.get("applicable_laws", [])),
              "| checklist:", len(solved_plan.get("checklist", [])),
              "| needs_more_info:", solved_plan.get("needs_more_info"))
        print("solve_id:", solve_id)

    # Prove the record landed in the real development database.
    con = sqlite3.connect("instance/legalgpt.db")
    count, latest = con.execute(
        "SELECT COUNT(*), MAX(id) FROM problem_solves WHERE category='consumer'"
    ).fetchone()
    con.close()
    print("problem_solves (consumer) rows in dev DB:", count)

    # Clean the throwaway user + its solves from the development DB.
    con = sqlite3.connect("instance/legalgpt.db")
    uid = con.execute("SELECT id FROM users WHERE username=?", (username,)).fetchone()
    if uid:
        con.execute("DELETE FROM problem_solves WHERE user_id=?", (uid[0],))
        con.execute("DELETE FROM users WHERE id=?", (uid[0],))
        con.commit()
        print("cleaned smoke-test user", uid[0], "from dev DB")
    con.close()

    ok = solved_plan is not None and events["token"] > 1 and solve_id is not None
    print("SMOKE TEST:", "PASSED" if ok else "FAILED")
    return 0 if ok else 2


if __name__ == "__main__":
    sys.exit(main())
