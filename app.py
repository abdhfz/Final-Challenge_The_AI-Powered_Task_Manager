from flask import Flask, request, jsonify, send_from_directory
from datetime import datetime, timezone
import os, json, traceback

# OpenAI SDK (pip install openai)
from openai import OpenAI

app = Flask(__name__)

# --------------------------
# In-memory storage
# --------------------------
TASKS = []
NEXT_ID = 1


def _now_iso():
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def _find_task(task_id: int):
    return next((t for t in TASKS if t["id"] == task_id), None)


# --------------------------
# CORS (allow file:// frontend)
# --------------------------
@app.after_request
def add_cors_headers(response):
    response.headers["Access-Control-Allow-Origin"] = "*"
    response.headers["Access-Control-Allow-Methods"] = "GET,POST,PUT,DELETE,OPTIONS"
    response.headers["Access-Control-Allow-Headers"] = "Content-Type"
    return response


# --------------------------
# Health / Preflight
# --------------------------
@app.route("/health", methods=["GET"])
def health():
    return jsonify({"status": "ok"})


@app.route("/tasks", methods=["OPTIONS"])
@app.route("/tasks/<int:task_id>", methods=["OPTIONS"])
@app.route("/tasks/<int:task_id>/complete", methods=["OPTIONS"])
def options(task_id=None):
    return ("", 204)


# --------------------------
# REST: Tasks
# --------------------------
@app.route("/tasks", methods=["POST"])
def create_task():
    global NEXT_ID
    data = request.get_json(silent=True) or {}
    description = (data.get("description") or "").strip()
    if not description:
        return jsonify({"error": "description is required"}), 400

    task = {
        "id": NEXT_ID,
        "description": description,
        "completed": False,
        "created_at": _now_iso(),
    }
    TASKS.append(task)
    NEXT_ID += 1
    return jsonify(task), 201


@app.route("/tasks", methods=["GET"])
def list_tasks():
    # newest first
    return jsonify(sorted(TASKS, key=lambda t: t["id"], reverse=True))


@app.route("/tasks/<int:task_id>/complete", methods=["PUT"])
def complete_task(task_id: int):
    task = _find_task(task_id)
    if not task:
        return jsonify({"error": "task not found"}), 404
    task["completed"] = True
    return jsonify(task)


@app.route("/tasks/<int:task_id>", methods=["DELETE"])
def delete_task(task_id: int):
    idx = next((i for i, t in enumerate(TASKS) if t["id"] == task_id), None)
    if idx is None:
        return jsonify({"error": "task not found"}), 404
    TASKS.pop(idx)
    return ("", 204)


# --------------------------
# AI: Natural language → function call JSON
# --------------------------

SYSTEM_PROMPT = """You are an AI assistant for a To-Do List application. Your ONLY job is to translate the user's natural-language request into EXACTLY ONE of the following function calls, formatted as strict JSON with keys "function" and "parameters":

Functions you can call:
- addTask(description: string)
- viewTasks()
- completeTask(task_id: int)
- deleteTask(task_id: int)

Rules:
1) Output ONLY the JSON object (no extra text, no backticks).
2) For add requests, require a non-empty description string.
3) For complete/delete requests, extract the task number from the user's text. Accept forms like "task 3", "#3", "3rd", "third", "number 3". Map ordinals one..ten → 1..10. If a number cannot be found, default to:
   {"function": "viewTasks", "parameters": {}}
4) For requests to show/list/view tasks, call viewTasks with empty parameters.
5) If the user's request matches none of the above categories, default to viewTasks.
"""

MODEL_CANDIDATES = [
    "gpt-4o-mini",
    "gpt-4o",
    "gpt-3.5-turbo"
]

@app.route("/ai/parse", methods=["POST"])
def ai_parse():
    """
    Body: { "message": "<user text>" }
    Returns: { "function": "...", "parameters": {...} }
    """
    data = request.get_json(silent=True) or {}
    user_text = (data.get("message") or "").strip()
    if not user_text:
        return jsonify({"error": "message is required"}), 400

    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        return jsonify({"error": "OPENAI_API_KEY not set"}), 500

    try:
        client = OpenAI(api_key=api_key)

        last_err = None
        for model in MODEL_CANDIDATES:
            try:
                resp = client.chat.completions.create(
                    model=model,
                    temperature=0,
                    messages=[
                        {"role": "system", "content": SYSTEM_PROMPT},
                        {"role": "user", "content": user_text},
                    ],
                )
                text = (resp.choices[0].message.content or "").strip()
                result = json.loads(text)
                if not isinstance(result, dict) or "function" not in result or "parameters" not in result:
                    return jsonify({"error": f"Model {model} returned invalid JSON"}), 500
                return jsonify(result)
            except Exception as m_err:
                last_err = m_err  # try next model

        return jsonify({"error": f"All model attempts failed: {last_err}"}), 500

    except Exception as e:
        traceback.print_exc()
        return jsonify({"error": f"AI parse failed: {e}"}), 500


# --------------------------
# Serve frontend at "/"
# --------------------------
@app.route("/")
def root():
    return send_from_directory(".", "index.html")

@app.route("/<path:path>")
def static_proxy(path):
    return send_from_directory(".", path)


# --------------------------
# Main
# --------------------------
if __name__ == "__main__":
    app.run(debug=True)
