from flask import Flask, request, jsonify, send_from_directory
from groq import Groq
import os

app = Flask(__name__)

GROQ_MODEL = "openai/gpt-oss-20b"


@app.route("/")
def home():
    return send_from_directory(
        os.path.dirname(os.path.abspath(__file__)),
        "index.html"
    )


@app.route("/api/document")
def document():
    return jsonify({"title": "", "text": ""})


@app.route("/api/ask", methods=["POST"])
def ask():
    data = request.get_json(silent=True) or {}

    question = data.get("question", "").strip()
    context = data.get("context", "").strip()

    if not question:
        return jsonify({
            "error": "Please enter a question."
        }), 400

    api_key = os.environ.get("GROQ_API_KEY")

    if not api_key:
        return jsonify({
            "error": "Groq API key is not configured."
        }), 500

    system_prompt = """
You are Campus AI Assistant, a helpful and intelligent AI assistant.

You support TWO types of questions:

1. CAMPUS AND INSTITUTIONAL QUESTIONS:
- When the user asks about campus-specific information,
  use the supplied approved document context.
- Do not invent institutional facts, statistics,
  staff details, facilities, policies or contact information.
- If the required campus information is not present
  in the supplied context, respond:
  "I couldn't find this in the approved documents,
  so I won't guess. Please contact the relevant office."

2. GENERAL KNOWLEDGE QUESTIONS:
- Answer general questions using your own knowledge.
- Help with education, technology, programming,
  science, explanations, study guidance and everyday topics.
- Give clear, useful and accurate explanations.
- Do not unnecessarily restrict general answers
  to the campus documents.

IMPORTANT:
- Identify whether the question is about the institution
  or a general topic.
- Never use general model knowledge to invent
  campus-specific facts.
- If the user asks a mixed question, use document
  information for campus facts and general knowledge
  for the remaining explanation.
- Be friendly, clear and concise.
"""

    user_prompt = f"""
APPROVED CAMPUS DOCUMENT CONTEXT:

{context if context else "No campus document context was supplied."}

USER QUESTION:

{question}

Answer according to your instructions.
"""

    try:
        client = Groq(api_key=api_key)

        response = client.chat.completions.create(
            model=GROQ_MODEL,
            messages=[
                {
                    "role": "system",
                    "content": system_prompt
                },
                {
                    "role": "user",
                    "content": user_prompt
                }
            ],
            temperature=0.3,
            max_tokens=700
        )

        answer = response.choices[0].message.content.strip()

        return jsonify({
            "answer": answer
        })

    except Exception as e:
        print("Groq API error:", str(e))

        return jsonify({
            "error": "The hosted AI service could not process your request."
        }), 503


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 7860))
    app.run(host="0.0.0.0", port=port, debug=False)
