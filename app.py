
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

    if not question or not context:
        return jsonify({
            "error": "Question and context are required."
        }), 400

    api_key = os.environ.get("GROQ_API_KEY")

    if not api_key:
        return jsonify({
            "error": "Groq API key is not configured."
        }), 500

    prompt = f"""Answer using ONLY the approved campus documents below.
Do not invent information.
If the answer is not present, say:
"I couldn't find this in the approved documents, so I won't guess. Please contact the relevant office."

APPROVED DOCUMENTS:
{context}

QUESTION:
{question}

ANSWER:"""

    try:
        client = Groq(api_key=api_key)

        response = client.chat.completions.create(
            model=GROQ_MODEL,
            messages=[
                {
                    "role": "system",
                    "content": "You are a precise Campus AI Assistant. Use only the supplied document context."
                },
                {
                    "role": "user",
                    "content": prompt
                }
            ],
            temperature=0.1,
            max_tokens=500
        )

        answer = response.choices[0].message.content.strip()

        return jsonify({"answer": answer})

    except Exception as e:
        print("Groq API error:", str(e))
        return jsonify({
            "error": "The hosted AI service could not process your request."
        }), 503


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 7860))
    app.run(host="0.0.0.0", port=port, debug=False)

