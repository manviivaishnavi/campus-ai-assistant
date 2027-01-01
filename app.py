from flask import Flask, request, jsonify, send_from_directory
import requests
import os

app = Flask(__name__)

HF_API_URL = "https://router.huggingface.co/v1/chat/completions"
HF_MODEL = "meta-llama/Llama-3.2-3B-Instruct"


@app.route("/")
def home():
    return send_from_directory(
        os.path.dirname(os.path.abspath(__file__)),
        "index.html"
    )


@app.route("/api/document")
def document():
    # No default campus document file is currently configured.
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

    token = os.environ.get("HF_TOKEN")

    if not token:
        return jsonify({
            "error": "Hugging Face API token is not configured."
        }), 500

    prompt = f"""Answer using ONLY the campus documents below.
Do not invent information.
If the answer is not present, say so.

DOCUMENTS:
{context}

QUESTION:
{question}

ANSWER:"""

    try:
        response = requests.post(
            HF_API_URL,
            headers={
                "Authorization": f"Bearer {token}",
                "Content-Type": "application/json"
            },
            json={
                "model": HF_MODEL,
                "messages": [
                    {"role": "user", "content": prompt}
                ],
                "temperature": 0.1,
                "max_tokens": 500
            },
            timeout=120
        )

        response.raise_for_status()
        result = response.json()

        answer = result["choices"][0]["message"]["content"].strip()

        return jsonify({"answer": answer})

    except requests.exceptions.RequestException as e:
        print("Hugging Face API error:", str(e))
        return jsonify({
            "error": "The hosted AI service could not process your request."
        }), 503

    except (KeyError, IndexError, TypeError, ValueError) as e:
        print("Unexpected API response:", str(e))
        return jsonify({
            "error": "Unexpected response from the AI service."
        }), 502


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 7860))
    app.run(host="0.0.0.0", port=port, debug=False)
