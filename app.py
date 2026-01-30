from flask import Flask, request, jsonify
from flask_cors import CORS
from agent_logic import initialize_coach, get_coach_prompt
from langchain_community.chat_message_histories import ChatMessageHistory

app = Flask(__name__)
CORS(app) # This allows your HTML file to talk to this server

# Initialize the AI components globally
llm = initialize_coach()
prompt_template = get_coach_prompt()
chain = prompt_template | llm
history = ChatMessageHistory()

@app.route('/chat', methods=['POST'])
def chat():
    data = request.json
    user_message = data.get("message")

    if not user_message:
        return jsonify({"error": "No message provided"}), 400

    try:
        # Get AI Response using the existing logic
        response = chain.invoke({
            "input": user_message,
            "history": history.messages
        })

        # Save to memory
        history.add_user_message(user_message)
        history.add_ai_message(response.content)

        return jsonify({"response": response.content})

    except Exception as e:
        return jsonify({"response": f"Error: {str(e)}"}), 500

if __name__ == "__main__":
    print("🚀 AI Server running on http://127.0.0.1:5000")
    app.run(debug=True, port=5000)