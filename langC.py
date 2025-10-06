import os
import gradio as gr
from dotenv import load_dotenv
from langchain_experimental.sql import SQLDatabaseChain   # ✅ Correct import
from langchain_community.utilities import SQLDatabase
from langchain_ollama import OllamaLLM

# Load environment variables from .env
load_dotenv()

# PostgreSQL connection string from .env
DATABASE_URL = f"postgresql://{os.getenv('DB_USER')}:{os.getenv('DB_PASSWORD')}@{os.getenv('DB_HOST')}:{os.getenv('DB_PORT')}/{os.getenv('DB_NAME')}"

# Connect to Postgres
db = SQLDatabase.from_uri(DATABASE_URL)

# Initialize Ollama LLM
llm = OllamaLLM(
    model=os.getenv('OLLAMA_MODEL', 'llama3.2'),
    base_url=os.getenv('OLLAMA_URL', 'http://localhost:11434'),
    temperature=0
)

# SQL Database Chain (instead of agent)
db_chain = SQLDatabaseChain.from_llm(llm, db, verbose=True, return_direct=True)


# ✅ Check Ollama is running
def check_ollama():
    try:
        test_response = llm.invoke("test")
        return True
    except Exception:
        return False


# ✅ Main chat function
def chat(message, history):
    if not message.strip():
        return "Please enter a question."

    if not check_ollama():
        return "❌ Ollama is not running!\n\nPlease start Ollama:\n1. Open terminal\n2. Run: ollama serve\n3. Try again"

    try:
        prompt = f"""
        You are an SQL assistant.
        Convert the following natural language question into SQL (PostgreSQL) if needed,
        execute it on the database, and return the clean final answer.

        Question: {message}
        """

        response = db_chain.run(prompt)

        if not response.strip():
            return "⚠️ I couldn't generate a proper response. Please rephrase your question."

        return response

    except Exception as e:
        error_msg = str(e)
        if "timeout" in error_msg.lower():
            return "⏱️ Request timed out. Try again."
        elif "connection" in error_msg.lower():
            return "❌ Connection error. Check database or Ollama."
        else:
            return f"⚠️ Error: {error_msg}"


# ✅ Gradio UI
with gr.Blocks(theme=gr.themes.Soft(), title="Database Chatbot") as app:

    gr.Markdown("# 💬 Database Chatbot\n### Ask questions about your PostgreSQL database")

    with gr.Row():
        status_text = gr.Markdown("**Status:** Checking...")

    chatbot = gr.Chatbot(height=400, type="messages")
    msg = gr.Textbox(label="Your Question", placeholder="Example: How many products are there?", lines=2)

    with gr.Row():
        submit = gr.Button("Send 📤", variant="primary", size="lg")
        clear = gr.Button("Clear 🗑️", variant="secondary")

    gr.Markdown("### 📝 Example Questions:")
    gr.Examples([
        "How many employees joined after 2015?",
        "List all product names and prices",
        "What is the average salary?",
        "Show all customers from Dhaka",
        "Which orders were placed in 2023?"
    ], inputs=msg)

    gr.Markdown("---\n**Tips:**\n- Make sure Ollama is running: `ollama serve`\n- Be specific with your questions\n")

    def respond(message, chat_history):
        if not message.strip():
            return "", chat_history
        bot_message = chat(message, chat_history)
        chat_history.append({"role": "user", "content": message})
        chat_history.append({"role": "assistant", "content": bot_message})
        return "", chat_history

    def update_status():
        if check_ollama():
            return "**Status:** ✅ Ollama is running | Database connected"
        else:
            return "**Status:** ❌ Ollama is NOT running - Start it with: `ollama serve`"

    app.load(update_status, None, status_text)
    submit.click(respond, [msg, chatbot], [msg, chatbot])
    msg.submit(respond, [msg, chatbot], [msg, chatbot])
    clear.click(lambda: [], None, chatbot)


# ✅ Run App
if __name__ == "__main__":
    print("=" * 60)
    print("🚀 Starting Database Chatbot...")
    print("=" * 60)

    if check_ollama():
        print("✅ Ollama is running")
    else:
        print("❌ WARNING: Ollama is NOT running! Run: ollama serve")

    print(f"\n📊 Database: {os.getenv('DB_NAME')}")
    print(f"🤖 Model: {os.getenv('OLLAMA_MODEL', 'llama3.2')}")

    try:
        tables = db.get_usable_table_names()
        print(f"📁 Tables: {', '.join(tables)}")
    except:
        print("⚠️ Could not fetch tables")

    print("\n🌐 Open: http://localhost:7860\n")
    app.launch(server_port=7860, inbrowser=True, show_error=True)
