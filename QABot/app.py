from flask import Flask, render_template, request, jsonify
#from generations.ollama_generation import generate_response
from generations.gemini_generation import main
from src.vectorization import Vectorizer
from src.retrieval import mainretriever

# 1. Initialize Vectorizer with chunks=None since the database already exists
vt = Vectorizer(chunks=None) 
db, graph = vt.create_graph_vectorstore() # Unpack BOTH the db and graph!

# 2. Initialize Retriever
rt = mainretriever()

app = Flask(__name__)

@app.route("/")
def index():
    return render_template("index.html")

@app.route("/ask", methods=["POST"])
def ask():
    # Parse JSON data sent from index.html
    data = request.get_json()
    if not data or "question" not in data:
        return jsonify({"error": "No question provided"}), 400
        
    query = data["question"]
    print(f"User Query: {query}")
    
    # 3. Retrieve Context 
    # Use Topkretriever and pass 'db' (not the tuple!)
    context = rt.Topkretriever(question=query, vector_db=db, TOP_K=5)
    
    # 4. Generate AI Response
    sys_prompt = (
        f"You are a senior advisor of Real estate at Raghava. "
        f"Give answers based on the context below. If the question cannot "
        f"be answered using the context,give me response that you analized in realworld, respond saying 'Please visit our office.'\n\n"
        f"Context:\n{context}\n\n"
        f"User Question: {query}"
    )
    
    # response = generate_response(sys_prompt)
    response = main(sys_prompt)

    # 5. Send results back to index.html
    return jsonify({"query": query, "response": response})

if __name__ == "__main__":
    app.run(debug=True)