from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
import os
from pathlib import Path
from langchain_community.retrievers import TFIDFRetriever
import pickle
from langchain_community.graph_vectorstores import CassandraGraphVectorStore
from sklearn.metrics.pairwise import cosine_similarity
import networkx as nx



EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"

embeddings = HuggingFaceEmbeddings(
    model_name = EMBEDDING_MODEL
)

class Vectorizer:
   
    def __init__(self, chunks, model_name="sentence-transformers/all-MiniLM-L6-v2"):
        # Save chunks and initialize your embedding model on the class
        self.chunks = chunks
        self.embeddings = HuggingFaceEmbeddings(model_name=model_name)

    def dense_vector(self):
        CHROMA_DIR = "dense_db"
        if Path(CHROMA_DIR).exists():
            print("Using Existing Dense Db ...")
            db = Chroma(
                persist_directory=CHROMA_DIR,
                embedding_function=embeddings
            )

        else:
            print("Ctreating New Dense DB...")
            db = Chroma.from_documents(
                self.chunks,
                embeddings,
                persist_directory=CHROMA_DIR
            )

        print("Dense Chroma DB is created Sucessfully!")
        return db
    
    def sparse_vector(self):
        retriever = TFIDFRetriever.from_documents(self.chunks)
        with open("tfidf_retriever.pkl", "wb") as f:
            pickle.dump(retriever, f)
            print("Sparse Vector Db created Sucessfully!")


    def create_graph_vectorstore(self, threshold=0.5):
        GRAPH_PATH = "graph.pkl"
        VECTOR_DB_PATH = "dense_db"
        
        os.makedirs(VECTOR_DB_PATH, exist_ok=True)

        # 1. Load existing databases if they exist
        if os.path.exists(GRAPH_PATH):
            vector_store = Chroma(
                persist_directory=VECTOR_DB_PATH,
                embedding_function=self.embeddings  # Fix: Added self.
            )

            with open(GRAPH_PATH, "rb") as file:
                graph = pickle.load(file)

            print("Graph vector store loaded successfully.")
            return vector_store, graph

        # 2. Guardrail to prevent running if chunks are missing
        if not self.chunks:
            raise ValueError(
                "Error: self.chunks is empty or None! "
                "Ensure that your chunking method returned a valid list of documents in your test file."
            )

        # 3. Create vector database
        db = Chroma.from_documents(
            documents=self.chunks,
            embedding=self.embeddings,  # Fix: Added self.
            persist_directory=VECTOR_DB_PATH
        )

        # 4. Create Graph Structure
        graph = nx.Graph()

        # Extract text content and calculate embeddings
        texts = [chunk.page_content for chunk in self.chunks]
        vectors = self.embeddings.embed_documents(texts)  # Fix: Added self.

        # Add nodes
        for i, chunk in enumerate(self.chunks):
            graph.add_node(
                i,
                text=chunk.page_content,
                metadata=chunk.metadata
            )

        # Add similarity edges
        for i in range(len(self.chunks)):
            for j in range(i + 1, len(self.chunks)):
                # Calculate cosine similarity between chunk vectors
                score = cosine_similarity(
                    [vectors[i]],
                    [vectors[j]]
                )[0][0]

                if score >= threshold:
                    graph.add_edge(
                        i,
                        j,
                        weight=float(score)
                    )

        # Save graph locally
        with open(GRAPH_PATH, "wb") as file:
            pickle.dump(graph, file)

        print("Graph vector store created successfully.")
        return db, graph