from src.file_loader import MainLoader
from src.chunking import Chunking
from src.vectorization import Vectorizer
from src.retrieval import mainretriever

# obj1 = MainLoader()


# obj1.document_loader()

# loaded_documents = obj1.document  


# obj2 = Chunking(loaded_documents)

# a=obj2.recursive_chunking()
# b=obj2.semantic_chunk_documents()
# c=obj2.fixed_chunking()
# d=obj2.overlap_chunking()
# e=obj2.para_chunk()


# obj3 = Vectorizer(a)
# #obj3.dense_vector()
# #obj3.sparse_vector()
# obj3.create_graph_vectorstore()

# obj4= mainretriever()
# obj4.Topkretriever()
# obj4.mmr_retrival()
# 1. Load the files
obj1 = MainLoader()
obj1.document_loader()

# 2. Chunk the documents (using your paragraph chunker)
obj2 = Chunking(documents=obj1.document)
actual_chunks = obj2.recursive_chunking() # Crucial: Capture the returned list!


# 3. Vectorize the chunks
# Pass the 'actual_chunks' we just created into your Vectorization class
obj3 = Vectorizer(chunks=actual_chunks) 

# 4. Create the vectorstore
# vector_db=obj3.create_graph_vectorstore() # This will now run successfully!

# obj4= mainretriever("What is the return on investment?",vector_db,3)
# obj4.Topkretriever()
# obj4.mmr_retrival()


vector_db, graph = obj3.create_graph_vectorstore() 
query = "What is the return on investment?"
k_value = 3

obj4 = mainretriever()

similarity_results = obj4.Topkretriever(question=query, vector_db=vector_db, TOP_K=k_value)
mmr_results = obj4.mmr_retrival(question=query, vector_db=vector_db, TOP_K=k_value)