class mainretriever:
    def __init__(self):
        pass

    def Topkretriever(self, question, vector_db, TOP_K):
        # 1. Similarity search using as_retriever + invoke
        retriever = vector_db.as_retriever(search_type="similarity", search_kwargs={"k": TOP_K})
        retrived_docs = retriever.invoke(question)

        context = "\n\n".join(doc.page_content for doc in retrived_docs)
        return context
    
    def mmr_retrival(self, question, vector_db, TOP_K):
        # 2. MMR search directly gets the docs list. No .invoke() needed!
        retrived_docs = vector_db.max_marginal_relevance_search(
            query=question, 
            k=TOP_K, 
            fetch_k=20, 
            lambda_mult=0.5
        )

        context = "\n\n".join(doc.page_content for doc in retrived_docs)
        return context