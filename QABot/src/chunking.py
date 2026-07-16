from langchain_text_splitters import RecursiveCharacterTextSplitter , CharacterTextSplitter
from langchain_experimental.text_splitter import SemanticChunker
from langchain_huggingface import HuggingFaceEmbeddings

#from langchain_core.documents import Document

class Chunking():
    def __init__(self,documents):
        self.document = documents
    
    def recursive_chunking(self):
        text_splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=100)
        
  
        chunks = text_splitter.split_documents(self.document)
        
        print("\n--- Recursive Chunking Executed ---")
        print(f"Generated {len(chunks)} chunks.")

        return chunks
    def semantic_chunk_documents(self,breakpoint_type: str = "percentile"):

            
        # 1. Initialize the embedding model
        embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
        
        # 2. Initialize the Semantic Chunker
        text_splitter = SemanticChunker(
            embeddings, 
            breakpoint_threshold_type=breakpoint_type
        )
        
        # 3. Split the documents (this automatically preserves metadata)
        chunked_docs = text_splitter.split_documents(self.document)
        print("\nsemantic_chunking")
        print(len(chunked_docs))

    def fixed_chunking(self, chunk_size: int = 500) -> list[str]:
        """Splits text into strict, non-overlapping chunks of a fixed character size."""
        if not self.document:
            return []
        print("\nfixed_chunking")
        print([self.document[i : i + chunk_size] for i in range(0, len(self.document), chunk_size)])
        

    def overlap_chunking(self, chunk_size: int = 500, overlap: int = 100) -> list[str]:
        """Splits text into chunks of a fixed size with a sliding overlapping window."""
        if not self.document:
            return []
        if overlap >= chunk_size:
            raise ValueError("Overlap must be smaller than the chunk size.")
            
        chunks = []
        start = 0
        while start < len(self.document):
            end = start + chunk_size
            chunks.append(self.document[start:end])
            # Move the cursor forward by chunk_size minus the overlap
            start += (chunk_size - overlap)
            
            # Break early if we've consumed the entire string
            if end >= len(self.document):
                break
        print("\noverlap_chunking")     
        print(len(chunks)) 

        
    def para_chunk(self):
        paragraph = CharacterTextSplitter(
            separator="\n\n",
            chunk_size = 4000,
            chunk_overlap = 0
        )

        chunks = paragraph.split_documents(self.document)

        print("Paragraph Chunks Created")
        print(f"No of Paragrah Chunks: {len(chunks)}")

        print(chunks)