import os
from dotenv import load_dotenv
from google import genai

from langchain_community.document_loaders import DirectoryLoader, PyPDFLoader, TextLoader, Docx2txtLoader, JSONLoader

class MainLoader():
    def __init__(self,path="data"):
        self.document = []
        self.path = path
    def document_loader(self):
        
        self.document += DirectoryLoader(self.path, glob="**/*.pdf",loader_cls=PyPDFLoader).load()
        self.document += DirectoryLoader(self.path, glob="**/*.docx", loader_cls=Docx2txtLoader).load()
        self.document += DirectoryLoader(self.path, glob="**/*.txt", loader_cls=TextLoader,loader_kwargs={"encoding":"UTF-8"}).load() 
        self.document += DirectoryLoader(self.path, glob="**/*.json",loader_cls=JSONLoader,loader_kwargs={ "jq_schema": ".text", "text_content": False}).load()
        print("\ndocuments loaded")
        print(len(self.document))
