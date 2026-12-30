"""Document Processing module for loading and splitting documents"""

from typing import List, Union
from pathlib import Path
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_classic.schema import Document
from langchain_community.document_loaders import (
    WebBaseLoader,
    TextLoader,
    PyPDFDirectoryLoader,
    PyPDFLoader
)

class DocumentProcessor:
    """Handles document loading and processing
    """
    def __init__(self, chunk_size: int=500, chunk_overlap: int=50):
        """Initialize the Document processing

        Args:
            chunk_size (int): Size of text chunks. Defaults to 500.
            chunk_overlap (int): Overlap between chunks. Defaults to 50.
        """
        
        self.chunk_size=chunk_size
        self.chunk_overlap=chunk_overlap
        self.splitter=RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap
        )
        
    def load_url(self,url:str)->List[Document]:
        """Load documents from urls"""
        loader=WebBaseLoader(url)
        return loader.load()
    
    def load_pdf_dir(self, directory: Union[str,Path])->List[Document]:
        """Load documents from all pdfs inside the directory"""
        directory=Path(directory)
        if not any(directory.glob("*.pdf")):
            return []
        loader=PyPDFDirectoryLoader(str(directory))
        return loader.load()
    
    def load_txt(self, file_path: Union[str,Path])->List[Document]:
        """Load document(s) from a TXT file"""
        loader=TextLoader(str(file_path), encoding="utf-8")
        return loader.load()
    
    def load_pdf(self, file_path: Union[str,Path])->List[Document]:
        """Load document(s) from a PDF file"""
        loader=PyPDFLoader(str(file_path))
        return loader.load()
    
    def load_documents(self, sources: Union[str,Path,List[Union[str,Path]]])->List[Document]:
        """Load Documents from urls, PDF directories, Txt files

        Args:
            source (List[str]): List of urls, PDF folder paths, Txt files paths

        Returns:
            List[Document]: List of loaded documents
        """
        if isinstance(sources,(str,Path)):
            sources=[sources] 
        
        docs: List[Document]=[]
        for src in sources:
            source=str(src)
            if source.startswith("http://") or source.startswith("https://"):
                docs.extend(self.load_url(source))
                continue
                
            path=Path(source)
            if path.is_dir():
                docs.extend(self.load_pdf_dir(path))
            elif path.suffix.lower()==".pdf":
                docs.extend(self.load_pdf(path))
            elif path.suffix.lower()==".text":
                docs.extend(self.load_txt(path))
            else:
                raise ValueError(
                    f"Unsupported source type: {source}."
                    "Use a URL, a .txt file, a .pdf file or a PDF folder."
                )
        return docs
    
    def split_documents(self, documents: List[Document])->List[Document]:
        """Split Documents into chunks

        Args:
            documents: List of documents to split

        Returns:
            List of split documents
        """
        return self.splitter.split_documents(documents)
    
    def process_url(self, urls:List[str])->List[Document]:
        """Complete Pipeline to load and split Documents
        
        Args:
            urls: List of URLs to process
            
        Returns:
            List of processed document chunks 
        """
        docs=self.load_documents(urls)
        return self.split_documents(docs)
    
        
        