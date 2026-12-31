"""Build the RAG pipeline once so the Streamlit UI and the API share it."""

from typing import List, Optional, Union, Iterator
from pathlib import Path

from src.config.config import Config
from src.state.rag_state import RAGState
from src.document_ingestion.document_processor import DocumentProcessor
from src.vectorstore.vectorstore import VectorStore
from src.graph_builder.graph_builder import GraphBuilder

DEFAULT_SOURCES= ["data"]

class Pipeline:
    """One built RAG Pipeline:- retriever, graph, document count."""
    
    def __init__(self, graph_builder:GraphBuilder, num_documents:int):
        self.graph_builder=graph_builder
        self.num_documents=num_documents
        
    def ask(self,question:str)->dict:
        """Answer one question through the graph

        Args:
            question: User's question

        Returns:
            Final RAG state with answer and retrieved_docs
        """
        return self.graph_builder.run(question)
    
    def stream(self, question: str) -> Iterator[dict]:
        """Yield the answer as it is generated.

        Events:
            {"type": "sources", "sources": [text, ...]} once, then
            {"type": "token", "text": "..."} for each piece of the answer
        """
        sources_sent = False
        for mode, payload in self.graph_builder.graph.stream(
            RAGState(question=question),
            stream_mode=["messages", "values"]
        ):
            if mode == "values":
                docs = payload.get("retrieved_docs") or []
                if docs and not sources_sent:
                    sources_sent = True
                    yield {
                        "type": "sources",
                        "sources": [doc.page_content for doc in docs]
                    }
            elif mode == "messages":
                chunk, metadata = payload
                if metadata.get("langgraph_node") == "responder":
                    yield {"type": "token", "text": chunk.content}

    
def build_pipeline(
    sources: Optional[Union[str, Path, List[Union[str, Path]]]] = None,
    chunk_size: Optional[int] = None,
    chunk_overlap: Optional[int] = None
)->Pipeline:
    """Load the Documents, build the vectorstore and compile the graph.

    Args:
        sources: urls, PDF folders/files or txt files. Defaults to ["data"].
        chunk_size: splitter chunk size. Defaults to Config.CHUNK_SIZE.
        chunk_overloap: splitter chunk overlap. Defaults to Config.CHUNK_OVERLAP.

    Returns:
        Pipeline: A ready pipeline and a complied graph
    """
    sources = sources or DEFAULT_SOURCES
    chunk_size = chunk_size or Config.CHUNK_SIZE
    chunk_overlap = chunk_overlap or Config.CHUNK_OVERLAP
    
    llm = Config.get_llm()
    
    doc_processer = DocumentProcessor(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap
    )
    documents = doc_processer.load_documents(sources)
    
    vector_store = VectorStore()
    vector_store.create_retriever(documents)
    
    graph_builder = GraphBuilder(
        retriever=vector_store.get_retriever(),
        llm=llm
    )
    graph_builder.build()

    return Pipeline(graph_builder=graph_builder, num_documents=len(documents))

    