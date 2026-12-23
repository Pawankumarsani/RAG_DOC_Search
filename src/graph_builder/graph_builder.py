"""Graph Builder for LangGraph workflow"""

from langgraph.graph import StateGraph, END
from src.state.rag_state import RAGState

class GraphBuilder:
    """Build and manages the LangGraph workflow"""
    def __init__(self, retriever, llm):
        """Initialize graph builder

        Args:
            retriever: document retriever instance
            llm: Language model instance 
        """
        self.nodes=None
        self.graph=None
        
    def build(self):
        """Build the RAG workflow graph
        
        Returns:
            Complete graph instance
        """
        
        # Create RAG state
        builder=StateGraph(RAGState)
        
        # Add nodes
        builder.add_node("retriever", self.nodes.retrieve_docs)
        builder.add_node("responder", self.nodes.generate_answer)
        
        # Set entry points
        builder.set_entry_point("retriever")
        
        # Add edges
        builder.add_edge("retriever", "responder")
        builder.add_edge("responder", END)
        
        # Complete Graph
        self.graph=builder.compile()
        return self.graph