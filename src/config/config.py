"""Configuration module for Agentic RAG system"""

import os
from dotenv import load_dotenv
from langchain.chat_models import init_chat_model


load_dotenv()
os.environ.setdefault("USER_AGENT", "ragdoc-search/0.1")

class Config:
    """Configuration class for RAG system"""
    
    #API Keys
    GROQ_API_KEY=os.getenv("GROQ_API_KEY")
    
    #LLM MODEL
    LLM_MODEL="groq:openai/gpt-oss-120b"
    
    #Document Processing
    CHUNK_SIZE=500
    CHUNK_OVERLAP=50
    
    @classmethod
    def get_llm(cls):
        """Initialize and return the LLM model"""
        os.environ["GROQ_API_KEY"]=cls.GROQ_API_KEY
        return init_chat_model(cls.LLM_MODEL)
    