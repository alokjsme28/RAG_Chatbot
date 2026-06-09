import os
from pathlib import Path
from typing import List
from langchain_core.documents import Document
from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.retrievers import BM25Retriever
from langchain_classic.retrievers import EnsembleRetriever
from langchain_classic.retrievers import ContextualCompressionRetriever
from langchain_classic.retrievers.document_compressors import CrossEncoderReranker
from langchain_community.cross_encoders import HuggingFaceCrossEncoder


class S3_Embed_Store():
    """Convert chunks to embeddings and store in a vector DB. Supports incremental updates from S3."""

    def __init__(
        self,
        path: str = r'D:\Alok\RAG\VectorStore',
        model_name: str = 'sentence-transformers/all-MiniLM-L6-v2',
        collection_name: str = 'VectorDB',
        top_k: int = 5,
    ):
        self.path = Path(path)
        self.model_name = model_name
        self.collection_name = collection_name
        self.top_k = top_k
        self.chunks = []
        self.vector_store = None

        # True if the DB doesn't exist yet OR exists but is empty
        self.new_directory = (
            not self.path.exists()
            or not any(self.path.iterdir())
        )
        self.path.mkdir(parents=True, exist_ok=True)

    def load_embedding_model(self):
        """Load the HuggingFace embedding model."""
        try:
            emb_model = HuggingFaceEmbeddings(model_name=self.model_name)
            print("Embedding model loaded successfully.")
            return emb_model
        except Exception as e:
            print(f'Unable to load embedding model: {e}')
            raise

    def build(self) -> Chroma:
        """Build a fresh vector store from self.chunks."""
        print(f'Embedding {len(self.chunks)} chunks and building vector store')
        self.vector_store = Chroma.from_documents(
            documents=self.chunks,
            embedding=self.load_embedding_model(),
            persist_directory=str(self.path),
            collection_name=self.collection_name,
        )
        return self.vector_store

    def load(self) -> Chroma:
        """Load an existing vector store from disk."""
        print(f"Loading existing vector store from: {self.path}")
        self.vector_store = Chroma(
            embedding_function=self.load_embedding_model(),
            persist_directory=str(self.path),
            collection_name=self.collection_name,
        )
        return self.vector_store

    def get_indexed_etags(self) -> set:
        """Return ETags of files already indexed in the vector store."""
        if self.vector_store is None:
            return set()
        data = self.vector_store.get(include=['metadatas'])
        return {m.get('etag') for m in data['metadatas'] if m.get('etag')}

    def add_chunks(self, chunks: List[Document]):
        """Append new chunks to an existing vector store."""
        if not chunks:
            print("No new chunks to add.")
            return
        if self.vector_store is None:
            raise ValueError("Vector store not initialized. Call build() or load() first.")
        print(f"Adding {len(chunks)} new chunks to vector store.")
        self.vector_store.add_documents(chunks)

    def get_retriever(self):
        """Return a retriever from the vector store."""
        if self.vector_store is None:
            raise ValueError('Vector store not initialized.')

        bm25_ret = BM25Retriever.from_documents(self.chunks)
        bm25_ret.k = self.top_k

        vector_retriever = self.vector_store.as_retriever(search_kwargs={'k':self.top_k})

        ensemble = EnsembleRetriever(
            retrievers = [bm25_ret, vector_retriever],
            weights = [0.4,0.6]   #tune based on corpus
        )

        return ensemble

        # return self.vector_store.as_retriever(
        #     search_type='similarity',
        #     search_kwargs={'k': self.top_k},
        # )

    def _load_all_chunks_from_store(self) -> List[Document]:
        data = self.vector_store.get(include=['documents', 'metadatas'])
        return [
            Document(page_content=doc, metadata=meta or {})
            for doc, meta in zip(data['documents'], data['metadatas'])
        ]

    def run(self, ingestion):
        """
        Build (first run) or incrementally update (later runs) the vector store.
        Pass in an S3DataIngestion instance.
        """
        try:
            if self.new_directory:
                # First run — DB doesn't exist, embed everything
                print("First run — building vector store from scratch.")
                initial_chunks = ingestion.run(known_etags=set())
                if not initial_chunks:
                    raise ValueError("No PDFs found in S3 to build the vector store.")
                self.chunks = initial_chunks
                self.build()
            else:
                # DB exists — load it, find what's new, add only those
                print("DB exists — checking for new files.")
                self.load()
                known_etags = self.get_indexed_etags()
                print(f"Already indexed: {len(known_etags)} unique files")
                new_chunks = ingestion.run(known_etags=known_etags)
                self.add_chunks(new_chunks)
                self.chunks = self._load_all_chunks_from_store()

            return self.get_retriever()

        except Exception as ex:
            print(f"Something went wrong: {ex}")
            raise