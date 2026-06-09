import boto3
from typing import List
import fitz  # PyMuPDF
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

class S3DataIngestion:
    """Stream PDFs from S3, parse in memory, split into chunks. No local disk."""

    def __init__(
        self,
        bucket: str = 'ragdirectory',
        prefix: str = '',
        chunk_size: int = 1000,
        chunk_overlap: int = 200,
    ):
        self.bucket = bucket
        self.prefix = prefix
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.s3 = boto3.client('s3')

    def list_s3_pdfs(self) -> List[dict]:
        """List every PDF under the prefix with its key and ETag."""
        paginator = self.s3.get_paginator('list_objects_v2')
        objects = []
        for page in paginator.paginate(Bucket=self.bucket, Prefix=self.prefix):
            for obj in page.get('Contents', []):
                if obj['Key'].lower().endswith('.pdf'):
                    objects.append({
                        'key': obj['Key'],
                        'etag': obj['ETag'].strip('"'),
                    })
        return objects
    
    def upload_file(self, file_obj, s3_key: str):

        self.s3.upload_fileobj(
            Fileobj=file_obj,
            Bucket=self.bucket,
            Key=s3_key
        )

        return f"s3://{self.bucket}/{s3_key}"

    def stream_pdf(self, key: str) -> bytes:
        """Fetch a single PDF's bytes from S3 (held in memory only)."""
        response = self.s3.get_object(Bucket=self.bucket, Key=key)
        return response['Body'].read()

    def parse_pdf_bytes(self, pdf_bytes: bytes, key: str, etag: str) -> List[Document]:
        """Parse in-memory PDF bytes into a list of page-level Documents."""
        documents = []
        with fitz.open(stream=pdf_bytes, filetype='pdf') as pdf:
            for page_num, page in enumerate(pdf):
                text = page.get_text()
                if not text.strip():
                    continue  # skip empty pages (e.g. image-only)
                documents.append(Document(
                    page_content=text,
                    metadata={
                        'source': f's3://{self.bucket}/{key}',
                        's3_key': key,
                        'etag': etag,
                        'page': page_num,
                    },
                ))
        return documents

    def load(self, known_etags: set = None) -> List[Document]:
        """Stream new/changed PDFs from S3, parse them, return Documents."""
        known_etags = known_etags or set()
        s3_objects = self.list_s3_pdfs()

        documents = []
        for obj in s3_objects:
            if obj['etag'] in known_etags:
                print(f"Skipping (already indexed): {obj['key']}")
                continue

            print(f"Streaming: {obj['key']}")
            try:
                pdf_bytes = self.stream_pdf(obj['key'])
                documents.extend(self.parse_pdf_bytes(pdf_bytes, obj['key'], obj['etag']))
            except Exception as e:
                print(f"  Failed to parse {obj['key']}: {e}")
                continue

        if not documents:
            print("No new documents to load.")
        else:
            print(f"{len(documents)} document pages loaded.")
        return documents

    def split(self, documents: List[Document]) -> List[Document]:
        """Split into chunks."""
        if not documents:
            return []
        splitter = RecursiveCharacterTextSplitter(
            chunk_size=self.chunk_size,
            chunk_overlap=self.chunk_overlap,
            separators=["\n\n", "\n", ". ", " ", ""],
        )
        chunks = splitter.split_documents(documents)
        print(f"Successfully split into {len(chunks)} chunks.")
        return chunks

    def run(self, known_etags: set = None) -> List[Document]:
        """Stream, load, split — in one call."""
        return self.split(self.load(known_etags=known_etags))