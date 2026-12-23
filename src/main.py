import argparse
import hashlib
import json
import logging
import os
import re
from pathlib import Path
from uuid import UUID

from dotenv import load_dotenv
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_qdrant import QdrantVectorStore
from qdrant_client import QdrantClient, models
from qdrant_client.http.exceptions import UnexpectedResponse

from config import get_config
from documents import read_pages
from gemini import call_gemini
from prompt import render_prompt
from rag.reranking import rerank
from rag.retrieval import retrieve_and_fuse


class DocumentRAG:
    def __init__(self):
        cfg = get_config()
        gemini_key = os.getenv("GEMINI_API_KEY")
        if not all((gemini_key, cfg.qdrant_url, cfg.qdrant_api_key)):
            raise ValueError("Set GEMINI_API_KEY, QDRANT_CLUSTER_URL, and QDRANT_API_KEY in .env")
        self.client = QdrantClient(
            url=cfg.qdrant_url, api_key=cfg.qdrant_api_key, timeout=120
        )
        self.embeddings = GoogleGenerativeAIEmbeddings(
            model=cfg.embedding_model,
            google_api_key=gemini_key,
            output_dimensionality=768,
        )

    def _collection_name(self, document_id: UUID) -> str:
        model_tag = hashlib.sha256(self.embeddings.model.encode()).hexdigest()[:12]
        return f"askbookie_document_{model_tag}_{document_id.hex}"

    def ingest(self, filename: str, data: bytes) -> dict:
        filename = Path(filename.replace("\\", "/")).name
        pages = read_pages(filename, data)
        digest = hashlib.sha256(filename.encode() + b"\0" + data)
        document_id = UUID(bytes=digest.digest()[:16], version=5)
        collection = self._collection_name(document_id)
        vectors = self.embeddings.embed_documents([page.page_content for page in pages])
        points = [
            models.PointStruct(
                id=page.metadata["page"],
                vector=vector,
                payload={"page_content": page.page_content, "metadata": page.metadata},
            )
            for page, vector in zip(pages, vectors, strict=True)
        ]

        if not self.client.collection_exists(collection):
            try:
                self.client.create_collection(
                    collection,
                    vectors_config=models.VectorParams(size=len(vectors[0]), distance=models.Distance.COSINE),
                )
            except UnexpectedResponse as exc:
                if exc.status_code not in (400, 409) or not self.client.collection_exists(collection):
                    raise
        self.client.upsert(collection, points, wait=True)
        return {"document_id": document_id, "filename": filename, "indexed_pages": len(pages)}

    def _retrieve(self, vectorstore, query_text: str, k: int, trace: dict):
        cfg = get_config()
        fused_docs, retrieval_trace = retrieve_and_fuse(vectorstore, query_text)
        trace.update(retrieval_trace)
        ranked_docs = rerank(query_text, fused_docs, min(k, cfg.rerank_top_k))
        if len(fused_docs) > 1:
            trace["reranked_pages"] = [doc.metadata["page"] for doc in ranked_docs]

        final = (ranked_docs or fused_docs)[:k]
        trace["selected_sources"] = [doc.metadata["page"] for doc in final]
        return final

    def ask(self, query_text: str, document_id: UUID, context_limit: int = 5) -> dict:
        collection_name = self._collection_name(document_id)
        if not self.client.collection_exists(collection_name):
            raise ValueError("Document is not indexed")
        vectorstore = QdrantVectorStore(
            client=self.client,
            collection_name=collection_name,
            embedding=self.embeddings,
            validate_collection_config=False,
        )
        trace = {"collection": collection_name}
        top_results = self._retrieve(vectorstore, query_text, context_limit, trace)
        result = {"collection": collection_name, "sources": []}
        if top_results:
            context = "\n\n".join(
                f"[p. {doc.metadata['page']}]\n{doc.page_content}" for doc in top_results
            )
            answer = call_gemini(render_prompt(context=context, question=query_text))
            cited = {int(page) for page in re.findall(r"\[p\. (\d+)\]", answer)}
            if cited.difference(trace["selected_sources"]):
                raise ValueError("Answer cited a page outside the retrieved context")
            result["answer"] = answer
            result["sources"] = [
                f"{doc.metadata['filename']}: Page {doc.metadata['page']}"
                for doc in top_results if doc.metadata["page"] in cited
            ]
        else:
            result["answer"] = "No relevant pages were found."
        if get_config().debug:
            result["retrieval_debug"] = trace
        return result

def main():
    parser = argparse.ArgumentParser(description="Index documents and ask questions about them.")
    commands = parser.add_subparsers(dest="command", required=True)
    index = commands.add_parser("index", help="Index a document and return its ID")
    index.add_argument("file", type=Path)
    ask = commands.add_parser("ask", help="Ask a question about an indexed document")
    ask.add_argument("document_id", type=UUID)
    ask.add_argument("question")
    args = parser.parse_args()
    if args.command == "ask" and not args.question.strip():
        parser.error("the question must contain text")

    load_dotenv()
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s: %(message)s")
    try:
        if args.command == "index":
            data = args.file.read_bytes()
            result = DocumentRAG().ingest(args.file.name, data)
        else:
            result = DocumentRAG().ask(args.question.strip(), args.document_id)
    except (OSError, ValueError) as exc:
        parser.exit(1, f"{parser.prog}: {exc}\n")

    print(json.dumps(result, default=str, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
