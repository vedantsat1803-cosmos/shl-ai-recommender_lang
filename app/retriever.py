"""
retriever.py
------------
Wraps app.catalog.Catalog's TF-IDF search behind a LangChain BaseRetriever,
so the retrieval half of the RAG pipeline is an explicit, swappable
LangChain component rather than an ad-hoc function call. This is what the
agent calls: catalog facts go in as Documents with metadata (name, url,
test_type), and the LLM only ever sees/quotes from those Documents when
composing a reply - it never invents a name or URL.

Swapping retrieval strategy later (e.g. to a LangChain VectorStore-backed
retriever using embeddings) only means changing this file; agent.py's
`retriever.invoke(query)` call site does not change.
"""
from typing import List, Optional

from langchain_core.documents import Document
from langchain_core.retrievers import BaseRetriever
from pydantic import ConfigDict

from app.catalog import Catalog


class SHLCatalogRetriever(BaseRetriever):
    """LangChain retriever over the SHL Individual Test Solutions catalog."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    catalog: Catalog
    top_k: int = 5
    type_filter: Optional[List[str]] = None

    def _get_relevant_documents(self, query: str, *, run_manager=None) -> List[Document]:
        items = self.catalog.search(query, top_k=self.top_k, type_filter=self.type_filter)
        return [
            Document(
                page_content=item.text_blob(),
                metadata={
                    "name": item.name,
                    "url": item.url,
                    "test_type": item.test_type,
                    "job_levels": item.job_levels,
                    "description": item.description,
                },
            )
            for item in items
        ]

    async def _aget_relevant_documents(self, query: str, *, run_manager=None) -> List[Document]:
        return self._get_relevant_documents(query, run_manager=run_manager)


def build_retriever(catalog: Catalog, top_k: int = 5, type_filter: Optional[List[str]] = None) -> SHLCatalogRetriever:
    return SHLCatalogRetriever(catalog=catalog, top_k=top_k, type_filter=type_filter)
