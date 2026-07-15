from langchain_core.embeddings import Embeddings

from app.services.embeddings import AsymmetricEmbeddings


class RecordingEmbeddings(Embeddings):
    """Records the texts it was asked to embed, per method."""

    def __init__(self, tag: str):
        self.tag = tag
        self.documents_seen = []
        self.queries_seen = []

    def embed_documents(self, texts):
        self.documents_seen.extend(texts)
        return [[1.0] for _ in texts]

    def embed_query(self, text):
        self.queries_seen.append(text)
        return [1.0]

    async def aembed_documents(self, texts):
        return self.embed_documents(texts)

    async def aembed_query(self, text):
        return self.embed_query(text)


def make_wrapper(storage_prefix="", query_prefix=""):
    storage = RecordingEmbeddings("storage")
    query = RecordingEmbeddings("query")
    wrapper = AsymmetricEmbeddings(
        storage_embeddings=storage,
        query_embeddings=query,
        storage_prefix=storage_prefix,
        query_prefix=query_prefix,
    )
    return wrapper, storage, query


def test_embed_documents_routes_to_storage_instance():
    wrapper, storage, query = make_wrapper()

    wrapper.embed_documents(["a", "b"])

    assert storage.documents_seen == ["a", "b"]
    assert query.documents_seen == []
    assert query.queries_seen == []


def test_embed_query_routes_to_query_instance():
    wrapper, storage, query = make_wrapper()

    wrapper.embed_query("hello")

    assert query.queries_seen == ["hello"]
    assert storage.queries_seen == []
    assert storage.documents_seen == []


async def test_aembed_documents_routes_to_storage_instance():
    wrapper, storage, query = make_wrapper()

    await wrapper.aembed_documents(["a", "b"])

    assert storage.documents_seen == ["a", "b"]
    assert query.documents_seen == []


async def test_aembed_query_routes_to_query_instance():
    wrapper, storage, query = make_wrapper()

    await wrapper.aembed_query("hello")

    assert query.queries_seen == ["hello"]
    assert storage.queries_seen == []


def test_prefixes_applied_to_matching_operation():
    wrapper, storage, query = make_wrapper(
        storage_prefix="passage: ", query_prefix="query: "
    )

    wrapper.embed_documents(["a", "b"])
    wrapper.embed_query("hello")

    assert storage.documents_seen == ["passage: a", "passage: b"]
    assert query.queries_seen == ["query: hello"]


async def test_prefixes_applied_to_async_operations():
    wrapper, storage, query = make_wrapper(
        storage_prefix="passage: ", query_prefix="query: "
    )

    await wrapper.aembed_documents(["a"])
    await wrapper.aembed_query("hello")

    assert storage.documents_seen == ["passage: a"]
    assert query.queries_seen == ["query: hello"]


def test_storage_prefix_alone_leaves_queries_untouched():
    wrapper, storage, query = make_wrapper(storage_prefix="passage: ")

    wrapper.embed_documents(["a"])
    wrapper.embed_query("hello")

    assert storage.documents_seen == ["passage: a"]
    assert query.queries_seen == ["hello"]


def test_query_prefix_alone_leaves_documents_untouched():
    wrapper, storage, query = make_wrapper(query_prefix="query: ")

    wrapper.embed_documents(["a"])
    wrapper.embed_query("hello")

    assert storage.documents_seen == ["a"]
    assert query.queries_seen == ["query: hello"]


def test_no_prefixes_passes_text_through_unchanged():
    wrapper, storage, query = make_wrapper()

    wrapper.embed_documents(["a"])
    wrapper.embed_query("hello")

    assert storage.documents_seen == ["a"]
    assert query.queries_seen == ["hello"]


def test_shared_instance_still_routes_both_operations():
    # build_embeddings passes the same object as both clients in prefix-only
    # mode; the wrapper must not assume the two are distinct.
    shared = RecordingEmbeddings("shared")
    wrapper = AsymmetricEmbeddings(
        storage_embeddings=shared,
        query_embeddings=shared,
        storage_prefix="passage: ",
        query_prefix="query: ",
    )

    wrapper.embed_documents(["a"])
    wrapper.embed_query("hello")

    assert shared.documents_seen == ["passage: a"]
    assert shared.queries_seen == ["query: hello"]
