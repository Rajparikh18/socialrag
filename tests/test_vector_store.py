import os
import runpy
import unittest
import warnings
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
from qdrant_client import QdrantClient, models

import vector_store


class VectorStoreTests(unittest.TestCase):
    def setUp(self):
        self.posts = [{
            "id": "p1", "author": "writer", "date": "2026-01-02",
            "text": "A camera in Jaipur", "hashtags": ["Travel"], "likes": 12,
            "shares": 3,
            "comments": [{"id": "c1", "author": "reader", "text": "Nice", "likes": 1}],
        }]
        self.database = Mock()
        self.database.collection_exists.return_value = False
        self.info = SimpleNamespace(
            config=SimpleNamespace(params=SimpleNamespace(vectors=models.VectorParams(
                size=384, distance=models.Distance.COSINE,
            )), metadata=vector_store._collection_metadata(self.posts)),
            points_count=2,
            payload_schema={"type": SimpleNamespace(data_type=models.PayloadSchemaType.KEYWORD)},
        )
        self.database.get_collection.return_value = self.info
        self.database.count.return_value = SimpleNamespace(count=2)
        self.embedding = Mock()
        self.embedding.embed.side_effect = lambda docs, **kwargs: iter(
            np.ones(384, dtype=np.float32) for _ in docs
        )
        for active_patch in (
            patch.object(vector_store, "client", self.database),
            patch.object(vector_store, "model", self.embedding),
            patch.object(vector_store, "COLLECTION", "test_social"),
            patch.dict(os.environ, {"SOCIALRAG_FORCE_REINDEX": "false"}),
            patch.dict(os.environ, {"RENDER": ""}),
        ):
            active_patch.start()
            self.addCleanup(active_patch.stop)

    def test_import_does_not_construct_model_or_client(self):
        with patch("fastembed.TextEmbedding") as embedding, \
                patch("qdrant_client.QdrantClient") as database:
            namespace = runpy.run_path(str(Path(vector_store.__file__)))
        self.assertIsNone(namespace["model"])
        self.assertIsNone(namespace["client"])
        embedding.assert_not_called()
        database.assert_not_called()

    def test_cloud_getter_initializes_only_once_even_concurrently(self):
        with patch.object(vector_store, "client", None), \
                patch.object(vector_store, "QdrantClient", return_value=self.database) as constructor, \
                patch.dict(os.environ, {"QDRANT_URL": "https://cluster.example.com", "QDRANT_API_KEY": "test-key"}):
            with ThreadPoolExecutor(max_workers=8) as executor:
                clients = list(executor.map(lambda _: vector_store._get_client(), range(8)))
        self.assertTrue(all(client is self.database for client in clients))
        constructor.assert_called_once_with(
            url="https://cluster.example.com", api_key="test-key", timeout=15,
        )

    def test_local_getter_uses_existing_development_path(self):
        with patch.object(vector_store, "client", None), \
                patch.object(vector_store, "QdrantClient", return_value=self.database) as constructor, \
                patch.dict(os.environ, {"QDRANT_URL": ""}):
            vector_store._get_client()
        constructor.assert_called_once_with(path="qdrant_db")

    def test_model_getter_uses_minilm_and_is_cached(self):
        with patch.object(vector_store, "model", None), \
                patch.object(vector_store, "TextEmbedding", return_value=self.embedding) as constructor, \
                patch.dict(os.environ, {"FASTEMBED_CACHE_PATH": "test-cache"}):
            self.assertIs(vector_store._get_model(), self.embedding)
            self.assertIs(vector_store._get_model(), self.embedding)
        constructor.assert_called_once_with(
            "sentence-transformers/all-MiniLM-L6-v2", cache_dir="test-cache", threads=2,
        )

    def test_existing_collection_skips_embedding_and_upserts(self):
        self.database.collection_exists.return_value = True
        with patch.object(vector_store, "_get_model") as get_model:
            vector_store.index_posts(self.posts)
        get_model.assert_not_called()
        self.database.delete_collection.assert_not_called()
        self.database.create_collection.assert_not_called()
        self.database.upsert.assert_not_called()
        self.database.create_payload_index.assert_not_called()
        self.database.count.assert_called_once_with("test_social", exact=True)

    def test_existing_collection_gets_missing_cloud_filter_index(self):
        self.database.collection_exists.return_value = True
        self.info.payload_schema = {}
        vector_store.index_posts(self.posts)
        self.database.create_payload_index.assert_called_once_with(
            "test_social", field_name="type", field_schema=models.PayloadSchemaType.KEYWORD, wait=True,
        )
        self.database.upsert.assert_not_called()

    def test_incompatible_or_incomplete_collection_is_not_silently_used(self):
        self.database.collection_exists.return_value = True
        self.info.config.params.vectors = models.VectorParams(size=768, distance=models.Distance.COSINE)
        with self.assertRaisesRegex(RuntimeError, "384-dimensional"):
            vector_store.index_posts(self.posts)
        self.info.config.params.vectors = models.VectorParams(size=384, distance=models.Distance.COSINE)
        self.database.count.return_value.count = 1
        with self.assertRaisesRegex(RuntimeError, "chunk count"):
            vector_store.index_posts(self.posts)
        self.database.delete_collection.assert_not_called()
        self.database.upsert.assert_not_called()

    def test_approximate_or_unknown_count_does_not_prevent_exact_reuse(self):
        self.database.collection_exists.return_value = True
        for approximate in (1, None):
            self.info.points_count = approximate
            vector_store.index_posts(self.posts)
        self.database.upsert.assert_not_called()

    def test_same_count_changed_dataset_or_model_manifest_is_rejected(self):
        self.database.collection_exists.return_value = True
        changed = [{**self.posts[0], "text": "Different dataset with the same count"}]
        with self.assertRaisesRegex(RuntimeError, "manifest"):
            vector_store.index_posts(changed)
        self.info.config.metadata["socialrag"]["embedding_model"] = "different/model"
        with self.assertRaisesRegex(RuntimeError, "manifest"):
            vector_store.index_posts(self.posts)
        self.database.delete_collection.assert_not_called()
        self.database.upsert.assert_not_called()

    def test_live_render_force_reindex_does_not_delete_shared_collection(self):
        self.database.collection_exists.return_value = True
        with patch.dict(os.environ, {"RENDER": "true"}), \
                self.assertRaisesRegex(RuntimeError, "live Render"):
            vector_store.index_posts(self.posts, force_reindex=True)
        self.database.delete_collection.assert_not_called()
        self.database.create_collection.assert_not_called()

    def test_new_index_preserves_chunk_payloads_and_384_dimensions(self):
        vector_store.index_posts(self.posts)
        vectors = self.database.create_collection.call_args.kwargs["vectors_config"]
        self.assertEqual(vectors.size, 384)
        self.assertEqual(vectors.distance, models.Distance.COSINE)
        self.assertEqual(self.database.create_collection.call_args.kwargs["metadata"],
                         vector_store._collection_metadata(self.posts))
        ids, docs, metas = vector_store.build_chunks(self.posts)
        points = self.database.upsert.call_args.kwargs["points"]
        self.assertEqual([point.id for point in points], [0, 1])
        for index, point in enumerate(points):
            self.assertEqual(len(point.vector), 384)
            self.assertEqual(point.payload, {**metas[index], "chunk_id": ids[index], "text": docs[index]})
        self.assertTrue(self.database.upsert.call_args.kwargs["wait"])
        self.database.create_payload_index.assert_called_once()

    def test_force_reindex_can_be_requested_explicitly_or_by_environment(self):
        self.database.collection_exists.return_value = True
        vector_store.index_posts(self.posts, force_reindex=True)
        self.database.delete_collection.assert_called_once_with("test_social")
        self.database.reset_mock()
        with patch.dict(os.environ, {"SOCIALRAG_FORCE_REINDEX": "true"}):
            vector_store.index_posts(self.posts)
        self.database.delete_collection.assert_called_once_with("test_social")

    def test_large_index_is_upserted_in_bounded_batches(self):
        posts = [{**self.posts[0], "id": f"p{index}", "comments": []} for index in range(130)]
        vector_store.index_posts(posts)
        self.assertEqual(
            [len(call.kwargs["points"]) for call in self.database.upsert.call_args_list],
            [64, 64, 2],
        )

    def test_empty_dataset_does_not_load_a_model(self):
        with patch.object(vector_store, "_get_model") as get_model:
            vector_store.index_posts([])
        get_model.assert_not_called()
        self.database.upsert.assert_not_called()
        self.assertEqual(self.database.create_collection.call_args.kwargs["vectors_config"].size, 384)

    def test_failed_index_removes_its_incomplete_collection(self):
        self.database.upsert.side_effect = RuntimeError("temporary failure")
        with self.assertRaisesRegex(RuntimeError, "temporary failure"):
            vector_store.index_posts(self.posts)
        self.database.delete_collection.assert_called_once_with("test_social")

    def test_semantic_search_returns_exact_original_schema_and_rounding(self):
        self.database.collection_exists.return_value = True
        payload = {"chunk_id": "p1", "post_id": "p1", "type": "post", "text": "A camera"}
        self.database.query_points.return_value = SimpleNamespace(points=[
            SimpleNamespace(payload=payload, score=0.7349),
        ])
        self.assertEqual(vector_store.semantic_search("camera"), [{
            "id": "p1", "text": "A camera", "post_id": "p1", "type": "post", "score": 0.735,
        }])
        arguments = self.database.query_points.call_args.kwargs
        self.assertEqual(arguments["limit"], 5)
        self.assertEqual(arguments["query_filter"].must[0].key, "type")
        self.assertEqual(arguments["query_filter"].must[0].match.value, "post")

    def test_zero_limit_and_missing_collection_skip_model_loading(self):
        with patch.object(vector_store, "_get_model") as get_model, \
                patch.object(vector_store, "_get_client", return_value=self.database) as get_client:
            self.assertEqual(vector_store.semantic_search("camera", k=0), [])
            get_client.assert_not_called()
            self.assertEqual(vector_store.semantic_search("camera"), [])
        get_model.assert_not_called()

    def test_real_local_qdrant_filters_post_and_comment_chunks(self):
        database = QdrantClient(":memory:")
        self.addCleanup(database.close)
        with patch.object(vector_store, "client", database), warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            vector_store.index_posts(self.posts)
            vector_store.index_posts(self.posts)
            posts = vector_store.semantic_search("camera")
            comments = vector_store.semantic_search("nice", chunk_type="comment")
        self.assertEqual([hit["id"] for hit in posts], ["p1"])
        self.assertEqual([hit["id"] for hit in comments], ["c1"])
        self.assertEqual(set(posts[0]), {"id", "text", "post_id", "type", "score"})

    def test_close_releases_and_clears_client_even_on_failure(self):
        self.database.close.side_effect = RuntimeError("close failed")
        with self.assertRaisesRegex(RuntimeError, "close failed"):
            vector_store.close_client()
        self.assertIsNone(vector_store.client)
        vector_store.close_client()
        self.database.close.assert_called_once()


if __name__ == "__main__":
    unittest.main()
