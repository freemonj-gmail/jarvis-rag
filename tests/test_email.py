"""Email verification: sync, extraction, preparation, retention, and checkpoints.

Uses synthetic files and local test embeddings, never real mail, a network
service, or an LLM. Run with ``make mail-test`` or directly through uv.
These checks prove lifecycle behavior, not model throughput or answer accuracy.
"""

import glob
import contextlib
import io
import json
import os
import re
import shutil
import sqlite3
import struct
import sys
import tempfile
import unittest
import uuid
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

ROOT = os.path.dirname(os.path.dirname(__file__))
sys.path.insert(0, ROOT)

from jarvisrag.docsync.mail import refresh_mail_set
from jarvisrag.docsync.sources import DocSet
from jarvisrag.extraction.mail import EmlxReader
import jarvisrag.docsync as docsync
import jarvisrag.docsync.mail as docsync_mail
import jarvisrag.docsync.sources as docsync_sources
from jarvisrag.vectorstore import MilvusVectorStore, create_milvus_vector_store
from llama_index.core import Settings
from llama_index.core.embeddings import MockEmbedding
from llama_index.core.ingestion import run_transformations
from llama_index.core.schema import Document, MetadataMode, TextNode
from llama_index.core.vector_stores.simple import SimpleVectorStore
from llama_index.core.vector_stores.types import VectorStoreQuery
from jarvisrag.extraction import indexing, owned_index, persistence
from scripts.bench_mail_embedding import AlignedTokenizer, copy_sample, embedding_order, measure_pipeline, padded_tokens, revise_sample_message
from tests.helpers import _patch_answer
from jarvisrag.answer.runtime import Domain

# An exported JARVIS_MAIL_ACCOUNTS scopes the walk to one real account, which
# would reject every synthetic fixture and trip the empty-scan guard instead.
_ACCOUNT_SCOPE = patch.dict(os.environ, {"JARVIS_MAIL_ACCOUNTS": ""})


def setUpModule():
    _ACCOUNT_SCOPE.start()


def tearDownModule():
    _ACCOUNT_SCOPE.stop()


class DomainCollectionTests(unittest.TestCase):
    """Each storage folder's domain indexes live in collections of their own, so
    an evaluation or test run can never replace the vectors the main docstore uses."""

    def test_default_storage_keeps_its_collection_names(self):
        from jarvisrag.answer import bootstrap
        from jarvisrag.config import STORAGE_DIR

        self.assertEqual(bootstrap._domain_collection_name("fedbenefits", STORAGE_DIR), "jarvis_domain_fedbenefits")
        self.assertEqual(bootstrap._domain_collection_name("mail", STORAGE_DIR), "jarvis_domain_mail")

    def test_other_storage_folders_get_their_own_collections(self):
        from jarvisrag.answer import bootstrap

        with tempfile.TemporaryDirectory() as first, tempfile.TemporaryDirectory() as second:
            names = {bootstrap._domain_collection_name("fedbenefits", folder) for folder in (first, second)}
            self.assertEqual(len(names), 2)
            self.assertNotIn("jarvis_domain_fedbenefits", names)
            # Same folder, same collection, so a later run reloads instead of rebuilding.
            self.assertIn(bootstrap._domain_collection_name("fedbenefits", first), names)
            for name in names:
                self.assertRegex(name, r"^[A-Za-z_][A-Za-z0-9_]*$")

    def test_domains_built_under_another_folder_use_its_collections(self):
        from jarvisrag.answer import bootstrap

        with tempfile.TemporaryDirectory() as corpus, tempfile.TemporaryDirectory() as persist:
            reference = DocSet(name="reference", corpus_dir=corpus, match_any=["reference"])
            with patch.object(bootstrap, "PERSIST_DIR", persist), \
                    patch.object(bootstrap, "load_document_sources", return_value=[reference]), \
                    patch.object(bootstrap, "_load_corpus_documents", return_value=[Document(text="Synthetic reference content.")]), \
                    patch.object(bootstrap, "_build_index", return_value=(Mock(), Mock(), "query", "milvus")) as build, \
                    patch.object(bootstrap, "build_hybrid_retriever", return_value=Mock()):
                bootstrap._build_domains(Mock(), Mock())
            self.assertNotEqual(build.call_args.kwargs["collection_name"], "jarvis_domain_reference")
            self.assertEqual(build.call_args.kwargs["collection_name"],
                             bootstrap._domain_collection_name("reference", persist))

    def test_a_fallback_only_set_is_built_but_never_routed_to(self):
        from jarvisrag.answer import bootstrap
        from jarvisrag.answer.domains import _domains_for_turn

        with tempfile.TemporaryDirectory() as corpus, tempfile.TemporaryDirectory() as persist:
            recipe = os.path.join(persist, "sources.json")
            with open(recipe, "w", encoding="utf-8") as handle:
                json.dump({"sets": [
                    {"name": "guide", "corpus_dir": corpus, "fallback_only": True, "match_any": ["credit"]},
                    {"name": "no_terms", "corpus_dir": corpus},
                ]}, handle)
            sets = docsync_sources.load_document_sources(recipe)
            with patch.object(bootstrap, "PERSIST_DIR", persist), \
                    patch.object(bootstrap, "load_document_sources", return_value=sets), \
                    patch.object(bootstrap, "_load_corpus_documents", return_value=[Document(text="Synthetic guide content.")]), \
                    patch.object(bootstrap, "_build_index", return_value=(Mock(), Mock(), "query", "milvus")), \
                    patch.object(bootstrap, "build_hybrid_retriever", return_value=Mock()):
                domains = bootstrap._build_domains(Mock(), Mock())
        self.assertEqual([(d.name, d.match_any) for d in domains], [("guide", [])])
        # Its own terms do not route to it; only the cascade (every unconsulted domain) reaches it.
        self.assertEqual(_domains_for_turn("Who qualifies for the credit?", domains), ([], []))

    def test_a_follow_up_is_never_routed_straight_to_earlier_editions(self):
        from jarvisrag.answer.domains import _domains_for_turn
        from jarvisrag.answer.runtime import Domain as RuntimeDomain

        guide = RuntimeDomain(name="guide", retriever=Mock())
        earlier = RuntimeDomain(name="guide_editions", retriever=Mock(), earlier_editions=True, current=guide)
        active, _keyword = _domains_for_turn("And how did it change from 2024 to 2025?", [guide, earlier],
                                             ["guide", "guide_editions"])
        self.assertEqual([d.name for d in active], ["guide"])

    def test_earlier_editions_become_a_fallback_domain_linked_to_the_current_one(self):
        from jarvisrag.answer import bootstrap
        from jarvisrag.docsync.editions import editions_dir

        with tempfile.TemporaryDirectory() as root, tempfile.TemporaryDirectory() as persist:
            corpus = os.path.join(root, "reference_corpus")
            os.makedirs(editions_dir(corpus))
            os.makedirs(corpus)
            Path(editions_dir(corpus), "guide (2024 tax year, published 2025-01).pdf").write_bytes(b"x")
            reference = DocSet(name="reference", corpus_dir=corpus, match_any=["reference"])
            with patch.object(bootstrap, "PERSIST_DIR", persist), \
                    patch.object(bootstrap, "load_document_sources", return_value=[reference]), \
                    patch.object(bootstrap, "_load_corpus_documents", return_value=[Document(text="Synthetic guide content.")]), \
                    patch.object(bootstrap, "_build_index", return_value=(Mock(), Mock(), "query", "milvus")), \
                    patch.object(bootstrap, "build_hybrid_retriever", return_value=Mock()):
                current, earlier = bootstrap._build_domains(Mock(), Mock())
        self.assertEqual((earlier.name, earlier.match_any, earlier.earlier_editions), ("reference_editions", [], True))
        self.assertIs(earlier.current, current)
        self.assertFalse(current.earlier_editions)


class MailStartupTests(unittest.TestCase):
    def test_unbuilt_mail_index_never_starts_a_long_build_on_launch(self):
        from jarvisrag.answer import bootstrap

        with tempfile.TemporaryDirectory() as corpus, tempfile.TemporaryDirectory() as persist:
            mail = DocSet(name="mail", corpus_dir=corpus, type="mail", match_any=["email"])
            with patch.object(bootstrap, "PERSIST_DIR", persist), \
                    patch.object(bootstrap, "load_document_sources", return_value=[mail]), \
                    patch.object(bootstrap, "_load_corpus_documents", side_effect=AssertionError("loaded the corpus")), \
                    patch.dict(os.environ, {}, clear=False):
                os.environ.pop("JARVIS_BUILD_MAIL_INDEX", None)
                self.assertEqual(bootstrap._build_domains(Mock(), Mock()), [])

            ledger = Path(persist, "domains", "mail")
            ledger.mkdir(parents=True)
            (ledger / "owned_index.sqlite3").touch()
            with patch.object(bootstrap, "PERSIST_DIR", persist), \
                    patch.object(bootstrap, "load_document_sources", return_value=[mail]), \
                    patch.object(bootstrap, "_load_corpus_documents", return_value=[Document(text="Synthetic staged message.")]), \
                    patch.object(bootstrap, "_build_index", return_value=(Mock(), Mock(), "query", "milvus")) as build, \
                    patch.object(bootstrap, "build_hybrid_retriever", return_value=Mock()):
                self.assertEqual(len(bootstrap._build_domains(Mock(), Mock())), 1)
            self.assertEqual(build.call_args.kwargs["owned_corpus_dir"], corpus)

    def test_explicit_opt_in_builds_the_mail_index(self):
        from jarvisrag.answer import bootstrap

        with tempfile.TemporaryDirectory() as corpus, tempfile.TemporaryDirectory() as persist:
            mail = DocSet(name="mail", corpus_dir=corpus, type="mail", match_any=["email"])
            with patch.object(bootstrap, "PERSIST_DIR", persist), \
                    patch.object(bootstrap, "load_document_sources", return_value=[mail]), \
                    patch.object(bootstrap, "_load_corpus_documents", return_value=[Document(text="Synthetic staged message.")]), \
                    patch.object(bootstrap, "_build_index", return_value=(Mock(), Mock(), "query", "milvus")) as build, \
                    patch.object(bootstrap, "build_hybrid_retriever", return_value=Mock()), \
                    patch.dict(os.environ, {"JARVIS_BUILD_MAIL_INDEX": "1"}):
                self.assertEqual(len(bootstrap._build_domains(Mock(), Mock())), 1)
            self.assertEqual(build.call_args.kwargs["owned_corpus_dir"], corpus)

    def test_only_mail_sets_request_owned_indexing(self):
        from jarvisrag.answer import bootstrap

        with tempfile.TemporaryDirectory() as directory, tempfile.TemporaryDirectory() as persist:
            mail = DocSet(name="mail", corpus_dir=directory, type="mail", match_any=["email"])
            general = DocSet(name="reference", corpus_dir=directory, match_any=["reference"])
            with patch.object(bootstrap, "PERSIST_DIR", persist), \
                    patch.object(bootstrap, "load_document_sources", return_value=[mail, general]), \
                    patch.object(bootstrap, "_load_corpus_documents", return_value=[Document(text="Synthetic reference content.")]), \
                    patch.object(bootstrap, "_build_index", return_value=(Mock(), Mock(), "query", "milvus")) as build, \
                    patch.object(bootstrap, "build_hybrid_retriever", return_value=Mock()), \
                    patch.dict(os.environ, {"JARVIS_BUILD_MAIL_INDEX": "1"}):
                self.assertEqual(len(bootstrap._build_domains(Mock(), Mock())), 2)
            self.assertEqual(build.call_args_list[0].kwargs["owned_corpus_dir"], directory)
            self.assertNotIn("owned_corpus_dir", build.call_args_list[1].kwargs)

    def test_mail_preserves_source_inventory(self):
        from jarvisrag.answer import bootstrap

        documents = [Document(text="...", metadata={"file_path": "/synthetic/one.emlx"})]
        with patch.dict(os.environ, {"JARVIS_VECTOR_BACKEND": "milvus", "JARVIS_CONTEXT_MODE": "chunk"}), \
                patch.object(bootstrap, "filter_informative_documents", side_effect=AssertionError("premature filtering")), \
                patch.object(bootstrap, "_is_port_open", return_value=True), \
                patch.object(bootstrap, "create_milvus_vector_store") as factory, \
                patch.object(bootstrap, "build_or_load_persistent_index", return_value=(Mock(), Mock())) as build:
            bootstrap._build_index(documents, Mock(), owned_corpus_dir="/synthetic")
        self.assertNotIn("max_vectors", factory.call_args.kwargs)
        self.assertEqual(build.call_args.args[0], documents)
        self.assertEqual(build.call_args.kwargs["owned_extensions"], (".emlx",))

    def test_failed_mail_build_never_falls_back_to_unverified_index(self):
        from jarvisrag.answer import bootstrap

        with patch.dict(os.environ, {"JARVIS_VECTOR_BACKEND": "milvus", "JARVIS_CONTEXT_MODE": "chunk", "JARVIS_REQUIRE_MILVUS": "0"}), \
                patch.object(bootstrap, "_is_port_open", return_value=True), \
                patch.object(bootstrap, "create_milvus_vector_store"), \
                patch.object(bootstrap, "build_or_load_persistent_index", side_effect=RuntimeError("synthetic interruption")) as build:
            with self.assertRaisesRegex(RuntimeError, "verification failed"):
                bootstrap._build_index([Document(text="Synthetic content for testing.")], Mock(), owned_corpus_dir="/synthetic")
        self.assertEqual(build.call_count, 1)


class OwnedIndexTests(unittest.TestCase):
    def test_length_bucketed_embedding_preserves_order_and_batches_by_length(self):
        nodes = [TextNode(text="word " * length) for length in (300, 5, 120, 40, 900, 70, 8, 250, 15)]
        seen_batches, seen_sizes = [], []

        class Recorder(MockEmbedding):
            def get_text_embedding_batch(self, texts, **kwargs):
                seen_batches.append(list(texts))
                seen_sizes.append(self.embed_batch_size)
                return [[float(len(t)), 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0] for t in texts]

        embedder = Recorder(embed_dim=8, embed_batch_size=32)
        result = owned_index._embed_length_bucketed(embedder, nodes)
        expected = [node.get_content(metadata_mode=MetadataMode.EMBED) for node in nodes]
        self.assertEqual([vector[0] for vector in result], [float(len(t)) for t in expected])
        self.assertEqual(sorted(seen_batches[0]), sorted(expected))
        self.assertEqual(seen_batches[0], sorted(expected, key=len))
        self.assertEqual(seen_sizes, [owned_index._BUCKET_BATCH])
        self.assertEqual(embedder.embed_batch_size, 32)

    def setUp(self):
        self.work = tempfile.TemporaryDirectory(prefix="jarvis_owned_test_")
        self.addCleanup(self.work.cleanup)
        self.root = Path(self.work.name, "corpus")
        self.root.mkdir()
        self.persist = str(Path(self.work.name, "index"))
        self.embedder = MockEmbedding(embed_dim=8)

    def document(self, name, text):
        path = self.root / name
        path.write_text(text)
        return Document(text=text, metadata={"file_path": str(path), "file_name": name})

    def build(self, documents, store=None):
        return persistence.build_or_load_persistent_index(
            documents, store or SimpleVectorStore(), self.persist, self.embedder,
            owned_corpus_dir=str(self.root), owned_extensions=(".txt",),
        )

    def test_warm_load_skips_preparation_and_embedding(self):
        documents = [self.document("one.txt", "The committee approved the project schedule after the final review.")]
        first, _ = self.build(documents)
        with patch.object(owned_index, "_prepare_children", side_effect=AssertionError("unexpected preparation")), \
                patch.object(MockEmbedding, "get_text_embedding_batch", side_effect=AssertionError("unexpected embedding")):
            second, _ = self.build(documents)
        self.assertEqual(set(first.docstore.docs), set(second.docstore.docs))

    def test_multiple_write_batches_flush_once_and_remain_recoverable(self):
        documents = [self.document(f"message-{ordinal}.txt", "The committee approved the schedule after reviewing the project report.") for ordinal in range(65)]
        with patch.object(persistence, "_flush_vector_store", side_effect=RuntimeError("synthetic final flush failure")) as flush:
            with self.assertRaisesRegex(RuntimeError, "final flush failure"):
                self.build(documents)
        flush.assert_called_once()
        with patch.object(MockEmbedding, "_get_text_embedding", side_effect=AssertionError("unexpected re-embedding")), \
                patch.object(persistence, "_flush_vector_store", wraps=persistence._flush_vector_store) as flush:
            recovered, _ = self.build(documents)
        flush.assert_called_once()
        self.assertEqual(len(recovered.vector_store.data.embedding_dict), 65)

    def test_failed_insert_resumes_without_reembedding(self):
        documents = [self.document("one.txt", "The committee approved the project schedule after the final review.")]
        with patch.object(SimpleVectorStore, "add", side_effect=RuntimeError("synthetic interruption")):
            with self.assertRaises(RuntimeError):
                self.build(documents)

        def forbid_text_embedding(texts, **kwargs):
            self.assertEqual(texts, [], "Cached vectors must not be re-embedded.")
            return []

        with patch.object(MockEmbedding, "get_text_embedding_batch", side_effect=forbid_text_embedding):
            index, _ = self.build(documents)
        self.assertEqual(len(index.docstore.docs), 1)

    def test_vectors_round_trip_and_legacy_float64_blobs_still_load(self):
        vector = [0.5, -0.25, 0.125, 2.0]
        current = owned_index._embedding_blob(vector)
        legacy = struct.pack(f"<{len(vector)}d", *vector)
        self.assertEqual(len(current), len(vector) * 4)
        self.assertEqual(owned_index._embedding_values(current, len(vector)), vector)
        self.assertEqual(owned_index._embedding_values(legacy, None), vector)

    def test_checkpoints_written_before_float32_are_reused_not_reembedded(self):
        documents = [self.document("one.txt", "The committee approved the project schedule after the final review.")]
        with patch.object(SimpleVectorStore, "add", side_effect=RuntimeError("synthetic interruption")):
            with self.assertRaises(RuntimeError):
                self.build(documents)
        with contextlib.closing(sqlite3.connect(os.path.join(self.persist, "owned_index.sqlite3"))) as ledger:
            stored = ledger.execute("SELECT id, embedding, dims FROM children").fetchall()
            self.assertTrue(stored)
            with ledger:
                for identity, blob, dims in stored:
                    values = owned_index._embedding_values(blob, dims)
                    ledger.execute(
                        "UPDATE children SET embedding=?, dims=NULL WHERE id=?",
                        (struct.pack(f"<{len(values)}d", *values), identity),
                    )

        def forbid_text_embedding(texts, **kwargs):
            self.assertEqual(texts, [], "Legacy vectors must not be re-embedded.")
            return []

        with patch.object(MockEmbedding, "get_text_embedding_batch", side_effect=forbid_text_embedding):
            index, _ = self.build(documents)
        self.assertEqual(len(index.docstore.docs), 1)

    def test_changed_and_removed_sources_replace_exact_children(self):
        first = self.document("one.txt", "The initial schedule has been approved for review by the committee.")
        second = self.document("two.txt", "The second report describes the completed inspection and its findings.")
        original, _ = self.build([first, second])
        old_ids = set(original.docstore.docs)
        Path(second.metadata["file_path"]).unlink()
        changed = self.document("one.txt", "The revised schedule has been rejected after further committee review.")
        updated, _ = self.build([changed])
        self.assertEqual(len(updated.docstore.docs), 1)
        self.assertFalse(old_ids & set(updated.docstore.docs))
        self.assertEqual(set(updated.vector_store.data.embedding_dict), set(updated.docstore.docs))

    def test_partial_extraction_cannot_prune(self):
        first = self.document("one.txt", "The initial schedule has been approved for review by the committee.")
        second = self.document("two.txt", "The second report describes the completed inspection and its findings.")
        self.build([first, second])
        with self.assertRaisesRegex(ValueError, "inventory"):
            self.build([first])

    def test_missing_child_is_restored_from_cached_embedding(self):
        document = self.document("one.txt", "The committee reviewed the project schedule and recorded its decision. " * 350)
        first, storage = self.build([document])
        identities = set(first.docstore.docs)
        self.assertGreater(len(identities), 1)
        first.vector_store.delete_nodes([next(iter(identities))])
        storage.persist(self.persist)
        with patch.object(MockEmbedding, "_get_text_embedding", side_effect=AssertionError("unexpected embedding")):
            recovered, _ = self.build([document])
        self.assertEqual(set(recovered.vector_store.data.embedding_dict), identities)

    def test_changed_docstore_text_is_recovered_without_embedding(self):
        document = self.document("one.txt", "The committee approved the schedule after reviewing the final report.")
        first, storage = self.build([document])
        identity = next(iter(first.docstore.docs))
        original = first.docstore.get_node(identity)
        corrupted = original.model_copy(deep=True)
        corrupted.text = "This is unrelated corrupted text with the same node identity."
        storage.docstore.add_documents([corrupted], allow_update=True)
        storage.persist(self.persist)
        with patch.object(MockEmbedding, "_get_text_embedding", side_effect=AssertionError("unexpected embedding")):
            recovered, _ = self.build([document])
        self.assertEqual(recovered.docstore.get_node(identity).text, original.text)

    def test_failed_deletion_cannot_report_success(self):
        first = self.document("one.txt", "The committee approved the schedule after reviewing the final report.")
        self.build([first])
        changed = self.document("one.txt", "The committee rejected the schedule after reviewing a revised report.")
        with patch.object(SimpleVectorStore, "delete_nodes", side_effect=RuntimeError("synthetic deletion failure")):
            with self.assertRaisesRegex(RuntimeError, "deletion failure"):
                self.build([changed])
        with patch.object(MockEmbedding, "_get_text_embedding", side_effect=AssertionError("unexpected embedding")):
            recovered, _ = self.build([changed])
        self.assertEqual(len(recovered.vector_store.data.embedding_dict), 1)
        self.assertIn("rejected", next(iter(recovered.docstore.docs.values())).text)

    def test_missing_vector_storage_is_recovered_without_embedding(self):
        document = self.document("one.txt", "The committee approved the schedule after reviewing the final report.")
        first, _ = self.build([document])
        identities = set(first.docstore.docs)
        for path in Path(self.persist).glob("*vector_store.json"):
            path.unlink()
        with patch.object(MockEmbedding, "_get_text_embedding", side_effect=AssertionError("unexpected embedding")):
            recovered, _ = self.build([document])
        self.assertEqual(set(recovered.vector_store.data.embedding_dict), identities)


class PreparedCacheTests(unittest.TestCase):
    def test_preparation_preserves_original_embedding_inputs(self):
        text = "The committee reviewed the project schedule and recorded its decision. " * 350
        document = Document(text=text, metadata={"file_path": "/synthetic/report.txt", "file_name": "report.txt"})
        originals = [document.model_copy(deep=True)]
        indexing.ensure_document_metadata(originals[0])
        prepared = indexing.filter_informative_documents(indexing.split_large_docs(originals))
        baseline = run_transformations(prepared, Settings.transformations)
        first = owned_index._prepare_children([document], "test-signature")
        second = owned_index._prepare_children([document], "test-signature")
        self.assertEqual([node.get_content(MetadataMode.EMBED) for node in baseline], [node.get_content(MetadataMode.EMBED) for node in first])
        self.assertEqual([node.node_id for node in first], [node.node_id for node in second])
        self.assertEqual([node.metadata for node in baseline], [node.metadata for node in first])
        self.assertNotIn("source", document.metadata)

    def test_cache_reuses_preparation_and_owner_is_exclusive(self):
        document = Document(text="The committee approved the final schedule after reviewing the report.", metadata={"file_path": "/synthetic/report.txt"})
        with tempfile.TemporaryDirectory() as directory:
            os.chmod(directory, 0o755)
            with owned_index._ledger(directory, "owner") as ledger:
                self.assertEqual(os.stat(directory).st_mode & 0o777, 0o700)
                self.assertEqual(os.stat(os.path.join(directory, "owned_index.sqlite3")).st_mode & 0o777, 0o600)
                owned_index._prepare_cache(ledger, {"source": [document]}, "signature")
                with patch.object(owned_index, "_prepare_children", side_effect=AssertionError("unexpected preparation")):
                    owned_index._prepare_cache(ledger, {"source": [document]}, "signature")
                with self.assertRaises(RuntimeError):
                    with owned_index._ledger(directory, "owner"):
                        pass
            with self.assertRaises(ValueError):
                with owned_index._ledger(directory, "different-owner"):
                    pass


class ScheduleTests(unittest.TestCase):
    def test_pilot_paths_and_prepared_inputs_repeat_without_shared_state(self):
        from scripts.bench_mail_embedding import pilot_directory, prepare_batches

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory, "staged")
            source = root / "message.emlx"
            _write_emlx(str(source), "sender@example.com", "Schedule", "The committee approved the project schedule. " * 180)
            documents = EmlxReader().load_data(str(source))
            snapshots = []
            for _ in range(2):
                with pilot_directory(Path(directory)) as workspace:
                    self.assertEqual(workspace.stat().st_mode & 0o777, 0o700)
                    with self.assertRaises(FileExistsError):
                        with pilot_directory(Path(directory)):
                            self.fail("Concurrent pilot was allowed.")
                    copied = copy_sample(documents, root, workspace / "corpus")
                    batches, _ = prepare_batches(copied, 64)
                    snapshots.append([(node.get_content(MetadataMode.EMBED), node.metadata) for batch in batches for node in batch])
                self.assertFalse(workspace.exists())
            self.assertEqual(snapshots[0], snapshots[1])

    def test_pipeline_measurement_forwards_actual_embedding_calls(self):
        embedder = MockEmbedding(embed_dim=8)
        with measure_pipeline(embedder) as measured:
            vectors = embedder.get_text_embedding_batch(["Synthetic first input.", "Synthetic second input."])
            empty = embedder.get_text_embedding_batch([])
        self.assertEqual(len(vectors), 2)
        self.assertEqual(empty, [])
        self.assertEqual(measured["embedded_texts"], 2)
        self.assertEqual(measured["calls"]["embedding"], 2)
        self.assertGreaterEqual(measured["wall_seconds"], measured["seconds"]["embedding"])

    def test_pilot_revision_keeps_body_and_changes_only_copied_message(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory, "staged")
            source = root / "message.emlx"
            _write_emlx(str(source), "sender@example.com", "Schedule", "The committee approved the project schedule.")
            documents = EmlxReader().load_data(str(source))
            copied_root = Path(directory, "pilot")
            copied = copy_sample(documents, root, copied_root)
            updated = revise_sample_message(Path(copied[0].metadata["file_path"]), copied_root)
            self.assertEqual(EmlxReader().load_data(str(source))[0].metadata["email_subject"], "Schedule")
            self.assertEqual(updated[0].metadata["email_subject"], "Schedule [pilot revision]")
            self.assertIn("The committee approved the project schedule.", updated[0].text)
            with self.assertRaisesRegex(ValueError, "outside"):
                revise_sample_message(source, copied_root)

    def test_pilot_copy_preserves_content_and_original_metadata(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory, "staged")
            source = root / "message.emlx"
            _write_emlx(str(source), "sender@example.com", "Schedule", "The committee approved the project schedule.")
            documents = EmlxReader().load_data(str(source))
            documents[0].metadata["file_path"] = str(source)
            before = documents[0].model_copy(deep=True)
            copied = copy_sample(documents, root, Path(directory, "pilot"))
            self.assertEqual(documents[0].to_json(), before.to_json())
            self.assertEqual(copied[0].text, before.text)
            self.assertEqual(Path(copied[0].metadata["file_path"]).read_bytes(), source.read_bytes())
            self.assertNotEqual(copied[0].metadata["file_path"], before.metadata["file_path"])
            Path(copied[0].metadata["file_path"]).unlink()
            self.assertTrue(source.exists())

    def test_pilot_copy_rejects_sources_outside_staged_corpus(self):
        with tempfile.TemporaryDirectory() as directory:
            document = Document(text="Synthetic message.", metadata={"file_path": "/outside/message.emlx"})
            with self.assertRaisesRegex(ValueError, "outside"):
                copy_sample([document], Path(directory, "staged"), Path(directory, "pilot"))

    def test_padding_adapter_preserves_tokenizer_arguments(self):
        tokenizer = Mock()
        aligned = AlignedTokenizer(tokenizer, 128)
        texts = ["Every source token stays in the input."]
        aligned(texts, padding=True, truncation=False, return_tensors="pt")
        tokenizer.assert_called_once_with(
            texts, padding=True, truncation=False, return_tensors="pt", pad_to_multiple_of=128,
        )

    def test_baseline_and_bucketed_keep_every_index_and_boundary(self):
        lengths = [8, 2, 6, 4, 9, 3]
        baseline = embedding_order(lengths, [4, 2], False)
        bucketed = embedding_order(lengths, [4, 2], True)
        self.assertEqual(baseline, [[0, 1, 2, 3], [4, 5]])
        self.assertEqual(bucketed, [[1, 3, 2, 0], [5, 4]])
        for original, reordered in zip(baseline, bucketed):
            self.assertEqual(sorted(original), sorted(reordered))
        self.assertLess(padded_tokens(bucketed, lengths, 2), padded_tokens(baseline, lengths, 2))

    def test_incomplete_coverage_rejected(self):
        with self.assertRaises(ValueError):
            embedding_order([8, 2, 6], [2], True)


class MailRefreshSafetyTests(unittest.TestCase):
    def setUp(self):
        self.work = tempfile.TemporaryDirectory(prefix="jarvis_mail_safety_")
        self.addCleanup(self.work.cleanup)
        self.mail_root = os.path.join(self.work.name, "mail")
        self.corpus = os.path.join(self.work.name, "corpus")
        self.first = os.path.join(self.mail_root, "Inbox", "one.emlx")
        self.second = os.path.join(self.mail_root, "Archive", "two.emlx")
        _write_emlx(self.first, "sender@example.com", "Schedule", "Initial schedule.", "<one@example.com>")
        _write_emlx(self.second, "sender@example.com", "Decision", "A separate decision.", "<two@example.com>")
        self.doc_set = DocSet(name="mail", corpus_dir=self.corpus, type="mail", mail_root=self.mail_root)
        self.assertEqual(refresh_mail_set(self.doc_set)[2], [])
        self.dest = os.path.join(self.corpus, docsync_mail._msgid_key("<one@example.com>"))
        self.state_path = os.path.join(self.corpus, ".docsync_state.json")

    def test_partial_scan_leaves_corpus_and_state_untouched(self):
        real_stat = os.stat
        prior_state = os.stat(self.state_path).st_mtime_ns

        def fail_one(path, *args, **kwargs):
            if os.fspath(path) == self.second:
                raise PermissionError("synthetic stat failure")
            return real_stat(path, *args, **kwargs)

        with patch.object(docsync_mail.os, "stat", side_effect=fail_one):
            changed, _, failed = refresh_mail_set(self.doc_set)
        self.assertEqual(changed, [])
        self.assertTrue(failed)
        self.assertEqual(len(_corpus_emlx(self.corpus)), 2)
        self.assertEqual(os.stat(self.state_path).st_mtime_ns, prior_state)

    def test_walk_failure_leaves_corpus_untouched(self):
        def incomplete_walk(root, onerror=None):
            if onerror:
                onerror(PermissionError("synthetic traversal failure"))
            yield os.path.dirname(self.first), [], [os.path.basename(self.first)]

        with patch.object(docsync_mail.os, "walk", side_effect=incomplete_walk):
            changed, _, failed = refresh_mail_set(self.doc_set)
        self.assertEqual(changed, [])
        self.assertTrue(failed)
        self.assertEqual(len(_corpus_emlx(self.corpus)), 2)

    def test_failed_update_retries_next_refresh(self):
        _write_emlx(self.first, "sender@example.com", "Schedule", "The updated schedule has new details.", "<one@example.com>")
        with patch.object(docsync_mail.shutil, "copyfile", side_effect=OSError("synthetic copy failure")):
            self.assertTrue(refresh_mail_set(self.doc_set)[2])
        changed, _, failed = refresh_mail_set(self.doc_set)
        self.assertIn("<one@example.com>", changed)
        self.assertEqual(failed, [])
        with open(self.dest, "rb") as handle:
            self.assertIn(b"updated schedule", handle.read())

    def test_header_is_parsed_only_after_copy(self):
        original = docsync_mail._emlx_message_id
        parsed_paths = []

        def observe(path):
            parsed_paths.append(path)
            self.assertEqual(os.path.dirname(path), self.corpus)
            return original(path)

        with patch.object(docsync_mail, "_emlx_message_id", side_effect=observe):
            changed, _, failed = refresh_mail_set(self.doc_set, force=True)
        self.assertEqual(failed, [])
        self.assertEqual(len(changed), 2)
        self.assertEqual(len(parsed_paths), 2)

    def test_unchanged_scan_neither_copies_nor_rewrites_state(self):
        before = os.stat(self.state_path).st_mtime_ns
        with patch.object(docsync_mail.shutil, "copyfile", side_effect=AssertionError("unexpected copy")):
            changed, unchanged, failed = refresh_mail_set(self.doc_set)
        self.assertEqual((changed, len(unchanged), failed), ([], 2, []))
        self.assertEqual(os.stat(self.state_path).st_mtime_ns, before)

    def test_same_bytes_with_new_mtime_preserves_destination(self):
        before = os.stat(self.dest).st_mtime_ns
        source_stat = os.stat(self.first)
        os.utime(self.first, ns=(source_stat.st_atime_ns, source_stat.st_mtime_ns + 2_000_000_000))
        changed, unchanged, failed = refresh_mail_set(self.doc_set)
        self.assertEqual(changed, [])
        self.assertIn("<one@example.com>", unchanged)
        self.assertEqual(failed, [])
        self.assertEqual(os.stat(self.dest).st_mtime_ns, before)

    def test_same_size_subsecond_change_is_detected(self):
        source_stat = os.stat(self.first)
        _write_emlx(self.first, "sender@example.com", "Schedule", "Revised schedule.", "<one@example.com>")
        os.utime(self.first, ns=(source_stat.st_atime_ns, source_stat.st_mtime_ns + 1))
        self.assertEqual(os.stat(self.first).st_size, source_stat.st_size)
        self.assertIn("<one@example.com>", refresh_mail_set(self.doc_set)[0])

    def test_missing_state_never_erases_completed_copy(self):
        os.remove(self.state_path)
        with patch.object(docsync_mail.shutil, "copyfile", side_effect=OSError("synthetic copy failure")):
            changed, _, failed = refresh_mail_set(self.doc_set)
        self.assertEqual(changed, [])
        self.assertTrue(failed)
        self.assertEqual(len(_corpus_emlx(self.corpus)), 2)

    def test_legacy_signature_upgrade_keeps_destination_mtime(self):
        with open(self.state_path, encoding="utf-8") as handle:
            state = json.load(handle)
        for entry in state["_sources"].values():
            entry.pop("mtime_ns", None)
        with open(self.state_path, "w", encoding="utf-8") as handle:
            json.dump(state, handle)
        before = os.stat(self.dest).st_mtime_ns
        changed, _, failed = refresh_mail_set(self.doc_set)
        self.assertEqual((changed, failed), ([], []))
        self.assertEqual(os.stat(self.dest).st_mtime_ns, before)

    def test_copy_race_is_retried(self):
        source_stat = os.stat(self.first)
        os.utime(self.first, ns=(source_stat.st_atime_ns, source_stat.st_mtime_ns + 1))
        original_copy = shutil.copyfile

        def mutate_after_copy(source, destination):
            result = original_copy(source, destination)
            source_stat = os.stat(source)
            os.utime(source, ns=(source_stat.st_atime_ns, source_stat.st_mtime_ns + 1))
            return result

        before = os.stat(self.dest).st_mtime_ns
        with patch.object(docsync_mail.shutil, "copyfile", side_effect=mutate_after_copy):
            changed, _, failed = refresh_mail_set(self.doc_set)
        self.assertEqual(changed, [])
        self.assertTrue(failed)
        self.assertEqual(os.stat(self.dest).st_mtime_ns, before)
        self.assertEqual(refresh_mail_set(self.doc_set)[2], [])

    def test_unchanged_duplicate_does_not_mask_changed_copy(self):
        duplicate = os.path.join(os.path.dirname(self.first), "duplicate.emlx")
        shutil.copyfile(self.first, duplicate)
        self.assertEqual(refresh_mail_set(self.doc_set)[2], [])
        _write_emlx(duplicate, "sender@example.com", "Schedule", "Updated schedule for review.", "<one@example.com>")
        with patch.object(docsync_mail.os, "walk", return_value=[
            (os.path.dirname(self.first), [], ["one.emlx", "duplicate.emlx"]),
            (os.path.dirname(self.second), [], ["two.emlx"]),
        ]):
            changed, unchanged, failed = refresh_mail_set(self.doc_set)
        self.assertEqual(changed, ["<one@example.com>"])
        self.assertNotIn("<one@example.com>", unchanged)
        self.assertEqual(failed, [])

    def test_state_save_failure_is_reported_and_previous_state_survives(self):
        with open(self.state_path, "rb") as handle:
            before = handle.read()
        with patch.object(docsync_mail.os, "replace", side_effect=OSError("synthetic replace failure")):
            self.assertFalse(docsync_sources._save_state(self.corpus, {"replacement": True}))
        with open(self.state_path, "rb") as handle:
            self.assertEqual(handle.read(), before)
        self.assertFalse(glob.glob(os.path.join(self.corpus, ".docsync-*")))

    def test_cli_failure_exit_and_no_false_index_claim(self):
        output = io.StringIO()
        with patch.object(docsync, "load_document_sources", return_value=[self.doc_set]), \
                patch.object(docsync, "refresh_mail_set", return_value=([], [], ["synthetic failure"])), \
                contextlib.redirect_stdout(output):
            self.assertEqual(docsync.main([]), 1)
        self.assertIn("Refresh incomplete", output.getvalue())
        self.assertNotIn("index is up to date", output.getvalue())


class RemoteRefreshTests(unittest.TestCase):
    def test_conditional_downloads_and_identical_bytes_keep_mtime(self):
        import httpx

        with tempfile.TemporaryDirectory(prefix="jarvis_remote_sync_") as corpus:
            source = docsync_sources.DocSource(name="reference.pdf", url="https://example.com/reference.pdf")
            doc_set = DocSet(name="reference", corpus_dir=corpus, documents=[source])
            request = httpx.Request("GET", source.url)
            with patch.object(httpx, "Client") as factory:
                client = factory.return_value.__enter__.return_value
                client.get.side_effect = [
                    httpx.Response(200, content=b"synthetic reference bytes", headers={"ETag": '"v1"'}, request=request),
                    httpx.Response(304, request=request),
                    httpx.Response(200, content=b"synthetic reference bytes", headers={"ETag": '"v2"'}, request=request),
                ]
                self.assertEqual(docsync_sources.refresh_document_set(doc_set), ([source.name], [], []))
                destination = os.path.join(corpus, source.name)
                before = os.stat(destination).st_mtime_ns
                self.assertEqual(docsync_sources.refresh_document_set(doc_set), ([], [source.name], []))
                self.assertEqual(docsync_sources.refresh_document_set(doc_set), ([], [source.name], []))
                self.assertEqual(os.stat(destination).st_mtime_ns, before)
                self.assertEqual(client.get.call_args.kwargs["headers"]["If-None-Match"], '"v1"')

    def test_a_refresh_first_states_when_the_set_was_last_refreshed(self):
        with tempfile.TemporaryDirectory(prefix="jarvis_remote_sync_") as corpus:
            doc_set = DocSet(name="reference", corpus_dir=corpus, documents=[])
            out = io.StringIO()
            with patch.object(docsync, "load_document_sources", return_value=[doc_set]), \
                    patch.object(docsync, "refresh_document_set", return_value=(["a.pdf", "b.pdf"], [], [])), \
                    contextlib.redirect_stdout(out):
                docsync.main([])
                docsync.main([])
            first, second = [line for line in out.getvalue().splitlines() if "last refreshed" in line]
        self.assertIn("no earlier refresh recorded", first)
        self.assertRegex(second, r"last refreshed: \w{3} \d{1,2}, \d{4} \d{1,2}:\d{2} [AP]M \S+ \(2 changed\)")

    def test_a_private_local_recipe_adds_to_the_committed_one(self):
        with tempfile.TemporaryDirectory(prefix="jarvis_recipe_") as folder:
            committed = os.path.join(folder, "document_sources.json")
            with open(committed, "w", encoding="utf-8") as handle:
                json.dump({"sets": [
                    {"name": "reference", "corpus_dir": "ref", "match_any": ["guide"],
                     "documents": [{"name": "public.pdf", "url": "https://example.com/public.pdf"}]},
                    {"name": "no_folder", "documents": []},
                ]}, handle)
            with open(os.path.join(folder, "document_sources.local.json"), "w", encoding="utf-8") as handle:
                json.dump({"sets": [
                    # Extends the committed set: new document and term only, no duplicates.
                    {"name": "reference", "match_any": ["guide", "state plan"], "documents": [
                        {"name": "public.pdf", "url": "https://example.com/public.pdf"},
                        {"name": "private.pdf", "url": "https://example.com/private.pdf"}]},
                    {"name": "extra", "corpus_dir": "extra", "documents": []},
                    {"name": "unknown_without_folder", "documents": []},
                ]}, handle)
            with patch.object(docsync_sources, "_DEFAULT_CONFIG", committed), \
                    patch.dict(os.environ, {}, clear=False):
                os.environ.pop("JARVIS_DOCUMENT_SOURCES", None)
                merged = {s.name: s for s in docsync_sources.load_document_sources()}
                self.assertEqual(sorted(merged), ["extra", "reference"])
                self.assertEqual([d.name for d in merged["reference"].documents], ["public.pdf", "private.pdf"])
                self.assertEqual(merged["reference"].match_any, ["guide", "state plan"])
                # An explicit recipe (as the evaluations pass) is read alone.
                alone = docsync_sources.load_document_sources(committed)
                self.assertEqual([(s.name, len(s.documents)) for s in alone], [("reference", 1)])
                with patch.dict(os.environ, {"JARVIS_DOCUMENT_SOURCES": committed}):
                    self.assertEqual(len(docsync_sources.load_document_sources()[0].documents), 1)


class EditionTests(unittest.TestCase):
    """A refresh that brings a newer edition keeps the copy it replaces, named
    for when that copy was published (docsync.editions)."""

    class _Reader:
        """Stands in for the model: reads the printed "Tax year" and "(Rev. M/YYYY)"
        from the opening text only, as the prompt asks."""

        def chat(self, messages):
            opening = messages[0].content.split("Opening text:\n", 1)[1].split("\n\nClosing text:", 1)[0]
            tax = re.search(r"Tax year (\d{4})", opening)
            rev = re.search(r"\(Rev\. (\d{1,2})/(\d{4})\)", opening)
            published = f"{rev.group(2)}-{int(rev.group(1)):02d}" if rev else "NONE"
            reply = f"PUBLISHED: {published}; TAX YEAR: {tax.group(1) if tax else 'NONE'}"
            return SimpleNamespace(message=SimpleNamespace(content=reply))

    @staticmethod
    def _edition(year, month):
        return f"Reference guide. Tax year {year}. (Rev. {month}/{year + 1})".encode()

    def test_a_newer_edition_keeps_the_replaced_copy_named_for_its_publication(self):
        import httpx
        from jarvisrag.docsync import editions

        with tempfile.TemporaryDirectory(prefix="jarvis_editions_") as root:
            corpus = os.path.join(root, "reference_corpus")
            source = docsync_sources.DocSource(name="guide.txt", url="https://example.com/guide.txt")
            doc_set = DocSet(name="reference", corpus_dir=corpus, documents=[source])
            reader = self._Reader()

            def keep(name, old, new):
                editions.archive_replaced(corpus, name, old, new, reader)

            request = httpx.Request("GET", source.url)
            bodies = [self._edition(2022, 1), self._edition(2023, 1), self._edition(2023, 6),
                      self._edition(2024, 1), self._edition(2025, 1), self._edition(2026, 1)]
            with patch.object(httpx, "Client") as factory:
                factory.return_value.__enter__.return_value.get.side_effect = [
                    httpx.Response(200, content=body, request=request) for body in bodies]
                for _ in bodies:
                    docsync_sources.refresh_document_set(doc_set, keep_edition=keep)
            kept = sorted(os.listdir(editions.editions_dir(corpus)))
            # 2023's June revision replaced its January copy as the current file and
            # was kept once 2024 arrived; only the newest three years remain.
            self.assertEqual(kept, [
                "guide (2023 tax year, published 2024-06).txt",
                "guide (2024 tax year, published 2025-01).txt",
                "guide (2025 tax year, published 2026-01).txt",
            ])
            with open(os.path.join(editions.editions_dir(corpus), kept[0]), "rb") as handle:
                self.assertEqual(handle.read(), self._edition(2023, 6))
            with open(os.path.join(corpus, "guide.txt"), "rb") as handle:
                self.assertEqual(handle.read(), self._edition(2026, 1))
            # The temporary download never stays in the corpus, where it would be indexed.
            self.assertEqual(sorted(n for n in os.listdir(corpus) if not n.startswith(".")), ["guide.txt"])

    def test_a_printed_date_wins_over_the_file_date_and_a_guess_is_refused(self):
        import fitz
        from jarvisrag.docsync import editions

        def model(reply):
            return SimpleNamespace(chat=lambda messages: SimpleNamespace(message=SimpleNamespace(content=reply)))

        with tempfile.TemporaryDirectory(prefix="jarvis_editions_") as folder:
            path = os.path.join(folder, "booklet.pdf")
            pdf = fitz.open()
            pdf.new_page().insert_text((72, 72), "Benefits booklet (3/2024) previous editions obsolete")
            pdf.set_metadata({"modDate": "D:20250610120000"})
            pdf.save(path)
            pdf.close()
            printed = editions.read_edition(path, model("PUBLISHED: 2024-03; TAX YEAR: NONE"))
            self.assertEqual((printed.published, printed.tax_year), ("2024-03", None))
            # A year not written in the document is a guess: the file's modified date is used.
            self.assertEqual(editions.read_edition(path, model("PUBLISHED: 2019-05; TAX YEAR: NONE")).published, "2025-06")
            self.assertEqual(editions.read_edition(path, model("PUBLISHED: NONE; TAX YEAR: NONE")).published, "2025-06")
            self.assertIsNone(editions.read_edition(path, None))  # without the model nothing printed can be told

    def test_an_added_edition_must_be_earlier_than_the_current_copy(self):
        from jarvisrag.docsync import editions

        with tempfile.TemporaryDirectory(prefix="jarvis_editions_") as root:
            corpus = os.path.join(root, "reference_corpus")
            os.makedirs(corpus)
            with open(os.path.join(corpus, "guide.txt"), "wb") as handle:
                handle.write(self._edition(2025, 1))
            older, same = os.path.join(root, "older.txt"), os.path.join(root, "same.txt")
            for path, body in ((older, self._edition(2024, 1)), (same, self._edition(2025, 3))):
                with open(path, "wb") as handle:
                    handle.write(body)
            kept, _why = editions.add_edition(corpus, "guide.txt", older, self._Reader())
            self.assertEqual(kept, "guide (2024 tax year, published 2025-01).txt")
            kept, why = editions.add_edition(corpus, "guide.txt", same, self._Reader())
            self.assertIsNone(kept)
            self.assertIn("not earlier", why)


class MailExclusionTests(unittest.TestCase):
    """Excluded mailboxes must drop only messages filed NOWHERE else."""

    def setUp(self):
        self.work = tempfile.TemporaryDirectory(prefix="jarvis_mail_exclude_")
        self.addCleanup(self.work.cleanup)
        self.mail_root = os.path.join(self.work.name, "mail")
        self.corpus = os.path.join(self.work.name, "corpus")
        account = os.path.join(self.mail_root, "V10", "acct")
        self.inbox = os.path.join(account, "INBOX.mbox", "Data", "Messages")
        self.trash = os.path.join(account, "Trash.mbox", "Data", "Messages")
        self.spam = os.path.join(account, "Spam.mbox", "Data", "Messages")
        # "Trashed Drafts" must survive: it merely CONTAINS an excluded word.
        self.lookalike = os.path.join(account, "Trashed Drafts.mbox", "Data", "Messages")

    def _write(self, folder, name, message_id):
        _write_emlx(os.path.join(folder, name), "s@example.com", "Subject", "Body text.", message_id)

    def _refresh(self, exclude):
        doc_set = DocSet(name="mail", corpus_dir=self.corpus, type="mail",
                         mail_root=self.mail_root, exclude_folders=exclude)
        changed, unchanged, failed = refresh_mail_set(doc_set)
        self.assertEqual(failed, [])
        return changed, unchanged

    def test_excludes_only_messages_with_no_other_copy(self):
        self._write(self.inbox, "1.emlx", "<keep@example.com>")
        self._write(self.trash, "1.emlx", "<keep@example.com>")   # same message, also in Trash
        self._write(self.trash, "2.emlx", "<drop@example.com>")   # Trash only
        self._write(self.spam, "3.emlx", "<spam@example.com>")    # Spam only
        self._write(self.lookalike, "4.emlx", "<lookalike@example.com>")

        self._refresh(["Trash", "Spam"])
        staged = {os.path.basename(p) for p in _corpus_emlx(self.corpus)}
        self.assertIn(docsync_mail._msgid_key("<keep@example.com>"), staged)
        self.assertIn(docsync_mail._msgid_key("<lookalike@example.com>"), staged)
        self.assertNotIn(docsync_mail._msgid_key("<drop@example.com>"), staged)
        self.assertNotIn(docsync_mail._msgid_key("<spam@example.com>"), staged)
        self.assertEqual(len(staged), 2)

    def test_enabling_exclusion_prunes_already_staged_messages(self):
        self._write(self.inbox, "1.emlx", "<keep@example.com>")
        self._write(self.trash, "2.emlx", "<drop@example.com>")
        self._refresh([])
        self.assertEqual(len(_corpus_emlx(self.corpus)), 2)

        changed, _ = self._refresh(["Trash"])
        self.assertIn("removed:<drop@example.com>", changed)
        staged = {os.path.basename(p) for p in _corpus_emlx(self.corpus)}
        self.assertEqual(staged, {docsync_mail._msgid_key("<keep@example.com>")})

    def test_no_exclusion_configured_keeps_everything(self):
        self._write(self.inbox, "1.emlx", "<keep@example.com>")
        self._write(self.trash, "2.emlx", "<drop@example.com>")
        self._refresh([])
        self.assertEqual(len(_corpus_emlx(self.corpus)), 2)

    def test_segment_matching_is_case_insensitive_and_ignores_mbox_suffix(self):
        wanted = docsync_mail._normalized_mailbox_names(["Trash", " spam "])
        self.assertTrue(docsync_mail._excluded_mailbox(os.path.join("acct", "TRASH.mbox", "m.emlx"), wanted))
        self.assertTrue(docsync_mail._excluded_mailbox(os.path.join("acct", "Spam", "m.emlx"), wanted))
        self.assertFalse(docsync_mail._excluded_mailbox(os.path.join("acct", "Trashed Drafts.mbox", "m.emlx"), wanted))
        self.assertFalse(docsync_mail._excluded_mailbox(os.path.join("acct", "Inbox.mbox", "m.emlx"), wanted))
        # An empty configuration must never exclude anything.
        self.assertFalse(docsync_mail._excluded_mailbox(os.path.join("Trash.mbox", "m.emlx"), set()))


class MailAccountScopeTests(unittest.TestCase):
    """Account scope is env-driven so no machine-specific id is ever committed."""

    def setUp(self):
        self.work = tempfile.TemporaryDirectory(prefix="jarvis_mail_account_")
        self.addCleanup(self.work.cleanup)
        self.mail_root = os.path.join(self.work.name, "mail")
        self.corpus = os.path.join(self.work.name, "corpus")
        self.keep = os.path.join(self.mail_root, "V10", "ACCT-KEEP", "INBOX.mbox", "Data", "Messages")
        self.other = os.path.join(self.mail_root, "V10", "ACCT-OTHER", "INBOX.mbox", "Data", "Messages")
        _write_emlx(os.path.join(self.keep, "1.emlx"), "s@example.com", "S", "Body.", "<keep@example.com>")
        _write_emlx(os.path.join(self.other, "2.emlx"), "s@example.com", "S", "Body.", "<other@example.com>")
        # One message filed in BOTH accounts must survive scoping.
        _write_emlx(os.path.join(self.keep, "3.emlx"), "s@example.com", "S", "Body.", "<both@example.com>")
        _write_emlx(os.path.join(self.other, "3.emlx"), "s@example.com", "S", "Body.", "<both@example.com>")

    def _staged(self):
        return {os.path.basename(p) for p in _corpus_emlx(self.corpus)}

    def _refresh(self, accounts):
        doc_set = DocSet(name="mail", corpus_dir=self.corpus, type="mail",
                         mail_root=self.mail_root, include_accounts=accounts)
        changed, unchanged, failed = refresh_mail_set(doc_set)
        self.assertEqual(failed, [])
        return changed

    def test_scoping_to_one_account_drops_only_the_others(self):
        self._refresh(["ACCT-KEEP"])
        self.assertEqual(self._staged(), {
            docsync_mail._msgid_key("<keep@example.com>"),
            docsync_mail._msgid_key("<both@example.com>"),
        })

    def test_unset_scope_indexes_every_account(self):
        with patch.dict(os.environ, {"JARVIS_MAIL_ACCOUNTS": ""}, clear=False):
            self._refresh([])
        self.assertEqual(len(self._staged()), 3)

    def test_environment_supplies_the_account_when_the_set_is_empty(self):
        with patch.dict(os.environ, {"JARVIS_MAIL_ACCOUNTS": "acct-keep"}, clear=False):
            self._refresh([])
        self.assertEqual(self._staged(), {
            docsync_mail._msgid_key("<keep@example.com>"),
            docsync_mail._msgid_key("<both@example.com>"),
        })

    def test_narrowing_scope_prunes_previously_staged_accounts(self):
        with patch.dict(os.environ, {"JARVIS_MAIL_ACCOUNTS": ""}, clear=False):
            self._refresh([])
        self.assertEqual(len(self._staged()), 3)
        changed = self._refresh(["ACCT-KEEP"])
        self.assertIn("removed:<other@example.com>", changed)
        self.assertNotIn(docsync_mail._msgid_key("<other@example.com>"), self._staged())


def _write_emlx(path: str, sender: str, subject: str, body: str, message_id: str | None = None) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    header = (
        f"From: {sender}\n"
        f"To: me@example.com\n"
        f"Subject: {subject}\n"
    )
    if message_id:
        header += f"Message-ID: {message_id}\n"
    msg = (
        header
        + "Date: Mon, 1 Jan 2026 10:00:00 -0500\n"
        + "Content-Type: text/plain; charset=utf-8\n"
        + "\n"
        + f"{body}\n"
    ).encode("utf-8")
    framed = str(len(msg)).encode("ascii") + b"\n" + msg + b'<?xml version="1.0"?><plist></plist>'
    with open(path, "wb") as handle:
        handle.write(framed)


def _corpus_emlx(corpus_dir: str) -> list[str]:
    return sorted(glob.glob(os.path.join(corpus_dir, "*.emlx")))


def run_tests() -> None:
    work = tempfile.mkdtemp(prefix="jarvis_mailtest_")
    try:
        mail_root = os.path.join(work, "mail")
        corpus = os.path.join(work, "corpus")
        inbox = os.path.join(mail_root, "V10", "acct", "INBOX.mbox", "Data", "Messages")
        archive = os.path.join(mail_root, "V10", "acct", "Archive.mbox", "Data", "Messages")

        # Message A exists TWICE (Gmail stores one email under two folders).
        _write_emlx(os.path.join(inbox, "1.emlx"), "Alice <alice@example.com>", "Quarterly report", "The quarterly report body.", "<a@example.com>")
        _write_emlx(os.path.join(archive, "1.emlx"), "Alice <alice@example.com>", "Quarterly report", "The quarterly report body.", "<a@example.com>")
        # Message B is unique.
        _write_emlx(os.path.join(inbox, "2.emlx"), "Bob <bob@example.com>", "Lunch plans", "Lunch Friday works.", "<b@example.com>")

        ds = DocSet(name="mail", corpus_dir=corpus, type="mail", mail_root=mail_root)

        # First run: 3 source files, 2 Message-IDs -> 2 corpus documents (deduped).
        changed, unchanged, failed = refresh_mail_set(ds)
        assert len(changed) == 2 and failed == [], f"first run c={changed} f={failed}"
        assert len(_corpus_emlx(corpus)) == 2, "dedup: 3 files with 2 Message-IDs -> 2 docs"

        # Idempotent: nothing changes on a second run.
        changed, unchanged, failed = refresh_mail_set(ds)
        assert changed == [] and len(unchanged) == 2 and failed == [], \
            f"idempotent c={changed} u={unchanged} f={failed}"

        # New unique message is added.
        _write_emlx(os.path.join(inbox, "3.emlx"), "Carol <carol@example.com>", "Invoice 42", "Invoice 42 mentions invoices.", "<c@example.com>")
        changed, unchanged, failed = refresh_mail_set(ds)
        assert len(changed) == 1 and len(_corpus_emlx(corpus)) == 3, f"add-one c={changed}"

        # Remove ONE copy of A: still referenced by the other copy -> NOT pruned.
        os.remove(os.path.join(archive, "1.emlx"))
        changed, unchanged, failed = refresh_mail_set(ds)
        assert not any(k.startswith("removed:") for k in changed), f"should not prune A yet: {changed}"
        assert len(_corpus_emlx(corpus)) == 3, "one duplicate removed, doc retained"

        # Remove the LAST copy of A: now it is pruned.
        os.remove(os.path.join(inbox, "1.emlx"))
        changed, unchanged, failed = refresh_mail_set(ds)
        assert any(k.startswith("removed:") for k in changed), f"expected prune of A: {changed}"
        assert len(_corpus_emlx(corpus)) == 2, "A fully gone -> 2 docs"

        # FDA guard: an empty scan must never wipe the corpus.
        for folder in (inbox, archive):
            for leftover in glob.glob(os.path.join(folder, "*.emlx")):
                os.remove(leftover)
        changed, unchanged, failed = refresh_mail_set(ds)
        assert changed == [] and failed, f"guard should report failure, not deletions: c={changed} f={failed}"
        assert len(_corpus_emlx(corpus)) == 2, "guard must preserve the corpus"

        # EmlxReader parses the deduped corpus into text + header metadata.
        subjects, bodies = set(), ""
        for path in _corpus_emlx(corpus):
            docs = EmlxReader().load_data(path)
            assert len(docs) == 1, f"one Document per message, got {len(docs)}"
            doc = docs[0]
            subjects.add(doc.metadata.get("email_subject", ""))
            assert doc.metadata.get("email_from") and doc.metadata.get("extracted_by") == "emlx"
            bodies += doc.text
        assert "Invoice 42" in subjects, f"subjects={subjects}"
        assert "invoices" in bodies, "message body text should be present"

        # No-Message-ID fallback: a message without a Message-ID is kept (not merged).
        work2 = tempfile.mkdtemp(prefix="jarvis_mailtest2_")
        try:
            mr2 = os.path.join(work2, "mail")
            cp2 = os.path.join(work2, "corpus")
            box2 = os.path.join(mr2, "V10", "acct", "INBOX.mbox", "Data", "Messages")
            _write_emlx(os.path.join(box2, "9.emlx"), "Dave <dave@example.com>", "No id here", "Body without a message id.", None)
            ds2 = DocSet(name="mail", corpus_dir=cp2, type="mail", mail_root=mr2)
            changed, unchanged, failed = refresh_mail_set(ds2)
            assert len(changed) == 1 and len(_corpus_emlx(cp2)) == 1 and failed == [], \
                f"no-msgid fallback c={changed} f={failed}"
        finally:
            shutil.rmtree(work2, ignore_errors=True)

    finally:
        shutil.rmtree(work, ignore_errors=True)


class MailFlowTests(unittest.TestCase):
    def test_deduplication_delta_and_reader_flow(self):
        run_tests()


class MailCitationTests(unittest.TestCase):
    """A domain-routed answer must cite the message, not its sha1 filename."""

    def _node(self, **metadata):
        return TextNode(text="body", metadata=metadata)

    def test_email_evidence_cites_subject_sender_and_date(self):
        from jarvisrag.answer.domains import _domain_reference_lines

        node = self._node(
            file_name="3f8a1c9e2b7d4a6f8c0e1d2b3a4c5d6e7f8a9b0c.emlx",
            email_subject="Quarterly budget review",
            email_from="Alex Example <alex@example.com>",
            email_date="Tue, 3 Sep 2026 09:14:00 -0400",
        )
        lines = ["- 3f8a1c9e2b7d4a6f8c0e1d2b3a4c5d6e7f8a9b0c.emlx: the budget was approved"]
        references, superseded = _domain_reference_lines(lines, [node])
        self.assertEqual(
            references,
            ['Email: "Quarterly budget review" from Alex Example <alex@example.com> '
             "(Tue, 3 Sep 2026 09:14:00 -0400)"],
        )
        self.assertNotIn("3f8a1c9e", references[0])
        self.assertIn("3f8a1c9e2b7d4a6f8c0e1d2b3a4c5d6e7f8a9b0c.emlx", superseded)

    def test_non_email_domain_evidence_keeps_its_file_label(self):
        from jarvisrag.answer.domains import _domain_reference_lines

        node = self._node(file_name="OPM_C050.pdf")
        lines = ["- OPM_C050.pdf, page 40: components of the basic annuity"]
        self.assertEqual(
            _domain_reference_lines(lines, [node]), (["OPM_C050.pdf, page 40"], set())
        )

    def test_a_message_without_a_subject_is_still_never_cited_by_filename(self):
        from jarvisrag.answer.domains import _domain_reference_lines

        node = self._node(file_name="abc123.emlx", email_subject="", email_from="a@example.com")
        references, superseded = _domain_reference_lines(["- abc123.emlx: body"], [node])
        self.assertEqual(references, ["Email (no subject) from a@example.com"])
        self.assertIn("abc123.emlx", superseded)

    def test_printed_answer_drops_a_citation_of_the_email_label_with_or_without_extension(self):
        from jarvisrag.answer.display import _format_response_for_display

        label = "0f1e2d3c4b5a69788796a5b4.emlx"
        answer = ("The total was $1,200 (0f1e2d3c4b5a69788796a5b4) and the order was placed on 3/4/2025 "
                  "(0f1e2d3c4b5a69788796a5b4.emlx). The rule is in section 24 (irc).")
        shown = _format_response_for_display(answer, None, ['Email: "Order" from shop@example.com'], {label})
        body = shown.split("\n\nReferences:")[0]
        self.assertNotIn("0f1e2d3c", body)
        self.assertIn("The total was $1,200 and the order was placed on 3/4/2025.", body)
        self.assertIn("(irc)", body)  # citations of other sources are untouched

    def test_only_delivered_evidence_is_cited(self):
        from jarvisrag.answer import pipeline as answer_module

        # The domain cap now follows JARVIS_MAX_EVIDENCE_LINES (default 30) so it
        # never sits tighter than the retriever's own output. Pin a small cap here
        # so truncation is exercised deterministically regardless of the default.
        cap = 5
        nodes = [self._node(file_name=f"m{i}.emlx", email_subject=f"Subject {i}") for i in range(cap + 8)]
        lines = [f"- m{i}.emlx: body {i}" for i in range(cap + 8)]
        with patch.dict(os.environ, {"JARVIS_MAX_EVIDENCE_LINES": str(cap)}), \
                _patch_answer("_retrieve_query_supported_evidence", return_value=(lines, nodes)):
            delivered, references, superseded = answer_module._retrieve_domain_evidence(
                "what did the email say", [Domain(name="mail", retriever=object())]
            )
        self.assertEqual(len(delivered), cap)
        self.assertEqual(len(references), cap)
        self.assertEqual(len(superseded), cap)
        self.assertIn('Email: "Subject 0"', references)
        self.assertNotIn(f'Email: "Subject {cap}"', references)

    def test_every_routed_domain_is_represented_under_the_shared_cap(self):
        from jarvisrag.answer import pipeline as answer_module

        cap = 6
        first = [f"- a{i}.pdf: alpha {i}" for i in range(20)]
        second = [f"- b{i}.pdf: beta {i}" for i in range(2)]
        retrievers = {"first": object(), "second": object()}
        by_retriever = {id(retrievers["first"]): first, id(retrievers["second"]): second}

        def retrieve(_query, retriever, **_kwargs):
            return by_retriever[id(retriever)], []

        domains = [Domain(name=name, retriever=retriever) for name, retriever in retrievers.items()]
        with patch.dict(os.environ, {"JARVIS_MAX_EVIDENCE_LINES": str(cap)}), \
                _patch_answer("_retrieve_query_supported_evidence", side_effect=retrieve):
            delivered, _refs, _superseded = answer_module._retrieve_domain_evidence("question", domains)
            single, _r, _s = answer_module._retrieve_domain_evidence("question", domains[:1])
        self.assertEqual(len(delivered), cap)
        self.assertEqual(delivered[:4], [first[0], second[0], first[1], second[1]])
        self.assertEqual(delivered[4:], first[2:4], "unused slots go to the domain that has more")
        self.assertEqual(single, first[:cap], "a single domain keeps its own order")

    def test_a_failing_domain_does_not_block_the_others(self):
        from jarvisrag.answer import pipeline as answer_module

        good = [f"- g{i}.pdf: good {i}" for i in range(3)]

        def retrieve(_query, retriever, **_kwargs):
            if retriever == "broken":
                raise RuntimeError("synthetic lookup failure")
            return good, []

        domains = [Domain(name="broken", retriever="broken"), Domain(name="good", retriever="good")]
        with _patch_answer("_retrieve_query_supported_evidence", side_effect=retrieve):
            delivered, _refs, _superseded = answer_module._retrieve_domain_evidence("question", domains)
        self.assertEqual(delivered, good)

    def test_references_survive_when_the_model_cites_nothing_in_prose(self):
        from jarvisrag.answer.display import _format_response_for_display

        rendered = _format_response_for_display(
            "The budget was approved.", None, ['Email: "Quarterly budget review"']
        )
        self.assertIn("References:", rendered)
        self.assertIn('Email: "Quarterly budget review"', rendered)

    def test_domain_lookup_failure_yields_no_evidence_and_no_references(self):
        from jarvisrag.answer.domains import _retrieve_domain_evidence

        self.assertEqual(_retrieve_domain_evidence("question", None), ([], [], set()))

    def test_message_filenames_are_never_spoken_or_printed(self):
        """A sha1(Message-ID).emlx name must not survive into the spoken or the
        printed answer, and must not reappear as its own References entry once a
        Subject/From/Date reference has replaced it."""
        from jarvisrag.answer.display import _format_response_for_display
        from jarvisrag.speech import _strip_inline_citations, _strip_source_filenames_for_speech

        name = "3f8a1c9e2b7d4a6f8c0e1d2b3a4c5d6e7f8a9b0c.emlx"
        prose = f"The budget was approved in {name}, and a follow-up was sent ({name})."

        spoken = _strip_source_filenames_for_speech(_strip_inline_citations(prose))
        self.assertNotIn(".emlx", spoken)
        self.assertNotIn("3f8a1c9e", spoken)
        self.assertIn("budget was approved", spoken)

        rendered = _format_response_for_display(
            prose, None, ['Email: "Quarterly budget review"'], {name.lower()}
        )
        self.assertNotIn(".emlx", rendered)
        self.assertIn('Email: "Quarterly budget review"', rendered)

    def test_every_ingested_extension_is_citation_suppressed(self):
        """The spoken/printed citation regex must cover the whole ingest list;
        mail (.emlx) and web archives (.html/.mhtml) were previously missed."""
        import re as _re
        from jarvisrag.answer.bootstrap import DOCUMENT_EXTENSIONS, IMAGE_EXTENSIONS
        from jarvisrag.speech import _CITATION_FILE_EXT

        pattern = _re.compile(rf"^(?:{_CITATION_FILE_EXT})$", _re.IGNORECASE)
        for ext in list(DOCUMENT_EXTENSIONS) + list(IMAGE_EXTENSIONS):
            with self.subTest(ext=ext):
                self.assertTrue(pattern.match(ext.lstrip(".")), f"{ext} not citation-suppressed")


def verify_live_milvus():
    """Explicit local-service validation using only a uniquely named disposable collection."""
    from jarvisrag.iotools import _is_port_open

    if not _is_port_open("127.0.0.1", "19530", timeout=2.0):
        raise RuntimeError("Live email validation requires local Milvus on 127.0.0.1:19530.")
    collection = "jarvis_mail_validation_" + uuid.uuid4().hex
    store = create_milvus_vector_store(collection_name=collection, dim=8)
    if store.has_collection():
        raise RuntimeError("Refusing to reuse an existing validation collection.")
    try:
        with tempfile.TemporaryDirectory(prefix="jarvis_mail_live_") as directory:
            root = Path(directory, "corpus")
            root.mkdir()
            persist = str(Path(directory, "index"))
            path = root / "one.txt"
            text = "The committee reviewed the project schedule and recorded its decision. " * 350
            path.write_text(text)
            document = Document(text=text, metadata={"file_path": str(path), "file_name": path.name})
            embedder = MockEmbedding(embed_dim=8)

            def build(documents, active_store=store):
                return persistence.build_or_load_persistent_index(
                    documents, active_store, persist, embedder,
                    owned_corpus_dir=str(root), owned_extensions=(".txt",),
                )

            original_add = MilvusVectorStore.add

            def partially_insert(active_store, nodes, **kwargs):
                original_add(active_store, nodes[:max(1, len(nodes) // 2)], **kwargs)
                raise RuntimeError("synthetic interruption after partial insertion")

            with patch.object(MilvusVectorStore, "add", new=partially_insert):
                try:
                    build([document])
                except RuntimeError as error:
                    assert "synthetic interruption" in str(error)
                else:
                    raise AssertionError("The interruption probe did not execute.")
            partial = store.indexed_node_ids()
            assert partial
            with patch.object(MockEmbedding, "_get_text_embedding", side_effect=AssertionError("unexpected re-embedding")):
                index, _ = build([document])
                expected = set(index.docstore.docs)
                assert partial < expected
                assert store.indexed_node_ids() == expected
                reconnected = create_milvus_vector_store(collection_name=collection, dim=8)
                try:
                    warm, _ = build([document], reconnected)
                    assert set(warm.docstore.docs) == expected
                    result = reconnected.query(VectorStoreQuery(query_embedding=[0.5] * 8, similarity_top_k=2))
                    assert result.ids and set(result.ids) <= expected
                finally:
                    if reconnected._client is not None:
                        reconnected._client.close()
                store.delete_nodes([next(iter(expected))], strict=True)
                store.flush()
                repaired, _ = build([document])
                assert set(repaired.docstore.docs) == store.indexed_node_ids() == expected
            extra = [TextNode(id_=f"synthetic-retention-{ordinal}", text="Synthetic retention check.", embedding=[0.5] * 8) for ordinal in range(5001)]
            store.add(extra, upsert=True)
            retained = store.indexed_node_ids()
            assert len(retained) == len(expected) + 5001
            store.add(extra[:3], upsert=True)
            assert store.indexed_node_ids() == retained
            with patch.object(MockEmbedding, "_get_text_embedding", side_effect=AssertionError("unexpected re-embedding")):
                build([document])
            assert store.indexed_node_ids() == expected
            changed_text = "The committee rejected the revised schedule after further review."
            path.write_text(changed_text)
            changed, _ = build([Document(text=changed_text, metadata=dict(document.metadata))])
            assert store.indexed_node_ids() == set(changed.docstore.docs)
            assert not expected & set(changed.docstore.docs)
            path.unlink()
            empty, _ = build([])
            assert not store.indexed_node_ids() and not empty.docstore.docs
            print("Live email validation passed: partial-write resume, warm search, child repair, >5000 retention, idempotent upsert, deltas and deletion.")
    finally:
        if store._client is not None:
            try:
                if store._client.has_collection(collection):
                    store._client.drop_collection(collection)
                assert not store._client.has_collection(collection)
                print("Disposable email validation collection removed.")
            finally:
                store._client.close()


class EmlxHtmlCleaningTests(unittest.TestCase):
    """An HTML-only email body must reduce to readable text: no <style>/<script>
    rule/code text, entities decoded, zero-width chars gone, whitespace
    collapsed -- while the From/To/Date/Subject metadata is preserved. Regression
    for the case where CSS ('a:hover { ... }') leaked into the answer."""

    _HTML = (
        "<html><head>"
        "<style>a:hover { border-style: none; text-decoration: underline rgb(57,60,65); }</style>"
        "<script>var t = 1; document.write(\"x\");</script>"
        "</head><body>\ufeff"
        "Your RMA is <b>ABC-0000EXAMPLE</b>. Return label&nbsp;tracking: 1Z999&amp;AA."
        "<!-- tracking pixel --></body></html>"
    )

    def test_html_to_text_strips_style_script_and_decodes(self):
        out = EmlxReader._html_to_text(self._HTML)
        self.assertIn("Your RMA is ABC-0000EXAMPLE", out)
        self.assertIn("1Z999&AA", out)          # &amp; decoded to &
        self.assertIn("tracking:", out)
        self.assertNotIn("a:hover", out)         # CSS rule text gone
        self.assertNotIn("text-decoration", out)
        self.assertNotIn("document.write", out)  # script code gone
        self.assertNotIn("<", out)               # no residual tags
        self.assertNotIn("\ufeff", out)          # BOM/zero-width removed
        self.assertNotIn("&nbsp;", out)          # entity decoded, not literal
        self.assertNotIn("  ", out)              # whitespace collapsed

    def _write_html_emlx(self, path: str, html: str) -> None:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        msg = (
            "From: sender@example.com\n"
            "To: me@example.com\n"
            "Subject: Your Order Update\n"
            "Date: Mon, 1 Jan 2026 10:00:00 -0500\n"
            "Content-Type: text/html; charset=utf-8\n"
            "\n"
            f"{html}\n"
        ).encode("utf-8")
        framed = str(len(msg)).encode("ascii") + b"\n" + msg + b'<?xml version="1.0"?><plist></plist>'
        with open(path, "wb") as handle:
            handle.write(framed)

    def test_load_data_cleans_html_body_and_keeps_headers(self):
        with tempfile.TemporaryDirectory() as directory:
            source = os.path.join(directory, "staged", "label.emlx")
            self._write_html_emlx(source, self._HTML)
            docs = EmlxReader().load_data(source)
            self.assertEqual(len(docs), 1)
            doc = docs[0]
            self.assertIn("ABC-0000EXAMPLE", doc.text)
            self.assertNotIn("a:hover", doc.text)
            self.assertNotIn("text-decoration", doc.text)
            # Header metadata preserved for citation.
            self.assertEqual(doc.metadata.get("email_subject"), "Your Order Update")
            self.assertEqual(doc.metadata.get("email_from"), "sender@example.com")


def _write_attachment_emlx(path: str, message_id: str, parts: list[tuple[str, str, bytes, str]]) -> None:
    """Multipart .emlx like Apple Mail writes. Each part is (filename, content
    type, payload, disposition); an empty payload models an attachment Apple
    Mail stored outside the message."""
    import base64

    os.makedirs(os.path.dirname(path), exist_ok=True)
    boundary = "BOUNDARY"
    body = [f"--{boundary}\nContent-Type: text/plain; charset=utf-8\n\nSee attached.\n"]
    for filename, ctype, payload, disposition in parts:
        cid = "Content-ID: <logo@example.com>\n" if disposition == "inline" else ""
        body.append(
            f"--{boundary}\nContent-Type: {ctype}; name=\"{filename}\"\n"
            f"Content-Disposition: {disposition}; filename=\"{filename}\"\n"
            f"Content-Transfer-Encoding: base64\n{cid}\n"
            f"{base64.b64encode(payload).decode('ascii')}\n"
        )
    msg = (
        "From: sender@example.com\nTo: me@example.com\nSubject: Documents\n"
        f"Message-ID: {message_id}\nDate: Mon, 1 Jan 2026 10:00:00 -0500\n"
        f"Content-Type: multipart/mixed; boundary=\"{boundary}\"\n\n"
        + "".join(body) + f"--{boundary}--\n"
    ).encode("utf-8")
    with open(path, "wb") as handle:
        handle.write(str(len(msg)).encode("ascii") + b"\n" + msg + b'<?xml version="1.0"?><plist></plist>')


class EmailAttachmentPointerTests(unittest.TestCase):
    """Mail refresh mirrors Apple Mail's external attachment files beside the
    corpus and the staged .emlx's MIME headers act as the pointer. At answer time
    the top evidence emails' attachments are read for their relevant passage
    (readable document types are also indexed with their email)."""

    def setUp(self):
        self.work = tempfile.TemporaryDirectory(prefix="jarvis_attach_")
        self.addCleanup(self.work.cleanup)
        self.mail_root = os.path.join(self.work.name, "mail")
        self.corpus = os.path.join(self.work.name, "corpus")
        data = os.path.join(self.mail_root, "Account", "INBOX.mbox", "Data", "1")
        self.source = os.path.join(data, "Messages", "7.partial.emlx")
        self.external = os.path.join(data, "Attachments", "7", "2", "notes.txt")
        _write_attachment_emlx(self.source, "<att@example.com>", [
            ("notes.txt", "text/plain", b"", "attachment"),
            ("memo.txt", "text/plain", b"Embedded memo text.", "attachment"),
            ("logo.png", "image/png", b"\x89PNG", "inline"),
        ])
        os.makedirs(os.path.dirname(self.external), exist_ok=True)
        with open(self.external, "w", encoding="utf-8") as handle:
            handle.write("The tracking code for the shipment is ZX-1.")
        self.doc_set = DocSet(name="mail", corpus_dir=self.corpus, type="mail", mail_root=self.mail_root)
        self.assertEqual(refresh_mail_set(self.doc_set)[2], [])
        self.staged = os.path.join(self.corpus, docsync_mail._msgid_key("<att@example.com>"))
        self.stem = os.path.basename(self.staged)[: -len(".emlx")]
        self.mirror = os.path.join(docsync_mail.mail_attachment_dir(self.corpus), self.stem)

    def test_refresh_mirrors_external_attachment_beside_corpus(self):
        mirrored = os.path.join(self.mirror, "2", "notes.txt")
        with open(mirrored, encoding="utf-8") as handle:
            self.assertIn("ZX-1", handle.read())
        self.assertFalse(os.path.abspath(self.mirror).startswith(os.path.abspath(self.corpus) + os.sep))
        self.assertEqual(glob.glob(os.path.join(self.corpus, "**", "notes.txt"), recursive=True), [])

    def test_refresh_prunes_mirror_when_message_leaves(self):
        shutil.rmtree(os.path.join(self.mail_root, "Account"))
        _write_emlx(os.path.join(self.mail_root, "Inbox", "other.emlx"), "sender@example.com", "Other", "Text.", "<other@example.com>")
        self.assertEqual(refresh_mail_set(self.doc_set)[2], [])
        self.assertFalse(os.path.exists(self.mirror))

    def test_pointer_resolves_external_and_embedded_but_skips_inline(self):
        from jarvisrag.extraction.mail import staged_email_attachments

        found = dict(staged_email_attachments(self.staged))
        self.assertEqual(sorted(found), ["memo.txt", "notes.txt"])
        self.assertTrue(all(os.path.isfile(path) for path in found.values()))
        with open(found["memo.txt"], encoding="utf-8") as handle:
            self.assertEqual(handle.read(), "Embedded memo text.")

    def test_attachment_text_is_dereferenced_on_demand_and_cites_its_email(self):
        import jarvisrag.answer.pipeline as ans
        from jarvisrag.answer import domains as answer_domains
        import jarvisrag.answer.bootstrap as boot

        cache = os.path.join(self.work.name, "cache")
        domain = Domain(name="mail", corpus_dir=os.path.abspath(self.corpus))
        evidence = [f"- {self.stem}.emlx: See attached.", "- other.pdf: unrelated text"]
        with patch.object(boot, "EXTRACTION_CACHE_DIR", cache), contextlib.redirect_stdout(io.StringIO()):
            lines = answer_domains._attachment_evidence_lines("What is the tracking code?", evidence, [domain])
        self.assertTrue(any("[Attachment: notes.txt]" in line and "ZX-1" in line for line in lines))
        self.assertTrue(all(line.startswith(f"- {self.stem}.emlx: ") for line in lines))
        self.assertTrue(os.listdir(cache))  # extraction went to the on-disk cache, not the index

    def test_emails_outside_the_domain_corpus_are_ignored(self):
        import jarvisrag.answer.pipeline as ans
        from jarvisrag.answer import domains as answer_domains

        other = Domain(name="mail", corpus_dir=os.path.join(self.work.name, "elsewhere"))
        self.assertEqual(answer_domains._evidence_email_paths([f"- {self.stem}.emlx: text"], [other]), [])

    def test_identical_attachment_on_two_emails_is_read_once(self):
        import jarvisrag.answer.pipeline as ans
        from jarvisrag.answer import domains as answer_domains
        import jarvisrag.answer.bootstrap as boot

        twin_stem = "f" * 24
        shutil.copyfile(self.staged, os.path.join(self.corpus, f"{twin_stem}.emlx"))
        shutil.copytree(self.mirror, os.path.join(docsync_mail.mail_attachment_dir(self.corpus), twin_stem))
        domain = Domain(name="mail", corpus_dir=os.path.abspath(self.corpus))
        evidence = [f"- {self.stem}.emlx: See attached.", f"- {twin_stem}.emlx: See attached."]
        with patch.object(boot, "EXTRACTION_CACHE_DIR", os.path.join(self.work.name, "cache")), \
                contextlib.redirect_stdout(io.StringIO()):
            lines = answer_domains._attachment_evidence_lines("What is the tracking code?", evidence, [domain])
        tracking = [line for line in lines if "[Attachment: notes.txt]" in line]
        self.assertEqual(len(tracking), 1)
        self.assertTrue(tracking[0].startswith(f"- {self.stem}.emlx: "))  # kept from the higher-ranked email

    def test_unrelated_attachment_is_not_added_to_evidence(self):
        import jarvisrag.answer.pipeline as ans
        from jarvisrag.answer import domains as answer_domains
        import jarvisrag.answer.bootstrap as boot

        domain = Domain(name="mail", corpus_dir=os.path.abspath(self.corpus))
        evidence = [f"- {self.stem}.emlx: See attached."]
        with patch.object(boot, "EXTRACTION_CACHE_DIR", os.path.join(self.work.name, "cache")), \
                contextlib.redirect_stdout(io.StringIO()):
            lines = answer_domains._attachment_evidence_lines("Which city hosts the annual gardening festival?", evidence, [domain])
        self.assertEqual(lines, [])


class MailAttachmentIndexingTests(unittest.TestCase):
    """Readable document attachments are indexed as part of their email, so a
    question can find an answer that only an attachment holds."""

    AGREEMENT = (b"Vehicle order agreement. Total price of the vehicle including options, "
                 b"fees and taxes: 41,875 dollars. Delivery expected in November.")

    def setUp(self):
        import jarvisrag.answer.bootstrap as boot

        self.boot = boot
        self.work = tempfile.TemporaryDirectory(prefix="jarvis_attach_index_")
        self.addCleanup(self.work.cleanup)
        self.corpus = os.path.join(self.work.name, "corpus")
        self.staged = os.path.join(self.corpus, "a" * 24 + ".emlx")
        _write_attachment_emlx(self.staged, "<order@example.com>", [
            ("agreement.txt", "text/plain", self.AGREEMENT, "attachment"),
            ("photo.png", "image/png", b"\x89PNG", "attachment"),
        ])
        self.email = Document(text="Thank you for your order.", metadata={
            "file_path": self.staged, "file_name": os.path.basename(self.staged),
            "email_subject": "Thank You for Your Order", "email_from": "orders@example.com",
        })
        self.inventory = os.path.join(self.work.name, "persist", "attachment_inventory.json")
        self.cache = os.path.join(self.work.name, "cache")

    def _index(self):
        from jarvisrag.extraction.mail import mail_attachment_documents

        with contextlib.redirect_stdout(io.StringIO()):
            return mail_attachment_documents([self.email], self.inventory, self.boot.file_extractor,
                                             self.cache, self.boot.MAIL_ATTACHMENT_EXTENSIONS)

    def test_attachment_text_becomes_part_of_its_email(self):
        docs = self._index()
        self.assertEqual(len(docs), 1)  # the image is left to answer time
        self.assertIn("41,875", docs[0].text)
        self.assertEqual(docs[0].metadata["file_path"], self.staged)
        self.assertEqual(docs[0].metadata["email_subject"], "Thank You for Your Order")
        self.assertEqual(docs[0].metadata["attachment_name"], "agreement.txt")

    def test_an_unchanged_attachment_is_not_judged_again_and_indexes_identically(self):
        import jarvisrag.text.textproc as textproc

        first = self._index()
        with patch.object(textproc, "is_low_information_text",
                          side_effect=AssertionError("re-judged unchanged text")):
            again = self._index()
        self.assertEqual([d.hash for d in again], [d.hash for d in first])  # same index fingerprint
        os.remove(self.inventory)  # without the remembered verdict, the text is judged again
        with patch.object(textproc, "is_low_information_text", return_value=True) as judge:
            self.assertEqual(self._index(), [])
        judge.assert_called_once()

    def test_attachments_read_from_the_cache_print_nothing(self):
        from jarvisrag.extraction.mail import mail_attachment_documents

        def run():
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                mail_attachment_documents([self.email], self.inventory, self.boot.file_extractor,
                                          self.cache, self.boot.MAIL_ATTACHMENT_EXTENSIONS)
            return out.getvalue()

        self.assertIn("Extraction cache: 0 hit, 1 miss", run())  # first read extracts and says so
        os.remove(self.inventory)  # re-read every attachment, now from the cache
        self.assertNotIn("Extraction cache", run())

    def test_only_new_or_changed_emails_are_parsed_again(self):
        from jarvisrag.extraction import mail as mail_extraction

        self.assertEqual(len(self._index()), 1)
        with patch.object(mail_extraction, "staged_email_attachments",
                          side_effect=AssertionError("re-parsed an unchanged email")):
            self.assertEqual(len(self._index()), 1)
        os.utime(self.staged, ns=(1, 1))
        with patch.object(mail_extraction, "staged_email_attachments", return_value=[]) as parse:
            self.assertEqual(self._index(), [])
        parse.assert_called_once()

    def test_answer_time_reading_skips_a_passage_the_evidence_already_holds(self):
        from jarvisrag.answer import domains as answer_domains

        domain = Domain(name="mail", corpus_dir=os.path.abspath(self.corpus))
        stem = os.path.basename(self.staged)[: -len(".emlx")]
        indexed = f"- {stem}.emlx: " + self.AGREEMENT.decode()
        with patch.object(self.boot, "EXTRACTION_CACHE_DIR", self.cache), contextlib.redirect_stdout(io.StringIO()):
            lines = answer_domains._attachment_evidence_lines(
                "What was the total price of the vehicle?", [indexed], [domain])
            fresh = answer_domains._attachment_evidence_lines(
                "What was the total price of the vehicle?", [f"- {stem}.emlx: Thank you for your order."], [domain])
        self.assertEqual(lines, [])
        self.assertTrue(any("41,875" in line for line in fresh))


if __name__ == "__main__":
    unittest.main()
