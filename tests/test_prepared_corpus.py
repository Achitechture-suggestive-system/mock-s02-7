"""Snapshot reuse must preserve retrieval results and fail on incompatible use."""
import copy
import json
import os
from pathlib import Path
import unittest
from unittest.mock import patch

from arch_context_pipeline import pipeline as p


@unittest.skipUnless(os.environ.get("ARCH_TEST_KB"), "Set ARCH_TEST_KB to a compatible KB snapshot")
class PreparedCorpusTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.kb = Path(os.environ["ARCH_TEST_KB"])
        example = Path(__file__).parents[1] / "examples" / "clinic_input.json"
        cls.requirements = p.normalize_input(json.loads(example.read_text(encoding="utf-8")))

    def test_reuse_is_identical_and_prepares_once(self):
        expected = p.retrieve(self.kb, self.requirements)
        with patch.object(p, "build_evidence_units", wraps=p.build_evidence_units) as build:
            corpus = p.prepare_corpus(self.kb)
            for _ in range(3):
                self.assertEqual(expected, p.retrieve(self.kb, self.requirements, prepared_corpus=corpus))
            self.assertEqual(build.call_count, 1)

    def test_rejects_different_root_and_config(self):
        corpus = p.prepare_corpus(self.kb)
        with self.assertRaisesRegex(ValueError, "different KB root"):
            p.retrieve(self.kb / "other", self.requirements, prepared_corpus=corpus)
        with self.assertRaisesRegex(ValueError, "different retrieval config"):
            p.retrieve(self.kb, self.requirements, config=p.RetrievalConfig(k1=2), prepared_corpus=corpus)

    def test_config_dictionaries_are_snapshotted(self):
        weights = dict(p.DEFAULT_FIELD_WEIGHTS)
        config = p.RetrievalConfig(field_weights=weights)
        corpus = p.prepare_corpus(self.kb, config=config)
        expected = p.retrieve(self.kb, self.requirements, prepared_corpus=corpus)
        weights[next(iter(weights))] = 1000
        self.assertEqual(expected, p.retrieve(self.kb, self.requirements, prepared_corpus=corpus))
        with self.assertRaises(ValueError):
            p.retrieve(self.kb, self.requirements, config=config, prepared_corpus=corpus)

    def test_mutating_output_does_not_poison_next_query(self):
        corpus = p.prepare_corpus(self.kb)
        output = p.retrieve(self.kb, self.requirements, prepared_corpus=corpus)
        expected = copy.deepcopy(output)
        output["exclusions"]["kb_evidence"].append({"corrupt": True})
        output["index_stats"]["average_field_lengths"].clear()
        output["method"]["lexical"]["legacy_index_field_weights"].clear()
        output["queries"][0]["evidence"].clear()
        self.assertEqual(expected, p.retrieve(self.kb, self.requirements, prepared_corpus=corpus))

    def test_default_path_still_refreshes_files(self):
        with patch.object(p, "read_json", wraps=p.read_json) as read:
            p.retrieve(self.kb, self.requirements)
            first = read.call_count
            p.retrieve(self.kb, self.requirements)
            self.assertGreater(read.call_count, first)

    def test_optional_model_calls_are_not_cached(self):
        class Embedding:
            model_name = "deterministic-test"
            vectors_are_l2_normalized = True
            def encode(self, texts):
                return [[1., 0.] for _ in texts]
        class Reranker:
            model_name = "deterministic-test"
            def score(self, query, documents):
                return [float(len(text)) for text in documents]
        corpus = p.prepare_corpus(self.kb)
        kwargs = {"semantic_provider": Embedding(), "reranker": Reranker()}
        self.assertEqual(
            p.retrieve(self.kb, self.requirements, **kwargs),
            p.retrieve(self.kb, self.requirements, prepared_corpus=corpus, **kwargs),
        )
