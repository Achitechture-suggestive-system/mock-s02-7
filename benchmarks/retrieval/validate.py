"""Run deterministic pipeline tests against a compatible KB snapshot."""
import argparse
import os
from pathlib import Path
import sys
import unittest

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--kb-root', type=Path, required=True)
args = parser.parse_args()
repo = Path(__file__).resolve().parents[2]
os.environ['ARCH_TEST_KB'] = str(args.kb_root.resolve())
sys.path[:0] = [str(repo/'src'),str(repo/'tests')]
import test_pipeline
import test_adaptive_retrieval
import test_prepared_corpus
test_pipeline.KB = args.kb_root.resolve()
suite = unittest.TestSuite(unittest.defaultTestLoader.loadTestsFromModule(m)
    for m in [test_pipeline,test_adaptive_retrieval,test_prepared_corpus])
result = unittest.TextTestRunner(verbosity=2).run(suite)
sys.exit(0 if result.wasSuccessful() else 1)
