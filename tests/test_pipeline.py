import csv
from pathlib import Path
import sys
import tempfile
import unittest
import numpy as np
from scipy.sparse import csr_matrix
sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"scripts"))
from sample import assign, key, tokens, records
from analysis import metrics, paired, holm, weighted, brute


class DataTests(unittest.TestCase):
    def test_quoted_message(self):
        with tempfile.TemporaryDirectory() as folder:
            f = Path(folder)/"tiny.csv"
            with f.open("w",newline="") as stream:
                w = csv.writer(stream)
                w.writerow(["label","text"])
                w.writerow(["Spam",'a, "quote"\nnext\tline'])
                w.writerow(["Ham",""])
            self.assertEqual(list(records(f)), [(0,"Spam",'a, "quote" next line'), (1,"Ham","")])

    def test_cleaning(self):
        self.assertEqual(tokens("img A! BUY 2 buy https"), ["a","buy","buy"])

    def test_same_bag_different_order(self):
        self.assertEqual(key(tokens("a b b")), key(tokens("B a b!")))
        self.assertNotEqual(key(tokens("a b b")), key(tokens("a b")))

    def test_deterministic_and_stratified(self):
        groups = {"Spam":range(10000),"Ham":range(10000,20000)}
        rows = assign(groups)
        self.assertEqual(rows,assign(groups))
        self.assertEqual(len({r[0] for r in rows}),8000)
        for fold in range(5):
            self.assertEqual(sum(f == fold for _,_,f,_ in rows),960)
            self.assertEqual(sum(f == fold and y == "Spam" for _,_,f,y in rows),454)
        for s in ["test","validation"]:
            self.assertEqual(sum(p == s and f == -1 for _,p,f,_ in rows),1600)
            self.assertEqual(sum(p == s and y == "Spam" for _,p,_,y in rows),757)


class ModelTests(unittest.TestCase):
    def test_idf_training_only(self):
        x = csr_matrix([[1.,1.],[1.,0.]])
        a,b = weighted(x,csr_matrix([[1.,2.]]))
        np.testing.assert_allclose(a.toarray(), [[0.,1.],[0.,0.]])
        np.testing.assert_allclose(b.toarray(), [[0.,1.]])

    def test_positive_neighbors_and_ties(self):
        a = csr_matrix([[1.,0.],[1.,0.],[0.,1.]])
        p,_ = brute(a,csr_matrix([[1.,0.],[0.,0.]]),np.array([1,0,0]),[1,2])
        np.testing.assert_array_equal(p[1],[1,0])
        np.testing.assert_array_equal(p[2],[0,0])

    def test_metric_denominators(self):
        result = metrics([0,0,1,1,1],[0,1,0,1,1])
        self.assertEqual([result[x] for x in ("tp","fp","tn","fn")],[2,1,1,1])
        self.assertAlmostEqual(result["f1"],2/3)
        self.assertEqual(metrics([0,1],[0,0])["precision"],0)

    def test_mcnemar_no_disagreements(self):
        y = np.array([0,1,1])
        result = paired(y,y,y)
        self.assertEqual(result["mcnemar_p"],1)
        self.assertEqual(result["ci_low"],0)
        self.assertEqual(result["ci_high"],0)

    def test_mcnemar_exact(self):
        y = np.ones(5)
        result = paired(y,y,1-y)
        self.assertAlmostEqual(result["mcnemar_p"],2/32)
        self.assertEqual(result["accuracy_delta"],1.)

    def test_holm_unsorted(self):
        values = [{"mcnemar_p":p} for p in [.2,.01,.03]]
        holm(values)
        np.testing.assert_allclose([v["holm_p"] for v in values],[.2,.03,.06])


if __name__ == "__main__":
    unittest.main()
