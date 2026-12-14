import json,unittest
from phase3.gridtest import jobs,LOCK,signature
from phase3.data import load

class GridStudyTests(unittest.TestCase):
    def test_fresh_cohort(self):
        old=load()[1]
        records=list(jobs("test",2))
        self.assertEqual(len(records),64)
        self.assertEqual(len(set(s for c,s in records)),64)
        self.assertEqual([s for c,s in records[::2]],list(range(74123,74155)))
        self.assertEqual(len({c["id"] for c,s in records}.intersection(c["id"] for c in old)),0)
        with self.assertRaises(AssertionError): list(jobs("test",1))
    @unittest.skipUnless(LOCK.is_file(),"requires locked follow-up")
    def test_lock(self):
        self.assertEqual(json.loads(LOCK.read_bytes()),signature())

if __name__=="__main__": unittest.main()

