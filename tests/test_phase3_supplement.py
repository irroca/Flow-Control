import unittest
from phase3 import gridbench as latency
from phase3.gridrefs_check import contrast
from phase3.aggregate import PRIMARY

class SupplementTests(unittest.TestCase):
    def setUp(self):
        self.rows = [
            dict(round=j, order=pos, arm=a, seconds=4 if a=="full" else 3, peak_gib=12,
                 clients_before=1, clients_after=1, n_dit=6, n_control=6 if a=="full" else 2,
                 n_head=int(a=="move_conv"))
            for j,pos,a in latency.bench.orders(latency.ARMS,latency.ROUNDS,latency.SEED)
        ]

    def test_time_and_order(self):
        result = {r["arm"]:r for r in latency.stats(self.rows)}
        self.assertAlmostEqual(result["move_conv"]["saving_vs_full"], .25)
        self.assertEqual(result["move_conv"]["faster_than_full"],7)
        with self.assertRaises(AssertionError):
            latency.stats(self.rows[:-1])
        with self.assertRaises(AssertionError):
            latency.stats(self.rows[::-1])

    def test_contamination_or_calls(self):
        for k,v in (("clients_before",2),("clients_after",0),("n_control",3),("n_dit",5),("seconds",0)):
            with self.subTest(k=k), self.assertRaises(AssertionError):
                latency.stats([dict(self.rows[0], **{k:v})]+self.rows[1:])

    def test_matched_interaction(self):
        ids = ["a","b","c","d"]
        gains = dict(hold=0,conv=1,move=10,move_conv=13)
        photos = [dict(id=c,arm=a,**{k:100*j+g for k in PRIMARY})
                  for j,c in enumerate(ids) for a,g in gains.items()]
        for row in contrast(photos[::-1],ids):
            self.assertEqual(row["original_grid_gain"],1)
            self.assertEqual(row["relocated_grid_gain"],3)
            self.assertEqual(row["difference"],2)
            self.assertEqual(row["low"],row["high"])
            self.assertEqual(row["positive"],4)

if __name__ == "__main__":
    unittest.main()
