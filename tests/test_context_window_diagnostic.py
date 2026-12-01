import unittest
from validation.context_window_diagnostic import enlarged_window

class ContextWindowTests(unittest.TestCase):
    def test_center_and_edge_window_crop_exact(self):
        for origin in ([0,0,0],[10,32,64],[84,128,128]):
            start,crop=enlarged_window((100,256,256),origin,(16,128,128),(32,192,192))
            self.assertTrue(all(0<=a and a+k<=n for a,k,n in zip(start,(32,192,192),(100,256,256))))
            self.assertEqual([a+b.start for a,b in zip(start,crop)],list(origin));self.assertEqual([s.stop-s.start for s in crop],[16,128,128])
        with self.assertRaises(ValueError):enlarged_window((20,256,256),(0,0,0),(16,128,128),(32,192,192))
if __name__=='__main__':unittest.main()
