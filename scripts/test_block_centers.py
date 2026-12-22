"""Check the vectorized medians on sparse and uneven strips."""
import unittest
import sys
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'App/grid'))
from printed_rule_grid import _block_centers

class BlockCenters(unittest.TestCase):
    def test_equivalence(self):
        rng=np.random.default_rng(38)
        for width in (5,6,17,84,85,86,256,448,512,600,768,1536):
            for density in (0,.001,.1,.9):
                with self.subTest(width=width,density=density):
                    rows,cols=np.nonzero(rng.random((11,width))<density)
                    expected=[]
                    for block in np.array_split(np.arange(width),max(5,round(width/17))):
                        take=(cols>=block[0]) & (cols<=block[-1])
                        if take.any():
                            expected.append([np.median(cols[take]),np.median(rows[take])])
                    actual=np.column_stack(_block_centers(cols,rows,width))
                    np.testing.assert_array_equal(actual,np.array(expected).reshape(-1,2))

if __name__=='__main__':
    unittest.main()
