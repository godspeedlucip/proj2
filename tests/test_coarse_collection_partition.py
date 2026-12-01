import tempfile
import unittest
from pathlib import Path
from rstar4d.utils.io import atomic_json
from validation.collect_axial_profiles_remaining import remaining_cases


class RemainingCasesTests(unittest.TestCase):
    def test_only_completed_valid_original_cases_excluded(self):
        cases=[{'case_id':f'case{i}','sha256':f'hash{i}'} for i in range(5)]
        with tempfile.TemporaryDirectory() as d:
            source=Path(d);(source/'cases').mkdir();atomic_json(source/'protocol.json',{'split':'train','checkpoint_sha256':'host','manifest_sha256':'manifest','tile_zyx':[16,128,128],'overlap_zyx':[8,64,64],'normalization':{'scale':.02,'offset':0.},'case_ids':[r['case_id'] for r in cases]})
            for i in (0,1):atomic_json(source/'cases'/f'case{i}.json',{'case_id':f'case{i}','source_sha256':f'hash{i}','checkpoint_sha256':'host','split':'train'})
            keep,completed=remaining_cases(cases,source,'train','host','manifest',{'scale':.02,'offset':0.})
            self.assertEqual([r['case_id'] for r in keep],['case2','case3','case4']);self.assertEqual(completed,['case0','case1'])
            atomic_json(source/'cases'/'case3.json',{'case_id':'case3','source_sha256':'wrong','checkpoint_sha256':'host','split':'train'})
            with self.assertRaisesRegex(ValueError,'stale'):remaining_cases(cases,source,'train','host','manifest',{'scale':.02,'offset':0.})

if __name__=='__main__':unittest.main()
