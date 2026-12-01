import unittest,tempfile
from unittest.mock import patch
from pathlib import Path
from rstar4d.utils.io import atomic_json,read_json,sha256
from validation.partitioned_metrics import partition_cases,merge_validation,merge_test
class PartitionedMetricsTests(unittest.TestCase):
    def test_disjoint_partition_and_merge_exact_scan_mean(self):
        rows=[{'case_id':str(i)} for i in range(6)];a,pa=partition_cases(rows,2,0);b,pb=partition_cases(rows,2,1)
        self.assertEqual([x['case_id'] for x in a],['0','2','4']);self.assertEqual([x['case_id'] for x in b],['1','3','5'])
        with tempfile.TemporaryDirectory() as d:
            r=Path(d);out=r/'merged';protocol={'scope':'direct_full_validation_volumes','case_ids':[x['case_id'] for x in rows],'labels':['host','host_calibrated'],'metric_names':['mse','rmse','psnr_db'],'aggregation':'scan_equal'}
            for i,(part,meta) in enumerate(((a,pa),(b,pb))):
                folder=r/f'part{i}';folder.mkdir();p=dict(protocol,partition=meta);atomic_json(folder/'summary.json',{'scope':'direct validation partition, NOT test','scans':len(part),'phases':sum(11 if x['case_id']=='0' else 10 for x in part),'protocol':p})
                for label in protocol['labels']:
                    case_dir=folder/label/'cases';case_dir.mkdir(parents=True)
                    for x in part:
                        n=int(x['case_id']);atomic_json(case_dir/f'{n}.json',{'case_id':str(n),'source_sha256':str(n),'phases':11 if n==0 else 10,'mse':.001,'rmse':.03,'psnr_db':30+n+(1 if label.endswith('calibrated') else 0)})
            v=merge_validation([r/'part0',r/'part1'],out);self.assertEqual(v['scans'],6);self.assertEqual(v['phases'],61);self.assertEqual(v['scan_equal_mean']['host']['psnr_db'],32.5);self.assertEqual(v['scan_equal_mean']['host_calibrated']['psnr_db'],33.5)
            self.assertEqual(read_json(out/'summary.json')['scope'],'direct full validation, NOT test')
            with self.assertRaises(ValueError):merge_validation([r/'part0',r/'part0'],r/'bad')
    def test_final_merge_exact_scan_mean_and_historical_support(self):
        rows=[{'case_id':str(i)} for i in range(13)]
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);base=root/'baseline';old={'psnr_db':29.,'mse':.004,'rmse':.06,'ssim':.8}
            atomic_json(base/'summary.json',{'scan_equal_mean':{'rstar_stam':old}})
            keys=['case_id','source_sha256','phases','valid_voxels','ssim_centers'];protocol={'scope':'locked final held-out test, validation-selected only','test_case_ids':[r['case_id'] for r in rows],'historical_summary_sha256':sha256(base/'summary.json')}
            roots=[]
            for i in range(2):
                part,meta=partition_cases(rows,2,i);folder=root/f'part{i}';roots.append(folder);phases=0
                for r in part:
                    cid=r['case_id'];n=int(cid);rec=dict(zip(keys,[cid,'hash'+cid,11 if n==0 else 10,100+n,50+n]));phases+=rec['phases'];atomic_json(base/'cases'/f'{cid}.json',dict(rec,rstar_stam=old));atomic_json(folder/'cases'/f'{cid}.json',dict(rec,psnr_db=26+n,mse=.002,rmse=.04,ssim=.9))
                atomic_json(folder/'summary.json',{'scope':'locked final test partition','scans':len(part),'phases':phases,'protocol':dict(protocol,partition=meta)})
            with patch('validation.evaluate_final_test.BASE',base):
                v=merge_test(roots,root/'merged');self.assertEqual((v['scans'],v['phases']),(13,131));self.assertEqual(v['scan_equal_mean']['psnr_db'],32.);self.assertTrue(v['target_met']);self.assertEqual(v['improvement_psnr_db'],3.);self.assertEqual(len(v['per_scan_delta_psnr_db']),13)
                for folder in roots:
                    f=folder/'summary.json';a=read_json(f);a['protocol']['audit_frozen_host_psnr']=True;atomic_json(f,a)
                    for path in (folder/'cases').glob('*.json'):
                        a=read_json(path);a['frozen_host']={'valid_voxels':a['valid_voxels'],'psnr_db':a['psnr_db']-1.5,'mse':.003,'rmse':.05};atomic_json(path,a)
                audited=merge_test(roots,root/'audited');self.assertEqual(audited['frozen_host_scan_equal_mean']['psnr_db'],30.5);self.assertEqual(audited['calibration_vs_frozen_host_psnr_db'],1.5)
                f=roots[1]/'cases'/'1.json';bad=read_json(f);bad['frozen_host']['valid_voxels']+=1;atomic_json(f,bad)
                with self.assertRaisesRegex(ValueError,'host.*support'):merge_test(roots,root/'bad_host')
                bad['frozen_host']['valid_voxels']-=1;bad['ssim_centers']+=1;atomic_json(f,bad)
                with self.assertRaisesRegex(ValueError,'support'):merge_test(roots,root/'bad')
if __name__=='__main__':unittest.main()
