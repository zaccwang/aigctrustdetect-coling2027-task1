import json
import os
from pathlib import Path
import tempfile
import unittest
import zipfile
import p2_delivery as d

class DeliveryTests(unittest.TestCase):
    def test_package(self):
        old=Path.cwd()
        with tempfile.TemporaryDirectory() as tmp:
            try:
                os.chdir(tmp)
                test=Path('testp2.json')
                ids=list(range(1000))
                test.write_text(json.dumps([{'id':i,'text':'synthetic'} for i in ids]))
                Path('train.json').write_text('[]')
                root=Path('p2_v16_fourway');root.mkdir()
                pred=root/'prediction_v16_fourway.json'
                valid=[{'id':i,'label':i%3} for i in ids]
                pred.write_text(json.dumps(valid))
                with zipfile.ZipFile(pred.with_suffix('.zip'),'w') as z:z.write(pred,'prediction.json')
                m={'test_sha':d.sha(test),'official_train_sha':d.sha('train.json'),'n':1000,'formula':{'weights':[.25]*4}}
                (root/'manifest.json').write_text(json.dumps(m))
                pdf=Path('report.pdf');pdf.write_bytes(b'%PDF-1.4\nsynthetic fixture')
                d.package('v16',test,pdf,'https://github.com/example/repo',Path('result.zip'),d.test_ids(test))
                with zipfile.ZipFile('result.zip') as z:
                    self.assertEqual(z.namelist(),['prediction.json','technical_report.pdf','github_url.txt'])
                    self.assertEqual(json.loads(z.read('prediction.json')),valid)
                with self.assertRaises(ValueError):d.package('v16',test,pdf,'https://github.com/example/repo',Path('result.zip'),ids)
                for bad in (valid[:-1],list(reversed(valid)),[dict(valid[0],label=True)]+valid[1:],[dict(valid[0],id='0')]+valid[1:]):
                    pred.write_text(json.dumps(bad))
                    with self.assertRaises(ValueError):d.validate_predictions(pred,ids)
                pred.write_text(json.dumps(valid))
                test.write_text(test.read_text()+' ')
                with self.assertRaises(ValueError):d.result_check('v16',test,ids)
            finally:
                os.chdir(old)
if __name__=='__main__':unittest.main()
