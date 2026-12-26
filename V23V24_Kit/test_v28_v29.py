"""CPU-only synthetic tests. No model, real P2 data, or training artifacts required."""
import tempfile,unittest,zipfile,hashlib
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import v28a_train as a
import v28b_train as b
import v28_refit_inference as r
import v29_refit_fusion as f
from v13a_ngram_fusion import digest
from v13a_p1_word2 import json_save, npz_save, sha_file, final_labels

class TestRefit(unittest.TestCase):
    def test_training_plan(self):
        for t,primary,schedule,warm in ((a,3225,7200,360),(b,1900,3600,180)):
            self.assertEqual(t.PRIMARY,primary);self.assertEqual(t.SCHEDULE,schedule)
            perm=t.order()
            np.testing.assert_array_equal(np.sort(perm),np.arange(57600))
            cov=t.coverage(perm,3600,np.array(['x']*19200))
            self.assertEqual(cov['groups_all3'],19200)
            self.assertEqual(cov['class_seen'],[19200]*3)
            self.assertEqual(t.lr_factor(warm),1.)
            self.assertAlmostEqual(t.lr_factor(schedule),.15)
        c=a.coverage(a.order(),3225,np.array(['x']*19200))
        self.assertEqual((c['groups_any'],c['groups_all3'],c['class_seen']),
                         (19183,13804,[17229,17208,17163]))

    def test_fixed_mix(self):
        rng=np.random.default_rng(100)
        n=99;s=rng.normal(size=n)
        z=[rng.normal(size=(n,3)) for _ in range(7)]
        p0,q0=f.five.branch(z[0],s)
        z8,z4,z12,zll,za,zb=z[1:]
        branches=[(p0,q0)]+[f.five.branch(x,s) for x in z[1:]]
        for variant in ('a','ab'):
            y,p,q=f.fixed_mix(p0,q0,z8,z4,z12,zll,s,za,zb if variant=='ab' else None)
            w=[.2,.2,.2,.1,.1 if variant=='ab' else .2,.1,.1 if variant=='ab' else 0.]
            for j,actual in enumerate((p,q)):
                expected=sum(wi*bi[j] for wi,bi in zip(w,branches))
                np.testing.assert_allclose(actual,expected,rtol=0,atol=1e-15)
            np.testing.assert_array_equal(y,final_labels(p,q))
            np.testing.assert_array_equal(p[:,1],q[:,1])
            self.assertAlmostEqual(sum(f.formula(variant)['weights'].values()),1)

    def test_frozen_original_replay(self):
        rng=np.random.default_rng(11); n=9;ids=[str(i) for i in range(n)]
        s=rng.normal(size=n); z=[rng.normal(size=(n,3)) for _ in range(5)]
        p0,q0=f.five.branch(z[0],s); z8,z4,z12,zll=z[1:]
        old,p4,q4,y,p5,q5=f.five.evaluate(p0,q0,[z8,z4,z12],s,zll)
        extras=[(x,{'x':i}) for i,x in enumerate((z8,z4,z12))]
        base={'base':True}; au={'llama':True}; ts='train';ss='test'
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)/'four';root.mkdir();root5=Path(tmp)/'five';root5.mkdir()
            json_save(root/'manifest.json',dict(formula=f.f.FORMULA,official_train_sha=ts,test_sha=ss,baseline=base,
                **{k:x[1] for k,x in zip(('v11c','v12b','v12c'),extras)}))
            npz_save(root/'ensemble_fourway.npz',base_prob=p4,guard_ungated=q4,labels=old)
            json_save(root/'prediction_v16_fourway.json',f.f.labels(ids,old))
            m=dict(version=1,candidate='v27a',phase='p2',official_train_sha=ts,test_sha=ss,n=n,
                formula=f.five.formula(f.SimpleCandidate()),v16_manifest_sha=sha_file(root/'manifest.json'),
                v16_prob_sha=sha_file(root/'ensemble_fourway.npz'),llama=au)
            json_save(root5/'manifest.json',m)
            npz_save(root5/'ensemble.npz',base_prob=p5,guard_ungated=q5,labels=y,signature=digest(m))
            pred=root5/'prediction_v27a_fiveway.json';json_save(pred,f.f.labels(ids,y))
            with zipfile.ZipFile(pred.with_suffix('.zip'),'w') as ar:ar.write(pred,'prediction.json')
            args=SimpleNamespace(baseline_fourway=root,baseline_fiveway=root5)
            f.original_check(args,ids,ts,ss,base,extras,au,old,p4,q4,y,p5,q5)
            with self.assertRaises(ValueError):
                f.original_check(args,ids,ts,ss,base,extras,au,old,p4,q4,y,p5+.01,q5)

    def test_export_provenance_and_cache(self):
        with tempfile.TemporaryDirectory() as td:
            base=Path(td)
            paths={k:base/k for k in ('pilot_dir','v9c','v12c','v27a','refit')}
            for d in paths.values():d.mkdir()
            audit=base/'audit.csv';style=base/'style.csv'
            audit.write_text('synthetic');style.write_text('synthetic style')
            ts='synthetic_train_sha'; ss='synthetic_test_sha'
            pilot={'patch_manifest':{'train_sha256':ts}};json_save(paths['pilot_dir']/'manifest.json',pilot)
            v9c={'source':'synthetic'};json_save(paths['v9c']/'manifest.json',v9c)
            args=SimpleNamespace(**paths,audit=audit,style=style)
            for arm in ('a','b'):
                spec=r.BRANCHES[arm];step=spec['primary'];root=paths['refit']
                ref=paths['v12c'] if arm=='a' else paths['v27a']
                old=dict(train_sha=ts,model_config_sha='config',weight_files=[['mock',1]])
                if arm=='b':old.update(repo='llama',revision='0'*40,weight_index_sha='index',tokenizer_files={})
                json_save(ref/'manifest.json',old)
                json_save(ref/'training_summary.json',dict(signature=digest(old),best_step=2250 if arm=='a' else 1500))
                k='v12c' if arm=='a' else 'v27a'
                order=b.order()
                cfg=dict(version=1,experiment=spec['experiment'],task='full_refit',architecture=spec['architecture'],
                    size=8,model_type=spec['model_type'],quantization='nf4_double_quant_bfloat16',
                    rank=8,lr=.0001,epochs=spec['epochs'],max_len=1024,optimizer='adamw',weight_decay=.01,
                    checkpoint=True,seed=b.SEED,steps_per_epoch=3600,scheduler_total_steps=spec['schedule'],
                    scheduler_warmup_steps=spec['warmup'],primary_step=step,secondary_step=3600,
                    selection='fixed_step_no_validation',token_policy='no_special_tokens_head_tail',train_sha=ts,
                    inner_dev_groups=[],outer_groups=[],save_every=100,training_groups=list(range(19200)),
                    actual_train_groups=list(range(19200)),micro_batch=1,accum=16,
                    training_script_sha=sha_file(r.HERE/spec['script']),core_script_sha=sha_file(Path(r.sh.core.__file__)),
                    permutation_sha=hashlib.sha256(order.astype('<i8').tobytes()).hexdigest(),
                    source_manifest_sha=digest(pilot),audit_sha=sha_file(audit),style_sha=sha_file(style),
                    ref_v9c_sha=digest(v9c), model_config_sha=old['model_config_sha'],weight_files=old['weight_files'],
                    **{'ref_'+k+'_sha':digest(old),'ref_'+k+'_summary_sha':sha_file(ref/'training_summary.json')})
                if arm=='b':
                    cfg.update(alpha=16,attention='sdpa',model_script_sha=sha_file(r.HERE/'v27a_model.py'),
                        **{key:old[key] for key in ('repo','revision','weight_index_sha','tokenizer_files')})
                json_save(root/'manifest.json',cfg)
                ck=root/f'fixed_step_{step:04d}.pt';ck.write_bytes(b'synthetic adapter bytes, not torch')
                json_save(root/'training_summary.json',dict(signature=digest(cfg),selection='fixed_step_no_validation',
                    inner_dev_macro=None,outer_oof_macro=None,primary_step=step,secondary_step=3600,
                    scheduled_steps=spec['schedule'],last_saved_step=step,
                    coverage=b.coverage(order,step,np.array(['x']*19200)),exports={str(step):sha_file(ck)}))
                cc,path,ident=r.export_meta(args,arm,root,step,ts)
                self.assertEqual(cc,cfg);self.assertEqual(path,ck)
                cache=base/('cache_'+arm);ids=['a','b'];z=np.array([[1.,2.,3.],[3.,2.,1.]],np.float32)
                m=dict(version=1,**ident,test_sha=ss,phase='p2',n=2,inference_script_sha=sha_file(Path(r.__file__)))
                r.write_result(cache,m,ids,z,0.,0.)
                zz,_=r.verified_cache(args,arm,root,step,cache,ids,ts,ss,'p2')
                np.testing.assert_array_equal(zz,z)
                with self.assertRaises(ValueError):r.verified_cache(args,arm,root,step,cache,ids[::-1],ts,ss,'p2')
                ck.write_bytes(b'corrupt')
                with self.assertRaises(ValueError):r.export_meta(args,arm,root,step,ts)

    def test_result_cache_write(self):
        with tempfile.TemporaryDirectory() as tmp:
            dst=Path(tmp)/'raw';ids=['a','b']; z=np.array([[1,2,3],[3,2,1]],np.float32)
            m={'phase':'synthetic'}
            r.write_result(dst,m,ids,z,0.,0.)
            from v13a_ngram_fusion import read
            self.assertEqual(read(dst/'prediction.json'),[{'id':'a','label':2},{'id':'b','label':0}])
            self.assertEqual(read(dst/'manifest.json')['logits_sha'],sha_file(dst/'logits.npz'))
            with self.assertRaises(ValueError):r.write_result(dst,m,ids,z,0.,0.)
            with self.assertRaises(ValueError):r.disjoint(Path(tmp),[dst])

if __name__=='__main__':unittest.main()
