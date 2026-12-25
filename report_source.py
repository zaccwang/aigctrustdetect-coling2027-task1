"""Render a method-specific technical report. Draft until registered identity is supplied."""
import argparse
from pathlib import Path
from xml.sax.saxutils import escape
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, PageBreak

def render(a):
    snapshot=a.candidate=='snapshot'
    draft=not all([a.authors,a.affiliation])
    title='Multilingual Detection of AI-Generated and AI-Refined Text with Long-Context LoRA Ensembles'
    method='V27A snapshot five-way' if snapshot else 'V16 four-way'
    styles=getSampleStyleSheet()
    styles.add(ParagraphStyle(name='ReportTitle',fontName='Helvetica-Bold',fontSize=20,leading=24,spaceAfter=9,textColor=colors.HexColor('#152b44')))
    styles.add(ParagraphStyle(name='Deck',fontName='Helvetica',fontSize=10,leading=13,spaceAfter=12,textColor=colors.HexColor('#405773')))
    styles.add(ParagraphStyle(name='Body2',fontName='Helvetica',fontSize=10,leading=13.7,spaceAfter=7))
    styles.add(ParagraphStyle(name='H2x',fontName='Helvetica-Bold',fontSize=13,leading=16,spaceBefore=10,spaceAfter=5,textColor=colors.HexColor('#152b44')))
    styles.add(ParagraphStyle(name='Small2',fontName='Helvetica',fontSize=8.5,leading=11,spaceAfter=5))
    styles.add(ParagraphStyle(name='Cell',fontName='Helvetica',fontSize=9,leading=11))
    styles.add(ParagraphStyle(name='CellHead',fontName='Helvetica-Bold',fontSize=9,leading=11,textColor=colors.white))
    st=[]
    def add(t,style='Body2'):st.append(Paragraph(t,styles[style]))
    def head(t):add(t,'H2x')
    def table(rows,widths):
        cells=[[Paragraph(escape(str(x)),styles['CellHead' if i==0 else 'Cell']) for x in row] for i,row in enumerate(rows)]
        tb=Table(cells,colWidths=widths,hAlign='LEFT',repeatRows=1)
        tb.setStyle(TableStyle([('BACKGROUND',(0,0),(-1,0),colors.HexColor('#254562')),('ROWBACKGROUNDS',(0,1),(-1,-1),[colors.white,colors.HexColor('#eef3f8')]),('VALIGN',(0,0),(-1,-1),'TOP'),('TOPPADDING',(0,0),(-1,-1),3.5),('BOTTOMPADDING',(0,0),(-1,-1),3.5),('LINEBELOW',(0,-1),(-1,-1),.5,colors.HexColor('#a9bbcc'))]))
        st.extend([tb,Spacer(1,5)])
    add(title,'ReportTitle')
    add('COLING 2027 AIGCTrustDetect | Shared Task 1 | Technical report | '+method,'Deck')
    add(('Team: '+escape(a.team)+'<br/>' if a.team else '')+'Authors: '+escape(a.authors or '[author list pending]')+'<br/>Contact: '+escape(a.affiliation or '[contact pending]'),'Small2')
    head('Abstract')
    families=' across two backbone families (Qwen3-Embedding and Llama-3.1)' if snapshot else ' using Qwen3-Embedding'
    add('We address multilingual three-way classification of human-written (HWT), language-model-generated (LGT), and language-model-refined text (HLT) for AIGCTrustDetect Shared Task 1. Our system combines group-disjoint supervised LoRA/QLoRA classifiers'+families+', head-tail and multi-window token coverage, and train-only lexical n-gram signals within an LGT-preserving fusion rule. Our selected system, '+method+', achieved '+('0.9635' if snapshot else '0.9631')+' Macro-F1 on the public Phase 1 feedback set. Phase 2 labels and scores are unavailable at submission time. All inference is performed independently per document without test-time adaptation.')
    head('1. Data and validation')
    add('The official training file contains 19,200 groups (57,600 texts), with an HWT, LGT and HLT record in each group. Training languages are Arabic, German, English, French, Portuguese and Chinese. Group-aware folds prevent texts from a related group appearing in both training and validation. Five folds have 3,840 groups each. For long-context full-pool fold 0, 15,160 groups train, 200 separate groups form inner development, and the entire outer fold is excluded. The standard representative outer sample has 651 documents; extra light-edit groups are separately tracked. The 651-record score is not the complete 3,840-group outer-fold score. LOLO experiments assess held-out languages, but do not establish robustness on unseen languages.')
    head('2. Model branches')
    rows=[['Family','Backbone / context','Adaptation / checkpoint'],
          ['V15D','Qwen3-Embedding-4B / 384','BF16 LoRA; five folds; multi-window + lexical guard'],
          ['V11C','Qwen3-Embedding-8B / 384','NF4 QLoRA, OOF0'],
          ['V12B','Qwen3-Embedding-4B / 1024','BF16 LoRA, OOF0; inner best'],
          ['V12C','Qwen3-Embedding-8B / 1024','NF4 QLoRA, OOF0; inner best']]
    if snapshot:rows.append(['V27A','Llama-3.1-8B / 1024','NF4 QLoRA, OOF0; snapshot inner best'])
    table(rows,[62,170,288])
    add('Qwen classifiers use mean-pooled hidden representations from layers 9, 18 and the final layer. Q/V/O projections receive rank-8 LoRA; the 1024-token Qwen trials use learning rate 1e-4 and effective batch 16. NF4 models use double quantization and BF16 computation. Head-tail truncation preserves the beginning and end of each long document. The final classifier predicts three logits.','Small2')
    st.append(PageBreak())
    head('3. Lexical and multi-window fusion')
    add('V15D starts from five frozen V9C Qwen4B classifiers. For long texts, it averages logits of distinct contiguous head, middle and tail windows; the window average receives weight 0.5 and the original head-tail logits receive weight 0.5. Short texts retain their original logits. Each fold fits two binary HWT-vs-HLT classifiers on official training groups outside that fold: hashed word bigrams and character 3–4-grams, 2^21 features, sublinear TF-IDF and LinearSVC (C=2, seed 2027). The signal s is their mean decision margin. No test documents enter any fit, IDF estimation, or vocabulary selection.')
    add('Class indices are 0: HWT, 1: LGT, and 2: HLT. For an original logit vector z, define p = softmax(z/2). Let c be the window-combined logit vector for V15D, or z for other model families. The corrected HLT conditional probability is sigmoid((c[2] - c[0] + 2 * clip(s, -2, 2))/2). Redistribute only the HWT+HLT mass of p according to this conditional probability, yielding q; leave p[1] unchanged. V15D averages p and q across its five folds. Other families use the fold-0 lexical signal. Average the pairs (p,q) with equal weight per family, '+('1/5 each' if snapshot else '1/4 each')+'. If the averaged original p selects LGT, emit LGT. Otherwise choose between HWT and HLT using the averaged corrected q. The inference path is ungated: no language detection, forced class balance or cross-test-document correction.')
    head('4. Empirical results and selection')
    table([['Model / candidate','Representative OOF0','P1 Macro-F1'],
          ['V9C 4B, single fold','0.9677','0.9356'],
          ['V15D ungated','0.9754','0.9459'],
          ['V11C 8B 384','0.9754','0.9436'],
          ['V12B 4B 1024','0.9739','0.9428'],
          ['V12C 8B 1024','0.9738','0.9605'],
          ['V16 three-way','0.9815','0.9546'],
          ['V16 four-way','0.9846','0.9631'],
          ['V27A Llama snapshot raw','0.9831','0.9303'],
          ['V27A snapshot five-way','0.9846','0.9635']],[248,146,126])
    add('P1 public results are diagnostic only and are not part of final ranking. Local fusion evaluation uses the matching single OOF0 fold of V15D rather than a five-fold ensemble that includes models trained on OOF0, avoiding leakage. V15D P1 uses all five folds. V16 four-way and V27A snapshot five-way both make 10 errors on the representative set; the 0.0004 P1 difference is not reliable evidence of an OOD improvement. V20C Base (OOF0 0.9800, P1 0.9484) and the weaker cross-architecture pilots were excluded.','Small2')
    if snapshot:
        add('The Llama branch uses Llama-3.1-8B, rank-8/alpha-16 Q/V/O NF4 QLoRA, mean pooling layers 8, 16 and final, 1024 head-tail, AdamW, LR 1e-4, and effective batch 16. The original snapshot was exported at update 2,500 of a planned 2,843-update epoch, preserving the inner-best state from update 1,500.','Small2')
        add('<b>Completed-training equivalence check.</b> Training subsequently resumed to update 2,843. Both the snapshot and completed run selected update 1,500, with identical inner Macro-F1 (0.9883326770) and validation loss (0.0347314041). A CPU checkpoint comparison verified identical saved state keys and exact elementwise equality of every stored state tensor using torch.equal. This establishes equivalence of the saved trained states, not of the checkpoint files byte for byte. We retain the original P1-validated snapshot and its provenance for Phase 2; no new predictions or P1 score are claimed for the completed run.','Small2')
    else:
        add('V16 is the operationally conservative frozen choice: no Llama dependency and unchanged four-family formula. V12C selected update 2,250 on inner dev (Macro-F1 0.988321); training early stopped after update 3,093.','Small2')
    st.append(PageBreak())
    head('5. Reproducibility and audit')
    add('Training and selection were conducted before the Phase 2 predictions. The system uses official training labels, pretrained model weights and fixed rules; no external labeled detection dataset is used by the submitted candidates. Phase 2 inference executes forward passes on independent documents and train-only n-gram refits; hashed provenance is used solely for artifact identity. No test-derived fit, pseudo-labeling, class-quota adjustment, language-level recalibration, or test-matching is performed. Model and cache checks reject mismatched data hashes, configuration and training reference logits. The pipeline preserves original adapter and tokenizer configurations and validates unique IDs, integer class labels and expected submission count.')
    add('The implementation includes the audited phase runner, versioned fusion functions, model/training sources, and a submission validator. Exact replay requires original train-derived split metadata, adapters, manifests and reference logits, plus the corresponding pretrained backbones and package versions. The public source release does not redistribute official data or upstream weights. Access to any additional trained artifacts is subject to organizer and model licensing terms; the repository documents the required inputs and remaining reproducibility limitations.')
    head('6. Limitations')
    add('The main limitation is generalization under distribution shift. Local OOF is a small representative sample of a grouped held-out fold; P1 feedback and LOLO scores are not independent estimates of P2 performance. All Qwen branches share a model family and training distribution; lexical signals may transfer poorly across languages. At most 1024 tokens enter a long-context classifier; the short-context multi-window method improves coverage but cannot guarantee all evidence is seen. HWT/HLT boundaries and light refinements remain difficult. Stronger P1 performance does not guarantee a higher Phase 2 score.')
    head('7. Implementation references')
    add('Official workshop and task: https://github.com/NLP2CT/COLING-2027-Workshop-AIGCTrustDetect','Small2')
    add('Pretrained checkpoints: https://huggingface.co/Qwen/Qwen3-Embedding-4B and https://huggingface.co/Qwen/Qwen3-Embedding-8B'+('; https://huggingface.co/meta-llama/Llama-3.1-8B' if snapshot else '')+'.','Small2')
    add('Run environment: local RTX 4080 SUPER (16 GiB), Python 3.12, PyTorch 2.9.1+cu126, transformers 4.57.3, bitsandbytes 0.51.0, accelerate 1.16.0; reproduce with the original environment and pinned model artifacts.','Small2')
    url=a.github_url or 'https://github.com/zaccwang/aigctrustdetect-coling2027-task1'
    add('Public source repository: <link href="'+escape(url, {'"':'&quot;'})+'" color="#254562">'+escape(url)+'</link>','Small2')
    if draft:add('DRAFT — author/contact and organizer-specific report requirements must be confirmed before submission.','Small2')
    def footer(canvas,doc):
        canvas.setStrokeColor(colors.HexColor('#a9bbcc'));canvas.line(46,42,566,42)
        canvas.setFont('Helvetica',8);canvas.setFillColor(colors.HexColor('#405773'))
        canvas.drawString(46,29,('DRAFT | ' if draft else '')+method+' | AIGCTrustDetect 2027')
        canvas.drawRightString(566,29,str(doc.page))
    doc=SimpleDocTemplate(str(a.output),pagesize=letter,leftMargin=46,rightMargin=46,topMargin=40,bottomMargin=54,title=title,author=a.authors or 'Draft')
    doc.build(st,onFirstPage=footer,onLaterPages=footer)

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--candidate',choices=('v16','snapshot'),required=True)
    p.add_argument('--team');p.add_argument('--authors');p.add_argument('--affiliation');p.add_argument('--github-url')
    p.add_argument('--output',required=True,type=Path)
    a=p.parse_args();render(a)
if __name__=='__main__':main()
