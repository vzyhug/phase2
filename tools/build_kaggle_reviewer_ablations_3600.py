"""Build reviewer-requested controlled ablations; do not alter existing trainers."""
import ast,base64,copy,hashlib,json
from pathlib import Path
import nbformat
from build_kaggle_u0_u2_mixed_3600 import PLAIN_BLOCK,payload_assignment
ROOT=Path(__file__).resolve().parents[1]
TEMPLATE=ROOT/'notebooks/kaggle_train_u3_qtdb_mixed_3600_100ep.ipynb'

def u4_payload():
    n=nbformat.read(ROOT/'notebooks/kaggle_train_qtdb_bw_em_ma.ipynb',4)
    for c in n.cells:
        if c.cell_type=='code' and 'EMBEDDED_SOURCE_B64 =' in c.source:
            node=payload_assignment(c.source)
            return json.loads(ast.literal_eval(node.value.args[0]))
    raise RuntimeError('U4 payload missing')

def build():
    baseline=nbformat.read(TEMPLATE,4); original=u4_payload()
    for tag,architecture,remove_stft in [('u4_no_hnf','U4_NO_HNF',False),('u4_no_stft','U4_NO_STFT',True)]:
        nb=copy.deepcopy(baseline)
        for i,c in enumerate(nb.cells):
            if i!=6:c.source=c.source.replace('U3',architecture).replace('u3',tag)
        payload=dict(original)
        if not remove_stft:
            network=base64.b64decode(payload['src/models/unet_1d.py']).decode('utf-8')
            network=network.replace('HNFBlock(', 'ConvBlock1D(')
            network=network.replace('class UNet1D(nn.Module):',PLAIN_BLOCK+'\nclass UNet1D(nn.Module):')
            compile(network,'no_hnf_network','exec')
            payload['src/models/unet_1d.py']=base64.b64encode(network.encode()).decode()
        node=payload_assignment(baseline.cells[6].source)
        nb.cells[6].source=baseline.cells[6].source.replace(ast.get_source_segment(baseline.cells[6].source,node),'EMBEDDED_SOURCE_B64 = '+repr(payload))
        nb.cells[6].source=nb.cells[6].source.replace('Imported U3 embedded source: original U4 network with attention replaced by Identity',f'Imported {architecture}: U4 attention retained')
        nb.cells[4].source=nb.cells[4].source.replace("'attention': 'identity',", "'attention': 'self_attention_4head',\n        'feature_block': '"+('hnf' if remove_stft else 'plain_conv3')+"', 'conditioning': 'film',")
        nb.cells[12].source=nb.cells[12].source.replace('assert isinstance(model.model.attn, torch.nn.Identity)', 'assert not isinstance(model.model.attn, torch.nn.Identity)')
        nb.cells[12].source=nb.cells[12].source.replace("assert not any('attn.' in name for name,_ in model.named_parameters())", "assert any('attn.' in name for name,_ in model.named_parameters())\nassert type(model.model.enc1).__name__ == "+repr('HNFBlock' if remove_stft else 'ConvBlock1D'))
        if remove_stft:
            nb.cells[4].source=nb.cells[4].source.replace("'lambda_freq': 0.1", "'lambda_freq': 0.0").replace('l1_mean_relative_stft_snr_weighted_continuous_alpha_v1','l1_mean_gaussian_only_no_stft_v1')
            marker='        # Reconstruct x0 with the exact continuous alpha used to create x_t.'
            branch="""        # Reviewer ablation: skip STFT computation and its gradients entirely.
        if self.lambda_freq == 0.0:
            zero = loss_time.detach().new_zeros(())
            return {'total': self.lambda_time * loss_time, 'time': loss_time,
                    'frequency': zero, 'frequency_unweighted': zero, 'frequency_weight': zero}

"""
            nb.cells[12].source=nb.cells[12].source.replace(marker,branch+marker)
            cls=next(a for a in ast.parse(nb.cells[12].source).body if isinstance(a,ast.ClassDef) and a.name=='ResearchLossDDPM')
            loss_hash=hashlib.sha256(ast.get_source_segment(nb.cells[12].source,cls).encode()).hexdigest()
            old='4b444b6e37bfb5385fca4f49e783f447fcd51c17b67d9345b494f4223c773714'
            for index in [4,12]:nb.cells[index].source=nb.cells[index].source.replace(old,loss_hash)
            # Reference check accepts only the intended loss changes.
            s=nb.cells[14].source
            s=s.replace("if ref.get(group,{}).get(key) != MODEL_CONFIG[group].get(key):", "if (group,key) in {('train','lambda_freq'),('experiment','loss_version'),('experiment','research_loss_sha256')}:\n                continue\n            if ref.get(group,{}).get(key) != MODEL_CONFIG[group].get(key):")
            nb.cells[14].source=s
        title='without STFT loss' if remove_stft else 'without HNF blocks'
        nb.cells[0].source=f'''# U4 {title} — reviewer ablation, 3600 points
Train from scratch: **{architecture}**. Same locked QTDB test, normalization, regenerated training mixtures, FiLM, four-head bottleneck attention, diffusion schedule, EMA and DDIM as the full model.

Only intended change: **{'lambda_freq=0; mean L1 Gaussian-prediction loss only. STFT is not computed.' if remove_stft else 'replace all seven encoder/decoder HNF blocks by two Conv1D(kernel 3)+ReLU layers; keep FiLM and attention.'}**

Default budget: **100 total epochs**, matching the existing U0–U3 trainers. U4 best checkpoint alone does not establish completed training budget; confirm the original run log before claiming equal-budget ablation. No pretrained checkpoint initializes this run.

{'Frequency loss log columns are zero because the term is disabled, not evidence of perfect spectral recovery. Validation selects the best checkpoint using L1 only; raw validation losses must not be ranked against multi-domain-loss runs.' if remove_stft else 'This tests the complete HNF block against a conventional convolution block; parameter counts differ. It does not isolate half normalization from the other HNF operations.'}

The notebook contains no fabricated results. Test pairs never select checkpoints.'''
        nb.cells[1].source=f'''## Kaggle: files and exact steps
1. Create a Kaggle Dataset containing the complete **common_qtdb_mixed_bwem_ma_3600_ntype1.npz**. Do not upload an LFS pointer, unassembled parts or a ZIP instead of the NPZ.
2. Import this notebook, then **Add Input → Your Datasets** and attach that dataset. The folder name can vary; notebook searches /kaggle/input recursively.
3. Settings → **GPU** and **Internet ON**. Internet downloads NSTDB BW/MA/EM source records; code and architecture are embedded, no repository upload is required.
4. First run requires **no checkpoint**. Defaults auto-resume this exact variant if present, otherwise start from scratch.
5. Default **100 total epochs**, maximum **5 epochs per session**. Set MAX_EPOCHS_THIS_SESSION=None to run all remaining epochs if the session permits.
6. To resume in a new session: Save Version, create/attach a Dataset containing the previous output's **last checkpoint + best checkpoint + training CSV**, and set REQUIRE_RESUME_CHECKPOINT=True. Do not supply U0–U4 checkpoints as resume files.
7. Outputs: /kaggle/working/{tag}_qtdb_mixed_bwem_ma_3600_100ep/checkpoints/**best_{tag}_qtdb_mixed_3600_100ep.pth** and **last_{tag}_qtdb_mixed_3600_100ep.pth**; reports/ contains logs/audits. Prediction export runs only after completion by default.

Optional REFERENCE_U4_PATH checks the full original training checkpoint metadata; this never loads its weights into the new run. Keep the same epoch budget and microbatch settings across all controlled variants.'''
        nb.cells[2].source=f'''## Controlled protocol
- 3600 points / 360 Hz / single lead; shared NPZ hash and 14 locked test records.
- Same training/validation split, mixture generation seeds and NSTDB training region as U0–U4.
- Noisy-input maxabs shared normalization, Adam 1e-4, effective batch 96 (microbatch 4 × accumulation 24), StepLR(150, 0.1), clip 1.0, AMP, EMA 0.9.
- Training seed 1234; evaluation seed 2024, DDIM 50, eta=0, one shot.
- FiLM and attention remain enabled; feature blocks: {'HNF' if remove_stft else 'ordinary Conv1D'}.
- Objective: {'L1 Gaussian prediction only, lambda_freq=0' if remove_stft else 'original L1 + 0.1 × SNR-weighted relative STFT loss (128,64)'}.

Loss ablation uses its own objective for validation-based checkpoint selection, matching the training pipeline. Compare final clean-reference test metrics, not different validation objectives.'''
        nb.cells[5].source=f'## Embedded architecture: {architecture}, FiLM + attention'
        nb.cells[-1].source=f'''## Reporting the reviewer ablation
Use this run alongside full U4, U3 (no attention), and the other reviewer variant. Evaluate identical 3600-point test pairs with EMA, shared normalization and DDIM settings. Report mean ± sample SD of per-segment metrics; retain best/last checkpoint, complete log, data/source hashes and budget audit.

The existing kaggle_evaluate_ablation_u0_u4_3600.ipynb supports original U0–U4 only. Do not rename this checkpoint to U0/U2/U4: its architecture/loss identity must remain {architecture}. Exported predictions preserve sample IDs for a later combined reviewer table.

No full QTDB training was run when preparing this notebook.'''
        nb.metadata['reviewer_ablation']={'variant':architecture,'without_stft':remove_stft,'attention':True,'input_length':3600,'trained':False,'template':TEMPLATE.name}
        for i,c in enumerate(nb.cells):
            if c.cell_type=='code':
                c.outputs=[];c.execution_count=None
                if not c.source.startswith('%pip'):compile(c.source,f'{tag}_{i}','exec')
        nbformat.validate(nb)
        out=ROOT/f'notebooks/kaggle_train_{tag}_qtdb_mixed_3600_100ep.ipynb'
        nbformat.write(nb,out);print(out)
if __name__=='__main__':build()
