"""Derive U0/U1/U2 from the existing U3 3600-point trainer, without changing U3."""
from __future__ import annotations

import ast
import base64
import copy
import hashlib
from pathlib import Path
import textwrap

import nbformat

ROOT = Path(__file__).resolve().parents[1]
TEMPLATE = ROOT / "notebooks/kaggle_train_u3_qtdb_mixed_3600_100ep.ipynb"
VARIANTS = {
    "U0": ("plain_conv3", "additive"),
    "U1": ("hnf", "additive"),
    "U2": ("plain_conv3", "film"),
}

PLAIN_BLOCK = '''
class ConvBlock1D(nn.Module):
    """Two ordinary same-length Conv1D layers, without HNF or normalization."""
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(in_channels, out_channels, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv1d(out_channels, out_channels, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.net(x)
'''

ADDITIVE_BLOCK = '''
class AdditiveTimeBlock(nn.Module):
    """Use the original sinusoidal noise-level encoding, with an additive offset."""
    sinusoidal_embedding = BridgeBlock.sinusoidal_embedding

    def __init__(self, features, emb_dim=128):
        super().__init__()
        self.emb_dim = emb_dim
        self.proj = nn.Sequential(nn.Linear(emb_dim, features), nn.SiLU())

    def forward(self, x, noise_scale):
        embedding = self.sinusoidal_embedding(noise_scale.reshape(-1))
        return x + self.proj(embedding).unsqueeze(-1)
'''


def payload_assignment(source):
    return next(
        n for n in ast.parse(source).body
        if isinstance(n, ast.Assign)
        and any(isinstance(t, ast.Name) and t.id == "EMBEDDED_SOURCE_B64"
                for t in n.targets)
    )


def build():
    source_nb = nbformat.read(TEMPLATE, as_version=4)
    node = payload_assignment(source_nb.cells[6].source)
    baseline_payload = ast.literal_eval(node.value)
    original_network = base64.b64decode(
        baseline_payload["src/models/unet_1d.py"]
    ).decode("utf-8")
    template_sha = hashlib.sha256(TEMPLATE.read_bytes()).hexdigest()

    for variant, (feature, conditioning) in VARIANTS.items():
        tag = variant.lower()
        nb = copy.deepcopy(source_nb)
        # Do not replace text inside serialized base64.
        for i, cell in enumerate(nb.cells):
            if i != 6:
                cell.source = cell.source.replace("U3", variant).replace("u3", tag)
        network = original_network.replace("U3", variant)
        network = network.replace(
            "def __init__(self, in_channels=24, base_channels=64, emb_dim=128, out_channels=12):",
            "def __init__(self, in_channels=2, base_channels=80, emb_dim=128, out_channels=1):",
        ).replace(
            "in_channels = 24 vì concat x_t (12 channels) và condition (12 channels)",
            "Two channels: diffusion state x_t and the observed single-lead ECG y.",
        )
        prefix = ""
        if feature == "plain_conv3":
            network = network.replace("HNFBlock(", "ConvBlock1D(")
            prefix += textwrap.dedent(PLAIN_BLOCK) + "\n"
        if conditioning == "additive":
            network = network.replace("BridgeBlock(", "AdditiveTimeBlock(")
            prefix += textwrap.dedent(ADDITIVE_BLOCK) + "\n"
        network = network.replace("class UNet1D(nn.Module):", prefix + "class UNet1D(nn.Module):")
        network = network.replace(
            "1D U‑Net với 4 levels, skip connections, HNF blocks,",
            f"Four-level 3600-point U-Net; feature block={feature},",
        ).replace(
            f"Bridge FiLM (timestep), không dùng self-attention tại bottleneck ({variant}).",
            f"conditioning={conditioning}; no bottleneck attention ({variant}).",
        )
        compile(network, f"{variant}_embedded_unet", "exec")
        payload = dict(baseline_payload)
        payload["src/models/unet_1d.py"] = base64.b64encode(network.encode("utf-8")).decode("ascii")
        embedded = source_nb.cells[6].source.replace(
            ast.get_source_segment(source_nb.cells[6].source, node),
            "EMBEDDED_SOURCE_B64 = " + repr(payload), 1,
        ).replace(
            "Imported U3 embedded source: original U4 network with attention replaced by Identity",
            f"Imported {variant}: {feature} + {conditioning}, no attention; shared U3/U4 diffusion",
        )
        nb.cells[6].source = embedded
        nb.cells[4].source = nb.cells[4].source.replace(
            "'attention': 'identity',",
            f"'attention': 'identity',\n"
            f"        'feature_block': '{feature}', 'conditioning': '{conditioning}',", 1,
        )
        block_name = "HNFBlock" if feature == "hnf" else "ConvBlock1D"
        bridge_name = "BridgeBlock" if conditioning == "film" else "AdditiveTimeBlock"
        checks = (f"\nassert type(model.model.enc1).__name__ == {block_name!r}\n"
                  f"assert type(model.model.bridge1).__name__ == {bridge_name!r}\n")
        nb.cells[12].source = nb.cells[12].source.replace(
            "parameter_count = sum(", checks + "parameter_count = sum(", 1
        )
        nb.cells[0].source = textwrap.dedent(f"""
            # {variant} architecture ablation — QTDB/NSTDB, 3600 samples

            Train **{variant} from scratch** with the data, normalization, research
            loss, optimizer, EMA, validation selection and DDIM protocol of U3.

            | Variant | Feature blocks | Diffusion-level conditioning | Attention |
            |---|---|---|---|
            | U0 | Two Conv1D(3) + ReLU | Additive embedding | No |
            | U1 | Original HNF | Additive embedding | No |
            | U2 | Two Conv1D(3) + ReLU | Original FiLM | No |
            | U3 (existing) | Original HNF | Original FiLM | No |
            | U4 (existing) | Original HNF | Original FiLM | Four-head |

            **This notebook: {variant} = {feature} + {conditioning}, no attention.**
            Four levels, widths 80/160/320/640, skip connections, and lengths
            3600/1800/900/450 are retained. Parameter counts may differ. Even
            without FiLM, the 128-D diffusion-level embedding remains present.

            Default **100 total epochs**, matching U3's completed budget.
            Confirm U4's completed budget from its last checkpoint/training log;
            best epoch alone does not establish an equal training budget.
            No 512-point or other-variant checkpoint initializes this model.
            This notebook supplies no new training or test results.
        """).strip()
        nb.cells[1].source = textwrap.dedent(f"""
            ## 1. Kaggle inputs and running instructions

            1. Import this notebook into a **new Kaggle Notebook**. In Settings
               enable **GPU** and **Internet**.
            2. Through **Add Input**, attach a Kaggle Dataset containing the complete
               file **common_qtdb_mixed_bwem_ma_3600_ntype1.npz**. The notebook
               searches recursively under /kaggle/input/; the dataset folder name
               may vary. If obtained as Git LFS parts, reconstruct the NPZ locally
               first. A pointer, a ZIP or unassembled parts cannot replace the NPZ.
            3. No checkpoint is required on the first run. Leave
               START_FROM_SCRATCH=False: auto-resume this variant's last checkpoint
               if found, otherwise initialize a new run.
            4. Defaults: **100 total epochs**, at most **5 per session**. Set
               MAX_EPOCHS_THIS_SESSION=None to attempt all remaining epochs in one
               GPU session. Keep the same total comparison budget for all variants.
            5. To resume, Save Version and attach the previous output containing
               this variant's **last + best checkpoints + training log** through
               Add Input. REQUIRE_RESUME_CHECKPOINT=True prevents accidental restart.
            6. Optionally attach the original U4 training checkpoint and set
               REFERENCE_U4_PATH to its absolute /kaggle/input/.../*.pth path.
               This checks metadata without initializing {variant} from U4.
               The compact EMA-only Streamlit checkpoint lacks the training
               config/fingerprints required for this optional check.

            Train/validation mixtures are regenerated deterministically from NSTDB
            with the U3/U4 seeds. The 5012 held-out test pairs stay locked. Internet
            is needed to obtain the three original NSTDB noise records. Test
            results never select epochs or checkpoints.
        """).strip()
        nb.cells[2].source = textwrap.dedent(f"""
            ## 2. Shared protocol and architecture control

            - Single-lead **3600 samples / 360 Hz / 10 s**, 14 held-out records.
            - Same NPZ SHA-256, split indices, mixture seeds, NSTDB first-half/
              channel-0 training region, and test pairs as U3.
            - Shared noisy-input max-absolute normalization.
            - Mean L1 Gaussian prediction + 0.1 times diffusion-SNR-weighted
              relative STFT magnitude error; STFT(128, 64).
            - Adam 1e-4, effective batch 96, micro-batch 4, accumulation 24,
              StepLR(150, 0.1), clip 1.0, AMP, EMA 0.9.
            - Training/mixing seed 1234; inference seed 2024; 50-step DDIM,
              eta=0, one shot, inference batch 4.
            - {variant}: **{feature} + {conditioning}, Identity attention**.
              Only the embedded U-Net changes. All other embedded source files
              are byte-identical to U3.
        """).strip()
        nb.cells[5].source = f"## 3. Embedded {variant}: {feature} + {conditioning}, no attention"
        nb.cells[-1].source += (
            "\n\n## Comparing saved runs\n\n"
            "Verify data_fingerprints in reports/run_info.json before combining results. "
            "Exports preserve raw amplitude units and sample ID order. Use the same "
            "shared metric evaluator as U3/U4; these notebooks export predictions "
            "instead of introducing another metric implementation. The 3600-point "
            "PRD convention uses mean-centered reference energy.\n\n"
            "U0/U1 evaluates HNF with additive conditioning, U0/U2 evaluates FiLM "
            "with plain convolutions, U1/U3 and U2/U3 evaluate the combination, "
            "and U3/U4 evaluates attention. A single seed supports descriptive "
            "comparisons, not a statistical-significance claim."
        )
        nb.metadata["ablation_3600"] = {
            "variant": variant, "feature_block": feature,
            "conditioning": conditioning, "attention": False,
            "source_notebook": TEMPLATE.name, "source_sha256": template_sha,
            "protocol": "U3/U4 mixed-noise 3600", "trained": False,
        }
        for cell in nb.cells:
            if cell.cell_type == "code":
                cell.execution_count, cell.outputs = None, []
                if not cell.source.startswith("%pip"):
                    compile(cell.source, f"{variant}_cell", "exec")
        nbformat.validate(nb)
        target = ROOT / f"notebooks/kaggle_train_{tag}_qtdb_mixed_3600_100ep.ipynb"
        nbformat.write(nb, target)
        print(target)


if __name__ == "__main__":
    build()
