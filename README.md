# CoRaPLM

Code for *Residue-level epitope benchmarks differ in whether they admit position-only solutions: evidence from jointly learned residue rationales in a protein language model (CoRaPLM)*.

A selector scores every residue of a sequence. The top-scoring positions are replaced by a counterfactual substitution drawn from the protein language model's masked-token distribution combined with a BLOSUM62 prior in logit space, and the predictor and the selector are trained in alternating phases, so the selector never sees task labels.

## Install

```bash
pip install -r requirements.txt
```

The backbone is `Synthyra/DPLM-150M` at revision `7b27673`. Set `HF_HUB_OFFLINE=1` with a local `HF_HOME` to stay on that revision; without the pin Hugging Face serves whatever is current.

`biopython` is required for BLOSUM62 and is not optional: `train_val.py` exits with an error if the matrix is requested and the import fails.

## Data

The 17 tasks are the DeepProtein benchmark splits, kept unmodified. The PEER tasks are at
<https://github.com/jiaqingxie/DeepProtein>, except the secondary-structure training and validation
splits, which come from the TAPE release at
<http://s3.amazonaws.com/songlabdata/proteindata/data_pytorch/secondary_structure.tar.gz>. The six
epitope, paratope, developability and CRISPR tasks are from Therapeutics Data Commons,
<https://doi.org/10.7910/DVN/21LKWG>.

The exact CSV splits used here, and the per-run outputs every reported number is read from, are in the
Zenodo deposit named in the paper. The scripts expect `final_dataset/` beside this directory.

## Train and test

One task, one seed:

```bash
python train_val.py --datasets PDB --seeds 42 --data-root ../final_dataset \
    --output-dir b62 --backbone Synthyra/DPLM-150M \
    --batch-size 16 --accumulation-steps 4 --backbone-lr 1e-5 --stability-weight 0.2

python test_ext.py --datasets PDB --seeds 42 --data-root ../final_dataset \
    --output-dir b62 --batch-size 8 --random-repeats 2 --n-bootstrap 100
```

Per-task flags are one line per job in `jobs_rerun_b62.txt` and `jobs_seed5.txt`. `worker_seed5.sh`
runs the four passes behind a reported run: training, test with the model's own substitution, test
with PLM-only substitution, and mask-token perturbation at 10 %. Masking curves need
`CFR_MASK_CURVE=1 CFR_MASK_RATIOS=0.05,0.10,0.20,0.30 CFR_MASK_REPEATS=2`.

## Reproducing the paper from stored outputs

No GPU. Each script reads the run outputs and prints the numbers as they appear in the paper.

| Paper | Script |
| --- | --- |
| Table 2, Section 4.1 counts, Discussion medians | `agg_paper_numbers_b62.py` |
| Holm correction, all five families | `agg_holm_b62.py` |
| Table 3 (loss ablations, five seeds) | `paper/make_tab_ablation_b62.py` |
| Section 4.4 perturbation controls | `compare_mask_vs_substitution_b62.py` |
| Section 4.6 position-only controls | `agg_pos_control_b62.py` |
| Supplementary Tables S3 to S6 | `paper/supp_tables_b62.py` |
| Figures 1, 3, 4, 5 | `paper/figure/fig*.py` |

`agg_backbone_compare.py` on its own maps tasks to the earlier run directories; use the `_b62`
wrappers for anything that goes in the paper. The figure scripts assert their values and refuse to
render if the data and the paper disagree.

## Baselines

`baselines/` holds the training and evaluation code for DPLM-150M, ESM-2 150M and ESM-C 300M, and
`externaldata/` their per-seed test summaries, which are what the baseline columns of Table 2 are
computed from. These runs were produced separately from the rest of the pipeline.

## Citation

```bibtex
@article{yang2026coraplm,
  title  = {Residue-level epitope benchmarks differ in whether they admit position-only solutions:
            evidence from jointly learned residue rationales in a protein language model (CoRaPLM)},
  author = {Yang, Hyun Woo and Kim, JeongWon and Kim, Jun and Mir, Bilal Ahmad and Lee, Seung Won},
  year   = {2026}
}
```
