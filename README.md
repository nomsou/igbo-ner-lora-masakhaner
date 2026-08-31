# Igbo NER with LoRA on MasakhaNER 2.0

Fine-tuning XLM-RoBERTa for Named Entity Recognition on Igbo (MasakhaNER 2.0) with full fine-tuning vs. LoRA parameter-efficient adaptation. This project quantifies the trade-offs between model performance and parameter efficiency for morphologically rich, low-resource African languages.

## Key Findings

| Metric           | Baseline (Full FT) | LoRA (r=16)  | Δ       |
| ---------------- | ------------------ | ------------ | ------- |
| F1               | 0.8790             | 0.8606       | -0.0184 |
| Precision        | 0.8761             | 0.8526       | -0.0235 |
| Recall           | 0.8820             | 0.8687       | -0.0133 |
| Accuracy         | 0.9880             | 0.9862       | -0.0018 |
| Trainable Params | 278M (100%)        | 597K (0.21%) | -99.79% |
| Training Time    | ~171 min           | ~53 min      | -69%    |

**BPE Tokenization Analysis:** XLM-R fragments **73.8%** of Igbo words into ≥2 subwords (avg 2.37 subwords/word), directly explaining the performance gap between full fine-tuning and LoRA on morphologically rich low-resource languages. The limited capacity of low-rank adapters struggles to adapt attention patterns to these fragmented subword boundaries compared to full parameter updates.

## Project Structure

- `data/` – MasakhaNER 2.0 Igbo CoNLL files (`train.txt`, `dev.txt`, `test.txt`)
- `notebooks/` – Reproducible Jupyter notebooks:
  - `01_data_loading.ipynb` – Local CoNLL parsing & HuggingFace DatasetDict creation
  - `02_bpe_tokenization_analysis.ipynb` – XLM-R subword fragmentation metrics & visualization
  - `03_baseline_training.ipynb` – Full fine-tuning training loop (F1=0.8790)
  - `04_lora_training.ipynb` – LoRA (r=16) adapter training (F1=0.8606, 0.21% params)
  - `05_results_analysis.ipynb` – Comparative metrics table & saved figures
- `figures/` – Generated analysis visualizations (`bpe_fragmentation_analysis.png`, `final_results_comparison.png`)
- `baseline_xlmr_igbo/` – Full fine-tuning checkpoints & trainer state
- `lora_xlmr_igbo/` – LoRA adapter checkpoints & configuration
- `requirements.txt` – Full dependency list
- `.gitignore` – Excludes `venv/`, `__pycache__/`, `*.pt`, `checkpoints/`

## Setup

```bash
# Create virtual environment
python3 -m venv venv && source venv/bin/activate

# Install dependencies
pip install torch torchvision torchaudio
pip install transformers datasets peft evaluate seqeval accelerate bitsandbytes matplotlib numpy jupyter

# Verify Apple Silicon MPS support
python -c "import torch; print(f'MPS available: {torch.backends.mps.is_available()}')"
```

## Citation

If you use this code or the MasakhaNER 2.0 dataset, please cite:

```bibtex
@inproceedings{adelani-etal-2022-masakhaner,
    title = "{M}asakha{NER} 2.0: {A}frica-centric Transfer Learning for Named Entity Recognition",
    author = "Adelani, David Ifeoluwa and Neubig, Graham and Ruder, Sebastian and Rijhwani, Shruti and Beukman, Michael and Palen-Michel, Chester and Lignos, Constantine and Alabi, Jesujoba Oluwadara and Muhammad, Shamsuddeen Hassan and Nabende, Peter and Dione, Cheikh M. Bamba and Bukula, Andiswa and Mabuya, Rooweither and Dossou, Bonaventure F. P. and Sibanda, Blessing K. and Buzaaba, Happy and Mukiibi, Jonathan and Kalipe, Godson and Mbaye, Derguene and Taylor, Amelia and Kabore, Fatoumata and Emezue, Chris Chinenye and Aremu, Anuoluwapo and Ogayo, Perez and Gitau, Catherine W. and Munkoh-Buabeng, Edwin and Memdjokam Koagne, Victoire and Tapo, Allahsera Auguste and Macucwa, Tebogo and Marivate, Vukosi and Mboning Tchiaze, Elvis and Gwadabe, Tajuddeen Rabiu and Adewumi, Tosin and Ahia, Orevaoghene and Nakatumba-Nabende, Joyce and Mokono, Neo Lerato and Ezeani, Ignatius M. and Chukwuneke, Chiamaka Ijeoma and Adeyemi, Mofetoluwa Oluwaseun and Hacheme, Gilles Quentin and Abdulmumin, Idris and Ogundepo, Odunayo and Yousuf, Oreen and Moteu Ngoli, Tatiana and Klakow, Dietrich",
    booktitle = "Proceedings of the 2022 Conference on Empirical Methods in Natural Language Processing",
    month = dec,
    year = "2022",
    address = "Abu Dhabi, United Arab Emirates",
    publisher = "Association for Computational Linguistics",
    url = "https://aclanthology.org/2022.emnlp-main.298",
    pages = "4488--4508"
}
```
