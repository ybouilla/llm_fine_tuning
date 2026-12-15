# LLM fine-tuning: LoRA and its variants

Fine-tuning a medical LLM (MedGemma 4B) on a free Colab GPU with QLoRA, and a short comparison with two related methods, LoHa and LoKr.

> Disclaimer Illustration only: the model must not be used for diagnosis.

## Notebooks

| Notebook | Content |
|---|---|
| [`lora_illustration.ipynb`](lora_illustration.ipynb) | first run, with its outputs and its known flaws |
| [`lora_medgemma_v2.ipynb`](lora_medgemma_v2.ipynb) | corrected version: same prompt everywhere, comparison with the base model |

**Task:** name one of six diseases from a description of symptoms ([dataset](https://huggingface.co/datasets/notlath/eng_dataset), 2,100 training and 450 test examples).

## Results

On the 450 test examples:

| Model | Accuracy | Macro F1 |
|---|---|---|
| Random guess | 16.7% | |
| MedGemma 4B, base | 63.1% | 63.1% |
| MedGemma 4B + LoRA, first run | 90.7% | 90.5% |
| **MedGemma 4B + LoRA, version 2** | **99.1%** | **99.1%** |
| TF-IDF + logistic regression | 99.8% | 99.8% |

- **Fine-tuning works:** accuracy goes from 63.1% to 99.1%.
- **The first run lost about 8 points.** Its training and evaluation prompts did not match. Version 2 fixes this, trains LoRA on the
  language layers only and runs two epochs instead of three; the share of each change was not measured.
- **The LLM is not needed here.** A classical model does just as well (three more correct answers out of 450) in seconds and without a GPU.
  This dataset is easy: the project is about the method.

## Three ways to write a small update

All three freeze the original weights $W_0$ and learn an update $\Delta W$ built from small matrices. What changes is how those matrices are combined.

| Method | Update $\Delta W$ | Product | Highest possible rank |
|---|---|---|---|
| **LoRA** | $BA$ | matrix product | $r$ |
| **LoHa** | $(B_1 A_1) \odot (B_2 A_2)$ | Hadamard (element by element) | $r^2$ |
| **LoKr** | $C \otimes (BA)$ | Kronecker (block by block) | $\mathrm{rank}(C) \times r$ |

(Scaling factors are left out.)

### LoRA: low-rank matrix product

Two thin matrices are multiplied. It is the simplest method, the best supported by tools, and the usual first choice.

### LoHa: Hadamard product

Two LoRA-like updates are multiplied **element by element**. With $r = 8$, each factor has rank 8 but the result can reach rank 64.
LoHa can therefore express richer updates than LoRA with the same number of parameters, at the cost of more computation during training.

### LoKr: Kronecker product

A small matrix $C$ is combined with a larger block: every element of $C$ multiplies the **whole block**.

$$\begin{pmatrix} c_{11} & c_{12} \\ c_{21} & c_{22} \end{pmatrix} \otimes M = \begin{pmatrix} c_{11}M & c_{12}M \\ c_{21}M & c_{22}M \end{pmatrix}$$

It needs very few parameters, but forces a repeated block structure, which may not suit every task.

### Example: one layer of MedGemma

For `gate_proj`, a $10240 \times 2560$ matrix:

| Method | Setting | Parameters | Highest possible rank |
|---|---|---|---|
| Full fine-tuning | | 26,214,400 | 2,560 |
| LoRA | $r = 16$ | 204,800 | 16 |
| LoHa | $r = 8$ | 204,800 | 64 |
| LoKr | $C$ of size $16 \times 16$, $r = 16$ | 13,056 | 256 |

A higher possible rank is not a guarantee of better results: that has to be measured on the task. **Only LoRA was trained here.**

### In code

The three methods are available in [PEFT](https://huggingface.co/docs/peft):

```python
from peft import LoHaConfig, LoKrConfig, LoraConfig

LoraConfig(r=16, lora_alpha=32, target_modules=["q_proj", "v_proj"])
LoHaConfig(r=8, alpha=16, target_modules=["q_proj", "v_proj"])
LoKrConfig(r=16, alpha=32, decompose_factor=16, target_modules=["q_proj", "v_proj"])
```

Check the PEFT documentation before using LoHa or LoKr on a 4-bit model: quantisation support is more limited than for LoRA.

## Run it

Open `lora_medgemma_v2.ipynb` in Google Colab with a T4 GPU. Accept the terms of [MedGemma](https://huggingface.co/google/medgemma-4b-it) first.
Set `QUICK_TEST = True` to check everything on a small subset before the full training.

## References

- LoRA: Hu et al., [2106.09685](https://arxiv.org/abs/2106.09685)
- QLoRA: Dettmers et al., [2305.14314](https://arxiv.org/abs/2305.14314)
- LoHa, introduced as FedPara for federated learning: Hyeon-Woo et al., [2108.06098](https://arxiv.org/abs/2108.06098)
- LoKr, in the LyCORIS paper: Yeh et al., [2309.14859](https://arxiv.org/abs/2309.14859)
