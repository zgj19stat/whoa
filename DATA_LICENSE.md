# Data licenses

## MuSiQue-Audited

MuSiQue-Audited derives from **MuSiQue**, by Harsh Trivedi, Niranjan Balasubramanian, Tushar Khot and Ashish Sabharwal. The original work is *MuSiQue: Multihop Questions via Single-hop Question Composition* (TACL, 2022). The upstream data and the derived MuSiQue-Audited manifests are licensed under Creative Commons Attribution 4.0 International. [MuSiQue project](https://github.com/StonyBrookNLP/musique/tree/922ac98f19a201998dbdae6d7f2887a5258dbdeb) · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)

The WHOA authors selected paired records, assigned question families and splits, audited answerability, and replaced rejected pairs within hop and split strata. The manifests provide upstream IDs, file offsets, audit decisions and accepted scoring aliases. Obtain the original passages and questions through the upstream distribution. Please credit the MuSiQue authors and cite both papers when using these manifests.

## ProloNg

The ProloNg tasks derive from **ProloNg**, by Hadeel Al-Negheimish, Jasna Ilieva and Yoon Kim. The original work is *Probing for Long-Horizon Deductive Reasoning Capabilities in Language Models with Prolog* (Findings of EMNLP, 2026). The upstream code is under the MIT license, and the upstream data and the tasks in `records/prolong/tasks/` are licensed under Creative Commons Attribution 4.0 International. [ProloNg project](https://github.com/halnegheimish/ProloNg/tree/f19c2d839e3d6351f6cc926b5d27073ad3e4553e) · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)

[prolong/tasks.py](prolong/tasks.py) calls the upstream generator at commit `f19c2d8`, which gives the program, the two queries and the missing fact of each pair. The WHOA authors added irrelevant rules and facts, changed constants in some of these facts, and checked both labels. Please credit the ProloNg authors and cite both papers when using these tasks.

## Code and models

The MIT license covers the authors' code. BERT and the IRT-Router implementation are available from their respective maintainers under their upstream terms. The published MIRT fits and rankings come from the WHOA experiments. The prompts in `baselines/mmaqa/` and `baselines/csc/` adapt those of [MM-AQA](https://arxiv.org/abs/2604.14799) and CSC to the tasks of this paper, and their authors keep the credit for the original methods. [BERT model](https://huggingface.co/google-bert/bert-base-uncased/tree/86b5e0934494bd15c9632b12f734a8a67f723594) · [IRT-Router](https://github.com/Mercidaiha/IRT-Router/tree/e8f258ced4ec3c40d795403603acd8c1cdfb994d)
