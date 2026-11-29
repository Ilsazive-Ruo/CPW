# CPW

**Network-Informed Deep Learning Framework for Pathway-Guided Active Pharmaceutical Ingredient Prioritization Against Drug-Induced Liver Injury**

This repository provides the code for a molecular–pathway interaction prediction framework used to prioritize candidate active pharmaceutical ingredients for drug-induced liver injury (DILI). Molecules are represented by 2,048-bit Morgan fingerprints, pathways by scGPT-based gene embeddings, and their associations are modeled using a Q-Former classifier. The repository also includes cross-validation, cold-start evaluation.

## Installation

```bash
git clone https://github.com/Ilsazive-Ruo/CPW.git
cd CPW
conda env create -n cpw -f environment.yml
conda activate cpw
```

The supplied `environment.yml` contains platform-specific dependencies and may require adjustment for your system.

For evaluation, use `Qformer_CV.py` (cross-validation) or `CV_qformer_cold_start.py` (cold-start evaluation). Additional analysis scripts are provided in the repository.

## License

The repository's source code is distributed under the [MIT License](LICENSE). Third-party datasets and pretrained scGPT assets remain subject to their respective terms; see the [scGPT repository](https://github.com/bowang-lab/scGPT).
