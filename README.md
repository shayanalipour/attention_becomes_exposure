# When Attention Becomes Exposure in Generative Search

This repository contains the data and audit framework for assessing exposure bias in Generative Search Engines (GSEs).

### Research Questions

- **RQ1: Diversity of Creators.** Creator communities in Web3 exhibit high temporal stability in both membership and rank.


- **RQ2: Creator Exposure.** GSEs disproportionately cite prominent voices, with exposure significantly skewed toward higher-ranked creators.


- **RQ3: Drivers of Exposure.** Citation visibility is positively associated with a creator's audience size and the concentration of the enterprise's ecosystem.


We also found a significant disparity between GSE access methods, where API calls consistently returned fewer and more limited citation panels than the user interface (UI), failing to ground results in social sources when the same query in the UI contained such sources.

---

### Community Stability
Membership and rank-order stability of creator communities across enterprises over a 20-day interval.

![Temporal persistency of creators](figures/yapper_stability.png)
---

### Key Data

#### Table 1: Citation Panel Breakdown

| GSE | Queries | Unique URLs | X URLs (n, %) | Handles (n, %) |
| --- | --- | --- | --- | --- |
| **Grok** | 132 | 2,223 | 1,123 (50.52%) | 152 (7.02%) |
| **Perplexity (UI)** | 132 | 3,698 | 1,255 (33.94%) | 134 (3.62%) |
| **Grok (only X)** | 132 | 2,194 | 2,194 (100%) | 333 (15.12%) |
| 


#### Table 2: Exposure Metrics and Associations

**(a) Top-10 Advantage & NCG Uplift**
| Configuration | Top-10 vs Tail (95% CI) | NCG Uplift (95% CI) |
| :--- | :--- | :--- |
| **Grok** | 4.32 (1.46, 7.51) | 9.39 (2.59, 16.45) |
| **Perplexity** | 4.79 (2.42, 7.35) | 9.94 (3.18, 16.57) |
| **Grok (X)** | 7.16 (3.81, 10.93) | 8.99 (3.83, 14.28) |

**(b) OLS Coefficients**
| Predictor | Coef. |
| :--- | :--- |
| **Intercept** | 3.05* |
| **Jaccard similarity ($j$)** | -1.62* |
| **Follower count ($\log(1+f)$)** | -0.44* |


---

### Citation

Accepted for oral presentation at **ECIR 2026 (IR-for-Good Track)**.

```bibtex
@inproceedings{alipour2026attention,
author = {Alipour, Shayan and Kargar, Mehdi and Zihayat, Morteza},
title = {When Attention Becomes Exposure in Generative Search},
year = {2026},
isbn = {978-3-032-21323-5},
publisher = {Springer-Verlag},
address = {Berlin, Heidelberg},
url = {https://doi.org/10.1007/978-3-032-21324-2_39},
doi = {10.1007/978-3-032-21324-2_39},
booktitle = {Advances in Information Retrieval: 48th European Conference on Information Retrieval, ECIR 2026, Delft, The Netherlands, March 29 – April 2, 2026, Proceedings, Part III},
pages = {521–528},
numpages = {8},
keywords = {Generative Search, Exposure Bias, Attention Economy}
}
```


This project is licensed under the GNU Affero General Public License v3.0 (AGPL-3.0). See [LICENSE](LICENSE) for details.
