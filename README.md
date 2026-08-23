SHAP-McNemar Stepwise Feature Selection

Backbone code of SHAP-McNemar stepwise feature selection, a model-agnostic wrapper feature selection method that integrates SHAP-based feature ranking with statistically grounded removal and addition decisions via the McNemar mid-p test, as proposed in:

Gonlachanvit, P., Senjuntichai, A., & Senjuntichai, T. (2026). SHAP-McNemar Stepwise Feature Selection for Machine Learning in Credit Risk Modeling. Machine Learning with Applications. https://doi.org/10.1016/j.mlwa.2026.100977

Overview

Traditional wrapper feature selection methods (e.g., Sequential Backward Floating Selection) rely on heuristic stopping rules and point-estimate performance comparisons, offering no statistical inference for the underlying population. SHAP-McNemar replaces this heuristic with a principled, statistically grounded stepwise search:

Backward phase — candidates are ranked by mean absolute SHAP value; the lowest-ranked feature is tested for removal using a McNemar mid-p test. A feature is removed only when there is insufficient evidence that its removal significantly hurts performance.
Forward phase — previously eliminated features are re-tested for re-addition, ranked by their SHAP contribution when reintroduced. A feature is re-added only when its inclusion yields a statistically significant improvement.
The search terminates adaptively once no candidate satisfies the removal or addition criterion in either direction — no fixed number of iterations, no arbitrary stopping tolerance.

The framework is model-agnostic: any classifier can be plugged in by supplying two callables (train_predict_fn, shap_fn).

If you use this code, please cite the manuscript:

bibtex
@article{gonlachanvit2026shapmcnemar,
  title   = {SHAP-McNemar Stepwise Feature Selection for Machine Learning in Credit Risk Modeling},
  author  = {Gonlachanvit, Passawish and Senjuntichai, Angsumalin and Senjuntichai, Teerapong},
  journal = {Machine Learning with Applications},
  year    = {2026},
  doi     = {10.1016/j.mlwa.2026.100977}
}

For questions regarding this implementation, please open an issue or contact the corresponding author.
