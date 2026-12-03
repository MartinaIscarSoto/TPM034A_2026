# Beyond Pixel Shares and Black Boxes: Governing Interpretability and Epistemic Blind Spots in Rotterdam Street-View Attractiveness Models

*Author: Martina Iscar Soto | Course: TPM034A: Machine Learning for Socio-Technical Systems, TU Delft*

## Abstract

Municipal planners increasingly use Street View imagery and computer vision to quantify urban attractiveness, creating a governance tension between transparency and predictive accuracy. Analyzing 101,444 Rotterdam Street View images segmented into 16 ADE20K semantic classes, this essay evaluates how policymakers should weigh Multiple Linear Regression ($R^2 = 0.593$) against a Multi-Layer Perceptron ($R^2 = 0.649$) and govern their epistemic blind spots. Despite nonlinear gains, 35.1% of test variance remains unexplained—showing mixed central/peripheral residuals and uncovered hexagons—due to semantic flattening and car-mounted sampling bias. Rotterdam should pair auditable baselines with spatial audits and participatory safeguards.

## Introduction

Urban planners increasingly deploy Street View imagery (SVI) and semantic segmentation to score perceived attractiveness at city scale (Biljecki & Ito, 2021; Salesses et al., 2013). For Rotterdam policymakers prioritizing greening or neighborhood investments, models trained on 101,444 street-level images (2008–2022) offer an efficient spatial decision aid. Yet automating aesthetic judgment introduces a dual socio-technical dilemma. First, planners must weigh the transparent weights of Multiple Linear Regression (OLS, test $R^2 = 0.593$) against the higher accuracy of an opaque Multi-Layer Perceptron (MLP, test $R^2 = 0.649$; Rudin, 2019). Second, focusing solely on that 0.056 $R^2$ gain obscures a deeper epistemic limit: the MLP still leaves 35.1% of test variance unexplained.

Drawing on critiques of urban quantification (Mattern, 2021), this essay traces that 35.1% residual gap to *semantic flattening*—reducing architectural quality, street vibrancy, and social atmosphere to 16 coarse 2D ADE20K pixel shares—and *sensor and sampling bias*, whereby car-mounted, multi-year snapshots and uneven coverage distort lived pedestrian experience (Biljecki & Ito, 2021). Accordingly, it asks: *How should municipal policymakers in Rotterdam weigh OLS interpretability ($R^2 = 0.593$) against MLP accuracy ($R^2 = 0.649$) when using Street View attractiveness models—and what institutional safeguards are needed to detect and mitigate their underlying epistemic blind spots and representation biases?*

## Empirical Analysis and Socio-Technical Governance

### Weighing Accuracy Against Accountability in a Two-Stage Workflow

Across 20,289 Rotterdam test images (with outcomes and predictors standardized in SD units), the MLP reaches $R^2 = 0.649$ ($\text{MAE} = 0.465\text{ SD}$) versus $R^2 = 0.593$ ($\text{MAE} = 0.503\text{ SD}$) for OLS and $R^2 = 0.598$ for Random Forest. Treating this 0.056 $R^2$ gain as reason to adopt the MLP wholesale risks surrendering institutional explainability for marginal predictive improvement in high-stakes public decisions (Rudin, 2019). Instead, Rotterdam should institutionalize a *two-stage workflow*: restricting the MLP to exploratory city-wide screening while retaining OLS as the primary basis for municipal budget justification and street-design decisions—analogous to computer-vision-enriched discrete choice frameworks that preserve behavioral interpretability (van Cranenburgh & Garrido-Valenzuela, 2025). Crucially, OLS provides *auditability rather than neutrality*, since both models inherit the same 16 pixel shares and rating labels.

**Figure 1 (Panel A)** shows why multivariable OLS auditability matters. Raw correlations suggest buildings strongly degrade attractiveness ($r = -0.508$), yet controlling jointly for vegetation (`tree`, $\beta = +0.514$; `grass`, $\beta = +0.246$; `plant`, $\beta = +0.228$), open `sky` ($\beta = +0.289$), and traffic (`road`, $\beta = -0.168$; `car`, $\beta = -0.106$) flips `building` positive ($\beta = +0.074$). Left unchecked, raw visual scores create a distributive equity hazard: dense, lower-greenery Rotterdam neighborhoods risk being doubly penalized—either stigmatized as "unattractive" because high building shares ($r = -0.508$) mask missing street trees ($\beta = +0.514$) and misdirect budgets, or targeted with cosmetic greening interventions that raise perceived attractiveness and risk housing displacement without addressing residents' non-visual needs.

![Figure 1: Model Transparency vs. Spatial Blind Spots in Rotterdam Street-View Attractiveness](figure_empirical.png)

*Figure 1.* Empirical audit of Rotterdam Street View attractiveness models ($n = 20,289$ test images). **Panel A** compares bivariate correlations ($r$) with standardized OLS coefficients ($\beta$, $R^2 = 0.593$) across 16 ADE20K classes, highlighting the `building` suppression flip. **Panel B** maps hexagon-level mean MLP out-of-sample residuals ($y - \hat{y}_{\text{MLP}}$, SD units) in EPSG:28992 (15,019 / 25,361 hexagons covered), distinguishing over-prediction (blue), under-prediction (red), and missing test coverage (grey).

### Epistemic Blind Spots Beneath the 35.1% Residual Gap

**Figure 1 (Panel B)** exposes a deeper shared limit: 35.1% of test variance remains unexplained as spatially structured error ($\text{std} = 0.556\text{ SD}$, 2nd–98th percentiles $-1.19$ to $+1.18\text{ SD}$), with mixed red under-prediction ($y - \hat{y} > 0$) and blue over-prediction ($y - \hat{y} < 0$) clusters across central and peripheral corridors alongside 10,342 unmeasured grey hexagons. Three mechanisms drive this gap: *semantic flattening* compresses architectural craft, upkeep, and street vibrancy into 16 2D pixel shares (`building`, `wall`, `person`), erasing lived qualities (Mattern, 2021); *sensor and temporal bias* from car-mounted 2008–2022 snapshots omits car-free courtyards, parks, and cycling waterfronts while conflating outdated and renovated streets (Biljecki & Ito, 2021); and *survey preference bias* encodes non-local rater tastes into ground truth (Salesses et al., 2013), risking systematic underinvestment in vibrant yet poorly photographed compact neighborhoods.

### Institutional Safeguards for Municipal Governance

To prevent these blind spots from skewing urban policy, Rotterdam should enforce three safeguards:

1. **Mandatory spatial residual and coverage audits:** Before funding allocation, analysts must publish hexagon-level error and coverage maps (Figure 1B), routing high-residual or grey data-void areas to manual field inspection.
2. **Metadata filtering and non-visual triangulation:** City pipelines should filter outdated capture years, flag road-centric sampling gaps, and triangulate visual scores with pedestrian/cyclist counts, municipal tree inventories, and maintenance logs (Biljecki & Ito, 2021).
3. **Participatory resident validation:** Consistent with Mattern (2021), planners must treat OLS and MLP outputs strictly as hypotheses, pairing linear diagnostics with neighborhood walk-alongs and resident co-design panels so algorithmic aesthetics inform rather than replace democratic planning.

## Conclusion

Rotterdam policymakers should not trade public accountability for a 0.056 $R^2$ gain (0.593 to 0.649). Combining exploratory MLP screening with OLS budget justification preserves auditable attribution, guards against correlation traps like the `building` suppression flip, and avoids penalizing compact neighborhoods (Rudin, 2019; van Cranenburgh & Garrido-Valenzuela, 2025). Yet transparency alone cannot fix what 16 pixel shares miss. Because 35.1% of variance persists as spatially mixed residuals and uncovered hexagons rooted in semantic flattening, car-mounted 2008–2022 sampling, and rater bias (Biljecki & Ito, 2021; Salesses et al., 2013), trustworthy deployment requires spatial audits, non-visual triangulation, and participatory validation (Mattern, 2021). Methodologically, these cross-sectional regressions remain associational rather than causal, and random train/test splitting across adjacent street points may overstate accuracy; future municipal studies should pair spatially blocked validation with local Rotterdam pedestrian surveys.

## References

Biljecki, F., & Ito, K. (2021). Street view imagery in urban analytics and GIS: A review. *Landscape and Urban Planning*, *215*, Article 104217. https://doi.org/10.1016/j.landurbplan.2021.104217

Mattern, S. (2021). *A city is not a computer: Other urban intelligences*. Princeton University Press.

Rudin, C. (2019). Stop explaining black box machine learning models for high stakes decisions and use interpretable models instead. *Nature Machine Intelligence*, *1*(5), 206–215. https://doi.org/10.1038/s42256-019-0048-x

Salesses, P., Schechtner, K., & Hidalgo, C. A. (2013). The collaborative image of the city: Mapping the inequality of urban perception. *PLOS ONE*, *8*(7), Article e68400. https://doi.org/10.1371/journal.pone.0068400

van Cranenburgh, S., & Garrido-Valenzuela, F. (2025). Computer vision-enriched discrete choice models, with an application to residential location choice. *Transportation Research Part A: Policy and Practice*, *192*, Article 104300. https://doi.org/10.1016/j.tra.2024.104300
