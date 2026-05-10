## Project Overview

The analysis is structured around two key business tasks designed to optimize marketing and operational strategies:

1.  **High Reliability Segments (Task 1):** Identifying groups where the probability of choosing Germany is **≥ 90%**. This helps in stabilizing core revenue streams and tailoring loyalty programs.
2.  **High Affinity Segments (Task 2):** Identifying groups that choose Germany at a rate **30% higher than the average passenger** (Lift > 1.30) with a substantial market presence (Support ≥ 10%).

---

## Technical Workflow

### 1. Data Preprocessing
* **Target Engineering:** A binary `Germany` feature was created from the `Airport` attribute.
* **Feature Binning:** Continuous `Age` values were discretized into 5 categorical bins (e.g., `<30`, `30-40`, `41-50`, `51-60`, `>60`).
* **Encoding:** All categorical variables (`PassengerClass`, `Reason`, `Profession`, etc.) underwent **One-Hot Encoding** to satisfy the requirements of the Apriori algorithm.

### 2. Modeling Parameters
* **Algorithm:** Apriori for frequent itemset generation.
* **Metrics:** * **Support:** Measures the frequency of the pattern in the total dataset.
    * **Confidence:** Measures the reliability of the prediction (e.g., *P(Germany | Segment)*).
    * **Lift:** Measures the strength of the association compared to random chance.

---

## Key Findings

### Task 1: The "Loyalists"
* **Identified Rule:** `Profession(businessman) AND ResidenceCountry(Germany) -> Airport(Germany)`
* **Reliability:** **93% Confidence**.
* **Business Insight:** German businessmen are highly predictable. Marketing should focus on "frictionless travel" and premium lounge access to maintain this high-retention group.

### Task 2: The "Growth Opportunities"
* **Identified Rule:** `Reason(business) AND Age(41-50) -> Airport(Germany)`
* **Affinity:** **1.52 Lift** (52% more likely than average).
* **Business Insight:** This middle-aged business demographic shows a disproportionate interest in German routes. Targeted corporate packages or mid-week flight promotions could capture more of this specific segment.

---

## Visualizations Generated
The script produces the following insights:
* `top_rules_visualization.png`: Comparing Support vs. Confidence.
* `top_lift_rules.png`: Visualizing the distribution of lift across segments.
* `contingency_heatmap_task1.png`: Statistical breakdown of True Positives and False Positives for the best rule.

---

## Requirements
```bash
pip install pandas numpy mlxtend matplotlib seaborn
