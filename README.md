# Apriori Algorithm

This repository contains an implementation of the **Apriori algorithm**, a classic machine learning approach used for **association rule learning** and frequent itemset mining.

## Overview
The Apriori algorithm is designed to operate on transactional databases (e.g., collections of items bought by customers in a supermarket). Its goal is to identify patterns, associations, and dependencies—frequently occurring groups of items (itemsets)—within large datasets.

## How It Works
The algorithm uses a "bottom-up" iterative approach:
1.  **Candidate Generation:** It identifies individual items (1-itemsets) that appear frequently based on a user-defined minimum support threshold.
2.  **Joining:** It uses these frequent items to generate larger candidate itemsets (e.g., 2-itemsets, 3-itemsets).
3.  **Pruning:** It removes candidate itemsets that do not meet the minimum support criteria.

The algorithm relies on the **Apriori Property**: If an itemset is frequent, all of its subsets must also be frequent. Conversely, if an itemset is infrequent, all of its supersets are considered infrequent, allowing the algorithm to "prune" the search space significantly and improve efficiency.



## Key Metrics
The algorithm evaluates the strength of associations using three primary metrics:

*   **Support:** The frequency with which an itemset appears in the total dataset. It measures the popularity of an itemset.
*   **Confidence:** The likelihood that item B is purchased when item A is purchased. It measures the reliability of the inference.
*   **Lift:** The ratio of the observed support to the expected support if A and B were independent. A lift greater than 1 suggests a strong positive association.

## Use Cases
*   **Market Basket Analysis:** Identifying products that customers frequently buy together to optimize store layouts and product recommendations.
*   **Recommendation Systems:** Suggesting items to users based on their historical purchase patterns.
*   **Fraud Detection:** Identifying unusual patterns or combinations of activities in transactional data.

## License
This project is open-source and available for use and modification.
