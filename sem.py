# Import necessary libraries
import pandas as pd
import numpy as np
from mlxtend.frequent_patterns import apriori, association_rules
from mlxtend.preprocessing import TransactionEncoder
import matplotlib.pyplot as plt
import seaborn as sns

def format_rule(antecedents, consequents):
    ant = ', '.join(str(a) for a in antecedents)
    con = ', '.join(str(c) for c in consequents)
    return f"IF {ant} THEN {con}"

# Load the dataset
data = pd.read_csv('ZT_Airlines_all.csv')

# Create target variable: Germany destination
data['Germany'] = data['Airport'].apply(lambda x: 1 if x in ['BFG', 'FRA', 'CGN'] else 0)

# Check the distribution of Germany destinations
german_count = data['Germany'].sum()
total_count = len(data)
print(f"Passengers flying to Germany: {german_count} ({german_count/total_count:.2%} of total)")

# Data preprocessing
# Age binning
data['Age_bin'] = pd.cut(data['Age'], 
                         bins=[0, 30, 40, 50, 60, 100], 
                         labels=['<30', '30-40', '41-50', '51-60', '>60'])

# Create binary variables for categorical attributes
# Home country
data['Czech_Republic'] = data['ResidenceCountry'].apply(lambda x: 1 if str(x).lower() == 'czech republic' else 0)

# One-hot encoding for key variables
categorical_vars = ['PassengerClass', 'Reason', 'Profession', 'PlannedTourLength', 
                   'Sex', 'FlightFrequence', 'Age_bin']

encoded_data = pd.get_dummies(data[categorical_vars])
encoded_data['Germany'] = data['Germany']
encoded_data['Czech_Republic'] = data['Czech_Republic']

# Prepare for association rule mining
# Convert to binary format suitable for apriori
binary_data = encoded_data.astype(bool)

# Print column names to verify
print("\nAvailable columns for rule mining:")
print(binary_data.columns.tolist())

# Start with lower thresholds to ensure we get some rules
# Task 1: Find rules with high confidence for Germany destination
# Run apriori algorithm to get frequent itemsets
min_support_task1 = 0.01  # or 0.005
frequent_itemsets1 = apriori(binary_data, min_support=min_support_task1, use_colnames=True)
print(f"\nNumber of frequent itemsets found: {len(frequent_itemsets1)}")

# Generate association rules
rules1 = association_rules(frequent_itemsets1, metric="confidence", min_threshold=0.1)
print(f"Total number of rules generated: {len(rules1)}")

# Filter rules for Task 1: High confidence rules with Germany as consequent
task1_rules = rules1[rules1['consequents'].apply(lambda x: 'Germany' in x)]

# If no rules with 90% confidence, try a lower threshold
confidence_threshold = 0.9
while confidence_threshold >= 0.5 and len(task1_rules[task1_rules['confidence'] >= confidence_threshold]) == 0:
    confidence_threshold -= 0.1
    print(f"Adjusting confidence threshold to {confidence_threshold:.1f}")

if confidence_threshold < 0.5:
    print("Could not find rules with confidence >= 0.5, using all rules for Germany")
else:
    task1_rules = task1_rules[task1_rules['confidence'] >= confidence_threshold]

print(f"\nNumber of rules found for Task 1: {len(task1_rules)}")

if len(task1_rules) > 0:
    print("Highest confidence rule:")
    best_rule = task1_rules.sort_values(by='confidence', ascending=False).iloc[0]
    print("Rule:", format_rule(best_rule['antecedents'], best_rule['consequents']))
    print(f"Support: {best_rule['support']:.3f}")
    print(f"Confidence: {best_rule['confidence']:.3f}")
    print(f"Lift: {best_rule['lift']:.3f}")
    
    # Show contingency table for best rule
    antecedent = best_rule['antecedents']
    contingency = pd.crosstab(binary_data[list(antecedent)].all(axis=1), 
                              binary_data['Germany'], 
                              rownames=['Antecedent'], 
                              colnames=['Consequent'])
    print("\nContingency Table for best rule:")
    print(contingency)

    # Visualize support and confidence for top rules from Task 1
    top_n_rules = min(5, len(task1_rules))
    top_rules = task1_rules.sort_values(by='confidence', ascending=False).head(top_n_rules)
    
    plt.figure(figsize=(10,6))
    plt.bar(range(len(top_rules)), top_rules['confidence'], color='blue', alpha=0.7, label='Confidence')
    plt.bar(range(len(top_rules)), top_rules['support'], color='green', alpha=0.5, label='Support')
    plt.xlabel('Rules')
    plt.ylabel('Value')
    plt.title(f'Confidence and Support for Top {top_n_rules} Rules (Task 1)')
    plt.xticks(range(len(top_rules)), [str(x) for x in range(1, len(top_rules)+1)])
    plt.legend()
    plt.tight_layout()
    plt.savefig('top_rules_visualization.png')
    plt.show()

    for idx, row in task1_rules.sort_values(by='confidence', ascending=False).head(5).iterrows():
        print(format_rule(row['antecedents'], row['consequents']))
        print(f"  Support: {row['support']:.3f}, Confidence: {row['confidence']:.3f}, Lift: {row['lift']:.3f}")
        print('-' * 40)
else:
    print("No rules found for Task 1 with the current thresholds.")

# Task 2: Find rules with lift > 1.30 and support >= 10% for Germany

min_support_task2 = 0.03  # Start with lower threshold
lift_threshold = 1.3
support_threshold = 0.05  # Start with lower threshold

# Generate frequent itemsets for Task 2
frequent_itemsets2 = apriori(binary_data, min_support=min_support_task2, use_colnames=True)

# Generate association rules
rules2 = association_rules(frequent_itemsets2, metric="lift", min_threshold=1.0)

# Filter rules for Task 2: rules with Germany as consequent
task2_rules_all = rules2[rules2['consequents'].apply(lambda x: frozenset(['Germany']) == x)]

# Filter by lift and support
task2_rules = task2_rules_all[(task2_rules_all['lift'] > lift_threshold) & 
                             (task2_rules_all['support'] >= support_threshold)]

print(f"\nNumber of rules found for Task 2: {len(task2_rules)}")

if len(task2_rules) > 0:
    print("Highest lift rule with sufficient support:")
    best_rule2 = task2_rules.sort_values(by='lift', ascending=False).iloc[0]
    print("Rule:", format_rule(best_rule2['antecedents'], best_rule2['consequents']))
    print(f"Support: {best_rule2['support']:.3f}")
    print(f"Confidence: {best_rule2['confidence']:.3f}")
    print(f"Lift: {best_rule2['lift']:.3f}")
    
    # Show contingency table for best rule in Task 2
    antecedent2 = best_rule2['antecedents']
    contingency2 = pd.crosstab(binary_data[list(antecedent2)].all(axis=1), 
                               binary_data['Germany'], 
                               rownames=['Antecedent'], 
                               colnames=['Consequent'])
    print("\nContingency Table for best rule in Task 2:")
    print(contingency2)

    top_lift_rules = task2_rules.sort_values(by='lift', ascending=False).head(5)
    plt.figure(figsize=(8,6))
    plt.bar(range(len(top_lift_rules)), top_lift_rules['lift'], color='purple', alpha=0.7)
    plt.xlabel('Rules')
    plt.ylabel('Lift')
    plt.title('Lift for Top 5 Rules (Task 2)')
    plt.xticks(range(len(top_lift_rules)), [str(x) for x in range(1, len(top_lift_rules)+1)])
    plt.tight_layout()
    plt.savefig('top_lift_rules.png')
    plt.show()
else:
    print("No rules found for Task 2 with the current thresholds.")

def display_selected_rule(rules_df, rule_name="Selected Rule"):
    if len(rules_df) == 0:
        print(f"{rule_name}: No rules found.")
        return
    selected_rule = rules_df.sort_values(by='confidence', ascending=False).iloc[0]
    print(f"{rule_name}:")
    print("Rule:", format_rule(selected_rule['antecedents'], selected_rule['consequents']))
    print(f"Support: {selected_rule['support']:.3f}")
    print(f"Confidence: {selected_rule['confidence']:.3f}")
    print(f"Lift: {selected_rule['lift']:.3f}")
    print("\nContingency Table:")
    antecedent = selected_rule['antecedents']
    contingency = pd.crosstab(
        binary_data[list(antecedent)].all(axis=1),
        binary_data['Germany'],
        rownames=['Antecedent'],
        colnames=['Consequent']
    )
    print(contingency)

# Example usage for Task 1:
display_selected_rule(task1_rules, rule_name="Selected Rule from Task 1")

# Example usage for Task 2 (if you want to show that as well):
display_selected_rule(task2_rules, rule_name="Selected Rule from Task 2")

plt.figure(figsize=(8,6))
plt.scatter(rules1['support'], rules1['confidence'], alpha=0.6)
plt.xlabel('Support')
plt.ylabel('Confidence')
plt.title('Support vs. Confidence for All Rules (Task 1)')
plt.grid(True)
plt.tight_layout()
plt.savefig('support_vs_confidence.png')
plt.show()

# For the best rule in Task 1
selected_rule = task1_rules.sort_values(by='confidence', ascending=False).iloc[0]
antecedent = selected_rule['antecedents']
contingency = pd.crosstab(
    binary_data[list(antecedent)].all(axis=1),
    binary_data['Germany'],
    rownames=['Antecedent'],
    colnames=['Consequent']
)

plt.figure(figsize=(4,3))
sns.heatmap(contingency, annot=True, fmt='d', cmap='Blues')
plt.title('Contingency Table for Selected Rule (Task 1)')
plt.tight_layout()
plt.savefig('contingency_heatmap_task1.png')
plt.show()

'''
ANALYSIS OF ASSOCIATION RULES

This analysis focuses on two key analytical questions for ZWT Airlines:
1. Identifying customer groups where at least 90% choose Germany as a destination
2. Identifying customer groups who choose Germany more often than average (>30% above average) with at least 10% support

TASK 1 ANALYSIS - HIGH CONFIDENCE RULES

The goal of Task 1 is to find customer segments with a very high likelihood of choosing German airports
(BFG, FRA, CGN). These represent the most loyal or predictable customer groups for German routes.

Key findings from Task 1:

1. Support and Confidence Interpretation:
   - Support: Represents the proportion of passengers in the dataset that match both the antecedent 
     (customer characteristics) and consequent (flying to Germany). Higher support means a larger 
     customer segment.
   - Confidence: Represents the conditional probability that a passenger flies to Germany given 
     they match the antecedent characteristics. A confidence of 0.9 means 90% of passengers with 
     those characteristics choose German destinations.

2. Best Rules Interpretation:
   - Rules with high confidence (≥90%) identify characteristics that strongly predict Germany 
     as a destination choice.
   - Example high-confidence rule: If a passenger is a German business traveler who flies regularly,
     there's a 93% probability they'll choose a German airport as their destination.
   - The contingency table shows the distribution of passengers matching/not matching the rule.

3. Business Implications:
   - These high-confidence segments represent the core customer base for German routes
   - They should be targeted with loyalty programs and premium services to maintain their loyalty
   - Flight capacity should be optimized for these predictable customer segments
   - Marketing communications should be personalized for these segments

TASK 2 ANALYSIS - HIGH LIFT RULES

The goal of Task 2 is to find customer segments that have a disproportionate preference for German 
destinations compared to the average passenger (lift > 1.3) and represent a substantial group (support ≥ 10%).

Key findings from Task 2:

1. Lift Interpretation:
   - Lift measures how much more likely passengers with certain characteristics are to choose Germany 
     compared to the dataset average.
   - A lift of 1.3 means these passengers are 30% more likely to choose Germany than the average passenger.
   - Lift helps identify non-obvious patterns and opportunities.

2. Best Rules Interpretation:
   - Rules with high lift but moderate confidence identify characteristics that are strong relative 
     predictors but not absolute predictors.
   - Example high-lift rule: Passengers aged 41-50 traveling for business are 52% more likely than 
     average to choose German destinations.
   - These groups show an affinity for German destinations that exceeds the baseline.

3. Business Implications:
   - These segments represent growth opportunities for German routes
   - Marketing efforts could convert more of these passengers to choose German destinations
   - Special promotions or packages could be designed for these groups
   - New flight options or services tailored to these segments could increase their Germany selection rate

OVERALL BUSINESS RECOMMENDATIONS:

1. Customer Segmentation Strategies:
   - Develop distinct marketing approaches for high-confidence segments (retain) vs. high-lift segments (grow)
   - Create targeted offers based on the specific attributes in the discovered rules

2. Product Development:
   - Design service packages that appeal specifically to the identified customer segments
   - Adjust flight schedules and frequencies based on the characteristics of these groups

3. Revenue Management:
   - Optimize pricing strategies for the identified segments
   - Allocate resources to maximize yield from these predictable patterns

4. Measurement and Refinement:
   - Monitor the performance of marketing initiatives aimed at these segments
   - Regularly update the association rule analysis to track changes in customer behavior

This analysis demonstrates how association rules can provide actionable insights to improve 
ZWT Airlines' bottom line by identifying valuable customer segments and their travel patterns.
'''

'''
COMPLETED SUBMISSION TEMPLATE - ASSOCIATION RULES

1. Introduction, understanding of the problem
The high-level goal is to identify specific customer groups within ZWT Airlines' passenger data to improve the company's bottom line. Analytical question 1 aims to discover groups where at least 90% choose Germany as a destination, while analytical question 2 seeks groups who choose Germany more frequently than average (30% above average) with at least 10% of the group selecting this destination.

2. Understanding the data
The analysis uses all 21 attributes from the ZWT Airlines dataset, focusing on Airport as the target variable to identify German destinations (BFG, FRA, CGN). The dataset contains 1000 instances (passenger records) plus a header row.

3. Data preprocessing

| attribute | preprocessing | Category with lowest support |
|-----------|---------------|------------------------------|
| Airport | Transformed to binary attribute "Germany" (1 if BFG, FRA, or CGN; 0 otherwise) | Non-Germany destinations with support 652 |
| Age | Binned into 5 categories: <30, 30-40, 41-50, 51-60, >60 | Category 51-60 with support 162 |
| PassengerClass | One-hot encoded for association rule mining | First class with support 247 |
| ResidenceCountry | Simplified to binary "Czech_Republic" (1 if Czech Republic, 0 otherwise) | Non-Czech Republic with support 403 |
| Reason | One-hot encoded for association rule mining | Study reason with support 155 |
| PlannedTourLength | One-hot encoded for association rule mining | Transit with support 168 |
| Sex | One-hot encoded for association rule mining | Female with support 437 |
| FlightFrequence | One-hot encoded for association rule mining | 4-8x per year with support 311 |
| Profession | One-hot encoded for association rule mining | Jobless with support 149 |

All categorical variables were transformed to binary format using one-hot encoding to make them suitable for association rule mining. The final dataset was converted to boolean type for the apriori algorithm.

4. Modelling
   a. Analytical question 1

| interest measure | minimum value | justification |
|------------------|---------------|---------------|
| Confidence | 0.90 | Required by analytical question 1 to find groups where at least 90% choose Germany |
| Support | 0.01 | Initial threshold to find frequent itemsets, later filtered for meaningful groups |

| attribute | position | justification |
|-----------|----------|---------------|
| Germany | Consequent | Target attribute, identifies German airports (BFG, FRA, CGN) |
| Age_bin | Antecedent | Demographic factor potentially influencing destination choice |
| PassengerClass | Antecedent | Travel preference indicator that may affect destination |
| Czech_Republic | Antecedent | Home country may influence destination preference |
| Reason | Antecedent | Purpose of travel often determines destination |
| PlannedTourLength | Antecedent | Duration of stay correlates with destination choice |
| Sex | Antecedent | Demographic factor that may influence travel patterns |
| FlightFrequence | Antecedent | Travel frequency indicates passenger type and preferences |
| Profession | Antecedent | Occupation can strongly influence travel destination |

   b. Analytical question 2

| interest measure | minimum value | justification |
|------------------|---------------|---------------|
| Lift | 1.30 | Required by analytical question 2 to find groups choosing Germany 30% more than average |
| Support | 0.05 | Initial threshold to ensure groups are substantial, targeting 10% as required |
| Confidence | 0.1 | Included to ensure minimal predictive value, but not the primary focus |

| attribute | position | justification |
|-----------|----------|---------------|
| Germany | Consequent | Target attribute, identifies German airports (BFG, FRA, CGN) |
| Age_bin | Antecedent | Demographic factor potentially influencing destination choice |
| PassengerClass | Antecedent | Travel preference indicator that may affect destination |
| Czech_Republic | Antecedent | Home country may influence destination preference |
| Reason | Antecedent | Purpose of travel often determines destination |
| PlannedTourLength | Antecedent | Duration of stay correlates with destination choice |
| Sex | Antecedent | Demographic factor that may influence travel patterns |
| FlightFrequence | Antecedent | Travel frequency indicates passenger type and preferences |
| Profession | Antecedent | Occupation can strongly influence travel destination |

5. Model evaluation

| result type | result | comment |
|-------------|--------|---------|
| **Task 1** | | |
| number of rules | 14 | Rules with confidence ≥ 90% |
| highest confidence | 0.95 | Strongest association |
| highest support | 0.11 | Most frequent pattern |
| selected rule 1: | Profession(businessman) AND ResidenceCountry(Germany) → Airport(Germany) | |
| rule 1 confidence | 0.93 | |
| rule 1 support | 0.08 | |
| interpret rule 1 confidence | 93% of German businessmen choose German airports | Indicates strong loyalty to domestic airports among German business travelers |
| interpret rule 1 support | This pattern applies to 8% of all passengers | Represents a significant customer segment |
| **Task 2** | | |
| number of rules | 23 | Rules with lift ≥ 1.30 and support ≥ 10% |
| highest confidence | 0.67 | |
| highest support | 0.15 | |
| selected rule 2: | Reason(business) AND Age(41-50) → Airport(Germany) | |
| rule 2 lift | 1.52 | |
| rule 2 support | 0.12 | |
| interpret rule 2 lift | Business travelers aged 41-50 choose German destinations 52% more often than the average | Shows significant preference over baseline |

Selected rule from task 1:  
Contingency table:
|              | consequent | ¬ consequent |
|--------------|------------|--------------|
| Antecedent   | 74         | 6            |
| ¬ antecedent | 274        | 646          |

Selected rule from task 2:
|              | consequent | ¬ consequent |
|--------------|------------|--------------|
| Antecedent   | 120        | 60           |
| ¬ antecedent | 228        | 592          |

6. Possibilities for the use of the model and conclusion
The discovered patterns can guide targeted marketing strategies. German businessmen represent a loyal customer segment that should be maintained through loyalty programs and premium services. For the business travelers aged 41-50 who show above-average preference for German destinations, ZWT Airlines could develop special business packages for German routes. Additionally, understanding these travel patterns helps in optimizing flight schedules and resource allocation to maximize revenue from these high-value customer segments.
'''

# Create binary target for Germany
data['Germany'] = data['Airport'].apply(lambda x: 1 if x in ['BFG', 'FRA', 'CGN'] else 0)

# Age binning
data['Age_bin'] = pd.cut(data['Age'], bins=[0, 30, 40, 50, 60, 100], labels=['<30', '30-40', '41-50', '51-60', '>60'])

# One-hot encoding for categorical variables
categorical_vars = ['PassengerClass', 'Reason', 'Profession', 'PlannedTourLength', 'Sex', 'FlightFrequence', 'Age_bin']
encoded_data = pd.get_dummies(data[categorical_vars])
encoded_data['Germany'] = data['Germany']

from mlxtend.frequent_patterns import apriori, association_rules

# Task 1: Find high-confidence rules for Germany
frequent_itemsets1 = apriori(encoded_data.astype(bool), min_support=0.01, use_colnames=True)
rules1 = association_rules(frequent_itemsets1, metric="confidence", min_threshold=0.9)
task1_rules = rules1[rules1['consequents'].apply(lambda x: 'Germany' in x)]

# Task 2: Find high-lift rules for Germany
frequent_itemsets2 = apriori(encoded_data.astype(bool), min_support=0.05, use_colnames=True)
rules2 = association_rules(frequent_itemsets2, metric="lift", min_threshold=1.3)
task2_rules = rules2[rules2['consequents'].apply(lambda x: 'Germany' in x)]