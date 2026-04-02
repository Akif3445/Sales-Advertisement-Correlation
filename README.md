# Sales & Advertisement Correlation Analysis 

## Overview
This project presents an end-to-end exploratory data analysis utilizing the **K-Means clustering algorithm** to uncover the hidden relationships between product sales volumes and advertisement budgets distributed across TV, Radio, and Newspapers.

## Dataset
The provided dataset (`advertising_sales.csv`) contains metrics on marketing budgets and the resulting sales conversions for 200 different markets.
* **TV**: Advertisement budget spent on TV broadcasts.
* **Radio**: Advertisement budget spent on Radio broadcasts.
* **Newspaper**: Advertisement budget spent on Newspaper prints.
* **Sales**: The targeted resulting sales metric.

## Workflow
1. **Data Exploration & Visualization**: Conducting pair-wise correlation distributions and visual statistical tests.
2. **Standardization**: Scaling data points via Scikit-Learn's `StandardScaler` to prepare for distance-based clustering.
3. **K-Means Clustering**: 
   * Tuning the optimal number of 'k' clusters dynamically using the **Elbow Method**.
   * Grouping different ad-spending behaviors.
4. **Hypothesis validation**: Visualizing how clustered ad-spending groups effectively translate to higher or lower sales performance segments.

## Requirements
* Python 3.x
* Pandas, NumPy
* Scikit-Learn
* Matplotlib, Seaborn
