# Customer Segmentation Analysis using K-Means

## Overview
This project applies K-Means clustering to segment customers based on their income and spending behavior.

The goal is to identify distinct customer groups that can be targeted for marketing strategies.

## Dataset
Mall Customers dataset containing:
- Age
- Annual Income (k$)
- Spending Score (1-100)

## Methodology
Data exploration (EDA)
Feature selection (Income & Spending Score)
Elbow Method to determine optimal clusters
K-Means clustering
Visualization of customer segments
Cluster analysis (average values per segment)

## Results
- Identified 5 distinct customer segments
- Each cluster represents a different type of customer behavior:
  - High income / high spending
  - High income / low spending
  - Low income / high spending
  - Low income / low spending
  - Average customers

## Key Insights
- Some customers have high income but low spending → potential marketing opportunity
- High spending clusters represent valuable customers
- Low spending clusters may require engagement strategies

## Business Value
This segmentation can help businesses:
- Identify high-value customers
- Target marketing campaigns more effectively
- Improve customer retention strategies
- Optimize resource allocation

## Project Structure

- segmentation.py → main script
- data/ → dataset
- README.md → project description

## Technologies Used
- Python
- Pandas
- Matplotlib
- Scikit-learn

## How to Run
Install dependencies:
   pip install pandas matplotlib scikit-learn
2. Run the script:
   python segmentation.py