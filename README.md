# Customer Segmentation Analysis Using Python

This project performs customer segmentation using the K-Means clustering algorithm.

## Files
- `generate_data.py`: Generates a synthetic "Mall Customers" dataset.
- `customer_segmentation.py`: Performs EDA and K-Means clustering.
- `requirements.txt`: List of dependencies.
- `Mall_Customers.csv`: The dataset (generated).
- `*.png`: Visualization plots.
- `cluster_summary.csv`: Summary statistics of the clusters.

## How to Run

1. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

2. Generate data (optional, included):
   ```bash
   python generate_data.py
   ```

3. Run analysis:
   ```bash
   python customer_segmentation.py
   ```

## Results
The analysis identifies 5 distinct customer segments based on their Annual Income and Spending Score. Check `clusters.png` for a visualization.
