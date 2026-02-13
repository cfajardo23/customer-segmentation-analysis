import pandas as pd
import numpy as np

def generate_mall_customers(n_samples=200):
    np.random.seed(42)
    
    customer_ids = np.arange(1, n_samples + 1)
    gender = np.random.choice(['Male', 'Female'], size=n_samples)
    age = np.random.randint(18, 70, size=n_samples)
    
    # Generate Income and Spending Score with some clusters in mind
    # Cluster 1: Low Income, Low Spending
    # Cluster 2: Low Income, High Spending
    # Cluster 3: Medium Income, Medium Spending
    # Cluster 4: High Income, Low Spending
    # Cluster 5: High Income, High Spending
    
    income = []
    score = []
    
    for _ in range(n_samples):
        cluster = np.random.choice([1, 2, 3, 4, 5], p=[0.1, 0.1, 0.6, 0.1, 0.1])
        
        if cluster == 1:
            inc = np.random.randint(15, 40)
            sc = np.random.randint(5, 40)
        elif cluster == 2:
            inc = np.random.randint(15, 40)
            sc = np.random.randint(60, 99)
        elif cluster == 3:
            inc = np.random.randint(40, 80)
            sc = np.random.randint(40, 60)
        elif cluster == 4:
            inc = np.random.randint(80, 137)
            sc = np.random.randint(5, 40)
        elif cluster == 5:
            inc = np.random.randint(80, 137)
            sc = np.random.randint(60, 99)
            
        income.append(inc)
        score.append(sc)
        
    data = pd.DataFrame({
        'CustomerID': customer_ids,
        'Gender': gender,
        'Age': age,
        'Annual Income (k$)': income,
        'Spending Score (1-100)': score
    })
    
    return data

if __name__ == "__main__":
    df = generate_mall_customers()
    df.to_csv('Mall_Customers.csv', index=False)
    print("Dataset 'Mall_Customers.csv' generated successfully.")
