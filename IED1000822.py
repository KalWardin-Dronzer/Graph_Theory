# -*- coding: utf-8 -*-
"""
Created on Thu Apr  2 08:06:03 2026

@author: Vivek Kumar IED/10008/22
ED 418 Big Data Lab 
Lab Quiz 
"""

# STREAMING DATA ANALYSIS ON RETAIL TRANSACTION LOGS

# libs
import pandas as pd
import numpy as np
import hashlib
import matplotlib.pyplot as plt

# Dataset
data = pd.read_csv(r"C:\Users\cqds\Desktop\Vivek\Big Data Quiz\Online Retail.csv",
                   encoding="latin1")

# Streams
customer_stream = data["CustomerID"].dropna().astype(int).tolist()
stock_stream = data["StockCode"].astype(str).tolist()


# A) Flajolet-Martin Algorithm

# Count trailing zeros in binary
def trailing_zeros(x):
    if x == 0:
        return 32
    count = 0
    while (x & 1) == 0:
        count += 1
        x >>= 1
    return count


# Hash function generator
def hash_function(value, seed):
    s = str(value) + str(seed)
    h = hashlib.md5(s.encode()).hexdigest()
    return int(h, 16)


# Flajolet-Martin Algorithm
def flajolet_martin(stream, num_hash=5):

    max_zeros = [0] * num_hash

    for item in stream:
        for i in range(num_hash):

            hash_value = hash_function(item, i)
            zeros = trailing_zeros(hash_value)

            max_zeros[i] = max(max_zeros[i], zeros)

    estimates = [2 ** r for r in max_zeros]

    return int(np.mean(estimates))


# B) Misra-Gries Algorithm

def misra_gries(stream, k=10):

    counters = {}

    for item in stream:

        if item in counters:
            counters[item] += 1

        elif len(counters) < k - 1:
            counters[item] = 1

        else:
            keys_to_delete = []

            for key in counters:
                counters[key] -= 1

                if counters[key] == 0:
                    keys_to_delete.append(key)

            for key in keys_to_delete:
                del counters[key]

    return counters



# STREAM SIZE COMPARISON
stream_sizes = [9000, 45000, 80000, 150000, 300000]

fm_results = []
mg_results = {}

for size in stream_sizes:

    # Flajolet-Martin
    stream = customer_stream[:size]

    estimate = flajolet_martin(stream, num_hash=5)
    actual = len(set(stream))

    fm_results.append({
        "Stream Size": size,
        "Actual Distinct": actual,
        "FM Estimate": estimate,
        "Absolute Error": abs(estimate - actual)
    })


    
    # Misra-Gries
    stock_substream = stock_stream[:size]

    candidates = misra_gries(stock_substream, k=10)

    # Validate using actual counts
    actual_counts = pd.Series(stock_substream).value_counts()

    validated = {}

    for item in candidates:
        validated[item] = actual_counts.get(item, 0)

    # Top heavy hitters
    mg_results[size] = dict(
        sorted(validated.items(),
        key=lambda x: x[1],
        reverse=True)[:10]
    )


# Convert FM results to dataframe
fm_df = pd.DataFrame(fm_results)

print("\nFlajolet-Martin Results\n")
print(fm_df)


print("\nMisra-Gries Heavy Hitters\n")
for size, items in mg_results.items():

    print("\nStream Size:", size)

    for product, freq in items.items():
        print(product, ":", freq)
        
        
# Visualization

# Actual vs Estimated Distinct Customers
plt.figure(figsize=(8,5))

plt.plot(fm_df["Stream Size"], fm_df["Actual Distinct"],
         marker='o', label="Actual Distinct Customers")

plt.plot(fm_df["Stream Size"], fm_df["FM Estimate"],
         marker='s', label="FM Estimated Customers")

plt.xlabel("Stream Size")
plt.ylabel("Number of Customers")
plt.title("Actual vs Flajolet-Martin Estimated Distinct Customers")
plt.legend()
plt.grid(True)

plt.show()


# Estimation Error
plt.figure(figsize=(8,5))

plt.plot(fm_df["Stream Size"], fm_df["Absolute Error"],
         marker='o')

plt.xlabel("Stream Size")
plt.ylabel("Absolute Error")
plt.title("Flajolet-Martin Estimation Error vs Stream Size")

plt.grid(True)

plt.show()


# Heavy Hitters Frequency (Largest Stream)

largest_stream = max(mg_results.keys())

products = list(mg_results[largest_stream].keys())
frequencies = list(mg_results[largest_stream].values())

plt.figure(figsize=(10,6))

plt.bar(products, frequencies)

plt.xlabel("Product (StockCode)")
plt.ylabel("Frequency")
plt.title("Heavy Hitters Products (Misra-Gries)")

plt.xticks(rotation=45)

plt.show()

        
    
