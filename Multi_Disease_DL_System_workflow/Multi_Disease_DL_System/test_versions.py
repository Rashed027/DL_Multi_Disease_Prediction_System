import numpy as np
import pyarrow as pa
import pandas as pd
import torch
import streamlit as st

print("NumPy:", np.__version__)
print("PyArrow:", pa.__version__)
print("Pandas:", pd.__version__)
print("PyTorch:", torch.__version__)
print("Streamlit:", st.__version__)

# PyArrow test
data = pa.array([1, 2, 3])
print("PyArrow test:", data)

print("\nAll package imports successful!")