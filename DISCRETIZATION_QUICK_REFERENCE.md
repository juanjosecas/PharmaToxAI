# 🎯 DISCRETIZATION QUICK REFERENCE GUIDE

## Problem: "Necesito saber realmente que estoy cayendo con los labels"

**Solution**: Use `explain_discretization()` to see EXACTLY how values map to labels!

---

## ⚡ Quick Checks (Copy & Paste)

### Binary Classification (threshold = 100)

```python
from pharmatoxai.discretization import explain_discretization

# See the EXACT mapping:
explain_discretization(
    strategy='binary',
    thresholds=[100],
    labels=['Low', 'High']
)
```

**Output will show:**

```
  Class_Label Condition           Example_Values
0        Low   value < 100    [0, 25, 50, 99]
1       High   value >= 100   [100, 150, 200, ...]
```

**Interpretation**:

- `< 100` → `Low` (Class 0)
- `>= 100` → `High` (Class 1)

---

### Multiclass Classification (thresholds = [50, 100])

```python
explain_discretization(
    strategy='multiclass',
    thresholds=[50, 100],
    labels=['Low', 'Medium', 'High']
)
```

**Output:**

```
  Class_Label              Condition            Example_Values
0        Low           value <= 50          [0, 25, 40, 50]
1     Medium     50 < value <= 100          [75, 80, 100]
2       High            value > 100         [150, 200, ...]
```

**Interpretation**:

- `<= 50` → `Low` (Class 0)
- `50 < value <= 100` → `Medium` (Class 1)
- `> 100` → `High` (Class 2)

---

## 📊 Apply Discretization to Your Data

```python
from pharmatoxai.discretization import discretize_endpoint

# Your data
values = [50, 75, 99, 100, 125, 150]

# Discretize
result = discretize_endpoint(
    values,
    strategy='binary',
    thresholds=[100],
    labels=['Low', 'High']
)

print(result)
# Output: ['Low', 'Low', 'Low', 'High', 'High', 'High']
```

---

## 🔍 Full Value → Label Mapping

```python
import pandas as pd
from pharmatoxai.discretization import discretize_endpoint

values = pd.Series([50, 75, 99, 100, 125, 150, np.nan])

result = discretize_endpoint(
    values,
    strategy='binary',
    thresholds=[100],
    labels=['Low', 'High']
)

# See the mapping
for val, label in zip(values, result):
    print(f"{val:8.0f} → {label}")

# Output:
#   50.0 → Low
#   75.0 → Low
#   99.0 → Low
#  100.0 → High
#  125.0 → High
#  150.0 → High
#    NaN → NaN
```

---

## 🎓 Understanding the Rules

### Binary (Single Threshold)

```
Threshold = 100

value < 100   →  Class 0 (Low)
value >= 100  →  Class 1 (High)
```

### Multiclass (Multiple Thresholds)

```
Thresholds = [50, 100]

value <= 50        →  Class 0 (Low)
50 < value <= 100  →  Class 1 (Medium)
value > 100        →  Class 2 (High)
```

### Key Point

- Lower threshold values get lower class indices
- NaN values are always preserved (not converted)
- Labels appear in the order you provide them

---

## 🛠️ In Your PAMPA Notebook

### Check before discretizing:

```python
# First, see the exact mapping
explain_discretization(
    strategy='binary',
    thresholds=[YOUR_THRESHOLD],
    labels=['Low', 'High']
)

# Then apply it
discretized = discretize_endpoint(
    your_data,
    strategy='binary',
    thresholds=[YOUR_THRESHOLD],
    labels=['Low', 'High']
)
```

### Example with PAMPA permeability

```python
# Threshold at 1e-6 cm/sec
explain_discretization(
    strategy='binary',
    thresholds=[1e-6],
    labels=['Low_Permeability', 'High_Permeability']
)

# Apply it
pampa_classes = discretize_endpoint(
    df['logPAMPA'],
    strategy='binary',
    thresholds=[1e-6],
    labels=['Low_Permeability', 'High_Permeability']
)
```

---

## ✅ Verification Checklist

Before using discretized data:

- [ ] Run `explain_discretization()` to see the mapping
- [ ] Verify the condition makes sense for your data
- [ ] Check example values are in the right ranges
- [ ] Confirm labels are in the order you want
- [ ] Check that NaN values are preserved

---

## 📚 Full Examples

See `/home/juan/Documents/PharmaToxAI/examples/discretization_examples.py` for:

- Binary classification examples
- Multiclass classification examples
- PAMPA permeability real-world example
- Quantile-based discretization with actual data

Run it:

```bash
python discretization_examples.py
```

---

**Now you know EXACTLY what's happening with your labels!** 🎯
