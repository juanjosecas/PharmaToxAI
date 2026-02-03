# Alerts Module

## Overview

The `alerts` module provides rule-based chemical alerts for evaluating drug-likeness, reactivity, and structural patterns. It includes Lipinski Rule of Five violations, Veber rules, SMARTS-based toxicophore detection, covalent warhead identification, and structural core recognition.

## Theory

**What are Chemical Alerts?**

Chemical alerts are predefined structural patterns or property rules that flag molecules with potential liabilities:
- **Drug-likeness**: Lipinski and Veber rules predict oral bioavailability
- **Toxicophores**: Substructures associated with toxicity or adverse effects
- **Reactive groups**: Covalent warheads and chemically unstable moieties
- **Structural cores**: Common scaffolds in medicinal chemistry

**Why Use Alerts?**

1. **Early filtering**: Remove problematic molecules before expensive experiments
2. **Risk assessment**: Flag molecules requiring special attention
3. **Prioritization**: Rank compounds by predicted ADMET properties
4. **Interpretability**: Understand why a molecule might fail

**Important Caveats:**

- Alerts are guidelines, not absolute rules
- Many successful drugs violate Lipinski's rules
- Context matters: covalent warheads are intentional in some drugs
- PAINS alerts can be controversial and may over-filter

## Main Functions

### `calculate_alerts()`

Calculate all chemical alerts for a single SMILES string.

**Parameters:**
- `smiles` (str): SMILES string

**Returns:**
- `dict`: Dictionary of alert names and values (0 or 1), or `None` if SMILES is invalid

**Alerts Included:**
- Lipinski violations
- Veber violation
- Charge-related alerts
- Size alerts
- SMARTS-based structural alerts (toxicophores, PAINS)
- Covalent warhead alerts
- Structural core alerts

**Example:**
```python
from pharmatoxai.alerts import calculate_alerts

# Drug-like molecule
alerts = calculate_alerts('CCO')
print(alerts)
# {'LipinskiViolations': 0, 'VeberViolation': 0, ...}

# Problematic molecule
alerts = calculate_alerts('c1ccc(O)c(O)c1O')  # Catechol
print(alerts.get('Catechol', 0))  # 1 (triggered)

# Check specific alerts
if alerts['LipinskiViolations'] > 1:
    print("Poor drug-likeness")
```

### `lipinski_violations()`

Count Lipinski Rule of Five violations.

**Lipinski's Rule of Five:**
- Molecular weight ≤ 500 Da
- LogP ≤ 5
- H-bond donors ≤ 5
- H-bond acceptors ≤ 10

**Theory:**
Lipinski's rules are empirical guidelines suggesting that orally active drugs typically satisfy most of these criteria. Violations >1 indicate potential problems with oral bioavailability.

**Parameters:**
- `mol` (rdkit.Chem.Mol): RDKit molecule object

**Returns:**
- `int`: Number of violations (0-4), or `np.nan` if no heavy atoms

**Example:**
```python
from rdkit import Chem
from pharmatoxai.alerts import lipinski_violations

mol = Chem.MolFromSmiles('CCO')
violations = lipinski_violations(mol)
print(f"Lipinski violations: {violations}")  # 0

# Large molecule
mol_large = Chem.MolFromSmiles('C' * 50)
violations = lipinski_violations(mol_large)
print(f"Violations: {violations}")  # Likely >1
```

### `veber_violation()`

Check Veber rule violation for oral bioavailability.

**Veber's Rules:**
- TPSA ≤ 140 Ų
- Rotatable bonds ≤ 10

**Theory:**
Veber's rules complement Lipinski by focusing on molecular flexibility and polar surface area. High TPSA reduces membrane permeability, while many rotatable bonds decrease oral bioavailability.

**Parameters:**
- `mol` (rdkit.Chem.Mol): RDKit molecule object

**Returns:**
- `int`: 1 if violation occurs, 0 otherwise

**Example:**
```python
from rdkit import Chem
from pharmatoxai.alerts import veber_violation

mol = Chem.MolFromSmiles('CCO')
violation = veber_violation(mol)
print(f"Veber violation: {violation}")  # 0

# Flexible molecule
mol_flex = Chem.MolFromSmiles('CCCCCCCCCCCC')
violation = veber_violation(mol_flex)
print(f"Violation: {violation}")  # 1 (too many rotatable bonds)
```

### `smarts_alerts()`

Evaluate comprehensive SMARTS-based structural alerts.

**Theory:**
SMARTS patterns encode substructures associated with:
- **Toxicophores**: Chemical groups linked to toxicity
- **PAINS**: Pan-Assay Interference Compounds (false positives in screening)
- **Reactive groups**: Alkylating agents, Michael acceptors
- **Unwanted elements**: Heavy metals, radioactive isotopes

**Parameters:**
- `mol` (rdkit.Chem.Mol): RDKit molecule object

**Returns:**
- `dict`: Dictionary of triggered alerts only (value = 1)

**Alert Categories:**
- Alkylating agents (epoxides, aziridines, alkyl halides)
- Redox-active groups (quinones, catechols, hydroquinones)
- PAINS motifs (rhodanines, phenyl hydrazones)
- Reactive carbonyls (Michael acceptors, acyl halides)
- Toxic elements and isotopes

**Example:**
```python
from rdkit import Chem
from pharmatoxai.alerts import smarts_alerts

# Check for reactive groups
mol = Chem.MolFromSmiles('C1CO1')  # Epoxide
alerts = smarts_alerts(mol)
print(alerts)
# {'Epoxide_Sub': 1, 'epoxides_thioepoxides_aziridines': 1}

# Clean molecule
mol_clean = Chem.MolFromSmiles('CCO')
alerts = smarts_alerts(mol_clean)
print(alerts)  # {} (no alerts)
```

### `covalent_warhead_alerts()`

Detect covalent warhead functional groups.

**Theory:**
Covalent warheads are reactive groups that form irreversible bonds with target proteins. While intentional in some drugs (e.g., aspirin, penicillin), they require careful design to avoid off-target reactivity.

**Warhead Types:**
- Michael acceptors (enones, enamides)
- Epoxides and aziridines
- Alkylating agents (alkyl halides, allyl halides)
- Acylating agents (acyl halides, anhydrides)
- Isocyanates and isothiocyanates
- Boronic acids and esters
- Nitriles

**Parameters:**
- `mol` (rdkit.Chem.Mol): RDKit molecule object

**Returns:**
- `dict`: Dictionary of triggered warhead alerts only

**Example:**
```python
from rdkit import Chem
from pharmatoxai.alerts import covalent_warhead_alerts

# Covalent inhibitor
mol = Chem.MolFromSmiles('C=CC(=O)N')  # Michael acceptor
alerts = covalent_warhead_alerts(mol)
print(alerts)
# {'MichaelAcceptor_Enone': 1}

# Boronic acid (common warhead)
mol = Chem.MolFromSmiles('B(O)O')
alerts = covalent_warhead_alerts(mol)
print(alerts.get('BoronicAcid', 0))  # 1
```

### `structural_core_alerts()`

Detect common structural cores and scaffolds.

**Theory:**
Identifies privileged scaffolds frequently found in drugs and bioactive molecules. Useful for:
- Chemical space analysis
- Scaffold hopping
- Library design
- Understanding structural diversity

**Core Categories:**
- Aromatic cores (benzene, naphthalene, biphenyl)
- 5-membered heteroaromatics (pyrrole, imidazole, thiazole)
- 6-membered heteroaromatics (pyridine, pyrimidine)
- Fused heterocycles (indole, quinoline, benzimidazole)
- Saturated heterocycles (piperidine, morpholine)

**Parameters:**
- `mol` (rdkit.Chem.Mol): RDKit molecule object

**Returns:**
- `dict`: Dictionary of all scaffold flags (0 or 1)

**Example:**
```python
from rdkit import Chem
from pharmatoxai.alerts import structural_core_alerts

# Drug-like molecule with pyridine core
mol = Chem.MolFromSmiles('c1ccncc1CCO')
cores = structural_core_alerts(mol)
print(cores['Pyridine'])  # 1
print(cores['Benzene'])  # 0

# Indole-containing molecule
mol = Chem.MolFromSmiles('c1ccc2[nH]ccc2c1')
cores = structural_core_alerts(mol)
print(cores['Indole'])  # 1
```

### Helper Functions

#### `charge_alerts()`

Charge-related alerts.

**Returns:**
- `FormalChargeTotal`: Sum of all formal charges
- `HasQuaternaryAmmonium`: 1 if quaternary ammonium present
- `HasMultipleCharges`: 1 if total charge magnitude >1

#### `size_alerts()`

Size-related alerts.

**Returns:**
- `TooHeavy_MW600`: 1 if MW >600 Da
- `TooManyHeavyAtoms_60`: 1 if heavy atom count >60

## Common Use Cases

### Basic Drug-Likeness Check

```python
from pharmatoxai.alerts import calculate_alerts

smiles = 'CCO'
alerts = calculate_alerts(smiles)

# Check drug-likeness
lipinski = alerts['LipinskiViolations']
veber = alerts['VeberViolation']

if lipinski <= 1 and veber == 0:
    print("Good drug-likeness")
else:
    print(f"Concerns: {lipinski} Lipinski violations, Veber={veber}")
```

### Filtering a Dataset for Drug-Likeness

```python
from pharmatoxai.alerts import lipinski_violations, veber_violation
from rdkit import Chem

def is_drug_like(smiles):
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return False
    return lipinski_violations(mol) <= 1 and veber_violation(mol) == 0

df['DrugLike'] = df['SMILES'].apply(is_drug_like)
df_filtered = df[df['DrugLike']]
print(f"Drug-like molecules: {len(df_filtered)}/{len(df)}")
```

### Identifying Reactive Molecules

```python
from pharmatoxai.alerts import covalent_warhead_alerts, smarts_alerts
from rdkit import Chem

def has_reactive_groups(smiles):
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return False
    
    warheads = covalent_warhead_alerts(mol)
    reactive = smarts_alerts(mol)
    
    # Check for unwanted reactivity
    unwanted = [
        'AlkylHalide', 'Epoxide', 'Aziridine',
        'AcylHalide', 'Quinone', 'Catechol'
    ]
    
    return any(k in warheads or k in reactive for k in unwanted)

df['Reactive'] = df['SMILES'].apply(has_reactive_groups)
df_safe = df[~df['Reactive']]
```

### Scaffold Analysis

```python
from pharmatoxai.alerts import structural_core_alerts
from rdkit import Chem
import pandas as pd

def get_scaffolds(smiles):
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return []
    
    cores = structural_core_alerts(mol)
    return [name for name, present in cores.items() if present == 1]

df['Scaffolds'] = df['SMILES'].apply(get_scaffolds)

# Count most common scaffolds
all_scaffolds = [s for scaffolds in df['Scaffolds'] for s in scaffolds]
scaffold_counts = pd.Series(all_scaffolds).value_counts()
print(scaffold_counts.head(10))
```

### Complete Alert Profile

```python
from pharmatoxai.alerts import calculate_alerts
import pandas as pd

# Calculate all alerts for dataset
alert_results = []

for smiles in df['SMILES']:
    alerts = calculate_alerts(smiles)
    if alerts is not None:
        alert_results.append(alerts)
    else:
        alert_results.append({})

# Convert to DataFrame
df_alerts = pd.DataFrame(alert_results)

# Summary statistics
print("Alert Summary:")
print(df_alerts.sum().sort_values(ascending=False).head(20))
```

### Prioritizing Molecules

```python
from pharmatoxai.alerts import calculate_alerts

def calculate_alert_score(smiles):
    """Lower score = better molecule"""
    alerts = calculate_alerts(smiles)
    if alerts is None:
        return 999  # Invalid SMILES
    
    score = 0
    
    # Penalize drug-likeness violations
    score += alerts['LipinskiViolations'] * 5
    score += alerts['VeberViolation'] * 3
    
    # Penalize reactive groups (from smarts_alerts)
    reactive_groups = [
        'Epoxide', 'Aziridine', 'AlkylHalide',
        'Quinone', 'Catechol', 'Rhodanine'
    ]
    for group in reactive_groups:
        score += alerts.get(group, 0) * 10
    
    return score

df['AlertScore'] = df['SMILES'].apply(calculate_alert_score)
df_ranked = df.sort_values('AlertScore')
print(df_ranked[['SMILES', 'AlertScore']].head(10))
```

## Best Practices

1. **Use as guidelines, not absolute rules**: Many successful drugs violate Lipinski
2. **Consider your application**: Covalent warheads are acceptable in targeted covalent inhibitors
3. **Be cautious with PAINS**: Some flagged compounds are genuinely active
4. **Combine multiple rules**: Use Lipinski + Veber + SMARTS for comprehensive filtering
5. **Context matters**: Central nervous system drugs have stricter requirements
6. **Check alerts early**: Filter before expensive computational or experimental work
7. **Document decisions**: Record which alerts were considered and why molecules were kept/filtered

## Integration with Workflow

```python
from pharmatoxai.data_io import load_data
from pharmatoxai.curation import standard_smiles
from pharmatoxai.alerts import calculate_alerts
import pandas as pd

# Load and curate data
df = load_data('molecules.csv')
df = standard_smiles(df, smiles_col='SMILES')

# Calculate alerts
alert_results = []
for smiles in df['SMILES_clean']:
    alerts = calculate_alerts(smiles)
    alert_results.append(alerts if alerts else {})

df_alerts = pd.DataFrame(alert_results)

# Add key alerts to main DataFrame
df['LipinskiViolations'] = df_alerts['LipinskiViolations']
df['VeberViolation'] = df_alerts['VeberViolation']

# Filter for drug-like molecules
df_druglike = df[
    (df['LipinskiViolations'] <= 1) &
    (df['VeberViolation'] == 0)
]

print(f"Drug-like molecules: {len(df_druglike)}/{len(df)}")
```

## Common Patterns and Interpretations

**Lipinski Violations:**
- 0 violations: Excellent drug-likeness
- 1 violation: Acceptable, common in drugs
- 2+ violations: Potential oral bioavailability issues

**Veber Violation:**
- 0: Good flexibility and permeability
- 1: May have absorption issues

**SMARTS Alerts:**
- No alerts: Clean molecule
- 1-2 alerts: Review carefully
- >3 alerts: Likely problematic

**Covalent Warheads:**
- Present: Check if intentional (targeted covalent inhibitors)
- Multiple warheads: High risk of off-target effects

## Alert Descriptions

### Drug-Likeness Alerts

**LipinskiViolations**: Count of Lipinski Rule of Five violations
**VeberViolation**: Binary flag for Veber rule violation
**TooHeavy_MW600**: Molecular weight >600 Da
**TooManyHeavyAtoms_60**: Heavy atom count >60

### Reactivity Alerts

**Epoxide**: Three-membered oxygen-containing ring
**Aziridine**: Three-membered nitrogen-containing ring
**AlkylHalide**: Alkyl halide (alkylating agent)
**MichaelAcceptor**: α,β-unsaturated carbonyl
**Quinone**: Oxidized aromatic diketone
**Catechol**: ortho-dihydroxybenzene

### Charge Alerts

**FormalChargeTotal**: Sum of formal charges
**HasQuaternaryAmmonium**: Permanent positive charge
**HasMultipleCharges**: Multiple charged centers

## Reference

SMARTS alerts based on:
- SureChEMBL structural alerts
- ToxAlerts database (Sushko et al., 2012)
- PAINS filters
- Medicinal chemistry best practices

**Citation:**
Sushko, I., et al. (2012). ToxAlerts: A Web Server of Structural Alerts for Toxic Chemicals and Compounds with Potential Adverse Reactions. Journal of Chemical Information and Modeling, 52(8), 2310-2316.
