## Derivation of $p K_a$ for Weak Acids ($AH$) and Conjugate Acids ($BH^+$)

## 1. Derivation of $p K_a$ for a Neutral Acid ($AH$)

When a generic monoprotic weak acid $AH$ dissolves in water, it reaches a dynamic chemical equilibrium by donating a proton ($H^+$) to water:

$$AH_{(aq)} + H_2 O_{(l)} \rightleftharpoons A^-_{(aq)} + H_3 O^+_{(aq)}$$

### Thermodynamic Equilibrium Constant ($K_{eq}$)

The equilibrium constant expression for this reaction is defined as:

$$K_{eq} = \frac{[A^-] [H_3 O^+]}{[AH] [H_2 O]}$$

Since water is the solvent and its concentration ($[H_2 O]$) is virtually constant in dilute aqueous solutions ($\approx 55.5 \text{ M}$), we multiply $K_{eq}$ by $[H_2 O]$ to define the **acid dissociation constant** ($K_a$):

$$K_a = K_{eq} [H_2 O] = \frac{[A^-] [H_3 O^+]}{[AH]}$$

### Definition of $p K_a$

The term $p X$ in chemistry represents the negative logarithm (base 10) of a quantity $X$. Applying this definition to $K_a$:

$$p K_a = -\log_{10} K_a$$

Substituting the $K_a$ expression gives the full fundamental relationship:

$$p K_a = -\log_{10} \left( \frac{[A^-] [H_3 O^+]}{[AH]} \right)$$

Using logarithm rules ($\log(a \cdot b) = \log a + \log b$):

$$p K_a = -\log_{10} [H_3 O^+] - \log_{10} \left( \frac{[A^-]}{[AH]} \right)$$

Since $p H = -\log_{10} [H_3 O^+]$, substituting $p H$ yields the **Henderson-Hasselbalch equation**:

$$p K_a = p H - \log_{10} \left( \frac{[A^-]}{[AH]} \right)$$

$$p H = p K_a + \log_{10} \left( \frac{[A^-]}{[AH]} \right)$$

---

## 2. Derivation of $p K_a$ for a Conjugate Acid ($BH^+$)

When a neutral weak base $B$ accepts a proton, it forms its conjugate acid $BH^+$. The dissociation of $BH^+$ in water is written as:

$$BH^+_{(aq)} + H_2 O_{(l)} \rightleftharpoons B_{(aq)} + H_3 O^+_{(aq)}$$

### Acid Dissociation Constant ($K_a$) of $BH^+$

The $K_a$ expression for the conjugate acid $BH^+$ is:

$$K_a (BH^+) = \frac{[B] [H_3 O^+]}{[BH^+]}$$

### Relationship Between $K_a$, $K_b$, and $K_w$

To understand how $p K_a$ relates to the base strength ($K_b$), consider the reaction of the weak base $B$ with water:

$$B_{(aq)} + H_2 O_{(l)} \rightleftharpoons BH^+_{(aq)} + OH^-_{(aq)}$$

The base dissociation constant ($K_b$) is:

$$K_b = \frac{[BH^+] [OH^-]}{[B]}$$

Multiplying $K_a (BH^+)$ by $K_b$:

$$K_a \times K_b = \left( \frac{[B] [H_3 O^+]}{[BH^+]} \right) \times \left( \frac{[BH^+] [OH^-]}{[B]} \right)$$

Canceling out terms $[B]$ and $[BH^+]$ yields the autoionization constant of water ($K_w$):

$$K_a \times K_b = [H_3 O^+] [OH^-] = K_w$$

### Logarithmic Derivation ($p K_a + p K_b = p K_w$)

Taking the negative logarithm (base 10) of both sides:

$$-\log_{10} (K_a \times K_b) = -\log_{10} K_w$$

$$-\log_{10} K_a - \log_{10} K_b = -\log_{10} K_w$$

$$p K_a + p K_b = p K_w$$

At standard temperature ($25^\circ \text{C}$), $K_w = 1.0 \times 10^{-14}$, so $p K_w = 14$:

$$p K_a + p K_b = 14$$

$$p K_a = 14 - p K_b$$

The equilibrium constant ($K_a$) of an acid dissociation reaction is directly linked to the **Standard Gibbs Free Energy Change of Dissociation** ($\Delta G^\circ_{diss}$) in solution through fundamental thermodynamics:

$$\Delta G^\circ_{diss} = -R T \ln K_a$$

Where:
* $\Delta G^\circ_{diss}$ is the standard Gibbs free energy of reaction ($\text{J}\cdot\text{mol}^{-1}$ or $\text{kJ}\cdot\text{mol}^{-1}$).
* $R$ is the universal gas constant ($8.314 \text{ J}\cdot\text{mol}^{-1}\cdot\text{K}^{-1}$).
* $T$ is the absolute temperature in Kelvin ($\text{K}$).
* $\ln$ is the natural logarithm (base $e$).

---

### Step-by-Step Derivation of $p K_a$ from $\Delta G^\circ_{diss}$

#### Step 1: Converting Natural Logarithm ($\ln$) to Base-10 Logarithm ($\log_{10}$)
Using the logarithmic change of base rule ($\ln x = \ln(10) \times \log_{10} x \approx 2.303 \log_{10} x$):

$$\Delta G^\circ_{diss} = -R T \ln(10) \log_{10} K_a$$

#### Step 2: Isolating $\log_{10} K_a$
Rearranging the equation to solve for $\log_{10} K_a$:

$$\log_{10} K_a = -\frac{\Delta G^\circ_{diss}}{R T \ln(10)}$$

#### Step 3: Applying the Definition of $p K_a$
Since $p K_a = -\log_{10} K_a$, multiply both sides by $-1$:

$$p K_a = \frac{\Delta G^\circ_{diss}}{R T \ln(10)}$$

Or explicitly using the factor $2.303$:

$$p K_a = \frac{\Delta G^\circ_{diss}}{2.303 \, R T}$$

---

### Numerical Calculation at Standard Temperature ($25^\circ \text{C} / 298.15 \text{ K}$)

At standard ambient temperature ($T = 298.15 \text{ K}$):

$$R T \ln(10) = \left(8.314 \text{ J}\cdot\text{mol}^{-1}\cdot\text{K}^{-1}\right) \times (298.15 \text{ K}) \times \ln(10)$$

$$R T \ln(10) \approx 5708.8 \text{ J}\cdot\text{mol}^{-1} = 5.709 \text{ kJ}\cdot\text{mol}^{-1}$$

Substituting this value back into the $p K_a$ equation:

$$p K_a = \frac{\Delta G^\circ_{diss} \text{ (in J/mol)}}{5708.8}$$

$$p K_a = \frac{\Delta G^\circ_{diss} \text{ (in kJ/mol)}}{5.709}$$

> **Key Rule of Thumb:** At $25^\circ \text{C}$, every increase of **$5.71 \text{ kJ/mol}$** (or **$1.36 \text{ kcal/mol}$**) in $\Delta G^\circ_{diss}$ increases the $p K_a$ by **$1.0$ unit** (making the acid $10\times$ weaker).

---

### Quantum Chemical Approach: Thermodynamic Cycle

In computational chemistry, $\Delta G^\circ_{diss, aq}$ in aqueous solution is typically obtained using a Born-Haber thermodynamic cycle that combines gas-phase deprotonation energy with solvation free energies ($\Delta G^\circ_{solv}$):

$$\Delta G^\circ_{diss, aq} = \Delta G^\circ_{gas} + \Delta G^\circ_{solv}(A^-) + \Delta G^\circ_{solv}(H^+) - \Delta G^\circ_{solv}(AH)$$

Where:
* $\Delta G^\circ_{gas} = G^\circ_{gas}(A^-) + G^\circ_{gas}(H^+) - G^\circ_{gas}(AH)$
* $p K_a$ is then computed directly via:

$$p K_a = \frac{\Delta G^\circ_{diss, aq}}{R T \ln(10)}$$

PharmaToxAI can use the pretrained pKa models distributed with OPERA 2.9. The
integration is an adapter: OPERA remains a separate local installation and
PharmaToxAI sends structures to its command-line interface. This avoids adding
the MATLAB Runtime, PaDEL and CDK to the Python environment.

OPERA reports the strongest acidic and strongest basic pKa, whether the
prediction is inside its applicability domain, an applicability-domain index
and a confidence index. PharmaToxAI preserves those outputs and can add
Henderson-Hasselbalch ionized-fraction features at selected pH values.

## Requirements

- Python 3.11 or newer, as required by PharmaToxAI.
- A local OPERA 2.9 command-line installation for Linux or Windows.
- RDKit from the normal PharmaToxAI environment.

OPERA is not installed by `pip install pharmatoxai`. Download the appropriate
command-line release from <https://github.com/NIEHS/OPERA/releases> and follow
its installer instructions.

## Usage

```python
from pharmatoxai.pka import add_opera_pka_features

featured = add_opera_pka_features(
    data=df,
    smiles_col="SMILES",
    opera_executable="/opt/OPERA/run_OPERA.sh",
    mcr_directory="/opt/OPERA/runtime/v912",
    ph_values=(1.5, 6.8, 7.4),
)
```

The returned table includes:

- `pka_acidic` and `pka_basic`;
- `pka_in_ad`, `pka_ad_index` and `pka_confidence_index`;
- `pka_status` (one of `predicted`, `invalid_smiles`, `not_ionizable_or_failed`);
- `pka_acid_fraction_ionized_ph_*`;
- `pka_base_fraction_ionized_ph_*`.

The table can be passed through the existing feature-cleaning, splitting,
training, model-bundle and inference functions. Persist the selected pKa
columns in the model's feature names exactly as for any other descriptor.

## Scientific scope

The pH-derived columns apply Henderson-Hasselbalch independently to OPERA's
strongest acidic and basic sites. They are useful fixed-width QSAR features,
but they are not microscopic pKa values or a thermodynamic microstate
population model. For polyprotic compounds, tautomer-coupled ionization or
detailed protonation-state generation, use a site-aware model and retain its
microstate representation instead of interpreting these fractions as exact
species populations.

OPERA standardization is enabled by default. Invalid input SMILES are retained
with missing pKa values. A missing acidic or basic prediction may mean that
OPERA classified the molecule as lacking that ionization type; it must not be
imputed as pKa zero.

## Training a project-specific pKa model

The existing PharmaToxAI regression workflow can train separate models for
acidic and basic pKa. Separate the endpoints before splitting, calculate the
same descriptors for train and inference, use a scaffold split, calibrate an
applicability domain and save each experiment as a model bundle. A numeric pKa
regressor alone does not identify ionizable sites or decide whether the acidic
or basic model applies. That requires a preceding ionization classifier or
explicit site annotations; OPERA already contains this decision stage.

## References

- Mansouri et al. (2019), *Open-source QSAR models for pKa prediction using
  multiple machine learning approaches*, Journal of Cheminformatics,
  <https://doi.org/10.1186/s13321-019-0384-1>.
- OPERA source and releases: <https://github.com/NIEHS/OPERA>.
- Pan et al. (2021), *MolGpKa: A Web Server for Small Molecule pKa Prediction
  Using a Graph-Convolutional Neural Network*, Journal of Chemical Information
  and Modeling, <https://doi.org/10.1021/acs.jcim.1c00075>.
