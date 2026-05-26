"""Utilities for physical constants, unit conversion, and basic phys/chem calculations."""

from __future__ import annotations

import importlib
import importlib.util
import math
from typing import Any

import numpy as np
import pandas as pd
from scipy import constants as sc

ureg = None
Q_ = None

_CURATED_CONSTANTS = {
    "avogadro": sc.Avogadro,
    "boltzmann": sc.Boltzmann,
    "gas_constant": sc.gas_constant,
    "planck": sc.Planck,
    "elementary_charge": sc.elementary_charge,
    "speed_of_light": sc.speed_of_light,
}

_UNIT_ALIASES = {
    "uM": "micromolar",
    "μM": "micromolar",
    "nM": "nanomolar",
    "mM": "millimolar",
    "M": "molar",
    "mg/mL": "milligram / milliliter",
    "ug/mL": "microgram / milliliter",
    "μg/mL": "microgram / milliliter",
    "g/L": "gram / liter",
    "mol/L": "mole / liter",
}

_MASS_CONC_UNITS = {"g/L", "mg/mL", "ug/mL", "μg/mL"}

_DIELECTRIC_CONSTANTS = {
    "water": 78.4,
    "methanol": 32.6,
    "ethanol": 24.3,
    "dmso": 46.7,
}


def _require_pint() -> None:
    global ureg, Q_
    if ureg is not None and Q_ is not None:
        return
    if importlib.util.find_spec("pint") is None:
        raise ValueError("'pint' is required for unit-aware operations.")
    pint_mod = importlib.import_module("pint")
    ureg = pint_mod.UnitRegistry()
    Q_ = ureg.Quantity


def _normalize_unit(unit: str) -> str:
    return _UNIT_ALIASES.get(unit, unit)


def _as_quantity(value: float, unit: str):
    _require_pint()
    try:
        return Q_(value, _normalize_unit(unit))
    except Exception as exc:
        raise ValueError(f"Invalid unit: {unit}") from exc


def _validate_mw(mw: float) -> None:
    if mw is None or mw <= 0:
        raise ValueError("Molecular weight (mw) must be provided and > 0.")


def _load_element_provider():
    if importlib.util.find_spec("mendeleev") is not None:
        return importlib.import_module("mendeleev").element
    if importlib.util.find_spec("periodictable") is not None:
        return importlib.import_module("periodictable")
    raise ValueError("Neither 'mendeleev' nor 'periodictable' is installed.")


def get_constant(name: str) -> float:
    """Return a curated physical constant from scipy.constants.

    Examples:
        >>> get_constant("avogadro")
        6.02214076e+23
        >>> get_constant("gas_constant")
        8.314462618...
    """
    key = name.strip().lower()
    if key not in _CURATED_CONSTANTS:
        raise ValueError(f"Unsupported constant: {name}")
    return float(_CURATED_CONSTANTS[key])


def list_constants() -> dict[str, float]:
    """Return supported constants.

    Examples:
        >>> "boltzmann" in list_constants()
        True
    """
    return {k: float(v) for k, v in _CURATED_CONSTANTS.items()}


def convert(value: float, from_unit: str, to_unit: str) -> float:
    """Convert value between explicit units using pint.

    Examples:
        >>> convert(1, "mM", "uM")
        1000.0
        >>> convert(60, "s", "min")
        1.0
    """
    source = _as_quantity(value, from_unit)
    try:
        return float(source.to(_normalize_unit(to_unit)).magnitude)
    except Exception as exc:
        raise ValueError(f"Invalid conversion from {from_unit} to {to_unit}") from exc


def molar_to_mass_conc(value: float, mw: float, unit: str = "g/L") -> float:
    """Convert molar concentration (mol/L) to mass concentration.

    Examples:
        >>> molar_to_mass_conc(0.001, 180.16, "mg/mL")
        0.18016
    """
    _validate_mw(mw)
    if unit not in _MASS_CONC_UNITS:
        raise ValueError(f"Unsupported mass concentration unit: {unit}")

    conc = _as_quantity(value, "mole / liter")
    mass_conc = conc * _as_quantity(mw, "gram / mole")
    return float(mass_conc.to(_normalize_unit(unit)).magnitude)


def mass_to_molar_conc(value: float, mw: float, unit: str = "mol/L") -> float:
    """Convert mass concentration to molar concentration.

    If `unit` is a mass unit (g/L, mg/mL, ug/mL), it is interpreted as
    input-unit and the output is mol/L. Otherwise, input is assumed g/L and
    output is converted to `unit`.

    Examples:
        >>> mass_to_molar_conc(1.0, 180.16, "mM")
        5.550621669...
        >>> mass_to_molar_conc(1.0, 180.16, "mg/mL")
        0.005550621669...
    """
    _validate_mw(mw)

    if unit in _MASS_CONC_UNITS:
        mass_conc = _as_quantity(value, unit)
        molar_conc = mass_conc.to("gram / liter") / _as_quantity(mw, "gram / mole")
        return float(molar_conc.to("mole / liter").magnitude)

    mass_conc = _as_quantity(value, "g/L")
    molar_conc = mass_conc / _as_quantity(mw, "gram / mole")
    try:
        return float(molar_conc.to(_normalize_unit(unit)).magnitude)
    except Exception as exc:
        raise ValueError(f"Unsupported molar target unit: {unit}") from exc


def dilution_c1v1(c1: float = None, v1: float = None, c2: float = None, v2: float = None) -> float:
    """Solve C1V1 = C2V2 for one missing term.

    Examples:
        >>> dilution_c1v1(c1=100, v1=1, c2=10, v2=None)
        10.0
        >>> dilution_c1v1(c1=100, v1=1, c2=None, v2=5)
        20.0
    """
    unknowns = sum(x is None for x in (c1, v1, c2, v2))
    if unknowns != 1:
        raise ValueError("Exactly one variable must be None.")

    if c1 is None:
        return (c2 * v2) / v1
    if v1 is None:
        return (c2 * v2) / c1
    if c2 is None:
        return (c1 * v1) / v2
    return (c1 * v1) / c2


def ic50_to_pic50(value_nM: float) -> float:
    """Convert IC50 in nM to pIC50.

    Examples:
        >>> ic50_to_pic50(1000)
        6.0
    """
    if value_nM <= 0:
        raise ValueError("IC50 must be > 0.")
    ic50_molar = value_nM * 1e-9
    return float(-np.log10(ic50_molar))


def pic50_to_ic50(pic50: float) -> float:
    """Convert pIC50 to IC50 in nM.

    Examples:
        >>> pic50_to_ic50(6.0)
        1000.0
    """
    return float((10 ** (-pic50)) * 1e9)


def molecular_weight_from_smiles(smiles: str) -> float | None:
    """Return RDKit molecular weight for a SMILES string.

    Invalid or missing SMILES return None so the result can be assigned directly
    to a pandas column.
    """
    if smiles is None or pd.isna(smiles):
        return None

    try:
        from rdkit import Chem
        from rdkit.Chem import Descriptors
    except ImportError as exc:
        raise ImportError("RDKit is required to calculate molecular weight from SMILES.") from exc

    mol = Chem.MolFromSmiles(str(smiles))
    if mol is None:
        return None
    return float(Descriptors.MolWt(mol))


def dose_mg_per_kg_to_mmol_per_kg(dose_mg_per_kg, molecular_weight):
    """Convert dose from mg/kg to mmol/kg using molecular weight in g/mol."""
    dose_is_scalar = np.ndim(dose_mg_per_kg) == 0
    mw_is_scalar = np.ndim(molecular_weight) == 0

    dose = pd.to_numeric(pd.Series(dose_mg_per_kg), errors="coerce")
    mw = pd.to_numeric(pd.Series(molecular_weight), errors="coerce")
    if dose_is_scalar and not mw_is_scalar:
        dose = pd.Series([dose.iloc[0]] * len(mw), index=mw.index)
    elif mw_is_scalar and not dose_is_scalar:
        mw = pd.Series([mw.iloc[0]] * len(dose), index=dose.index)

    converted = dose / mw
    converted = converted.where((mw > 0) & mw.notna())

    if dose_is_scalar and mw_is_scalar:
        value = converted.iloc[0]
        return None if pd.isna(value) else float(value)
    return converted


def add_molecular_weight_and_mmol_kg(
    df: pd.DataFrame,
    smiles_col: str,
    dose_col: str,
    *,
    molecular_weight_col: str = "Molecular_Weight",
    output_col: str = "LD50_mmol_kg",
) -> pd.DataFrame:
    """Add molecular weight and mg/kg-to-mmol/kg dose conversion columns.

    The input DataFrame is copied. Invalid SMILES or non-positive molecular
    weights produce NaN in the converted output column.
    """
    missing = [col for col in (smiles_col, dose_col) if col not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    out = df.copy()
    out[molecular_weight_col] = out[smiles_col].apply(molecular_weight_from_smiles)
    out[output_col] = dose_mg_per_kg_to_mmol_per_kg(
        out[dose_col],
        out[molecular_weight_col],
    )
    return out


def get_element(symbol: str) -> dict[str, Any]:
    """Return selected periodic-table properties by symbol.

    Examples:
        >>> get_element("C")["atomic_number"]
        6
    """
    provider = _load_element_provider()

    if callable(provider):
        try:
            el = provider(symbol)
        except Exception as exc:
            raise ValueError(f"Invalid element symbol: {symbol}") from exc
        return {
            "symbol": el.symbol,
            "atomic_number": el.atomic_number,
            "atomic_weight": float(el.atomic_weight) if el.atomic_weight is not None else None,
            "electronegativity": el.en_pauling,
            "covalent_radius": el.covalent_radius,
            "vdw_radius": el.vdw_radius,
        }

    try:
        el = getattr(provider, symbol)
    except Exception as exc:
        raise ValueError(f"Invalid element symbol: {symbol}") from exc

    return {
        "symbol": el.symbol,
        "atomic_number": el.number,
        "atomic_weight": float(el.mass) if el.mass is not None else None,
        "electronegativity": None,
        "covalent_radius": float(el.covalent_radius) if getattr(el, "covalent_radius", None) is not None else None,
        "vdw_radius": float(el.vdw_radius) if getattr(el, "vdw_radius", None) is not None else None,
    }


def periodic_table_dataframe() -> pd.DataFrame:
    """Return periodic-table properties as a DataFrame.

    Examples:
        >>> df = periodic_table_dataframe()
        >>> "symbol" in df.columns
        True
    """
    rows = []
    provider = _load_element_provider()
    if callable(provider):
        for i in range(1, 119):
            rows.append(get_element(provider(i).symbol))
    else:
        for i in range(1, 119):
            rows.append(get_element(provider.elements[i].symbol))
    return pd.DataFrame(rows)


def ideal_gas_pressure(n: float, V: float, T: float) -> float:
    """Compute pressure (Pa) via ideal gas law, P = nRT/V.

    Examples:
        >>> round(ideal_gas_pressure(1.0, 0.024465, 298.15), 0)
        101325.0
    """
    if V <= 0 or T <= 0:
        raise ValueError("Volume and temperature must be > 0.")
    return float((n * get_constant("gas_constant") * T) / V)


def beer_lambert(A: float = None, epsilon: float = None, c: float = None, l: float = None) -> float:
    """Solve Beer-Lambert equation A = epsilon * c * l for one unknown.

    Examples:
        >>> beer_lambert(A=None, epsilon=10000, c=1e-5, l=1)
        0.1
    """
    unknowns = sum(x is None for x in (A, epsilon, c, l))
    if unknowns != 1:
        raise ValueError("Exactly one variable must be None.")

    if A is None:
        return epsilon * c * l
    if epsilon is None:
        return A / (c * l)
    if c is None:
        return A / (epsilon * l)
    return A / (epsilon * c)


def diffusion_coefficient(kT: float, viscosity: float, radius: float) -> float:
    """Compute diffusion coefficient via Stokes-Einstein relation.

    D = kT / (6 * pi * viscosity * radius)

    Examples:
        >>> diffusion_coefficient(4.11e-21, 0.001, 1e-9) > 0
        True
    """
    if viscosity <= 0 or radius <= 0:
        raise ValueError("viscosity and radius must be > 0.")
    return float(kT / (6 * math.pi * viscosity * radius))


def dielectric_constant(solvent: str) -> float:
    """Return curated dielectric constants.

    Examples:
        >>> dielectric_constant("water")
        78.4
    """
    key = solvent.strip().lower()
    if key not in _DIELECTRIC_CONSTANTS:
        raise ValueError(f"Unsupported solvent: {solvent}")
    return float(_DIELECTRIC_CONSTANTS[key])


def convert_ic50_units(value: float, unit: str, mw: float = None) -> float:
    """Normalize IC50 values to nM.

    Molar units are converted directly; mass units require molecular weight.

    Examples:
        >>> convert_ic50_units(1, "uM")
        1000.0
    """
    if unit in _MASS_CONC_UNITS:
        _validate_mw(mw)
        mass_conc = _as_quantity(value, unit).to("gram / liter")
        molar = mass_conc / _as_quantity(mw, "gram / mole")
        return float(molar.to("nanomolar").magnitude)

    try:
        return float(_as_quantity(value, unit).to("nanomolar").magnitude)
    except Exception as exc:
        raise ValueError(f"Unsupported IC50 unit: {unit}") from exc
