# Cambios: Detección Automática de Carga en qm_featurization.py

## Resumen
Se agregó una función simple para detectar la carga formal de moléculas y se modificó `run_xtb_pipeline()` para usarla automáticamente, permitiendo que xTB realice cálculos con la carga correcta sin necesidad de especificarla manualmente.

## Función Nueva

### `get_molecule_charge(mol) -> int`
**Ubicación**: Después de `read_xyz_symbols()` (aprox. línea 169)

Calcula la carga formal total de una molécula RDKit sumando las cargas formales de todos los átomos.

```python
def get_molecule_charge(mol) -> int:
    """
    Calculate the total formal charge of an RDKit Mol object.
    
    Sums the formal charges of all atoms in the molecule to determine
    the net molecular charge. Returns 0 for neutral molecules.
    """
    if mol is None:
        return 0
    return sum(atom.GetFormalCharge() for atom in mol.GetAtoms())
```

**Retorna**: 
- `0` para moléculas neutras
- `+N` para moléculas catiónicas
- `-N` para moléculas aniónicas

## Cambios en `run_xtb_pipeline()`

### Cambio 1: Parámetro `charge`
- **Antes**: `charge: int = 0`
- **Después**: `charge: Optional[int] = None`

### Cambio 2: Parámetro `uhf`
- **Antes**: `uhf: int = 0`
- **Después**: `uhf: Optional[int] = None`

### Cambio 3: Auto-detección de Carga
Se agregó lógica al inicio de la función para detectar automáticamente la carga:

```python
# Auto-detect charge if not specified
if charge is None:
    charge = get_molecule_charge(mol_3d)
    logger.debug(f"Auto-detected molecular charge: {charge}")

# Set default UHF if not specified
if uhf is None:
    uhf = 0
```

### Cambio 4: Docstring Actualizado
Se actualizó la documentación para indicar que la carga se detecta automáticamente.

## Uso

### Antes (Manual)
```python
result = run_xtb_pipeline(
    "c1ccccc1",  # benzene (neutral)
    "benzene_job",
    charge=0,
    uhf=0
)

result = run_xtb_pipeline(
    "[NH4+]",  # ammonium (cationic)
    "ammonium_job",
    charge=1,
    uhf=0
)
```

### Después (Automático)
```python
# Para moléculas neutras: carga se detecta como 0
result = run_xtb_pipeline(
    "c1ccccc1",
    "benzene_job"
)

# Para moléculas cargadas: carga se detecta automáticamente
result = run_xtb_pipeline(
    "[NH4+]",
    "ammonium_job"
)
```

## Beneficios

1. **Menos errores**: No hay riesgo de especificar manualmente una carga incorrecta
2. **Código más limpio**: Los parámetros opcionales se pueden omitir
3. **SMILES explícitos**: Si el SMILES especifica la carga (ej: `[NH4+]`), se respeta automáticamente
4. **Retrocompatibilidad**: Los scripts existentes que especifican `charge=` manualmente siguen funcionando

## Notas Técnicas

- La detección usa `atom.GetFormalCharge()` de RDKit, que lee la información de carga especificada en el SMILES
- La carga se detecta DESPUÉS de crear la molécula 3D (que incluye hidrógenos explícitos)
- Se registra en el logger la carga detectada para debugging
- El parámetro `uhf` se establece a 0 por defecto si no se especifica (spin multiplicity = singlete)
