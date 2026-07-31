from __future__ import annotations

"""
Molecular and descriptor visualization utilities.

Provides functions for 2D/3D molecular rendering, fingerprint visualization,
topological descriptor visualization (VSA, EState), and integration with
matplotlib plots.
"""

import math
import numpy as np
import pandas as pd
import seaborn as sns
from rdkit import Chem
from rdkit.Chem import Crippen
import matplotlib.pyplot as plt
from matplotlib.axes import Axes
from matplotlib.figure import Figure
import matplotlib.patches as mpatches
from matplotlib.colors import Normalize
from rdkit.Chem.Draw import rdMolDraw2D
from rdkit.Chem import AllChem, Draw, Descriptors
from pharmatoxai.featurization import _smiles_to_mol
from typing import Optional, List, Tuple, Dict, Any, Union
from matplotlib.offsetbox import AnnotationBbox, OffsetImage


def _prepare_2d_mol(mol: Chem.Mol, kekulize: bool = False) -> Chem.Mol:
    """Return a copy of a molecule with 2D coordinates."""
    mol_copy = Chem.Mol(mol)
    if not mol_copy.GetNumConformers():
        AllChem.Compute2DCoords(mol_copy)
    if kekulize:
        try:
            Chem.Kekulize(mol_copy, clearAromaticFlags=False)
        except Exception:
            pass
    return mol_copy


def _as_rgb_tuple(color: Any) -> Tuple[float, float, float]:
    """Convert a matplotlib-compatible color to an RGB tuple in 0-1 range."""
    from matplotlib.colors import to_rgb

    return tuple(float(v) for v in to_rgb(color))


def _element_color(symbol: str, palette: str = "cpk") -> Tuple[float, float, float]:
    """Return a simple atom color for common element palettes."""
    cpk = {
        "H": (1.00, 1.00, 1.00),
        "C": (0.20, 0.20, 0.20),
        "N": (0.05, 0.20, 1.00),
        "O": (1.00, 0.05, 0.05),
        "F": (0.00, 0.80, 0.20),
        "Cl": (0.00, 0.80, 0.20),
        "Br": (0.55, 0.15, 0.05),
        "I": (0.40, 0.00, 0.60),
        "S": (1.00, 0.85, 0.05),
        "P": (1.00, 0.50, 0.00),
        "B": (1.00, 0.70, 0.70),
        "Si": (0.90, 0.60, 0.40),
    }
    pastel = {
        "H": (0.95, 0.95, 0.95),
        "C": (0.35, 0.35, 0.35),
        "N": (0.35, 0.50, 0.95),
        "O": (0.95, 0.35, 0.35),
        "F": (0.35, 0.85, 0.50),
        "Cl": (0.35, 0.85, 0.50),
        "Br": (0.70, 0.35, 0.25),
        "I": (0.55, 0.35, 0.75),
        "S": (0.95, 0.80, 0.30),
        "P": (0.95, 0.60, 0.25),
    }
    palette_map = pastel if palette == "pastel" else cpk
    return palette_map.get(symbol, (0.70, 0.70, 0.70))


def _mol_to_2d_image(
    mol: Chem.Mol,
    size: Tuple[int, int] = (400, 400),
    kekulize: bool = True,
) -> Optional[np.ndarray]:
    """Generate 2D image array from Mol object."""
    if mol is None:
        return None
    try:
        img = molecule_to_image(mol, size=size, kekulize=kekulize)
        return np.array(img)
    except Exception:
        return None


def _generate_molecule_colors(
    mol: Chem.Mol,
    color_scheme: str = "heatmap",
) -> Dict[int, Tuple[float, float, float]]:
    """
    Generate atom color map based on descriptor values.
    
    Args:
        mol: RDKit Mol object.
        color_scheme: 'heatmap' (continuous), 'discrete', or 'none'.
    
    Returns:
        Dictionary mapping atom indices to RGB tuples (0-1 range).
    """
    atom_colors = {}
    
    if color_scheme == "none":
        return atom_colors
    
    try:
        # Calculate partial charges (Gasteiger-Marsili)
        AllChem.ComputeGasteigerCharges(mol)
        charges = [float(atom.GetDoubleProp("_GasteigerCharge")) for atom in mol.GetAtoms()]
        
        if color_scheme == "heatmap":
            charge_min = min(charges)
            charge_max = max(charges)
            charge_range = charge_max - charge_min if charge_max != charge_min else 1.0
            
            for idx, charge in enumerate(charges):
                normalized = (charge - charge_min) / charge_range
                # Red (positive) to Blue (negative)
                if normalized > 0.5:
                    r = 1.0
                    g = 2.0 * (1.0 - normalized)
                    b = 0.0
                else:
                    r = 2.0 * normalized
                    g = 0.0
                    b = 1.0
                atom_colors[idx] = (r, g, b)
        
        elif color_scheme == "discrete":
            for idx, charge in enumerate(charges):
                if charge > 0.05:
                    atom_colors[idx] = (1.0, 0.0, 0.0)  # Red: positive
                elif charge < -0.05:
                    atom_colors[idx] = (0.0, 0.0, 1.0)  # Blue: negative
                else:
                    atom_colors[idx] = (0.8, 0.8, 0.8)  # Gray: neutral
    
    except Exception:
        pass
    
    return atom_colors


def _element_atom_colors(
    mol: Chem.Mol,
    palette: str = "cpk",
) -> Dict[int, Tuple[float, float, float]]:
    """Generate atom colors by chemical element."""
    return {
        atom.GetIdx(): _element_color(atom.GetSymbol(), palette=palette)
        for atom in mol.GetAtoms()
    }


def _bond_colors_from_atom_colors(
    mol: Chem.Mol,
    atom_colors: Dict[int, Tuple[float, float, float]],
) -> Dict[int, Tuple[float, float, float]]:
    """Color each bond using the average color of its two atoms."""
    bond_colors = {}
    for bond in mol.GetBonds():
        begin_idx = bond.GetBeginAtomIdx()
        end_idx = bond.GetEndAtomIdx()
        if begin_idx in atom_colors and end_idx in atom_colors:
            c1 = np.array(atom_colors[begin_idx], dtype=float)
            c2 = np.array(atom_colors[end_idx], dtype=float)
            bond_colors[bond.GetIdx()] = tuple(((c1 + c2) / 2).tolist())
    return bond_colors


def _remove_white_background(image_array: np.ndarray, threshold: int = 245) -> np.ndarray:
    """Make white pixels transparent so molecule overlays do not hide plot data."""
    rgba = image_array
    if rgba.shape[-1] == 3:
        alpha = np.full(rgba.shape[:2] + (1,), 255, dtype=np.uint8)
        rgba = np.concatenate([rgba, alpha], axis=-1)
    white = np.all(rgba[:, :, :3] >= threshold, axis=-1)
    rgba = rgba.copy()
    rgba[white, 3] = 0
    return rgba


def molecule_to_image(
    mol_or_smiles: Union[str, Chem.Mol],
    size: Tuple[int, int] = (400, 400),
    color_scheme: str = "none",
    highlight_atoms: Optional[List[int]] = None,
    highlight_bonds: Optional[List[int]] = None,
    atom_colors: Optional[Dict[int, Any]] = None,
    bond_colors: Optional[Dict[int, Any]] = None,
    atom_palette: str = "cpk",
    bond_palette: str = "atom",
    kekulize: bool = False,
    transparent_background: bool = False,
) -> Optional[np.ndarray]:
    """
    Render a molecule as an image array with independent atom and bond colors.

    Args:
        mol_or_smiles: RDKit Mol or SMILES string.
        size: Image size in pixels.
        color_scheme: 'none', 'heatmap', 'discrete', 'cpk', or 'pastel'.
        highlight_atoms: Optional atom indices to highlight. If omitted, all
            generated atom colors are used.
        highlight_bonds: Optional bond indices to highlight. If omitted, all
            generated bond colors are used.
        atom_colors: Optional explicit mapping {atom_index: color}.
        bond_colors: Optional explicit mapping {bond_index: color}.
        atom_palette: Element palette for 'cpk'/'pastel' coloring.
        bond_palette: 'atom' uses averaged atom colors, otherwise bonds use
            explicit bond_colors only.
        kekulize: If True, draw Kekule bonds where possible.
        transparent_background: If True, white background is converted to alpha.

    Returns:
        Image as a numpy array, or None for invalid molecules.
    """
    mol = _smiles_to_mol(mol_or_smiles) if isinstance(mol_or_smiles, str) else mol_or_smiles
    if mol is None:
        return None

    mol = _prepare_2d_mol(mol, kekulize=kekulize)

    generated_atom_colors = {}
    if color_scheme in {"heatmap", "discrete"}:
        generated_atom_colors = _generate_molecule_colors(mol, color_scheme=color_scheme)
    elif color_scheme in {"cpk", "element", "by_element"}:
        generated_atom_colors = _element_atom_colors(mol, palette=atom_palette)
    elif color_scheme == "pastel":
        generated_atom_colors = _element_atom_colors(mol, palette="pastel")

    final_atom_colors = dict(generated_atom_colors)
    if atom_colors:
        final_atom_colors.update({int(k): _as_rgb_tuple(v) for k, v in atom_colors.items()})
    else:
        final_atom_colors = {int(k): _as_rgb_tuple(v) for k, v in final_atom_colors.items()}

    final_bond_colors = {}
    if bond_palette == "atom" and final_atom_colors:
        final_bond_colors.update(_bond_colors_from_atom_colors(mol, final_atom_colors))
    if bond_colors:
        final_bond_colors.update({int(k): _as_rgb_tuple(v) for k, v in bond_colors.items()})

    if highlight_atoms is None:
        highlight_atoms = list(final_atom_colors.keys())
    if highlight_bonds is None:
        highlight_bonds = list(final_bond_colors.keys())

    drawer = rdMolDraw2D.MolDraw2DCairo(int(size[0]), int(size[1]))
    options = drawer.drawOptions()
    options.padding = 0.05
    options.clearBackground = not transparent_background
    if color_scheme in {"cpk", "element", "by_element", "pastel"}:
        options.useBWAtomPalette()

    rdMolDraw2D.PrepareAndDrawMolecule(
        drawer,
        mol,
        highlightAtoms=list(dict.fromkeys(highlight_atoms or [])),
        highlightBonds=list(dict.fromkeys(highlight_bonds or [])),
        highlightAtomColors=final_atom_colors,
        highlightBondColors=final_bond_colors,
    )
    drawer.FinishDrawing()

    from PIL import Image
    from io import BytesIO

    image = Image.open(BytesIO(drawer.GetDrawingText())).convert("RGBA")
    image_array = np.array(image)
    if transparent_background:
        image_array = _remove_white_background(image_array)
    return image_array


def _draw_molecule_on_ax(
    mol: Chem.Mol,
    ax: plt.Axes,
    x: float,
    y: float,
    width: float = 0.15,
    height: float = 0.15,
    color_scheme: str = "none",
    zoom: float = 0.35,
) -> None:
    """
    Draw molecule on existing matplotlib axes at specified coordinates.
    
    Args:
        mol: RDKit Mol object.
        ax: Matplotlib axes.
        x, y: Coordinates for molecule center.
        width, height: Size of molecule in data coordinates.
        color_scheme: 'none', 'heatmap', or 'discrete'.
    """
    if mol is None:
        return
    
    try:
        img_array = molecule_to_image(
            mol,
            size=(220, 220),
            color_scheme=color_scheme,
            transparent_background=True,
        )
        if img_array is None:
            return
        image = OffsetImage(
            img_array,
            alpha=0.95,
            zoom=zoom,
            interpolation="lanczos",
        )
        box = AnnotationBbox(
            image,
            (x, y),
            frameon=False,
            pad=0.0,
            xycoords="data",
            box_alignment=(0.5, 0.5),
            zorder=10,
        )
        ax.add_artist(box)
    
    except Exception:
        pass


def render_molecule_images(
    smiles_list: List[str],
    names: Optional[List[str]] = None,
    size: Tuple[int, int] = (220, 220),
    color_scheme: str = "none",
    atom_palette: str = "cpk",
    return_format: str = "dict",
    transparent_background: bool = True,
) -> Union[Dict[Any, np.ndarray], List[np.ndarray], pd.DataFrame]:
    """
    Pre-render molecule images for reuse in matplotlib plots.

    Args:
        smiles_list: SMILES strings to render.
        names: Optional names/IDs. If provided and return_format='dict', names
            are used as keys. The SMILES string is always stored in DataFrame mode.
        size: Image size in pixels.
        color_scheme: 'none', 'heatmap', 'discrete', 'cpk', or 'pastel'.
        atom_palette: Element palette for CPK-style coloring.
        return_format: 'dict', 'list', or 'dataframe'.
        transparent_background: If True, molecule images have transparent
            backgrounds for plot overlay.

    Returns:
        Dict, list, or DataFrame containing rendered image arrays.
    """
    if names is not None and len(names) != len(smiles_list):
        raise ValueError("names and smiles_list must have the same length")

    records = []
    image_list = []
    image_dict = {}

    for idx, smiles in enumerate(smiles_list):
        image = molecule_to_image(
            smiles,
            size=size,
            color_scheme=color_scheme,
            atom_palette=atom_palette,
            transparent_background=transparent_background,
        )
        key = names[idx] if names is not None else smiles
        image_list.append(image)
        if image is not None:
            image_dict[key] = image
            image_dict[smiles] = image
            image_dict[idx] = image
        records.append(
            {
                "index": idx,
                "name": names[idx] if names is not None else None,
                "smiles": smiles,
                "image": image,
                "valid": image is not None,
            }
        )

    if return_format == "list":
        return image_list
    if return_format == "dataframe":
        return pd.DataFrame(records)
    if return_format == "dict":
        return image_dict
    raise ValueError("return_format must be 'dict', 'list', or 'dataframe'")


def _normalize_molecule_image_cache(
    molecule_images: Optional[Union[List[np.ndarray], Dict[Any, np.ndarray], pd.DataFrame]],
    smiles_list: List[str],
    image_key_col: str = "smiles",
    image_col: str = "image",
) -> Dict[Any, np.ndarray]:
    """Normalize molecule image cache to a lookup dictionary."""
    if molecule_images is None:
        return {}
    if isinstance(molecule_images, dict):
        return molecule_images
    if isinstance(molecule_images, list):
        return {
            idx: image
            for idx, image in enumerate(molecule_images)
            if image is not None
        }
    if isinstance(molecule_images, pd.DataFrame):
        if image_col not in molecule_images.columns:
            raise ValueError(f"image_col not found in molecule_images: {image_col}")
        lookup = {}
        for idx, row in molecule_images.iterrows():
            image = row[image_col]
            if image is None:
                continue
            lookup[idx] = image
            if "index" in molecule_images.columns:
                lookup[int(row["index"])] = image
            if image_key_col in molecule_images.columns:
                lookup[row[image_key_col]] = image
        return lookup
    raise TypeError("molecule_images must be a list, dict, DataFrame, or None")


# Draw mol grid
def molgrid():
    from rdkit import Chem
    from rdkit.Chem import Draw

# ==========================================================
# 2D Molecular Visualization
# ==========================================================


def view_mol(
    smiles: str,
    size: Tuple[int, int] = (400, 400),
    color_scheme: str = "none",
    atom_colors: Optional[Dict[int, Any]] = None,
    bond_colors: Optional[Dict[int, Any]] = None,
    highlight_atoms: Optional[List[int]] = None,
    highlight_bonds: Optional[List[int]] = None,
    atom_palette: str = "cpk",
    show_smiles: bool = True,
    kekulize: bool = False,
) -> None:
    """
    Display 2D structure of a molecule from SMILES string.
    
    Renders the molecule in 2D using RDKit's drawing engine with optional
    coloring by atom properties (Gasteiger charges).
    
    Args:
        smiles: SMILES string representing the molecule.
        size: Image size in pixels (width, height).
        color_scheme: Atom coloring scheme: 'none', 'heatmap', 'discrete',
            'cpk', 'element', 'by_element', or 'pastel'.
            'heatmap' colors by Gasteiger charge gradient.
            'discrete' colors atoms as positive/negative/neutral.
            'cpk'/'element' colors atoms by element.
        atom_colors: Explicit atom color mapping {atom_index: color}.
        bond_colors: Explicit bond color mapping {bond_index: color}.
        highlight_atoms: Atom indices to highlight. Defaults to colored atoms.
        highlight_bonds: Bond indices to highlight. Defaults to colored bonds.
        atom_palette: Palette for element coloring: 'cpk' or 'pastel'.
        show_smiles: If True, display SMILES string as title.
        kekulize: If True, convert aromatic bonds to Kekule form.
    """
    mol = _smiles_to_mol(smiles)
    if mol is None:
        print(f"Invalid SMILES: {smiles}")
        return
    
    try:
        img = molecule_to_image(
            mol,
            size=size,
            color_scheme=color_scheme,
            atom_colors=atom_colors,
            bond_colors=bond_colors,
            highlight_atoms=highlight_atoms,
            highlight_bonds=highlight_bonds,
            atom_palette=atom_palette,
            kekulize=kekulize,
        )
        if img is None:
            print(f"Could not render molecule: {smiles}")
            return
        
        fig, ax = plt.subplots(figsize=(6, 6), dpi=100)
        ax.imshow(img)
        ax.axis("off")
        
        if show_smiles:
            title = f"SMILES: {smiles}"
            if color_scheme != "none":
                title += f"\n(colored by {color_scheme})"
            ax.set_title(title, fontsize=10, wrap=True)
        
        plt.tight_layout()
        plt.show()
    
    except Exception as e:
        print(f"Error displaying molecule: {e}")


def view_mol_3d(
    smiles: str,
    num_conformers: int = 1,
    force_field: str = "mmff94",
    backend: str = "py3dmol",
    style: str = "ball_and_stick",
    color_scheme: str = "cpk",
    width: int = 500,
    height: int = 400,
    show_hydrogens: bool = True,
    return_view: bool = False,
) -> Any:
    """
    Generate and display 3D structure of a molecule.
    
    Generates 3D coordinates using RDKit's conformer generation and force field
    optimization. Uses py3Dmol by default in notebooks and can fall back to a
    static RDKit projection.
    
    Args:
        smiles: SMILES string representing the molecule.
        num_conformers: Number of conformers to generate and minimize.
        force_field: Force field for geometry optimization: 'uff' or 'mmff94'.
        backend: 'py3dmol' for interactive 3D or 'rdkit' for static fallback.
        style: 'ball_and_stick', 'stick', 'sphere', 'line', or 'cross'.
        color_scheme: 'cpk', 'jmol', or any py3Dmol colorscheme string.
        width: Viewer width in pixels.
        height: Viewer height in pixels.
        show_hydrogens: Keep explicit hydrogens in the 3D viewer.
        return_view: If True, return the py3Dmol viewer object.
    """
    mol = _smiles_to_mol(smiles)
    if mol is None:
        print(f"Invalid SMILES: {smiles}")
        return
    
    try:
        mol = Chem.AddHs(mol)
        AllChem.EmbedMultipleConfs(
            mol,
            numConfs=num_conformers,
            randomSeed=42,
            clearConfs=True,
        )
        
        for i in range(mol.GetNumConformers()):
            if force_field == "mmff94":
                if AllChem.MMFFHasAllMoleculeParams(mol):
                    AllChem.MMFFOptimizeMolecule(
                        mol,
                        mmffVariant="MMFF94",
                        confId=i,
                    )
                else:
                    AllChem.UFFOptimizeMolecule(mol, confId=i)
            elif force_field == "uff":
                AllChem.UFFOptimizeMolecule(mol, confId=i)
        
        if backend.lower() == "py3dmol":
            try:
                import py3Dmol
                from IPython.display import display

                view_mol = mol if show_hydrogens else Chem.RemoveHs(mol)
                mol_block = Chem.MolToMolBlock(view_mol, confId=0)
                viewer = py3Dmol.view(width=width, height=height)
                viewer.addModel(mol_block, "mol")

                scheme = "Jmol" if color_scheme.lower() in {"cpk", "jmol"} else color_scheme
                if style == "ball_and_stick":
                    viewer.setStyle(
                        {
                            "stick": {"radius": 0.16, "colorscheme": scheme},
                            "sphere": {"scale": 0.28, "colorscheme": scheme},
                        }
                    )
                elif style == "sphere":
                    viewer.setStyle({"sphere": {"scale": 0.45, "colorscheme": scheme}})
                elif style == "line":
                    viewer.setStyle({"line": {"colorscheme": scheme}})
                elif style == "cross":
                    viewer.setStyle({"cross": {"linewidth": 2, "colorscheme": scheme}})
                else:
                    viewer.setStyle({"stick": {"colorscheme": scheme}})

                viewer.zoomTo()
                if return_view:
                    return viewer
                display(viewer)
                return viewer
            except Exception as exc:
                print(f"py3Dmol rendering failed, using RDKit fallback: {exc}")

        draw_mol = Chem.RemoveHs(mol)
        AllChem.Compute2DCoords(draw_mol)
        img = molecule_to_image(draw_mol, size=(400, 400), color_scheme="cpk")

        fig, ax = plt.subplots(figsize=(6, 6), dpi=100)
        ax.imshow(img)
        ax.axis("off")
        ax.set_title(
            f"3D-optimized {force_field.upper()} static projection\nSMILES: {smiles}",
            fontsize=10,
        )

        plt.tight_layout()
        plt.show()
        return None
    
    except Exception as e:
        print(f"Error generating 3D structure: {e}")


# ==========================================================
# Molecule Integration with Existing Plots
# ==========================================================


def add_molecules_to_plot(
    ax: plt.Axes,
    smiles_list: List[str],
    coordinates: np.ndarray,
    mol_size: float = 0.1,
    color_scheme: str = "none",
    molecule_images: Optional[Union[List[np.ndarray], Dict[Any, np.ndarray], pd.DataFrame]] = None,
    image_key_col: str = "smiles",
    image_col: str = "image",
    zoom: Optional[float] = None,
) -> None:
    """
    Add molecular structures to an existing matplotlib plot at specified coordinates.
    
    Overlays molecule images on a scatter plot or other visualization, useful
    for displaying molecules at their positions in PCA/UMAP/descriptor space.
    
    Args:
        ax: Matplotlib axes object to draw on.
        smiles_list: List of SMILES strings.
        coordinates: Nx2 array of (x, y) coordinates for each molecule.
        mol_size: Relative molecule size. Internally converted to OffsetImage zoom.
        color_scheme: Atom coloring: 'none', 'heatmap', 'discrete'.
        molecule_images: Optional pre-rendered images as list, dict, or DataFrame.
            This is useful when molecule images are generated once and reused as
            a plot layer.
        image_key_col: Key column for DataFrame image caches.
        image_col: Image column for DataFrame image caches.
        zoom: Explicit OffsetImage zoom. If None, derived from mol_size.
    """
    if len(smiles_list) != len(coordinates):
        raise ValueError("smiles_list and coordinates must have same length")
    
    image_lookup = _normalize_molecule_image_cache(
        molecule_images,
        smiles_list=smiles_list,
        image_key_col=image_key_col,
        image_col=image_col,
    )
    effective_zoom = zoom if zoom is not None else max(0.05, float(mol_size) * 2.4)

    for i, smiles in enumerate(smiles_list):
        x, y = coordinates[i]
        img_array = image_lookup.get(i)
        if img_array is None:
            img_array = image_lookup.get(smiles)
        if img_array is None:
            img_array = molecule_to_image(
                smiles,
                size=(220, 220),
                color_scheme=color_scheme,
                transparent_background=True,
            )
        if img_array is None:
            continue

        image = OffsetImage(
            img_array,
            alpha=0.95,
            zoom=effective_zoom,
            interpolation="lanczos",
        )
        box = AnnotationBbox(
            image,
            (x, y),
            frameon=False,
            pad=0.0,
            xycoords="data",
            box_alignment=(0.5, 0.5),
            zorder=10,
        )
        ax.add_artist(box)


def molecule_scatter_plot(
    smiles_list: List[str],
    x_coords: np.ndarray,
    y_coords: np.ndarray,
    values: Optional[np.ndarray] = None,
    mol_size: float = 0.12,
    cmap: str = "viridis",
    color_scheme: str = "none",
    molecule_images: Optional[Union[List[np.ndarray], Dict[Any, np.ndarray], pd.DataFrame]] = None,
    figsize: Tuple[int, int] = (12, 10),
) -> Tuple[plt.Figure, plt.Axes]:
    """
    Create scatter plot with molecules at specified coordinates.
    
    Combines molecular structures with coordinate-based positioning
    (e.g., from PCA, UMAP, or descriptor properties).
    
    Args:
        smiles_list: List of SMILES strings.
        x_coords: X-axis coordinates (e.g., PC1, UMAP1, descriptor1).
        y_coords: Y-axis coordinates (e.g., PC2, UMAP2, descriptor2).
        values: Optional values for background colormap (e.g., activity).
        mol_size: Size of molecule images.
        cmap: Matplotlib colormap name for background points.
        color_scheme: Molecule atom coloring: 'none', 'heatmap', 'discrete'.
        molecule_images: Optional pre-rendered image cache.
        figsize: Figure size (width, height).
    
    Returns:
        Tuple of (figure, axes) for further customization.
    """
    fig, ax = plt.subplots(figsize=figsize, dpi=100)
    
    # Plot background scatter
    if values is not None:
        scatter = ax.scatter(x_coords, y_coords, c=values, cmap=cmap, s=100, alpha=0.6)
        plt.colorbar(scatter, ax=ax, label="Property Value")
    else:
        ax.scatter(x_coords, y_coords, s=100, alpha=0.3, color="gray")
    
    # Overlay molecules
    coords = np.column_stack([x_coords, y_coords])
    add_molecules_to_plot(
        ax,
        smiles_list,
        coords,
        mol_size=mol_size,
        color_scheme=color_scheme,
        molecule_images=molecule_images,
    )
    
    ax.set_xlabel("Dimension 1", fontsize=12)
    ax.set_ylabel("Dimension 2", fontsize=12)
    ax.grid(True, alpha=0.3)
    
    return fig, ax


# ==========================================================
# Fingerprint Visualization
# ==========================================================


def fingerprint_heatmap(
    smiles_list: List[str],
    fingerprint_type: str = "morgan",
    radius: int = 2,
    n_bits: int = 2048,
    figsize: Tuple[int, int] = (14, 8),
) -> Tuple[plt.Figure, plt.Axes]:
    """
    Visualize fingerprints as a heatmap (molecules x bits).
    
    Generates fingerprints for a list of molecules and displays as a heatmap
    showing bit activation patterns across molecules.
    
    Args:
        smiles_list: List of SMILES strings.
        fingerprint_type: 'morgan' (circular) or 'maccs' (167 bits).
        radius: Radius for Morgan fingerprints (ignored for MACCS).
        n_bits: Number of bits (ignored for MACCS).
        figsize: Figure size (width, height).
    
    Returns:
        Tuple of (figure, axes).
    """
    from rdkit.Chem import MACCSkeys
    
    fingerprints = []
    valid_smiles = []
    
    for smiles in smiles_list:
        mol = _smiles_to_mol(smiles)
        if mol is not None:
            try:
                if fingerprint_type == "morgan":
                    fp = AllChem.GetMorganFingerprintAsBitVect(mol, radius, nBits=n_bits)
                elif fingerprint_type == "maccs":
                    fp = MACCSkeys.GenMACCSKeys(mol)
                else:
                    continue
                
                fingerprints.append(np.array(fp))
                valid_smiles.append(smiles)
            except Exception:
                continue
    
    if not fingerprints:
        print("No valid fingerprints generated")
        return None, None
    
    fp_array = np.array(fingerprints)
    
    fig, ax = plt.subplots(figsize=figsize, dpi=100)
    im = ax.imshow(fp_array, cmap="binary", aspect="auto")
    
    ax.set_ylabel("Molecule Index", fontsize=12)
    ax.set_xlabel("Fingerprint Bit", fontsize=12)
    ax.set_title(f"{fingerprint_type.upper()} Fingerprint Heatmap ({fp_array.shape[0]} molecules)",
                fontsize=12)
    
    plt.colorbar(im, ax=ax, label="Bit Active")
    plt.tight_layout()
    
    return fig, ax


def fingerprint_similarity_matrix(
    smiles_list: List[str],
    fingerprint_type: str = "morgan",
    radius: int = 2,
    n_bits: int = 2048,
    figsize: Tuple[int, int] = (10, 10),
) -> Tuple[plt.Figure, plt.Axes]:
    """
    Visualize Tanimoto similarity between molecules as a heatmap.
    
    Args:
        smiles_list: List of SMILES strings.
        fingerprint_type: 'morgan' or 'maccs'.
        radius: Radius for Morgan fingerprints.
        n_bits: Number of bits.
        figsize: Figure size (width, height).
    
    Returns:
        Tuple of (figure, axes).
    """
    from rdkit.Chem import MACCSkeys
    from rdkit.DataStructs import TanimotoSimilarity
    
    fingerprints = []
    valid_smiles = []
    
    for smiles in smiles_list:
        mol = _smiles_to_mol(smiles)
        if mol is not None:
            try:
                if fingerprint_type == "morgan":
                    fp = AllChem.GetMorganFingerprintAsBitVect(mol, radius, nBits=n_bits)
                elif fingerprint_type == "maccs":
                    fp = MACCSkeys.GenMACCSKeys(mol)
                else:
                    continue
                
                fingerprints.append(fp)
                valid_smiles.append(smiles)
            except Exception:
                continue
    
    if len(fingerprints) < 2:
        print("Need at least 2 valid molecules")
        return None, None
    
    # Compute similarity matrix
    n = len(fingerprints)
    sim_matrix = np.zeros((n, n))
    
    for i in range(n):
        for j in range(n):
            sim_matrix[i, j] = TanimotoSimilarity(fingerprints[i], fingerprints[j])
    
    fig, ax = plt.subplots(figsize=figsize, dpi=100)
    im = ax.imshow(sim_matrix, cmap="RdYlGn", vmin=0, vmax=1)
    
    ax.set_xticks(range(len(valid_smiles)))
    ax.set_yticks(range(len(valid_smiles)))
    ax.set_xticklabels([f"M{i}" for i in range(len(valid_smiles))], fontsize=8)
    ax.set_yticklabels([f"M{i}" for i in range(len(valid_smiles))], fontsize=8)
    
    ax.set_title(f"Tanimoto Similarity Matrix ({fingerprint_type.upper()})", fontsize=12)
    
    plt.colorbar(im, ax=ax, label="Similarity")
    plt.tight_layout()
    
    return fig, ax


# ==========================================================
# Descriptor Visualization
# ==========================================================


def visualize_descriptor_distribution(
    smiles_list: List[str],
    descriptors: List[str] = None,
    figsize: Tuple[int, int] = (14, 10),
) -> Tuple[plt.Figure, np.ndarray]:
    """
    Calculate and visualize distribution of molecular descriptors.
    
    Computes topological descriptors (MW, LogP, HBA, HBD, TPSA, RotBonds)
    for molecules and displays as histograms.
    
    Args:
        smiles_list: List of SMILES strings.
        descriptors: List of descriptor names. If None, use standard set.
        figsize: Figure size (width, height).
    
    Returns:
        Tuple of (figure, axes array).
    """
    if descriptors is None:
        descriptors = [
            "MW",
            "LogP",
            "HBA",
            "HBD",
            "TPSA",
            "RotBonds",
        ]
    
    descriptor_data = {desc: [] for desc in descriptors}
    
    for smiles in smiles_list:
        mol = _smiles_to_mol(smiles)
        if mol is not None:
            try:
                for desc in descriptors:
                    if desc == "MW":
                        descriptor_data[desc].append(Descriptors.MolWt(mol))
                    elif desc == "LogP":
                        descriptor_data[desc].append(Crippen.MolLogP(mol))
                    elif desc == "HBA":
                        descriptor_data[desc].append(Descriptors.NumHAcceptors(mol))
                    elif desc == "HBD":
                        descriptor_data[desc].append(Descriptors.NumHDonors(mol))
                    elif desc == "TPSA":
                        descriptor_data[desc].append(Descriptors.TPSA(mol))
                    elif desc == "RotBonds":
                        descriptor_data[desc].append(Descriptors.NumRotatableBonds(mol))
            except Exception:
                continue
    
    n_descriptors = len([d for d in descriptors if descriptor_data[d]])
    n_cols = 3
    n_rows = (n_descriptors + n_cols - 1) // n_cols
    
    fig, axes = plt.subplots(n_rows, n_cols, figsize=figsize, dpi=100)
    axes = axes.flatten()
    
    ax_idx = 0
    for desc in descriptors:
        if descriptor_data[desc]:
            ax = axes[ax_idx]
            ax.hist(descriptor_data[desc], bins=30, alpha=0.7, color="steelblue", edgecolor="black")
            ax.set_xlabel(desc, fontsize=10)
            ax.set_ylabel("Frequency", fontsize=10)
            ax.set_title(f"{desc} Distribution", fontsize=11)
            ax.grid(True, alpha=0.3)
            ax_idx += 1
    
    # Hide unused subplots
    for idx in range(ax_idx, len(axes)):
        axes[idx].set_visible(False)
    
    plt.tight_layout()
    return fig, axes


def plot_sas_map(
    pairs_df: pd.DataFrame,
    similarity_threshold: float = 0.8,
    cliff_delta: float = 2.0,
    ax: Optional[Axes] = None,
    highlight_mmp: bool = True,
) -> Tuple[Figure, Axes]:
    """Plot a structure-activity similarity map from a calculated pair table.

    Args:
        pairs_df: Pair table with similarity and delta-pActivity columns.
        similarity_threshold: Vertical boundary between low and high similarity.
        cliff_delta: Horizontal activity-cliff boundary.
        ax: Optional matplotlib axes.
        highlight_mmp: Draw matched molecular pairs with distinct markers.

    Returns:
        Matplotlib figure and axes.
    """
    if ax is None:
        fig, ax = plt.subplots(figsize=(7, 5))
    else:
        fig = ax.figure
    classes = pairs_df.get("pair_class", pd.Series("pair", index=pairs_df.index))
    palette = {"cliff": "#c44e52", "confirmed_cliff": "#c44e52", "intermediate": "#dd8452", "noncliff": "#4c72b0", "confirmed_noncliff": "#4c72b0"}
    colors = classes.map(palette).fillna("#777777")
    ax.scatter(pairs_df["similarity"], pairs_df["delta_pactivity"], c=colors, alpha=0.7, s=28)
    if highlight_mmp and "is_mmp" in pairs_df:
        mmp = pairs_df[pairs_df["is_mmp"]]
        ax.scatter(mmp["similarity"], mmp["delta_pactivity"], facecolors="none", edgecolors="black", s=70, label="MMP")
    ax.axvline(similarity_threshold, color="black", linestyle="--", linewidth=1)
    ax.axhline(cliff_delta, color="black", linestyle="--", linewidth=1)
    ax.set(xlabel="Tanimoto similarity", ylabel="|Δ pActivity|", title="Structure-activity similarity map")
    ax.text(0.02, 0.02, "scaffold hopping", transform=ax.transAxes)
    ax.text(0.72, 0.02, "smooth", transform=ax.transAxes)
    ax.text(0.72, 0.94, "activity cliff", transform=ax.transAxes, va="top")
    ax.text(0.02, 0.94, "uncertain", transform=ax.transAxes, va="top")
    if highlight_mmp and "is_mmp" in pairs_df and pairs_df["is_mmp"].any():
        ax.legend()
    return fig, ax


def plot_activity_cliff_distribution(
    pairs_df: pd.DataFrame,
    noncliff_delta: float = 1.0,
    cliff_delta: float = 2.0,
    bins: int = 30,
    ax: Optional[Axes] = None,
) -> Tuple[Figure, Axes]:
    """Plot the distribution of exact pair activity differences.

    Args:
        pairs_df: Activity-cliff pair table.
        noncliff_delta: Noncliff threshold shown on the plot.
        cliff_delta: Cliff threshold shown on the plot.
        bins: Histogram bin count.
        ax: Optional matplotlib axes.

    Returns:
        Matplotlib figure and axes.
    """
    if ax is None:
        fig, ax = plt.subplots(figsize=(7, 4))
    else:
        fig = ax.figure
    values = pd.to_numeric(pairs_df["delta_pactivity"], errors="coerce").dropna()
    ax.hist(values, bins=bins, color="#4c72b0", alpha=0.75, edgecolor="white")
    ax.axvline(noncliff_delta, color="#55a868", linestyle="--", label="noncliff threshold")
    ax.axvline(cliff_delta, color="#c44e52", linestyle="--", label="cliff threshold")
    ax.set(xlabel="|Δ pActivity|", ylabel="Pair count", title="Activity-difference distribution")
    ax.legend()
    return fig, ax


def plot_activity_cliff_generators(
    compounds_df: pd.DataFrame,
    top_n: int = 20,
    ax: Optional[Axes] = None,
) -> Tuple[Figure, Axes]:
    """Rank compounds by cliff degree while displaying cliff fraction.

    Args:
        compounds_df: Compound summary table.
        top_n: Maximum compounds shown.
        ax: Optional matplotlib axes.

    Returns:
        Matplotlib figure and axes.
    """
    required = {"compound_id", "cliff_degree", "cliff_fraction"}
    if missing := required.difference(compounds_df.columns):
        raise ValueError(f"Missing generator columns: {sorted(missing)}")
    ranked = compounds_df.sort_values(["cliff_degree", "cliff_fraction"], ascending=False).head(top_n)
    if ax is None:
        fig, ax = plt.subplots(figsize=(8, max(3, 0.35 * len(ranked))))
    else:
        fig = ax.figure
    bars = ax.barh(ranked["compound_id"].astype(str), ranked["cliff_degree"], color="#c44e52")
    ax.invert_yaxis()
    for bar, fraction in zip(bars, ranked["cliff_fraction"]):
        ax.text(bar.get_width(), bar.get_y() + bar.get_height() / 2, f" {fraction:.2f}", va="center")
    ax.set(xlabel="Cliff degree (labels show cliff fraction)", ylabel="Compound", title="Activity-cliff generators")
    return fig, ax


def plot_activity_cliff_pair_grid(
    pairs_df: pd.DataFrame,
    max_pairs: int = 12,
    sort_by: str = "sali",
) -> Tuple[Figure, Axes]:
    """Draw selected activity-cliff pairs with stereochemistry and pair metrics.

    Args:
        pairs_df: Pair table with isomeric SMILES and pair statistics.
        max_pairs: Explicit maximum number of pairs drawn.
        sort_by: Column used to rank pairs before drawing.

    Returns:
        Matplotlib figure and axes containing the RDKit grid image.
    """
    if max_pairs < 1 or max_pairs > 30:
        raise ValueError("max_pairs must be between 1 and 30.")
    selected = pairs_df.sort_values(sort_by, ascending=False, na_position="last").head(max_pairs)
    mols = []
    legends = []
    for _, row in selected.iterrows():
        mols.extend([Chem.MolFromSmiles(row["canonical_isomeric_smiles_1"]), Chem.MolFromSmiles(row["canonical_isomeric_smiles_2"])])
        text = f"Δ={row.get('delta_pactivity', np.nan):.2f}  T={row.get('similarity', np.nan):.2f}  SALI={row.get('sali', np.nan):.2f}"
        legends.extend([f"{row['compound_id_1']}\n{text}", f"{row['compound_id_2']}\n{row.get('mmp_transformation', '')}"])
    image = Draw.MolsToGridImage(mols, molsPerRow=4, subImgSize=(260, 220), legends=legends)
    fig, ax = plt.subplots(figsize=(10, max(3, 2.7 * int(np.ceil(len(mols) / 4)))))
    ax.imshow(image)
    ax.axis("off")
    return fig, ax


def plot_sali_heatmap(
    pairs_df: pd.DataFrame,
    max_compounds: int = 50,
    ax: Optional[Axes] = None,
) -> Tuple[Figure, Axes]:
    """Plot a dense SALI heatmap only for an explicitly small compound set.

    Args:
        pairs_df: Pair table containing identifiers and SALI.
        max_compounds: Maximum unique compounds allowed.
        ax: Optional matplotlib axes.

    Returns:
        Matplotlib figure and axes.
    """
    compound_ids = sorted(set(pairs_df["compound_id_1"]) | set(pairs_df["compound_id_2"]), key=str)
    if len(compound_ids) > max_compounds:
        raise ValueError(f"SALI heatmap has {len(compound_ids)} compounds; max_compounds={max_compounds}.")
    matrix = pd.DataFrame(np.nan, index=compound_ids, columns=compound_ids, dtype=float)
    for _, row in pairs_df.iterrows():
        matrix.loc[row["compound_id_1"], row["compound_id_2"]] = row["sali"]
        matrix.loc[row["compound_id_2"], row["compound_id_1"]] = row["sali"]
    if ax is None:
        fig, ax = plt.subplots(figsize=(max(5, 0.35 * len(compound_ids)), max(4, 0.35 * len(compound_ids))))
    else:
        fig = ax.figure
    sns.heatmap(matrix, cmap="magma", ax=ax, mask=matrix.isna(), square=True)
    ax.set_title("SALI heatmap (undefined values remain masked)")
    return fig, ax


def plot_cliff_aware_model_performance(
    metrics: Dict[str, Any],
    ax: Optional[Axes] = None,
) -> Tuple[Figure, Axes]:
    """Compare global and cliff-compound prediction errors.

    Args:
        metrics: Metric dictionary from ``evaluate_activity_cliff_predictions``.
        ax: Optional matplotlib axes.

    Returns:
        Matplotlib figure and axes.
    """
    if ax is None:
        fig, ax = plt.subplots(figsize=(7, 4))
    else:
        fig = ax.figure
    names = ["MAE global", "MAE cliff", "RMSE global", "RMSE cliff"]
    values = [metrics.get("mae_global"), metrics.get("mae_cliff_compounds"), metrics.get("rmse_global"), metrics.get("rmse_cliff_compounds")]
    ax.bar(names, values, color=["#4c72b0", "#c44e52", "#4c72b0", "#c44e52"])
    ax.set(ylabel="pActivity error", title=f"Cliff-aware performance (precision={metrics.get('precision', np.nan):.2f}, sensitivity={metrics.get('sensitivity', np.nan):.2f})")
    ax.tick_params(axis="x", rotation=20)
    return fig, ax


def plot_split_landscape_diagnostics(
    diagnostics_df: pd.DataFrame,
    ax: Optional[Axes] = None,
) -> Tuple[Figure, Axes]:
    """Plot available cliff prevalence and structural coverage by split.

    Args:
        diagnostics_df: One row per split with diagnostic metric columns.
        ax: Optional matplotlib axes.

    Returns:
        Matplotlib figure and axes.
    """
    metric_columns = [
        column
        for column in ["train_cliff_prevalence", "test_cliff_prevalence", "unseen_test_scaffold_fraction", "unseen_test_mmp_core_fraction"]
        if column in diagnostics_df.columns
    ]
    if not metric_columns:
        raise ValueError("No supported split diagnostic columns were provided.")
    plot_data = diagnostics_df.set_index("split") if "split" in diagnostics_df.columns else diagnostics_df
    if ax is None:
        fig, ax = plt.subplots(figsize=(8, 4))
    else:
        fig = ax.figure
    plot_data[metric_columns].plot(kind="bar", ax=ax)
    ax.set(ylabel="Fraction", title="Activity-cliff split diagnostics")
    ax.legend(title="Diagnostic")
    return fig, ax


def descriptor_heatmap(
    smiles_list: List[str],
    descriptors: List[str] = None,
    normalize: bool = True,
    figsize: Tuple[int, int] = (12, 8),
) -> Tuple[plt.Figure, plt.Axes]:
    """
    Visualize descriptor values as a heatmap (molecules x descriptors).
    
    Args:
        smiles_list: List of SMILES strings.
        descriptors: List of descriptor names. If None, use standard set.
        normalize: If True, normalize each descriptor to [0, 1].
        figsize: Figure size (width, height).
    
    Returns:
        Tuple of (figure, axes).
    """
    if descriptors is None:
        descriptors = [
            "MW",
            "LogP",
            "HBA",
            "HBD",
            "TPSA",
            "RotBonds",
        ]
    
    descriptor_matrix = []
    valid_smiles = []
    
    for smiles in smiles_list:
        mol = _smiles_to_mol(smiles)
        if mol is not None:
            try:
                row = []
                for desc in descriptors:
                    if desc == "MW":
                        row.append(Descriptors.MolWt(mol))
                    elif desc == "LogP":
                        row.append(Crippen.MolLogP(mol))
                    elif desc == "HBA":
                        row.append(Descriptors.NumHAcceptors(mol))
                    elif desc == "HBD":
                        row.append(Descriptors.NumHDonors(mol))
                    elif desc == "TPSA":
                        row.append(Descriptors.TPSA(mol))
                    elif desc == "RotBonds":
                        row.append(Descriptors.NumRotatableBonds(mol))
                
                descriptor_matrix.append(row)
                valid_smiles.append(smiles)
            except Exception:
                continue
    
    if not descriptor_matrix:
        print("No valid molecules found")
        return None, None
    
    desc_array = np.array(descriptor_matrix)
    
    if normalize:
        desc_min = desc_array.min(axis=0)
        desc_max = desc_array.max(axis=0)
        desc_range = desc_max - desc_min
        desc_range[desc_range == 0] = 1.0
        desc_array = (desc_array - desc_min) / desc_range
    
    fig, ax = plt.subplots(figsize=figsize, dpi=100)
    im = ax.imshow(desc_array, cmap="RdYlBu_r", aspect="auto")
    
    ax.set_xticks(range(len(descriptors)))
    ax.set_yticks(range(len(valid_smiles)))
    ax.set_xticklabels(descriptors, fontsize=10)
    ax.set_yticklabels([f"M{i}" for i in range(len(valid_smiles))], fontsize=8)
    
    ax.set_title(f"Descriptor Heatmap ({len(valid_smiles)} molecules)", fontsize=12)
    
    plt.colorbar(im, ax=ax, label="Normalized Value" if normalize else "Value")
    plt.tight_layout()
    
    return fig, ax


# ==========================================================
# SMARTS-based Visualization
# ==========================================================


def highlight_smarts_pattern(
    smiles: str,
    smarts_list: List[Tuple[str, str]] = None,
    figsize: Tuple[int, int] = (6, 6),
) -> None:
    """
    Display molecule with SMARTS pattern matches highlighted.
    
    Highlights substructures matching SMARTS patterns on the molecule structure.
    Useful for identifying functional groups or structural features.
    
    Args:
        smiles: SMILES string.
        smarts_list: List of tuples (smarts_pattern, label) to highlight.
                    If None, highlights common functional groups.
        figsize: Figure size (width, height).
    """
    if smarts_list is None:
        smarts_list = [
            ("[#8]", "Oxygen"),
            ("[#7]", "Nitrogen"),
            ("[#16]", "Sulfur"),
            ("[#17]", "Chlorine"),
        ]
    
    mol = _smiles_to_mol(smiles)
    if mol is None:
        print(f"Invalid SMILES: {smiles}")
        return
    
    try:
        AllChem.Compute2DCoords(mol)
        
        highlight_atoms = []
        highlight_bonds = []
        atom_colors = {}
        bond_colors = {}
        
        colors_palette = [
            (1.0, 0.0, 0.0),
            (0.0, 0.0, 1.0),
            (0.0, 1.0, 0.0),
            (1.0, 1.0, 0.0),
            (1.0, 0.0, 1.0),
            (0.0, 1.0, 1.0),
        ]
        
        for pattern_idx, (smarts, label) in enumerate(smarts_list):
            pattern = Chem.MolFromSmarts(smarts)
            if pattern is not None:
                matches = mol.GetSubstructMatches(pattern)
                color = colors_palette[pattern_idx % len(colors_palette)]
                
                for match in matches:
                    for atom_idx in match:
                        highlight_atoms.append(atom_idx)
                        atom_colors[atom_idx] = color

                    match_atoms = set(match)
                    for bond in mol.GetBonds():
                        if (
                            bond.GetBeginAtomIdx() in match_atoms
                            and bond.GetEndAtomIdx() in match_atoms
                        ):
                            highlight_bonds.append(bond.GetIdx())
                            bond_colors[bond.GetIdx()] = color
        
        img = Draw.MolToImage(
            mol,
            size=(400, 400),
            highlightAtoms=list(set(highlight_atoms)),
            highlightBonds=highlight_bonds,
            highlightAtomColors=atom_colors,
            highlightBondColors=bond_colors,
        )
        
        fig, ax = plt.subplots(figsize=figsize, dpi=100)
        ax.imshow(np.array(img))
        ax.axis("off")
        
        # Create legend
        handles = []
        for pattern_idx, (smarts, label) in enumerate(smarts_list):
            color = colors_palette[pattern_idx % len(colors_palette)]
            handles.append(
                mpatches.Patch(
                    color=color,
                    label=f"{label} ({smarts})",
                )
            )
        
        ax.legend(handles=handles, loc="upper left", fontsize=9)
        ax.set_title(f"SMARTS Highlighting: {smiles}", fontsize=10, wrap=True)
        
        plt.tight_layout()
        plt.show()
    
    except Exception as e:
        print(f"Error highlighting SMARTS patterns: {e}")


def smarts_occurrence_heatmap(
    smiles_list: List[str],
    smarts_patterns: List[Tuple[str, str]] = None,
    figsize: Tuple[int, int] = (12, 8),
) -> Tuple[plt.Figure, plt.Axes]:
    """
    Visualize SMARTS pattern occurrences across molecules as a heatmap.
    
    Args:
        smiles_list: List of SMILES strings.
        smarts_patterns: List of (smarts_pattern, label) tuples.
                        If None, uses common functional groups.
        figsize: Figure size (width, height).
    
    Returns:
        Tuple of (figure, axes).
    """
    if smarts_patterns is None:
        smarts_patterns = [
            ("[CX3]=[OX1]", "Carbonyl"),
            ("[NX3,NX4][CX4][CX4][NX3,NX4]", "Secondary Amine"),
            ("[#8][CX4][#8]", "Ether"),
            ("c1ccccc1", "Benzene"),
            ("[SX2H]", "Thiol"),
        ]
    
    occurrence_matrix = []
    valid_smiles = []
    
    for smiles in smiles_list:
        mol = _smiles_to_mol(smiles)
        if mol is not None:
            try:
                row = []
                for smarts, _ in smarts_patterns:
                    pattern = Chem.MolFromSmarts(smarts)
                    if pattern is not None:
                        matches = mol.GetSubstructMatches(pattern)
                        row.append(len(matches))
                    else:
                        row.append(0)
                
                occurrence_matrix.append(row)
                valid_smiles.append(smiles)
            except Exception:
                continue
    
    if not occurrence_matrix:
        print("No valid molecules found")
        return None, None
    
    occ_array = np.array(occurrence_matrix)
    
    fig, ax = plt.subplots(figsize=figsize, dpi=100)
    im = ax.imshow(occ_array, cmap="YlOrRd", aspect="auto")
    
    ax.set_xticks(range(len(smarts_patterns)))
    ax.set_yticks(range(len(valid_smiles)))
    ax.set_xticklabels([label for _, label in smarts_patterns], fontsize=10, rotation=45)
    ax.set_yticklabels([f"M{i}" for i in range(len(valid_smiles))], fontsize=8)
    
    ax.set_title(f"SMARTS Pattern Occurrence ({len(valid_smiles)} molecules)", fontsize=12)
    
    plt.colorbar(im, ax=ax, label="Count")
    plt.tight_layout()
    
    return fig, ax


# ==========================================================
# Global Configuration and Defaults
# ==========================================================

PLOT_DEFAULTS = {
    "figsize": {
        "small": (8, 5),
        "medium": (12, 6),
        "large": (15, 8),
        "wide": (16, 5),
        "molecules": (14, 10),
        "residuals": (15, 5),
        "training": (10, 4),
        "comparison": (12, 6),
    },
    "dpi": {
        "display": 100,
        "save": 300,
    },
    "colors": {
        "train": "gray",
        "test": "darkblue",
        "inside_ad": "steelblue",
        "outside_ad": "red",
        "before": "#2E86AB",
        "after": "#54A24B",
    },
    "alphas": {
        "train": 0.5,
        "test": 0.7,
        "background": 0.3,
        "line": 0.8,
    },
    "marker_sizes": {
        "train": 20,
        "test": 50,
        "default": 30,
    },
    "palettes": {
        "importance": "viridis",
        "heatmap": "RdYlBu_r",
        "patterns": "YlOrRd",
        "confusion": "cividis",
    },
}


# ==========================================================
# Training and Model Evaluation Visualization
# ==========================================================


def plot_training_history(
    history: Dict[str, List[float]],
    metrics: Optional[List[str]] = None,
    figsize: Optional[Tuple[int, int]] = None,
    save_path: Optional[str] = None,
) -> Tuple[Figure, np.ndarray]:
    """
    Plot training history with train/validation curves.
    
    Automates visualization of training metrics across epochs,
    typically used for deep learning models.
    
    Args:
        history: Dictionary with keys like 'train_loss', 'val_loss', 'train_acc', 'val_acc'.
                 Values should be lists of floats (one per epoch).
        metrics: List of metric names to plot (defaults to all keys in history).
                 For each metric, both 'train_metric' and 'val_metric' should exist.
        figsize: Figure size. Defaults to (12, 4) for 2 metrics, (12, 6) for more.
        save_path: Optional path to save the figure.
    
    Returns:
        Tuple of (figure, axes array).
    """
    if metrics is None:
        train_keys = [k for k in history.keys() if "train" in k.lower()]
        metrics = [k.replace("train_", "").replace("train", "") for k in train_keys]
        metrics = [m.strip("_") for m in metrics if m]
        if not metrics:
            metrics = ["loss"]
    
    n_metrics = len(metrics)
    if figsize is None:
        figsize = (12, 4) if n_metrics <= 2 else (12, 6)
    
    fig, axes = plt.subplots(1, n_metrics, figsize=figsize, dpi=100)
    if n_metrics == 1:
        axes = np.array([axes])
    
    for idx, metric in enumerate(metrics):
        ax = axes[idx]
        
        train_key = f"train_{metric}"
        val_key = f"val_{metric}"
        
        if train_key in history:
            ax.plot(
                history[train_key],
                label="Train",
                linewidth=2,
                alpha=PLOT_DEFAULTS["alphas"]["line"],
                color=PLOT_DEFAULTS["colors"]["train"],
            )
        
        if val_key in history:
            ax.plot(
                history[val_key],
                label="Validation",
                linewidth=2,
                alpha=PLOT_DEFAULTS["alphas"]["line"],
                color=PLOT_DEFAULTS["colors"]["test"],
            )
        
        ax.set_xlabel("Epoch", fontweight="bold")
        ax.set_ylabel(metric.capitalize(), fontweight="bold")
        ax.set_title(f"Training History - {metric.capitalize()}", fontweight="bold")
        ax.legend()
        ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=PLOT_DEFAULTS["dpi"]["save"])
    
    return fig, axes


def plot_residuals_analysis(
    y_actual_train: np.ndarray,
    y_pred_train: np.ndarray,
    y_actual_test: np.ndarray,
    y_pred_test: np.ndarray,
    figsize: Optional[Tuple[int, int]] = None,
    save_path: Optional[str] = None,
) -> Tuple[Figure, np.ndarray]:
    """
    Create a comprehensive residuals analysis with three subplots.
    
    Visualizes predicted vs actual, residuals vs predicted, and
    residuals distribution for both train and test sets.
    
    Args:
        y_actual_train: Training set actual values.
        y_pred_train: Training set predicted values.
        y_actual_test: Test set actual values.
        y_pred_test: Test set predicted values.
        figsize: Figure size. Defaults to (15, 5).
        save_path: Optional path to save the figure.
    
    Returns:
        Tuple of (figure, axes array).
    """
    if figsize is None:
        figsize = PLOT_DEFAULTS["figsize"]["residuals"]

    fig, axes = plt.subplots(1, 3, figsize=figsize, dpi=100)

    residuals_train = y_actual_train - y_pred_train
    residuals_test = y_actual_test - y_pred_test

    # [0] Predicted vs Actual
    y_min = min(y_actual_train.min(), y_actual_test.min())
    y_max = max(y_actual_train.max(), y_actual_test.max())

    axes[0].scatter(
        y_actual_train, y_pred_train,
        alpha=PLOT_DEFAULTS["alphas"]["train"],
        s=PLOT_DEFAULTS["marker_sizes"]["train"],
        c=PLOT_DEFAULTS["colors"]["train"],
        label="Train",
    )
    axes[0].scatter(
        y_actual_test, y_pred_test,
        alpha=PLOT_DEFAULTS["alphas"]["test"],
        s=PLOT_DEFAULTS["marker_sizes"]["test"],
        c=PLOT_DEFAULTS["colors"]["test"],
        edgecolors="black",
        linewidth=0.5,
        label="Test",
    )
    axes[0].plot([y_min, y_max], [y_min, y_max], "k--", lw=2, label="Perfect Prediction")
    axes[0].set_xlabel("Actual", fontweight="bold")
    axes[0].set_ylabel("Predicted", fontweight="bold")
    axes[0].set_title("Predicted vs Actual", fontweight="bold")
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    # [1] Residuals vs Predicted
    axes[1].scatter(
        y_pred_train, residuals_train,
        alpha=PLOT_DEFAULTS["alphas"]["train"],
        s=PLOT_DEFAULTS["marker_sizes"]["train"],
        c=PLOT_DEFAULTS["colors"]["train"],
        label="Train",
    )
    axes[1].scatter(
        y_pred_test, residuals_test,
        alpha=PLOT_DEFAULTS["alphas"]["test"],
        s=PLOT_DEFAULTS["marker_sizes"]["test"],
        c=PLOT_DEFAULTS["colors"]["test"],
        edgecolors="black",
        linewidth=0.5,
        label="Test",
    )
    axes[1].axhline(y=0, color="red", linestyle="--", lw=2, label="Zero Error")
    axes[1].set_xlabel("Predicted", fontweight="bold")
    axes[1].set_ylabel("Residuals", fontweight="bold")
    axes[1].set_title("Residuals vs Predicted", fontweight="bold")
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    # [2] Residuals Distribution
    axes[2].hist(
        residuals_test,
        bins=30,
        alpha=0.7,
        color=PLOT_DEFAULTS["colors"]["test"],
        edgecolor="black",
        label="Test Residuals",
    )

    residuals_mean = residuals_test.mean()
    residuals_std = residuals_test.std()

    axes[2].axvline(residuals_mean, color="green", linestyle="--", lw=2, label="Mean")
    axes[2].axvline(
        residuals_mean + residuals_std, color="orange", linestyle="--", lw=2, label="+1 Std"
    )
    axes[2].axvline(
        residuals_mean - residuals_std, color="orange", linestyle="--", lw=2, label="-1 Std"
    )

    axes[2].set_xlabel("Residuals", fontweight="bold")
    axes[2].set_ylabel("Frequency", fontweight="bold")
    axes[2].set_title("Residuals Distribution", fontweight="bold")
    axes[2].legend()
    axes[2].grid(True, alpha=0.3, axis="y")

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=PLOT_DEFAULTS["dpi"]["save"])

    return fig, axes


# ------------------------------------------------------------
# Grilla NxM de Predicted vs Experimental (Test set)
# ------------------------------------------------------------
def plot_predicted_vs_experimental_grid(
    trained_models: Dict[str, Dict[str, Any]], 
    X_test: pd.DataFrame, 
    y_test: pd.Series, 
    figsize: Tuple[int, int] = None, 
    save_path: str = None, 
    manage_nan: str = "median"
) -> None:
    """
    Plot predictions vs experimental values in a grid for multiple models.
    
    Parameters:
    -----------
    trained_models : Dict[str, Dict[str, Any]]
        Dictionary with model names and model info (must include 'model' and optionally 'selected_features')
        
    X_test : pd.DataFrame
        Test feature matrix
        
    y_test : pd.Series or np.array
        Test target values
        
    figsize : Tuple[int, int], optional
        Figure size. If None, auto-calculated based on number of models
        
    save_path : str, optional
        Path to save the figure
        
    manage_nan : str, default='median'
        Strategy for handling NaNs: 'median', 'mean', 'drop', 'forward_fill'
    """
    import matplotlib.pyplot as plt
    from sklearn.metrics import r2_score
    
    # ─────────────────────────────────────────────────────────────
    # Helper function to handle NaNs
    # ─────────────────────────────────────────────────────────────
    def _handle_nans(X_data, strategy="median"):
        """Handle NaN values in data according to strategy."""
        X_clean = X_data.copy()
        
        if strategy == "median":
            return X_clean.fillna(X_clean.median())
        elif strategy == "mean":
            return X_clean.fillna(X_clean.mean())
        elif strategy == "forward_fill":
            return X_clean.fillna(method="ffill").fillna(method="bfill")
        elif strategy == "drop":
            return X_clean.dropna()
        else:
            raise ValueError(f"Unknown NaN handling strategy: {strategy}")
    
    # ─────────────────────────────────────────────────────────────
    # Helper function for dot colors
    # ─────────────────────────────────────────────────────────────
    def _dot_color(alpha):
        """Return RGBA color with adjustable alpha."""
        return (0.2, 0.4, 0.6, alpha)
    
    # ─────────────────────────────────────────────────────────────
    # Make a copy to avoid modifying original
    # ─────────────────────────────────────────────────────────────
    X_test_copy = X_test.copy()
    models = list(trained_models.keys())
    n_models = len(models)

    # ═════════════════════════════════════════════════════════════
    # PLOT 1: Predictions vs Experimental
    # ═════════════════════════════════════════════════════════════
    
    n_cols = 3  # adjustable
    n_rows = int((n_models + n_cols - 1) / n_cols)

    fig, axes = plt.subplots(
        n_rows,
        n_cols,
        figsize=figsize or (3 * n_cols, 3 * n_rows),
        squeeze=False,
        sharex=True,
        sharey=True,
        dpi=120,
    )

    axes = axes.flatten()

    for ax, model_name in zip(axes, models):
        try:
            model_info = trained_models[model_name]
            model = model_info["model"]
            features = model_info.get("selected_features", None)

            # Select and clean features
            if features is not None:
                X_plot = X_test_copy[features].copy()
            else:
                X_plot = X_test_copy.copy()
            
            # Handle NaNs
            X_plot = _handle_nans(X_plot, strategy=manage_nan)
            
            # Ensure consistency after NaN handling
            if X_plot.isna().sum().sum() > 0:
                # If still NaNs, drop rows
                X_plot = X_plot.dropna()
                # Get corresponding y_test values
                y_true_subset = y_test.iloc[X_plot.index] if hasattr(y_test, 'iloc') else y_test
            else:
                y_true_subset = y_test

            # Prediction
            y_pred = model.predict(X_plot)
            y_true = y_true_subset.values if hasattr(y_true_subset, "values") else y_true_subset

            # Metric
            r2 = r2_score(y_true, y_pred)

            # Common limits
            lim_min = min(y_true.min(), y_pred.min())
            lim_max = max(y_true.max(), y_pred.max())
            margin = (lim_max - lim_min) * 0.05
            lim_min -= margin
            lim_max += margin

            # Scatter plot
            ax.scatter(
                y_true,
                y_pred,
                color=_dot_color(0.9),
                alpha=0.75,
                edgecolor="white",
                s=15,
            )

            # Identity line
            ax.plot(
                [lim_min, lim_max],
                [lim_min, lim_max],
                "r--",
                lw=2,
                label="Perfect prediction"
            )

            ax.set_title(f"{model_name.upper()}\nTest R² = {r2:.3f}")
            ax.set_xlabel("Experimental")
            ax.set_ylabel("Predicted")
            ax.set_aspect("equal", adjustable="box")
            ax.grid(alpha=0.3)
            ax.set_xlim(lim_min, lim_max)
            ax.set_ylim(lim_min, lim_max)
            
        except Exception as e:
            ax.text(0.5, 0.5, f"Error: {str(e)[:30]}", 
                   ha='center', va='center', transform=ax.transAxes)
            ax.set_title(f"{model_name.upper()}\n[ERROR]")

    # Turn off empty axes
    for ax in axes[n_models:]:
        ax.axis("off")

    plt.tight_layout()
    if save_path:
        plt.savefig(f"{save_path}_pred_vs_exp.png", dpi=300, bbox_inches='tight')
    plt.show()


    # ═════════════════════════════════════════════════════════════
    # PLOT 2: Residuals vs Predicted
    # ═════════════════════════════════════════════════════════════
    
    n_cols = 3
    n_rows = int((n_models + n_cols - 1) / n_cols)

    fig, axes = plt.subplots(
        n_rows,
        n_cols,
        figsize=figsize or (3 * n_cols, 2 * n_rows),
        squeeze=False,
        sharex=False,
        sharey=False,
        dpi=120,
    )

    axes = axes.flatten()

    for ax, model_name in zip(axes, models):
        try:
            model_info = trained_models[model_name]
            model = model_info["model"]
            features = model_info.get("selected_features", None)

            # Select and clean features
            if features is not None:
                X_plot = X_test_copy[features].copy()
            else:
                X_plot = X_test_copy.copy()
            
            # Handle NaNs
            X_plot = _handle_nans(X_plot, strategy=manage_nan)
            
            # Ensure consistency after NaN handling
            if X_plot.isna().sum().sum() > 0:
                X_plot = X_plot.dropna()
                y_true_subset = y_test.iloc[X_plot.index] if hasattr(y_test, 'iloc') else y_test
            else:
                y_true_subset = y_test

            # Prediction and residuals
            y_pred = model.predict(X_plot)
            y_true = y_true_subset.values if hasattr(y_true_subset, "values") else y_true_subset
            residuals = y_true - y_pred

            # Scatter residuals vs predicted
            ax.scatter(
                y_pred,
                residuals,
                color=_dot_color(0.9),
                alpha=0.75,
                edgecolor="white",
                s=15,
            )

            # Zero error line
            ax.axhline(0.0, color="red", linestyle="--", lw=2, label="Zero error")

            ax.set_title(model_name.upper())
            ax.set_xlabel("Predicted")
            ax.set_ylabel("Residuals")
            ax.grid(alpha=0.3)
            
        except Exception as e:
            ax.text(0.5, 0.5, f"Error: {str(e)[:30]}", 
                   ha='center', va='center', transform=ax.transAxes)
            ax.set_title(f"{model_name.upper()}\n[ERROR]")

    # Turn off empty axes
    for ax in axes[n_models:]:
        ax.axis("off")

    plt.tight_layout()
    if save_path:
        plt.savefig(f"{save_path}_residuals_vs_pred.png", dpi=300, bbox_inches='tight')
    plt.show()


    # ═════════════════════════════════════════════════════════════
    # PLOT 3: Residuals Histogram
    # ═════════════════════════════════════════════════════════════
    
    n_cols = 3
    n_rows = int((n_models + n_cols - 1) / n_cols)

    fig, axes = plt.subplots(
        n_rows,
        n_cols,
        figsize=figsize or (3 * n_cols, 2 * n_rows),
        squeeze=False,
        sharex=False,
        sharey=False,
        dpi=120,
    )

    axes = axes.flatten()

    for ax, model_name in zip(axes, models):
        try:
            model_info = trained_models[model_name]
            model = model_info["model"]
            features = model_info.get("selected_features", None)

            # Select and clean features
            if features is not None:
                X_plot = X_test_copy[features].copy()
            else:
                X_plot = X_test_copy.copy()
            
            # Handle NaNs
            X_plot = _handle_nans(X_plot, strategy=manage_nan)
            
            # Ensure consistency after NaN handling
            if X_plot.isna().sum().sum() > 0:
                X_plot = X_plot.dropna()
                y_true_subset = y_test.iloc[X_plot.index] if hasattr(y_test, 'iloc') else y_test
            else:
                y_true_subset = y_test

            # Prediction and residuals
            y_pred = model.predict(X_plot)
            y_true = y_true_subset.values if hasattr(y_true_subset, "values") else y_true_subset
            residuals = y_true - y_pred

            # Statistics
            mean_r = residuals.mean()
            std_r = residuals.std()

            # Histogram
            ax.hist(
                residuals,
                bins=15,
                color=_dot_color(0.9),
                alpha=0.75,
                edgecolor=_dot_color(0.7),
            )

            # Reference lines
            ax.axvline(0.0, color="red", linestyle="--", lw=2, label="Zero")
            ax.axvline(mean_r, color=_dot_color(0.9), linestyle="--", lw=2, label=f"Mean={mean_r:.2f}")
            ax.axvline(mean_r + std_r, color=_dot_color(0.7), linestyle="--", lw=1.5, alpha=0.7)
            ax.axvline(mean_r - std_r, color=_dot_color(0.7), linestyle="--", lw=1.5, alpha=0.7, label=f"±Std={std_r:.2f}")

            ax.set_title(model_name.upper())
            ax.set_xlabel("Residuals")
            ax.set_ylabel("Frequency")
            ax.grid(alpha=0.3)
            
        except Exception as e:
            ax.text(0.5, 0.5, f"Error: {str(e)[:30]}", 
                   ha='center', va='center', transform=ax.transAxes)
            ax.set_title(f"{model_name.upper()}\n[ERROR]")

    # Turn off empty axes
    for ax in axes[n_models:]:
        ax.axis("off")

    plt.tight_layout()
    if save_path:
        plt.savefig(f"{save_path}_residuals_hist.png", dpi=300, bbox_inches='tight')
    plt.show()


def plot_model_comparison_heatmap(
    metrics_df: pd.DataFrame,
    model_col: str = "model",
    metric_cols: Optional[List[str]] = None,
    metrics_to_invert: Optional[List[str]] = None,
    figsize: Optional[Tuple[int, int]] = None,
    cmap: str = "RdYlBu_r",
    save_path: Optional[str] = None,
) -> Tuple[Figure, Axes]:
    """
    Create a heatmap comparing multiple models across metrics.
    
    Normalizes metrics for fair comparison (higher is better).
    Metrics like RMSE and MAE are inverted so red indicates better performance.
    
    Args:
        metrics_df: DataFrame with one row per model and metric columns.
        model_col: Name of the column with model names (used as row labels).
        metric_cols: Columns to include. If None, uses all numeric columns except model_col.
        metrics_to_invert: Metric names where lower values are better (e.g., 'RMSE', 'MAE').
                          These are inverted (1 - normalized_value) for visualization.
        figsize: Figure size. Defaults to (12, 6).
        cmap: Colormap. Defaults to 'RdYlBu_r' (red=good).
        save_path: Optional path to save the figure.
    
    Returns:
        Tuple of (figure, axes).
    """
    if figsize is None:
        figsize = PLOT_DEFAULTS["figsize"]["comparison"]
    
    if metrics_to_invert is None:
        metrics_to_invert = ["rmse", "mae", "mape", "loss", "error"]
    
    metrics_to_invert_lower = [m.lower() for m in metrics_to_invert]
    
    df_prep = metrics_df.copy()
    if model_col in df_prep.columns:
        df_prep = df_prep.set_index(model_col)
    
    if metric_cols is None:
        metric_cols = df_prep.select_dtypes(include=[np.number]).columns.tolist()
    
    df_prep = df_prep[metric_cols]
    
    heatmap_data = df_prep.copy()
    for col in heatmap_data.columns:
        col_min = heatmap_data[col].min()
        col_max = heatmap_data[col].max()
        col_range = col_max - col_min if col_max != col_min else 1.0
        
        normalized = (heatmap_data[col] - col_min) / col_range
        
        if col.lower() in metrics_to_invert_lower:
            normalized = 1 - normalized
        
        heatmap_data[col] = normalized
    
    fig, ax = plt.subplots(figsize=figsize, dpi=100)
    
    import seaborn as sns
    sns.heatmap(
        heatmap_data,
        annot=True,
        fmt=".2f",
        cmap=cmap,
        cbar_kws={"label": "Normalized Score (1.0=best)"},
        ax=ax,
        linewidths=0.5,
    )
    
    ax.set_title("Model Performance Comparison (Normalized)", fontweight="bold", fontsize=14)
    ax.set_ylabel("Model", fontweight="bold")
    ax.set_xlabel("Metric", fontweight="bold")
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=PLOT_DEFAULTS["dpi"]["save"])
    
    return fig, ax


def plot_feature_importance(
    feature_names: np.ndarray,
    importances: np.ndarray,
    top_n: int = 15,
    figsize: Optional[Tuple[int, int]] = None,
    palette: str = "viridis",
    show_cumulative: bool = False,
    save_path: Optional[str] = None,
) -> Union[Tuple[Figure, Axes], Tuple[Figure, np.ndarray]]:
    """
    Plot feature importance as a horizontal barplot.
    
    Optionally shows cumulative importance curve to identify
    how many features explain a certain percentage of importance.
    
    Args:
        feature_names: Array of feature names.
        importances: Array of importance values.
        top_n: Number of top features to display.
        figsize: Figure size. Defaults to (12, 6) for single plot,
                (14, 6) for cumulative.
        palette: Colormap for bars. Defaults to 'viridis'.
        show_cumulative: If True, create 2-panel plot with cumulative curve.
        save_path: Optional path to save the figure.
    
    Returns:
        If show_cumulative=False: (fig, ax)
        If show_cumulative=True: (fig, axes)
    """
    importance_df = pd.DataFrame({
        "feature": feature_names,
        "importance": importances,
    }).sort_values("importance", ascending=True).tail(top_n)
    
    if show_cumulative:
        if figsize is None:
            figsize = (14, 6)
        fig, axes = plt.subplots(1, 2, figsize=figsize, dpi=100)
        
        # Left: Barplot
        import seaborn as sns
        sns.barplot(
            data=importance_df,
            y="feature",
            x="importance",
            palette=palette,
            ax=axes[0],
        )
        axes[0].set_title(f"Feature Importance (Top {top_n})", fontweight="bold")
        axes[0].set_xlabel("Importance", fontweight="bold")
        axes[0].set_ylabel("Feature", fontweight="bold")
        axes[0].grid(True, alpha=0.3, axis="x")
        
        # Right: Cumulative
        all_importance = pd.DataFrame({
            "feature": feature_names,
            "importance": importances,
        }).sort_values("importance", ascending=False)
        
        cumsum = all_importance["importance"].cumsum() / all_importance["importance"].sum()
        
        axes[1].plot(range(len(cumsum)), cumsum, marker="o", linewidth=2, color="steelblue")
        
        idx_80 = (cumsum >= 0.80).argmax()
        idx_90 = (cumsum >= 0.90).argmax()
        
        axes[1].scatter([idx_80], [cumsum.iloc[idx_80]], s=100, c="green", zorder=5, label=f"80% @ {idx_80}")
        axes[1].scatter([idx_90], [cumsum.iloc[idx_90]], s=100, c="red", zorder=5, label=f"90% @ {idx_90}")
        
        axes[1].axhline(0.80, color="green", linestyle="--", alpha=0.5)
        axes[1].axhline(0.90, color="red", linestyle="--", alpha=0.5)
        
        axes[1].set_ylabel("Cumulative Importance", fontweight="bold")
        axes[1].set_xlabel("Feature Index", fontweight="bold")
        axes[1].set_title("Pareto Analysis", fontweight="bold")
        axes[1].legend()
        axes[1].grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=PLOT_DEFAULTS["dpi"]["save"])
        
        return fig, axes
    else:
        if figsize is None:
            figsize = (12, 6)
        fig, ax = plt.subplots(figsize=figsize, dpi=100)
        
        import seaborn as sns
        sns.barplot(
            data=importance_df,
            y="feature",
            x="importance",
            palette=palette,
            ax=ax,
        )
        ax.set_title(f"Feature Importance (Top {top_n})", fontweight="bold")
        ax.set_xlabel("Importance", fontweight="bold")
        ax.set_ylabel("Feature", fontweight="bold")
        ax.grid(True, alpha=0.3, axis="x")
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=PLOT_DEFAULTS["dpi"]["save"])
        
        return fig, ax


def plot_applicability_domain(
    leverage: np.ndarray,
    residuals_std: np.ndarray,
    in_ad: np.ndarray,
    leverage_threshold: Optional[float] = None,
    figsize: Optional[Tuple[int, int]] = None,
    save_path: Optional[str] = None,
) -> Tuple[Figure, Axes]:
    """
    Create Williams plot for applicability domain visualization.
    
    Plots leverage (hat values) vs standardized residuals to identify
    samples outside the applicability domain.
    
    Args:
        leverage: Hat/leverage values (X coordinates).
        residuals_std: Standardized residuals (Y coordinates).
        in_ad: Boolean array indicating if samples are inside AD.
        leverage_threshold: Critical leverage value. If None, calculated as 3*mean.
        figsize: Figure size. Defaults to (10, 6).
        save_path: Optional path to save the figure.
    
    Returns:
        Tuple of (figure, axes).
    """
    if figsize is None:
        figsize = PLOT_DEFAULTS["figsize"]["medium"]

    if leverage_threshold is None:
        leverage_threshold = float(3 * np.mean(leverage))

    fig, ax = plt.subplots(figsize=figsize, dpi=100)

    inside_ad = in_ad == True
    outside_ad = in_ad == False

    ax.scatter(
        leverage[inside_ad],
        residuals_std[inside_ad],
        c=PLOT_DEFAULTS["colors"]["inside_ad"],
        s=PLOT_DEFAULTS["marker_sizes"]["default"],
        alpha=PLOT_DEFAULTS["alphas"]["test"],
        label="Inside AD",
        edgecolors="black",
        linewidth=0.5,
    )

    ax.scatter(
        leverage[outside_ad],
        residuals_std[outside_ad],
        c=PLOT_DEFAULTS["colors"]["outside_ad"],
        s=PLOT_DEFAULTS["marker_sizes"]["default"],
        alpha=PLOT_DEFAULTS["alphas"]["test"],
        label="Outside AD",
        edgecolors="black",
        linewidth=0.5,
    )

    # Reference lines
    ax.axhline(y=3.0, color="orange", linestyle=":", linewidth=1.5, label="±3σ")
    ax.axhline(y=-3.0, color="orange", linestyle=":", linewidth=1.5)
    ax.axvline(x=leverage_threshold, color="gray", linestyle="--", linewidth=1.5, label=f"h* threshold")

    ax.set_xlabel("Leverage (Hat)", fontweight="bold")
    ax.set_ylabel("Standardized Residuals", fontweight="bold")
    ax.set_title("Williams Plot (Applicability Domain Validation)", fontweight="bold")
    ax.legend()
    ax.grid(True, alpha=0.3)

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=PLOT_DEFAULTS["dpi"]["save"])

    return fig, ax


# ------------------------------------------------------------
# 2. Barplot Mean ± Std por métrica
# ------------------------------------------------------------
def plot_metric_bar(df, metric, higher_is_better=True, cmap="viridis", figsize=(6, 2)):
    d = df[df["Metric"] == metric].sort_values("Mean", ascending=not higher_is_better)

    # check if cmap exists
    if cmap not in plt.colormaps():
        cmap = "viridis" # fallbnack a default colormap if the specified one is not found

    colors = plt.cm.get_cmap(cmap)(np.linspace(0, 1, len(d)))

    plt.figure(figsize=figsize)
    plt.bar(
        d["Model"],
        d["Mean"],
        yerr=d["Std"],
        capsize=4,
        color=colors,
        alpha=0.85,
    )

    plt.ylabel(metric)
    plt.title(f"{metric} (CV mean ± std)")
    plt.xticks(rotation=45, ha="right")
    plt.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    plt.show()


def plot_distribution_comparison(
    data_before: np.ndarray,
    data_after: np.ndarray,
    title: str = "Distribution Comparison",
    xlabel: str = "Value",
    ylabel: str = "Frequency",
    labels: Tuple[str, str] = ("Before", "After"),
    bins: int = 30,
    figsize: Optional[Tuple[int, int]] = None,
    save_path: Optional[str] = None,
) -> Tuple[Figure, np.ndarray]:
    """
    Compare distributions before and after a transformation or cleaning step.
    
    Creates a side-by-side histogram comparison to visualize how data distributions change.
    
    Args:
        data_before: Array of values before transformation.
        data_after: Array of values after transformation.
        title: Overall plot title.
        xlabel: Label for x-axis.
        ylabel: Label for y-axis.
        labels: Tuple of labels for the two distributions (before, after).
        bins: Number of bins for histograms.
        figsize: Figure size. Defaults to (12, 4).
        save_path: Optional path to save the figure.
    
    Returns:
        Tuple of (figure, axes array).
    """
    if figsize is None:
        figsize = PLOT_DEFAULTS["figsize"]["training"]

    if len(data_before) == 0 or len(data_after) == 0:
        print("One of the distributions is empty. Cannot plot comparison.")
        return None, None

    if labels[0] == labels[1]:
        print("Warning: Both distributions have the same label. Consider using different labels for clarity.")
    
    # si no hay labels puestos asignamos un fallback tipo: Before y After
    if not labels[0]:
        labels = ("Before", labels[1])
    if not labels[1]:
        labels = (labels[0], "After")

    # we need to make xlim and bins consistent across both histograms for a fair comparison
    combined_data = np.concatenate([data_before, data_after])
    x_min, x_max = combined_data.min(), combined_data.max()
    bins = np.linspace(x_min, x_max, bins + 1)
   
    fig, axes = plt.subplots(1, 2, figsize=figsize, dpi=100)
    
    axes[0].hist(
        data_before,
        bins=bins,
        alpha=0.7,
        color=PLOT_DEFAULTS["colors"]["before"],
        edgecolor="black",
    )
    axes[0].set_title(labels[0], fontweight="bold")
    axes[0].set_xlabel(xlabel, fontweight="bold")
    axes[0].set_ylabel(ylabel, fontweight="bold")
    axes[0].grid(True, alpha=0.3, axis="y")
    
    axes[1].hist(
        data_after,
        bins=bins,
        alpha=0.7,
        color=PLOT_DEFAULTS["colors"]["after"],
        edgecolor="black",
    )
    axes[1].set_title(labels[1], fontweight="bold")
    axes[1].set_xlabel(xlabel, fontweight="bold")
    axes[1].set_ylabel(ylabel, fontweight="bold")
    axes[1].grid(True, alpha=0.3, axis="y")
    
    fig.suptitle(title, fontsize=14, fontweight="bold", y=1.02)
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=PLOT_DEFAULTS["dpi"]["save"], bbox_inches="tight")
    
    return fig, axes
