from __future__ import annotations

"""
Molecular and descriptor visualization utilities.

Provides functions for 2D/3D molecular rendering, fingerprint visualization,
topological descriptor visualization (VSA, EState), and integration with
matplotlib plots.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.colors import Normalize
from matplotlib.offsetbox import AnnotationBbox, OffsetImage
from typing import Optional, List, Tuple, Dict, Any, Union
from rdkit import Chem
from rdkit.Chem import AllChem, Draw, Descriptors
from rdkit.Chem import Crippen
from rdkit.Chem.Draw import rdMolDraw2D
import warnings

warnings.filterwarnings("ignore", category=DeprecationWarning)


# ==========================================================
# Internal utilities (NOT public API)
# ==========================================================


def _smiles_to_mol(smiles: str) -> Optional[Chem.Mol]:
    """Convert SMILES string to RDKit Mol object."""
    try:
        return Chem.MolFromSmiles(smiles)
    except Exception:
        return None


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
    from rdkit.DataStructs import TanimotoSimilarity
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
