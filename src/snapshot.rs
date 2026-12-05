//! Related to storing snapshots (also known as trajectories) of MD runs.

use std::{
    collections::HashMap,
    f32::consts::{PI, TAU},
    fs,
    io::{self, BufWriter, ErrorKind, Write},
    path::Path,
    time::Instant,
};

#[cfg(feature = "encode")]
use bincode::{Decode, Encode};
use bio_files::{
    AtomGeneric, BondGeneric, ChargeType, MmCif, Mol2, MolType,
    dcd::{DcdFrame, DcdTrajectory, DcdUnitCell},
    gromacs,
    gromacs::{
        GromacsFrame, GromacsOutput, OutputControl,
        gro::{AtomGro, Gro},
    },
    trr::write_trr_with_metadata,
    xtc::write_xtc_with_steps,
};
use lin_alg::f32::Vec3;
use na_seq::Element;

use crate::{AtomDynamics, MdState, barostat::SimBox};

// Append to any snapshot-saving files every this number of snapshots. E.g.
// DCD, TRR, XTC. We want this to be such that we don't experience too much memory use.
const TRAJ_FILE_SAVE_INTERVAL: usize = 2_000;

#[cfg_attr(feature = "encode", derive(Encode, Decode))]
#[derive(Debug, Clone, PartialEq)]
/// For saving snapshots.
pub struct SnapshotHandlers {
    pub memory: Option<usize>,
    pub dcd: Option<usize>,
    /// This includes detailed data for saving positions, velocities, forces etc separately
    /// to TRR files, and saving energy data to EDR files. Also can write XTC,
    pub gromacs: OutputControl,
}

impl Default for SnapshotHandlers {
    /// This uses GROMACS default for XTC, TRR velocity and force, and energy logging.
    fn default() -> Self {
        Self {
            memory: Some(10),
            dcd: None,
            gromacs: OutputControl {
                // Not the GROMACS default, but to use this in our workflows that parse TRR,
                // we need something here.
                nstxout: Some(10),
                ..Default::default()
            },
        }
    }
}

/// Pressure, temperature, energy, etc. Could also be described as thermodynamic properties.
/// All energies are in kcal / mol
#[derive(Clone, Debug)]
pub struct SnapshotEnergyData {
    /// kcal / mol
    pub energy_kinetic: f32,
    pub energy_potential: f32,
    /// Used to track which molecule each atom is associated with in our flattened structures.
    /// This is the potential energy between every pair of molecules.
    pub energy_potential_between_mols: Vec<f32>,
    /// Energy from non-bonded interactions only. A simple proxy for molecule-molecule potential energy,
    /// although includes energy within the molecule as well.
    pub energy_potential_nonbonded: f32,
    /// E.g. energy in covalent bonds, as modelled as oscillators.
    pub energy_potential_bonded: f32,
    /// Optionally added as a post-processing step.
    pub hydrogen_bonds: Vec<HydrogenBond>,
    /// Instantaneous temperature in Kelvin.
    pub temperature: f32,
    /// Instantaneous pressure in Bar.
    pub pressure: f32,
    /// Instantaneous ∂H/∂λ in kcal/mol, for alchemical free-energy calculations.
    ///
    /// Recorded only when `MdState::alch_mol_idx` is set. This is the current
    /// non-bonded alchemical derivative, including soft-core short-range LJ and
    /// linearly scaled Coulomb/SPME cross terms. Average this over a λ window's
    /// trajectory and pass the result to `alchemical::collect_window` /
    /// `alchemical::free_energy_ti`.
    pub dh_dl: Option<f32>,
    /// Simulation box volume in **Å³**.
    pub volume: f32,
    // System density in **kg/m³**.
    /// System density in **amu/Å³3**.
    pub density: f32,
}

impl From<gromacs::OutputEnergy> for SnapshotEnergyData {
    fn from(e: gromacs::OutputEnergy) -> Self {
        // kJ/mol → kcal/mol
        const KJ_TO_KCAL: f32 = 1.0 / 4.184;
        // nm³ → Å³ (1 nm = 10 Å, so 1 nm³ = 1000 Å³)
        const NM3_TO_ANG3: f32 = 1_000.0;
        // kg/m³ → amu/Å³ (1 kg = 1/1.66054e-27 amu; 1 m³ = 1e30 Å³)
        const KG_M3_TO_AMU_ANG3: f32 = 6.02214076e-4;

        Self {
            energy_kinetic: e.kinetic_energy.unwrap_or_default() * KJ_TO_KCAL,
            energy_potential: e.potential_energy.unwrap_or_default() * KJ_TO_KCAL,
            energy_potential_between_mols: Vec::new(),
            energy_potential_nonbonded: 0.,
            energy_potential_bonded: 0.,
            hydrogen_bonds: Vec::new(),
            // K and bar need no conversion.
            temperature: e.temperature.unwrap_or_default(),
            pressure: e.pressure.unwrap_or_default(),
            dh_dl: None,
            volume: e.volume.unwrap_or_default() * NM3_TO_ANG3,
            density: e.density.unwrap_or_default() * KG_M3_TO_AMU_ANG3,
        }
    }
}

/// This stores the positions and velocities of all atoms in the system, and the total energy.
/// It represents the output of the simulation. A set of these can be used to play it back over time.
/// We save load and save this to disk in the __ format.
#[derive(Clone, Debug, Default)]
pub struct Snapshot {
    pub time: f64,
    pub atom_posits: Vec<Vec3>,
    pub atom_velocities: Option<Vec<Vec3>>,
    pub energy_data: Option<SnapshotEnergyData>,
    pub cell: Option<SimBox>,
    pub water_o_posits: Vec<Vec3>,
    pub water_h0_posits: Vec<Vec3>,
    pub water_h1_posits: Vec<Vec3>,
    /// Single velocity per solvent molecule, as it's rigid.
    pub water_velocities: Option<Vec<Vec3>>,
    /// Force acting on each atom.
    pub force: Option<Vec<Vec3>>,
}

impl Snapshot {
    fn wrap_atom_posits(cell: &SimBox, atom_posits: impl IntoIterator<Item = Vec3>) -> Vec<Vec3> {
        atom_posits.into_iter().map(|p| cell.wrap(p)).collect()
    }

    /// Initialize with position data only. We construct these with positions only, then augment
    /// with velocity and energy data as required.
    pub fn new(state: &MdState) -> Self {
        let mut water_o_posits = Vec::with_capacity(state.water.len());
        let mut water_h0_posits = Vec::with_capacity(state.water.len());
        let mut water_h1_posits = Vec::with_capacity(state.water.len());

        for water in &state.water {
            water_o_posits.push(water.o.posit);
            water_h0_posits.push(water.h0.posit);
            water_h1_posits.push(water.h1.posit);
        }

        Self {
            time: state.time,
            // Keep trajectory/output coordinates in the primary unit cell so playback matches
            // GROMACS-style PBC visualization even though the force path already uses PBC.
            atom_posits: Self::wrap_atom_posits(&state.cell, state.atoms.iter().map(|a| a.posit)),
            cell: Some(state.cell),
            water_o_posits,
            water_h0_posits,
            water_h1_posits,
            ..Default::default()
        }
    }

    pub fn update_with_velocities(&mut self, state: &MdState) {
        self.atom_velocities = Some(state.atoms.iter().map(|a| a.vel).collect());
        self.water_velocities = Some(state.water.iter().map(|w| w.o.vel).collect());
    }

    pub fn update_with_energy(&mut self, state: &MdState, pressure: f32, temperature: f32) {
        self.atom_velocities = Some(state.atoms.iter().map(|a| a.vel).collect());
        self.water_velocities = Some(state.water.iter().map(|w| w.o.vel).collect());

        let energy_potential_between_mols = state
            .potential_energy_between_mols
            .iter()
            .map(|v| *v as f32)
            .collect();

        let mut mass = 0.;
        for atom in &state.atoms {
            mass += atom.mass as f64;
        }
        mass += state.water_model.mass() as f64 * state.water.len() as f64;

        let volume = state.cell.volume();
        let density = mass as f32 / volume;

        let hydrogen_bonds = compute_h_bonds(
            &state.atoms,
            &self.atom_posits,
            &state.adjacency_list,
            &self.water_o_posits,
            &self.water_h0_posits,
            &self.water_h1_posits,
            &state.cell,
        );

        self.energy_data = Some(SnapshotEnergyData {
            energy_kinetic: state.kinetic_energy as f32,
            energy_potential: state.potential_energy as f32,
            energy_potential_between_mols,
            energy_potential_nonbonded: state.potential_energy_nonbonded as f32,
            energy_potential_bonded: state.potential_energy_bonded as f32,
            hydrogen_bonds,
            temperature,
            pressure,
            dh_dl: state
                .alchemical
                .mol_idx
                .map(|_| state.alchemical.dh_dl as f32),
            volume,
            density,
        });
    }

    /// Unflatten positions and velocities on a per-molecule basis. `mol_start_indices` may be
    /// taken directly from `MdState`. Inner: (Posit, Vel). Does not unflatten the solvent, which is placed
    /// after all non-solvent molecules in the flat arrays.
    pub fn unflatten(&self, mol_start_indices: &[usize]) -> io::Result<Vec<Vec<(Vec3, Vec3)>>> {
        let n_atoms = self.atom_posits.len();
        let mut per_mol = Vec::with_capacity(mol_start_indices.len());

        for (i, &start) in mol_start_indices.iter().enumerate() {
            let end = if i + 1 < mol_start_indices.len() {
                mol_start_indices[i + 1]
            } else {
                n_atoms
            };

            if end > self.atom_posits.len() {
                return Err(io::Error::new(
                    ErrorKind::InvalidData,
                    format!(
                        "Snapshot atom position out of range. posit: {end} Len: {}",
                        self.atom_posits.len()
                    ),
                ));
            }

            let atoms = self.atom_posits[start..end]
                .iter()
                .enumerate()
                .map(|(i, &p)| {
                    let v = self
                        .atom_velocities
                        .as_deref()
                        .and_then(|vels| vels.get(start + i))
                        .copied()
                        .unwrap_or_default();
                    (p, v)
                })
                .collect();

            per_mol.push(atoms);
        }

        Ok(per_mol)
    }

    /// Populate `SnapshotEnergyData::hydrogen_bonds` for an existing snapshot.
    ///
    /// Useful as a post-processing step on snapshots loaded from disk (DCD/TRR/XTC),
    /// where energy data may not have been written by `update_with_energy`.
    /// `atoms`, `adjacency_list`, and `cell` must come from the same `MdState`
    /// the snapshot was produced from. Atom indices in `adjacency_list` must
    /// match `atoms` / `self.atom_posits`.
    pub fn populate_hydrogen_bonds(
        &mut self,
        atoms: &[AtomDynamics],
        adjacency_list: &[Vec<usize>],
        cell: &SimBox,
    ) {
        let h_bonds = compute_h_bonds(
            atoms,
            &self.atom_posits,
            adjacency_list,
            &self.water_o_posits,
            &self.water_h0_posits,
            &self.water_h1_posits,
            cell,
        );
        if let Some(energy) = self.energy_data.as_mut() {
            energy.hydrogen_bonds = h_bonds;
        }
    }

    pub fn to_dcd(&self, cell: &SimBox, write_water: bool) -> DcdFrame {
        let cell = self.cell.as_ref().unwrap_or(cell);
        let mut atom_posits = Self::wrap_atom_posits(cell, self.atom_posits.iter().copied());

        if write_water {
            for i in 0..self.water_o_posits.len() {
                atom_posits.push(self.water_o_posits[i]);
                atom_posits.push(self.water_h0_posits[i]);
                atom_posits.push(self.water_h1_posits[i]);
            }
        }

        DcdFrame {
            // DcdFrame.time is in fs; Snapshot.time is in ps.
            time: self.time * 1_000.0,
            atom_posits,
            unit_cell: DcdUnitCell {
                bounds_low: cell.bounds_low,
                bounds_high: cell.bounds_high,
            },
        }
    }

    /// Note: Most of our fields are not available in the DCD format, so we leave them empty, using
    /// the Default impl.
    pub fn from_dcd(dcd: &DcdTrajectory) -> Vec<Self> {
        let mut result = Vec::with_capacity(dcd.frames.len());

        for frame in &dcd.frames {
            result.push(Snapshot {
                time: frame.time / 1_000.0,
                atom_posits: frame.atom_posits.clone(),
                ..Default::default()
            })
        }

        result
    }
}

impl From<GromacsFrame> for Snapshot {
    fn from(frame: GromacsFrame) -> Self {
        // nm → Å
        let atom_posits = frame
            .atom_posits
            .iter()
            .map(|p| Vec3 {
                x: (p.x * 10.0) as f32,
                y: (p.y * 10.0) as f32,
                z: (p.z * 10.0) as f32,
            })
            .collect();

        // nm/ps → Å/ps; absent if the velocity block was empty.
        let atom_velocities = if frame.atom_velocities.is_empty() {
            None
        } else {
            Some(
                frame
                    .atom_velocities
                    .iter()
                    .map(|v| Vec3 {
                        x: (v.x * 10.0) as f32,
                        y: (v.y * 10.0) as f32,
                        z: (v.z * 10.0) as f32,
                    })
                    .collect(),
            )
        };

        Self {
            time: frame.time,
            atom_posits,
            atom_velocities,
            energy_data: frame.energy.map(SnapshotEnergyData::from),
            cell: None,
            water_o_posits: Vec::new(),
            water_h0_posits: Vec::new(),
            water_h1_posits: Vec::new(),
            water_velocities: None,
            // kJ/(mol·nm) → kcal/(mol·Å): divide by 4.184 and by 10.
            force: if frame.atom_forces.is_empty() {
                None
            } else {
                const KJ_NM_TO_KCAL_ANG: f32 = 1.0 / 41.84;
                Some(
                    frame
                        .atom_forces
                        .iter()
                        .map(|f| Vec3 {
                            x: (f.x as f32) * KJ_NM_TO_KCAL_ANG,
                            y: (f.y as f32) * KJ_NM_TO_KCAL_ANG,
                            z: (f.z as f32) * KJ_NM_TO_KCAL_ANG,
                        })
                        .collect(),
                )
            },
        }
    }
}

impl From<DcdFrame> for Snapshot {
    fn from(frame: DcdFrame) -> Self {
        // DcdFrame.time is in fs; Snapshot.time is in ps.
        Self {
            time: frame.time / 1_000.0,
            atom_posits: frame.atom_posits,
            atom_velocities: None,
            energy_data: None,
            cell: Some(SimBox::new(
                frame.unit_cell.bounds_low,
                frame.unit_cell.bounds_high,
            )),
            water_o_posits: Vec::new(),
            water_h0_posits: Vec::new(),
            water_h1_posits: Vec::new(),
            water_velocities: None,
            force: None,
        }
    }
}

/// Used for visualizing hydrogen bonds on a given snapshot.
/// We distinguish this, as we handle water molecules separately in our
/// state.
#[derive(Clone, Copy, PartialEq, Debug)]
pub enum HBondAtomType {
    Standard,
    WaterO,
    WaterH0,
    WaterH1,
}

// Note: Chimera shows H bonds as ranging generally from 2.8 to 3.3.
// Note: These values all depend on which is the donor. Your code doesn't take this into account.
// Copy + Pasted from Molchanica (`bond_inference.rs`); converted from f64 to f32.
const H_BOND_O_O_DIST: f32 = 2.7;
const H_BOND_N_N_DIST: f32 = 3.05;
const H_BOND_O_N_DIST: f32 = 2.9;

const H_BOND_N_F_DIST: f32 = 2.75;
const H_BOND_N_S_DIST: f32 = 3.35;

const H_BOND_DIST_THRESH: f32 = 0.3;
const H_BOND_DIST_GRID: f32 = 3.6;

const H_BOND_ANGLE_THRESH: f32 = TAU / 3.;

// H-bond strength scoring: distance and angle ranges.
const H_BOND_STRENGTH_DIST_MIN: f32 = 2.4; // Å — strongest
const H_BOND_STRENGTH_DIST_MAX: f32 = 3.6; // Å — cutoff
const H_BOND_STRENGTH_ANGLE_MIN: f32 = PI * 2. / 3.; // 120° — weakest accepted

/// Copy + Pasted from Molchanica (`bond_inference.rs`); converted from f64 to f32.
/// Calculate hydrogen bond strength from donor heavy-atom, hydrogen, and acceptor positions.
/// Uses the D···A distance and the D-H···A angle (at H). Returns a value in [0, 1].
fn h_bond_strength(donor_posit: Vec3, h_posit: Vec3, acc_posit: Vec3) -> f32 {
    let dist = (donor_posit - acc_posit).magnitude();
    let dist_score = ((H_BOND_STRENGTH_DIST_MAX - dist)
        / (H_BOND_STRENGTH_DIST_MAX - H_BOND_STRENGTH_DIST_MIN))
        .clamp(0., 1.);

    // D-H···A angle measured at the hydrogen. 180° (π) is ideal / linear.
    let vec_hd = (donor_posit - h_posit).to_normalized();
    let vec_ha = (acc_posit - h_posit).to_normalized();
    let angle = vec_hd.dot(vec_ha).clamp(-1., 1.).acos();

    let angle_score =
        ((angle - H_BOND_STRENGTH_ANGLE_MIN) / (PI - H_BOND_STRENGTH_ANGLE_MIN)).clamp(0., 1.);

    dist_score * angle_score
}

/// Copy + Pasted from Molchanica (`bond_inference.rs`).
fn h_bond_candidate_el(element: Element) -> bool {
    matches!(
        element,
        Element::Nitrogen | Element::Oxygen | Element::Sulfur | Element::Fluorine
    )
}

/// Copy + Pasted from Molchanica (`bond_inference.rs`); converted from f64 to f32.
/// Spatial grid cell key for a 3D position.
fn cell_key(pos: Vec3) -> (i32, i32, i32) {
    (
        (pos.x / H_BOND_DIST_GRID).floor() as i32,
        (pos.y / H_BOND_DIST_GRID).floor() as i32,
        (pos.z / H_BOND_DIST_GRID).floor() as i32,
    )
}

/// Used for visualizing hydrogen bonds on a given snapshot. Similar to one used in Molchanica.
#[derive(Clone, Debug)]
pub struct HydrogenBond {
    pub donor: (HBondAtomType, usize),
    pub acceptor: (HBondAtomType, usize),
    pub hydrogen: (HBondAtomType, usize),
    pub strength: f32,
}

/// One acceptor entry in the spatial grid: tagged index, position, element.
type AcceptorEntry = ((HBondAtomType, usize), Vec3, Element);
type AcceptorGrid = HashMap<(i32, i32, i32), Vec<AcceptorEntry>>;

/// Copy + Pasted from Molchanica (`bond_inference.rs`); adapted to take typed
/// (HBondAtomType, usize) indices and to apply the simulation cell's
/// minimum-image convention for distance/angle math.
///
/// Returns Some(HydrogenBond) when the donor / hydrogen / acceptor triplet
/// satisfies the distance and D-H···A angle thresholds.
fn hydrogen_bond_inner(
    cell: &SimBox,
    donor_idx: (HBondAtomType, usize),
    h_idx: (HBondAtomType, usize),
    acc_idx: (HBondAtomType, usize),
    donor_posit: Vec3,
    h_posit: Vec3,
    acc_posit: Vec3,
    donor_element: Element,
    acc_element: Element,
) -> Option<HydrogenBond> {
    let d_e = donor_element;
    let a_e = acc_element;
    // todo: Take into account typical lengths of donor and receptor; here your order isn't used.
    let dist_thresh = if d_e == Element::Oxygen && a_e == Element::Oxygen {
        H_BOND_O_O_DIST
    } else if d_e == Element::Nitrogen && a_e == Element::Nitrogen {
        H_BOND_N_N_DIST
    } else if (d_e == Element::Oxygen && a_e == Element::Nitrogen)
        || (d_e == Element::Nitrogen && a_e == Element::Oxygen)
    {
        H_BOND_O_N_DIST
    } else if (d_e == Element::Fluorine && a_e == Element::Nitrogen)
        || (d_e == Element::Nitrogen && a_e == Element::Fluorine)
    {
        H_BOND_N_F_DIST
    } else {
        H_BOND_N_S_DIST // Good enough for other combos involving S and F, for now.
    };

    let dist_thresh_min = dist_thresh - H_BOND_DIST_THRESH;
    let dist_thresh_max = dist_thresh + H_BOND_DIST_THRESH;

    // Use minimum-image displacement so atoms wrapped to opposite sides of the
    // box are still recognized as close.
    let donor_acc = cell.min_image(acc_posit - donor_posit);
    let dist = donor_acc.magnitude();
    if dist < dist_thresh_min || dist > dist_thresh_max {
        return None;
    }

    let donor_h = cell.min_image(h_posit - donor_posit);
    let donor_acceptor = -donor_acc; // i.e. donor - acceptor (already min-imaged).

    let angle = donor_acceptor
        .to_normalized()
        .dot(donor_h.to_normalized())
        .clamp(-1., 1.)
        .acos();

    if angle > H_BOND_ANGLE_THRESH {
        // For strength we use the same min-imaged geometry: shift the acceptor
        // position to the donor's image so h_bond_strength sees a coherent
        // triplet without needing PBC awareness itself.
        let acc_imaged = donor_posit + donor_acc;
        let strength = h_bond_strength(donor_posit, h_posit, acc_imaged);
        Some(HydrogenBond {
            donor: donor_idx,
            acceptor: acc_idx,
            hydrogen: h_idx,
            strength,
        })
    } else {
        None
    }
}

/// Compute hydrogen bonds in a snapshot, covering solute–solute, solute–water,
/// water–solute, and water–water donor/acceptor pairs.
///
/// Solute donors are taken from the adjacency list (heavy N/O/S/F atoms with a
/// covalently-bonded hydrogen). Each water molecule contributes two donors
/// (O–H0 and O–H1) and one acceptor (O). The returned `HydrogenBond` indices
/// are tagged with `HBondAtomType` so callers can dispatch into either
/// `MdState::atoms` or `MdState::water`.
fn compute_h_bonds(
    atoms: &[AtomDynamics],
    atom_posits: &[Vec3],
    adjacency_list: &[Vec<usize>],
    water_o_posits: &[Vec3],
    water_h0_posits: &[Vec3],
    water_h1_posits: &[Vec3],
    cell: &SimBox,
) -> Vec<HydrogenBond> {
    // Build the acceptor grid (solute heavy candidates + water O).
    let mut grid: AcceptorGrid = HashMap::new();

    for (i, atom) in atoms.iter().enumerate() {
        if !h_bond_candidate_el(atom.element) {
            continue;
        }
        let posit = atom_posits[i];
        grid.entry(cell_key(posit)).or_default().push((
            (HBondAtomType::Standard, i),
            posit,
            atom.element,
        ));
    }
    for (i, &posit) in water_o_posits.iter().enumerate() {
        grid.entry(cell_key(posit)).or_default().push((
            (HBondAtomType::WaterO, i),
            posit,
            Element::Oxygen,
        ));
    }

    // Build donor candidates: (donor heavy idx, H idx, donor posit, H posit, donor element).
    let mut donor_candidates: Vec<(
        (HBondAtomType, usize),
        (HBondAtomType, usize),
        Vec3,
        Vec3,
        Element,
    )> = Vec::new();

    // Solute donors: find heavy–H pairs via the adjacency list.
    for (i, atom) in atoms.iter().enumerate() {
        if !h_bond_candidate_el(atom.element) {
            continue;
        }
        let Some(neighbors) = adjacency_list.get(i) else {
            continue;
        };
        for &j in neighbors {
            if j >= atoms.len() {
                continue;
            }
            if atoms[j].element == Element::Hydrogen {
                donor_candidates.push((
                    (HBondAtomType::Standard, i),
                    (HBondAtomType::Standard, j),
                    atom_posits[i],
                    atom_posits[j],
                    atom.element,
                ));
            }
        }
    }

    // Water donors: each water has O–H0 and O–H1.
    for i in 0..water_o_posits.len() {
        let o_pos = water_o_posits[i];
        donor_candidates.push((
            (HBondAtomType::WaterO, i),
            (HBondAtomType::WaterH0, i),
            o_pos,
            water_h0_posits[i],
            Element::Oxygen,
        ));
        donor_candidates.push((
            (HBondAtomType::WaterO, i),
            (HBondAtomType::WaterH1, i),
            o_pos,
            water_h1_posits[i],
            Element::Oxygen,
        ));
    }

    let mut result = Vec::new();

    for (donor_idx, h_idx, donor_posit, h_posit, donor_element) in donor_candidates {
        let center = cell_key(donor_posit);

        for dx in -1i32..=1 {
            for dy in -1i32..=1 {
                for dz in -1i32..=1 {
                    let key = (center.0 + dx, center.1 + dy, center.2 + dz);
                    let Some(acceptors) = grid.get(&key) else {
                        continue;
                    };
                    for &(acc_idx, acc_posit, acc_element) in acceptors {
                        // Skip self (donor heavy can't be its own acceptor).
                        if acc_idx == donor_idx {
                            continue;
                        }
                        if let Some(bond) = hydrogen_bond_inner(
                            cell,
                            donor_idx,
                            h_idx,
                            acc_idx,
                            donor_posit,
                            h_posit,
                            acc_posit,
                            donor_element,
                            acc_element,
                        ) {
                            result.push(bond);
                        }
                    }
                }
            }
        }
    }

    result
}

impl Snapshot {
    pub fn make_mol2(&self, atoms_: &[AtomGeneric], bonds: &[BondGeneric]) -> io::Result<Mol2> {
        if atoms_.len() != self.atom_posits.len() {
            return Err(io::Error::new(
                ErrorKind::InvalidData,
                "Atom position mismatch",
            ));
        }

        let mut atoms = atoms_.to_vec();
        for (i, atom) in atoms.iter_mut().enumerate() {
            atom.posit = self.atom_posits[i].into();
        }

        Ok(Mol2 {
            ident: "MD run".to_string(),
            metadata: HashMap::new(),
            atoms,
            bonds: bonds.to_vec(),
            mol_type: MolType::Small,
            charge_type: ChargeType::User,
            pharmacophore_features: Vec::new(),
            comment: None,
        })
    }

    pub fn make_mmcif(&self, atoms_: &[AtomGeneric], _bonds: &[BondGeneric]) -> io::Result<MmCif> {
        if atoms_.len() != self.atom_posits.len() {
            return Err(io::Error::new(
                ErrorKind::InvalidData,
                "Atom position mismatch",
            ));
        }

        let mut atoms = atoms_.to_vec();
        for (i, atom) in atoms.iter_mut().enumerate() {
            atom.posit = self.atom_posits[i].into();
        }

        Ok(MmCif {
            ident: "MD run".to_string(),
            atoms,
            ..Default::default()
        })
    }
}

impl MdState {
    /// Run this each step: For each enabled snapshot handler, store to memory, or save to
    /// disk as required.
    pub(crate) fn handle_snapshots(&mut self, pressure: f32) {
        let i = self.step_count;

        // Compute temperature a maximum of once in this fn.
        let mut temperature = None;

        if let Some(ratio) = self.cfg.snapshot_handlers.memory
            && ratio != 0
            && i.is_multiple_of(ratio)
        {
            if temperature.is_none() {
                temperature = Some(self.measure_temperature() as f32);
            }

            let ss = {
                let mut v = Snapshot::new(self);
                v.update_with_velocities(self);
                v.update_with_energy(self, pressure, temperature.unwrap());
                v.force = Some(self.atoms.iter().map(|a| a.force).collect());

                v
            };

            self.snapshots.push(ss);
        }

        if let Some(ratio) = self.cfg.snapshot_handlers.dcd
            && ratio != 0
            && i.is_multiple_of(ratio)
        {
            // DCD: No energy or velocity, for now. todo: Check teh spec.
            self.snapshot_queue_for_dcd.push(Snapshot::new(self));
        }

        let oc = &self.cfg.snapshot_handlers.gromacs;

        // TRR frames can include velocities and forces.
        let write_posit = oc
            .nstxout
            .is_some_and(|r| r != 0 && i.is_multiple_of(r as usize));
        let write_vel = oc
            .nstvout
            .is_some_and(|r| r != 0 && i.is_multiple_of(r as usize));
        let write_en = oc
            .nstenergy
            .is_some_and(|r| r != 0 && i.is_multiple_of(r as usize));
        let write_f = oc
            .nstfout
            .is_some_and(|r| r != 0 && i.is_multiple_of(r as usize));

        if write_en {
            let temperature = temperature.unwrap_or_else(|| self.measure_temperature() as f32);
            self.energy_output.push((
                self.time,
                [
                    self.potential_energy * 4.184,
                    self.kinetic_energy * 4.184,
                    f64::from(temperature),
                    f64::from(pressure),
                ],
            ));
        }

        if write_posit || write_vel || write_f {
            let ss = {
                let mut s = Snapshot::new(self);

                if write_vel {
                    s.update_with_velocities(self);
                }

                if write_f {
                    s.force = Some(
                        self.atoms
                            .iter()
                            .map(|a| a.force)
                            .chain(
                                self.water
                                    .iter()
                                    .flat_map(|w| [w.o.force, w.h0.force, w.h1.force]),
                            )
                            .collect(),
                    );
                }

                s
            };

            self.snapshot_queue_for_trr.push(ss);
        }

        if let Some(ratio) = oc.nstxout_compressed
            && ratio != 0
            && i.is_multiple_of(ratio as usize)
        {
            self.snapshot_queue_for_xtc.push(Snapshot::new(self));
        }

        self.handle_ss_file_writes();
        self.update_run_log(pressure);
    }

    fn handle_ss_file_writes(&mut self) {
        if self.step_count.is_multiple_of(TRAJ_FILE_SAVE_INTERVAL) {
            self.flush_snapshot_queues();
        }
    }

    /// Save the initial structure and settings before stepping a run of known length.
    pub fn start_run_output(&mut self, n_steps: usize, dt: f32) -> io::Result<&Path> {
        self.open_run_output(Some(n_steps), dt)
    }

    fn open_run_output(&mut self, n_steps: Option<usize>, dt: f32) -> io::Result<&Path> {
        if self.output_dir.is_none() {
            let dir = bio_files::md_out::create_run_dir("dynamics")?;
            self.cfg
                .save_mdp(&dir.join("md.mdp"), n_steps.unwrap_or(self.step_count), dt)?;
            self.save_run_gro(&dir.join("conf.gro"))?;
            self.run_log = Some(crate::run_log::RunLog::new(&dir, self, n_steps, dt)?);
            self.output_dir = Some(dir);
            self.output_dt = dt;
        }

        Ok(self.output_dir.as_deref().unwrap())
    }

    /// Save the final structure and flush remaining snapshots.
    pub fn finish_run_output(&mut self) -> io::Result<Option<&Path>> {
        let start = Instant::now();
        let snapshots = self.write_snapshot_queues();
        let result = self
            .output_dir
            .as_ref()
            .map_or(Ok(()), |dir| self.save_run_gro(&dir.join("confout.gro")))
            .and(snapshots);
        self.log_output_write_time(start.elapsed());
        let log_result = self.finish_run_log(result.as_ref().err());
        result?;
        log_result?;

        Ok(self.output_dir.as_deref())
    }

    fn save_run_gro(&self, path: &Path) -> io::Result<()> {
        let mut gro = Gro {
            head_text: "Dynamics".into(),
            box_vec: lin_alg::f64::Vec3::from(self.cell.extent) / 10.,
            atoms: Vec::new(),
        };
        let mut starts = self.mol_start_indices.iter().copied().skip(1).peekable();
        let mut mol_id = 1;
        let mut push = |mol_id, mol_name, name: &str, atom: &AtomDynamics, posit: Vec3| {
            gro.atoms.push(AtomGro {
                mol_id,
                mol_name,
                element: atom.element,
                atom_type: name.into(),
                serial_number: (gro.atoms.len() + 1) as u32,
                posit: lin_alg::f64::Vec3::from(posit) / 10.,
                velocity: Some(lin_alg::f64::Vec3::from(atom.vel) / 10.),
            });
        };

        for (i, atom) in self.atoms.iter().enumerate() {
            if starts.next_if_eq(&i).is_some() {
                mol_id += 1;
            }
            push(
                mol_id,
                format!("MOL{mol_id}"),
                &atom.element.to_letter(),
                atom,
                self.cell.wrap(atom.posit),
            );
        }

        for water in &self.water {
            mol_id += 1;
            for (name, atom) in [("OW", &water.o), ("HW1", &water.h0), ("HW2", &water.h1)] {
                push(mol_id, "SOL".into(), name, atom, atom.posit);
            }
        }

        gro.save(path)
    }

    /// Flush queued trajectory and energy output.
    pub fn flush_snapshot_queues(&mut self) {
        let start = Instant::now();
        if let Err(e) = self.write_snapshot_queues() {
            eprintln!("Error writing Dynamics output: {e}");
        }
        self.log_output_write_time(start.elapsed());
    }

    fn write_snapshot_queues(&mut self) -> io::Result<()> {
        if self.snapshot_queue_for_dcd.is_empty()
            && self.snapshot_queue_for_trr.is_empty()
            && self.snapshot_queue_for_xtc.is_empty()
            && self.energy_output.is_empty()
        {
            return Ok(());
        }

        if self.output_dir.is_none() {
            let dt = (self.time / self.step_count.max(1) as f64) as f32;
            self.open_run_output(None, dt)?;
        }
        let dir = self.output_dir.as_deref().unwrap();

        if !self.snapshot_queue_for_dcd.is_empty() {
            let frames: Vec<_> = self
                .snapshot_queue_for_dcd
                .iter()
                .map(|ss| ss.to_dcd(&self.cell, true))
                .collect();

            let dcd = DcdTrajectory { frames };

            dcd.save(&dir.join("traj.dcd"))?;

            self.snapshot_queue_for_dcd.clear();
        }

        if !self.snapshot_queue_for_trr.is_empty() {
            let path = dir.join("traj.trr");
            write_trr_snapshots(&path, &self.snapshot_queue_for_trr, self.output_dt)?;

            self.snapshot_queue_for_trr.clear();
        }

        if !self.energy_output.is_empty() {
            let file = fs::OpenOptions::new()
                .create(true)
                .append(true)
                .open(dir.join("energy_out.xvg"))?;
            let mut out = BufWriter::new(file);
            if out.get_ref().metadata()?.len() == 0 {
                writeln!(out, r#"@ xaxis label "Time (ps)""#)?;
                for (i, name) in ["Potential", "Kinetic En.", "Temperature", "Pressure"]
                    .iter()
                    .enumerate()
                {
                    writeln!(out, r#"@ s{i} legend "{name}""#)?;
                }
            }
            for (time, [potential, kinetic, temperature, pressure]) in &self.energy_output {
                writeln!(
                    out,
                    "{time:.9} {potential:.6} {kinetic:.6} {temperature:.6} {pressure:.6}"
                )?;
            }
            out.flush()?;
            self.energy_output.clear();
        }

        if !self.snapshot_queue_for_xtc.is_empty() {
            let frames: Vec<_> = self
                .snapshot_queue_for_xtc
                .iter()
                .map(|ss| ss.to_dcd(&self.cell, true))
                .collect();
            let steps: Vec<_> = self
                .snapshot_queue_for_xtc
                .iter()
                .map(|ss| (ss.time / f64::from(self.output_dt)).round() as i32)
                .collect();

            write_xtc_with_steps(&dir.join("traj.xtc"), &frames, &steps)?;

            self.snapshot_queue_for_xtc.clear();
        }

        Ok(())
    }
}

/// Write TRR snapshots with their steps and box dimensions.
pub fn write_trr_snapshots(path: &Path, snapshots: &[Snapshot], dt: f32) -> io::Result<()> {
    for chunk in snapshots.chunks(128) {
        let frames = ss_to_gromacs_frames(chunk);
        let metadata: Vec<_> = chunk
            .iter()
            .map(|snap| {
                let step = (snap.time / f64::from(dt)).round() as i32;
                let cell = snap.cell.map(|cell| (cell.extent / 10.).to_arr());
                (step, cell)
            })
            .collect();
        write_trr_with_metadata(path, &frames, &metadata)?;
    }

    Ok(())
}

/// Convert GROMACS trajectory frames into `Snapshot` values.
/// This converts positions in nm and velocities in nm/ps to Å, and Å/ps
///
/// `solute_atom_count` is the number of non-water atoms (computed before solvation).
/// Atoms beyond that index are OPC water molecules, laid out as groups of 4:
/// OW, HW1, HW2, MW (virtual site). MW positions are discarded since `Snapshot`
/// has no field for them and the virtual site carries no mass.
pub fn gromacs_frames_to_ss(out: &GromacsOutput) -> Vec<Snapshot> {
    // OPC water has 4 sites per molecule (OW, HW1, HW2, MW virtual site).
    const OPC_SITES_PER_MOL: usize = 4;
    const NM_TO_ANGSTROM: f64 = 10.;

    out.trajectory
        .iter()
        .map(|frame| {
            let n = frame.atom_posits.len();
            let solute_end = out.solute_atom_count.min(n);

            let atom_posits: Vec<Vec3> = frame.atom_posits[..solute_end]
                .iter()
                .map(|p| {
                    Vec3::new(
                        (p.x * NM_TO_ANGSTROM) as f32,
                        (p.y * NM_TO_ANGSTROM) as f32,
                        (p.z * NM_TO_ANGSTROM) as f32,
                    )
                })
                .collect();

            let water_block = &frame.atom_posits[solute_end..];
            let n_water_mols = water_block.len() / OPC_SITES_PER_MOL;

            let mut water_o_posits = Vec::with_capacity(n_water_mols);
            let mut water_h0_posits = Vec::with_capacity(n_water_mols);
            let mut water_h1_posits = Vec::with_capacity(n_water_mols);

            for i in 0..n_water_mols {
                let base = i * OPC_SITES_PER_MOL;
                let to_vec3 = |p: &lin_alg::f64::Vec3| {
                    Vec3::new(
                        (p.x * NM_TO_ANGSTROM) as f32,
                        (p.y * NM_TO_ANGSTROM) as f32,
                        (p.z * NM_TO_ANGSTROM) as f32,
                    )
                };

                water_o_posits.push(to_vec3(&water_block[base]));
                water_h0_posits.push(to_vec3(&water_block[base + 1]));
                water_h1_posits.push(to_vec3(&water_block[base + 2]));
                // base + 3 is the MW virtual site — no Snapshot field for it.
            }

            let energy_data = frame
                .energy
                .as_ref()
                .map(|f| SnapshotEnergyData::from(f.clone()));

            Snapshot {
                time: frame.time,
                atom_posits,
                water_o_posits,
                water_h0_posits,
                water_h1_posits,
                energy_data,
                ..Snapshot::default()
            }
        })
        .collect()
}

/// Convert `Snapshot` values into GROMACS trajectory frames.
///
/// This is the inverse of `gromacs_frames_to_ss`:
/// - Positions are converted from Å → nm (÷ 10).
/// - Velocities are converted from Å/ps → nm/ps (÷ 10), when present.
/// - Solute atoms come first, followed by water molecules laid out as
///   [OW, HW1, HW2] per molecule.  The OPC MW virtual site is omitted
///   because it was discarded on load and its position is unknown.
/// - Water velocities (one COM velocity per molecule) are replicated to
///   all three sites (OW, HW1, HW2) when available.
pub fn ss_to_gromacs_frames(ss: &[Snapshot]) -> Vec<GromacsFrame> {
    let to_nm = |p: &Vec3| -> lin_alg::f64::Vec3 {
        lin_alg::f64::Vec3 {
            x: p.x as f64 / 10.0,
            y: p.y as f64 / 10.0,
            z: p.z as f64 / 10.0,
        }
    };

    ss.iter()
        .map(|snap| {
            // Solute atoms (Å → nm).
            let mut atom_posits: Vec<lin_alg::f64::Vec3> =
                snap.atom_posits.iter().map(to_nm).collect();

            // Water sites: OW, HW1, HW2 per molecule (no MW virtual site).
            let n_water = snap.water_o_posits.len();
            for i in 0..n_water {
                atom_posits.push(to_nm(&snap.water_o_posits[i]));
                atom_posits.push(to_nm(&snap.water_h0_posits[i]));
                atom_posits.push(to_nm(&snap.water_h1_posits[i]));
            }

            // Velocities: solute then water, all Å/ps → nm/ps.
            let atom_velocities = if let Some(vels) = &snap.atom_velocities {
                let mut all_vels: Vec<lin_alg::f64::Vec3> = vels.iter().map(to_nm).collect();

                if let Some(water_vels) = &snap.water_velocities {
                    for wv in water_vels {
                        let v = to_nm(wv);
                        all_vels.push(v); // OW
                        all_vels.push(v); // HW1
                        all_vels.push(v); // HW2
                    }
                }

                all_vels
            } else {
                Vec::new()
            };

            // Forces: kcal/(mol·Å) → kJ/(mol·nm): multiply by 41.84.
            let atom_forces = if let Some(forces) = &snap.force {
                let to_kj_nm = |f: &Vec3| -> lin_alg::f64::Vec3 {
                    lin_alg::f64::Vec3 {
                        x: f.x as f64 * 41.84,
                        y: f.y as f64 * 41.84,
                        z: f.z as f64 * 41.84,
                    }
                };
                forces.iter().map(to_kj_nm).collect()
            } else {
                Vec::new()
            };

            GromacsFrame {
                time: snap.time,
                atom_posits,
                atom_velocities,
                atom_forces,
                energy: None,
            }
        })
        .collect()
}
