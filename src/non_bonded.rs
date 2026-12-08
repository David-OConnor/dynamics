//! For VDW and Coulomb forces

use std::{collections::HashMap, f64::consts::PI, ops::AddAssign};

#[cfg(feature = "encode")]
use bincode::{Decode, Encode};
use ewald::{PmeRecip, force_coulomb_short_range, get_grid_n};
#[allow(unused)]
use lin_alg::f32::{Vec3x8, Vec3x16, f32x8, f32x16};
use lin_alg::{f32::Vec3, f64::Vec3 as Vec3F64};
use rayon::prelude::*;
use statrs::function::erf::erf;

#[cfg(any(feature = "cuda", feature = "hip"))]
use crate::gpu_interface::force_nonbonded_gpu;
use crate::{
    AtomDynamics, ComputationDevice, MdOverrides, MdState,
    alchemical::{
        SOFT_CORE_ALPHA, SOFT_CORE_POWER, SOFT_CORE_SIGMA_MIN, staged_decoupling_schedule,
    },
    barostat::SimBox,
    forces::{LjModCoeffs, force_e_lj_mod},
    solvent::{ForcesOnWaterMol, WaterModel, WaterMolOpc, WaterSite},
    validate_mol_start_indices,
};
#[allow(unused)]
use crate::{AtomDynamicsx8, AtomDynamicsx16};

// // Å. 9-12 should be fine; there is very little VDW force > this range due to
// // the ^-7 falloff.
// pub const CUTOFF_VDW: f32 = 12.0;

// Ewald SPME approximation for Coulomb force

// Instead of a hard cutoff between short and long-range forces, these
// parameters control a smooth taper.
// Our neighbor list must use the same cutoff as this, so we use it directly.

// The distance beyond which we truncate the real-space erfc-screened interaction.
// This is not used for the reciprical part.
// We don't use a taper, for now.
// const LONG_RANGE_SWITCH_START: f64 = 8.0; // start switching (Å)

// pub const LONG_RANGE_CUTOFF: f32 = 12.0; // Å

// // A bigger α means more damping, and a smaller real-space contribution. (Cheaper real), but larger
// // reciprocal load.
// // Common rule for α: erfc(α r_c) ≲ 10⁻⁴…10⁻⁵
// pub const EWALD_ALPHA: f32 = 0.35; // Å^-1. 0.35 is good for cutoff of 10–12 Å.

/// Scale factors for non-bonded interactions between atoms separated by three bonds (1-4 pairs).
/// These are part of a force field's definition, so each molecule's 1-4 pairs use the factors of
/// the force field its parameters come from.
///
/// See Amber RM, section 15, "1-4 Non-Bonded Interaction Scaling"
/// "Non-bonded interactions between atoms separated by three consecutive bonds... require a special
/// treatment in Amber force fields."
#[cfg_attr(feature = "encode", derive(Encode, Decode))]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Scale14 {
    /// Multiplies LJ force and energy. This is 1/SCNB in Amber terms.
    pub lj: f32,
    /// Multiplies Coulomb force and energy. This is 1/SCEE in Amber terms.
    pub coulomb: f32,
}

impl Scale14 {
    /// "By default, vdW 1-4 interactions are divided (scaled down) by a factor of 2.0, electrostatic
    /// 1-4 terms by a factor of 1.2." (SCNB = 2.0, SCEE = 1.2) Used by ff19SB, GAFF2, lipid21, OL3,
    /// OL24, and OpenFF.
    pub const AMBER: Self = Self {
        lj: 0.5,
        coulomb: 1.0 / 1.2,
    };
    /// OPLS-AA scales both LJ and electrostatic 1-4 interactions by one half.
    pub const OPLS: Self = Self {
        lj: 0.5,
        coulomb: 0.5,
    };

    /// GLYCAM carbohydrates leave 1-4 interactions unscaled. (SCNB = SCEE = 1.0)
    pub const GLYCAM: Self = Self {
        lj: 1.0,
        coulomb: 1.0,
    };
}

impl Default for Scale14 {
    fn default() -> Self {
        Self::AMBER
    }
}

/// The non-bonded interaction of a 1-4 pair: Its scale factors, and optionally LJ parameters
/// that replace the pair's normal ones, e.g. CHARMM's special 1-4 parameters.
#[cfg_attr(feature = "encode", derive(Encode, Decode))]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Pair14 {
    pub scale: Scale14,
    /// (σ Å, ε kcal/mol), before scaling.
    pub lj: Option<(f32, f32)>,
}

impl From<Scale14> for Pair14 {
    fn from(scale: Scale14) -> Self {
        Self { scale, lj: None }
    }
}

/// Pair-specific LJ parameters (σ Å, ε kcal/mol) by force field type, which override the
/// combining rule. (CHARMM's NBFIX) Keys may be in either order.
pub type NbFix = HashMap<(String, String), (f32, f32)>;

/// How we combine per-atom LJ parameters into pair parameters. This is part of a force field's
/// definition.
#[cfg_attr(feature = "encode", derive(Encode, Decode))]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub enum LjCombiningRule {
    /// σ = (σ_i + σ_j) / 2, ε = √(ε_i ε_j). Amber, CHARMM, and OpenFF. GROMACS `comb-rule = 2`.
    #[default]
    LorentzBerthelot,
    /// σ = √(σ_i σ_j), ε = √(ε_i ε_j). OPLS-AA. GROMACS `comb-rule = 3`.
    Geometric,
}

impl LjCombiningRule {
    pub(crate) fn for_system(self, mut rules: impl Iterator<Item = Self>) -> Self {
        let Some(first) = rules.next() else {
            return self;
        };

        if rules.all(|rule| rule == first) {
            first
        } else {
            self
        }
    }

    /// Keep a shared molecule rule, or use the system rule for unlike solutes.
    /// Water and added ions use the rule of their solute partner.
    fn for_pair(self, a: Option<Self>, b: Option<Self>) -> Self {
        match (a, b) {
            (Some(a), Some(b)) if a == b => a,
            (Some(rule), None) | (None, Some(rule)) => rule,
            _ => self,
        }
    }

    /// Returns (σ, ε) for a pair. Order doesn't matter.
    pub fn combine(self, sigma_0: f32, eps_0: f32, sigma_1: f32, eps_1: f32) -> (f32, f32) {
        let σ = match self {
            Self::LorentzBerthelot => 0.5 * (sigma_0 + sigma_1),
            Self::Geometric => (sigma_0 * sigma_1).sqrt(),
        };
        let ε = (eps_0 * eps_1).sqrt();

        (σ, ε)
    }
}

/// How the LJ interaction is brought to zero at `MdConfig::lj_cutoff`. See the GROMACS reference
/// manual, "Modified non-bonded interactions".
#[cfg_attr(feature = "encode", derive(Encode, Decode))]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub enum LjModifier {
    /// Truncate at the cutoff; force and energy drop to zero there. This is Amber's convention.
    #[default]
    None,
    /// Shift the potential by a constant so it's zero at the cutoff. Forces are unchanged.
    /// GROMACS `Potential-shift`.
    PotentialShift,
    /// Smoothly switch the force to zero between `r_switch` (Å) and the cutoff, and shift the
    /// potential to match. GROMACS `Force-switch`. CHARMM36 uses this with `r_switch` = 10 Å, and a
    /// 12 Å cutoff.
    ForceSwitch { r_switch: f32 },
}

// Multiply by this to convert partial charges from elementary charge (What we store in Atoms loaded from mol2
// files and amino19.lib.) to the self-consistent amber units required to calculate Coulomb force.
// We apply this to dynamic and static atoms when building Indexed params, and to solvent molecules
// on their construction. We do not apply this during integration.
// Electrostatic constant: 332.0522 kcal·Å/(mol·e²). This is the square root of that.
pub const CHARGE_UNIT_SCALER: f32 = 18.2223;

/// We use this to load the correct data from LJ lookup tables. Since we use indices,
/// we must index correctly into the dynamic, or static tables. We have single-index lookups
/// for atoms acting on solvent, since there is only one O LJ type.
#[derive(Debug)]
pub enum LjTableIndices {
    /// (tgt, src)
    StdStd((usize, usize)),
    /// (dyn tgt or src)), with water O.
    StdWater(usize),
    /// (dyn tgt or src)), with water H.
    StdWaterH(usize),
    /// One value, stored as a constant (Water O -> Water O)
    WaterWater,
    WaterWaterOH,
    WaterWaterHH,
}

/// We cache σ and ε on the first step, then use it on the others. This increases
/// memory use, and reduces CPU use. We use indices, as they're faster than HashMaps.
/// The indices are flattened, of each interaction pair. Values are (σ, ε).
///
/// Water sites have one set of parameters each, so water-water pairs have one per site pair.
#[derive(Default)]
pub struct LjTables {
    /// Non-solvent, non-solvent interactions. Upper triangle.
    pub std: Vec<(f32, f32)>,
    /// Water O, non-solvent interactions.
    pub water_std: Vec<(f32, f32)>,
    /// Water H, non-solvent interactions. Only used by water models with LJ on H.
    pub water_std_h: Vec<(f32, f32)>,
    /// Water O, water O. Combining identical atoms yields their own parameters under any rule.
    pub water_water: (f32, f32),
    pub water_water_oh: (f32, f32),
    pub water_water_hh: (f32, f32),
    pub n_std: usize,
}

#[allow(unused)]
#[derive(Default)]
pub struct LjTablesx8 {
    /// Non-solvent, non-solvent interactions. Upper triangle.
    pub std: Vec<(f32x8, f32x8)>,
    /// Water, non-solvent interactions.
    pub water_std: Vec<(f32x8, f32x8)>,
    pub n_std: [usize; 8],
}

#[allow(unused)]
#[derive(Default)]
pub struct LjTablesx16 {
    /// Non-solvent, non-solvent interactions. Upper triangle.
    pub std: Vec<(f32x16, f32x16)>,
    /// Water, non-solvent interactions.
    pub water_std: Vec<(f32x16, f32x16)>,
    pub n_std: [usize; 16],
}

// todo note: On large systems, this can have very high memory use. Consider
// todo setting up your table by atom type, instead of by atom, if that proves to be a problem.
impl LjTables {
    /// Create an indexed table, flattened. `nbfix` overrides the combining rule for pairs of
    /// non-solvent atoms, by their force field types.
    pub fn new(
        atoms: &[AtomDynamics],
        water_model: &WaterModel,
        rule: LjCombiningRule,
        nbfix: &NbFix,
        atom_rules: &[LjCombiningRule],
    ) -> Self {
        let rule = rule.for_system(atom_rules.iter().copied());
        let atom_rules = if atom_rules.iter().all(|&r| r == rule) {
            &[]
        } else {
            atom_rules
        };
        let n_std = atoms.len();
        let (s_o, e_o) = (water_model.lj_sigma_o, water_model.lj_eps_o);
        let (s_h, e_h) = (water_model.lj_sigma_h, water_model.lj_eps_h);
        let water_water = (s_o, e_o);
        let water_water_oh = rule.combine(s_o, e_o, s_h, e_h);
        let water_water_hh = (s_h, e_h);

        if n_std == 0 {
            // Otherwise, we will get an out-of-bounds error when subtracting.
            return Self {
                water_water,
                water_water_oh,
                water_water_hh,
                ..Default::default()
            };
        }

        // NBFIX by small type indices, for speed: Only types that appear in NBFIX entries.
        let mut type_ids: HashMap<&str, usize> = HashMap::new();
        for (t0, t1) in nbfix.keys() {
            for t in [t0, t1] {
                let n = type_ids.len();
                type_ids.entry(t.as_str()).or_insert(n);
            }
        }
        let n_types = type_ids.len();
        let mut nbfix_table = vec![None; n_types * n_types];
        for ((t0, t1), v) in nbfix {
            let (a, b) = (type_ids[t0.as_str()], type_ids[t1.as_str()]);
            nbfix_table[a * n_types + b] = Some(*v);
            nbfix_table[b * n_types + a] = Some(*v);
        }
        let atom_type_ids: Vec<Option<usize>> = atoms
            .iter()
            .map(|a| type_ids.get(a.force_field_type.as_str()).copied())
            .collect();

        // Construct an upper triangle table, excluding reverse order, and self interactions.
        let mut std = Vec::with_capacity(n_std * (n_std - 1) / 2);

        for (i_0, atom_0) in atoms.iter().enumerate() {
            for (i_1, atom_1) in atoms.iter().enumerate() {
                if i_1 <= i_0 {
                    continue;
                }
                if let (Some(a), Some(b)) = (atom_type_ids[i_0], atom_type_ids[i_1])
                    && let Some(v) = nbfix_table[a * n_types + b]
                {
                    std.push(v);
                    continue;
                }
                let pair_rule =
                    rule.for_pair(atom_rules.get(i_0).copied(), atom_rules.get(i_1).copied());
                std.push(pair_rule.combine(
                    atom_0.lj_sigma,
                    atom_0.lj_eps,
                    atom_1.lj_sigma,
                    atom_1.lj_eps,
                ));
            }
        }

        // One LJ pair per dynamic atom vs solvent O, and vs solvent H.
        let mut water_std = Vec::with_capacity(n_std);
        let mut water_std_h = Vec::with_capacity(n_std);
        for (i, atom) in atoms.iter().enumerate() {
            let water_rule = rule.for_pair(atom_rules.get(i).copied(), None);
            water_std.push(water_rule.combine(atom.lj_sigma, atom.lj_eps, s_o, e_o));
            water_std_h.push(water_rule.combine(atom.lj_sigma, atom.lj_eps, s_h, e_h));
        }

        Self {
            std,
            water_std,
            water_std_h,
            water_water,
            water_water_oh,
            water_water_hh,
            n_std,
        }
    }

    /// Get (σ, ε)
    pub fn lookup(&self, i: &LjTableIndices) -> (f32, f32) {
        match i {
            LjTableIndices::StdStd((i_0, i_1)) => {
                // Map to (i<j), then index into the packed upper triangle (row-major).
                let (i, j) = if i_0 < i_1 {
                    (*i_0, *i_1)
                } else {
                    (*i_1, *i_0)
                };

                if i >= self.n_std {
                    println!("I > i: {i} std: {}", self.n_std);
                }

                if j >= self.n_std {
                    println!("J > J: {j} std: {}", self.n_std);
                }

                // Elements before row i: sum_{r=0}^{i-1} (N-1-r) = i*(2N - i - 1)/2
                // Offset within row i: (j - i - 1)
                let idx = i * (2 * self.n_std - i - 1) / 2 + (j - i - 1);

                self.std[idx]
            }
            LjTableIndices::StdWater(ix) => self.water_std[*ix],
            LjTableIndices::StdWaterH(ix) => self.water_std_h[*ix],
            LjTableIndices::WaterWater => self.water_water,
            LjTableIndices::WaterWaterOH => self.water_water_oh,
            LjTableIndices::WaterWaterHH => self.water_water_hh,
        }
    }
}

impl AddAssign<Self> for ForcesOnWaterMol {
    fn add_assign(&mut self, rhs: Self) {
        self.f_o += rhs.f_o;
        self.f_h0 += rhs.f_h0;
        self.f_h1 += rhs.f_h1;
        self.f_m += rhs.f_m;
    }
}

#[derive(Copy, Clone)]
pub enum BodyRef {
    NonWater(usize),
    // Static(usize),
    Water { mol: usize, site: WaterSite },
}

impl BodyRef {
    pub(crate) fn get<'a>(
        &self,
        non_waters: &'a [AtomDynamics],
        waters: &'a [WaterMolOpc],
    ) -> &'a AtomDynamics {
        match *self {
            BodyRef::NonWater(i) => &non_waters[i],
            BodyRef::Water { mol, site } => waters[mol].site(site),
        }
    }
}

pub struct NonBondedPair {
    pub tgt: BodyRef,
    pub src: BodyRef,
    /// Present if this is a 1-4 pair.
    pub pair_14: Option<Pair14>,
    pub lj_indices: LjTableIndices,
    pub calc_lj: bool,
    pub calc_coulomb: bool,
    pub symmetric: bool,
    /// True when this pair is a cross interaction between the alchemical molecule
    /// and the rest of the system, and therefore should use alchemical LJ/Coulomb
    /// handling.
    /// False unless using an alchemical free-energy computation.
    pub alch_interaction: bool,
}

/// Add a force into the right accumulator (std or solvent). Static never accumulates.
fn add_to_sink(
    sink_non_water: &mut [Vec3F64],
    sink_wat: &mut [ForcesOnWaterMol],
    body_type: BodyRef,
    f: Vec3F64,
) {
    match body_type {
        BodyRef::NonWater(i) => sink_non_water[i] += f,
        BodyRef::Water { mol, site } => match site {
            WaterSite::O => sink_wat[mol].f_o += f,
            WaterSite::M => sink_wat[mol].f_m += f,
            WaterSite::H0 => sink_wat[mol].f_h0 += f,
            WaterSite::H1 => sink_wat[mol].f_h1 += f,
        },
        // BodyRef::Static(_) => (),
    }
}

lin_alg::simd_dispatch! {
/// Pack current pair data; discard padding before accumulation.
fn nonbonded_batch(
    pairs: &[NonBondedPair],
    atoms: &[AtomDynamics],
    water: &[WaterMolOpc],
    cell: &SimBox,
    tables: &LjTables,
    overrides: &MdOverrides,
    lambda: f64,
    alpha: f32,
    cutoff: f32,
    lj_mod: &LjModCoeffs,
) -> [(Vec3, f32, f32, f64); 8] {
    let mut diff = [Vec3::new_zero(); 8];
    let mut sigma = [0.; 8];
    let mut eps = [0.; 8];
    let mut q0 = [0.; 8];
    let mut q1 = [0.; 8];
    let mut lj_scale = [1.; 8];
    let mut coul_scale = [1.; 8];
    for (i, p) in pairs.iter().enumerate() {
        let tgt = p.tgt.get(atoms, water);
        let src = p.src.get(atoms, water);
        diff[i] = cell.min_image(tgt.posit - src.posit);
        if p.alch_interaction || diff[i].magnitude_squared() < 1e-12 {
            continue;
        }

        if p.calc_lj && !overrides.lj_disabled {
            (sigma[i], eps[i]) = p
                .pair_14
                .and_then(|p| p.lj)
                .unwrap_or_else(|| tables.lookup(&p.lj_indices));
        }
        if p.calc_coulomb && !overrides.coulomb_disabled {
            q0[i] = tgt.partial_charge;
            q1[i] = src.partial_charge;
        }
        if let Some(p) = p.pair_14 {
            lj_scale[i] = p.scale.lj;
            coul_scale[i] = p.scale.coulomb;
        }
    }

    let s = f32x8::splat;
    let diff_v = Vec3x8::from_array(diff);
    let dist_sq = diff_v.magnitude_squared();
    let safe_dist_sq = dist_sq.lt(s(1e-12)).select(s(1.), dist_sq);
    let dist = safe_dist_sq.sqrt();
    let inv = s(1.) / dist;
    let dir = diff_v * inv;
    let eps = dist
        .gt(s(lj_mod.cutoff))
        .select(s(0.), f32x8::from_array(eps));
    let (flj, elj) =
        crate::forces::force_e_lj_mod_x8(dir, dist, inv, f32x8::from_array(sigma), eps, lj_mod);
    let (fc, ec) = ewald::force_coulomb_short_range_x8(
        dir,
        dist,
        inv,
        f32x8::from_array(q0),
        f32x8::from_array(q1),
        s(cutoff),
        s(alpha),
    );
    let force = (flj * f32x8::from_array(lj_scale) + fc * f32x8::from_array(coul_scale)).to_array();
    let energy =
        (elj * f32x8::from_array(lj_scale) + ec * f32x8::from_array(coul_scale)).to_array();
    let mut result = [(Vec3::new_zero(), 0., 0., 0.); 8];
    for (i, p) in pairs.iter().enumerate() {
        if p.alch_interaction {
            let mut virial = 0.;
            let (f, e, dh) = f_nonbonded_cpu(
                &mut virial,
                p.tgt.get(atoms, water),
                p.src.get(atoms, water),
                cell,
                p.pair_14,
                &p.lj_indices,
                tables,
                p.calc_lj,
                p.calc_coulomb,
                overrides,
                alpha,
                cutoff,
                lj_mod,
                Some(lambda as f32),
            );
            result[i] = (f, e, dh, virial);
        } else if diff[i].magnitude_squared() >= 1e-12 {
            result[i] = (force[i], energy[i], 0., diff[i].dot(force[i]) as f64);
        }
    }

    result
}

}

/// Applies non-bonded force in parallel (CPU thread-pool) over a set of atoms, with indices assigned
/// upstream.
///
/// Returns (forces on non-solvent atoms, forces on solvent molecules, virial, potential energy total,
/// potential energy between molecule pairs. (kcal/mol)
fn calc_force_cpu(
    pairs: &[NonBondedPair],
    atoms_std: &[AtomDynamics],
    water: &[WaterMolOpc],
    cell: &SimBox,
    lj_tables: &LjTables,
    overrides: &MdOverrides,
    mol_start_indices: &[usize],
    // For alchemical free-energy computation. Ignored unless a pair has
    // alch_interaction = true.
    lambda_alch: f64,
    spme_alpha: f32,
    coulomb_cutoff: f32,
    lj_mod: &LjModCoeffs,
) -> (Vec<Vec3F64>, Vec<ForcesOnWaterMol>, f64, f64, Vec<f64>, f64) {
    let n_std = atoms_std.len();
    let n_wat = water.len();
    let n_mol = mol_start_indices.len();

    // Map atom -> molecule once. The previous implementation binary-searched
    // molecule starts twice for every non-water pair in the hot force loop.
    let atom_to_mol = atom_to_mol_indices(n_std, mol_start_indices);

    let min_batches = pairs
        .len()
        .div_ceil(rayon::current_num_threads())
        .div_ceil(8)
        .max(32);

    pairs
        .par_chunks(8)
        .with_min_len(min_batches)
        .fold(
            || {
                (
                    // Sums as f64.
                    vec![Vec3F64::new_zero(); n_std],
                    vec![ForcesOnWaterMol::default(); n_wat],
                    0.0_f64,                                       // Virial sum
                    0.0_f64,                                       // Energy sum
                    vec![0.0_f64; mol_start_indices.len().pow(2)], // Per-pair
                    0.0_f64,                                       // Alchemical dH/dlambda
                )
            },
            |(
                mut f_std,
                mut f_wat,
                mut virial,
                mut energy,
                mut energy_between_mols,
                mut alch_dh_dl,
            ),
             batch| {
                let values = nonbonded_batch(
                    batch,
                    atoms_std,
                    water,
                    cell,
                    lj_tables,
                    overrides,
                    lambda_alch,
                    spme_alpha,
                    coulomb_cutoff,
                    lj_mod,
                );
                for (p, (f, e_pair, dh_dl_pair, pair_virial)) in batch.iter().zip(values) {
                    virial += pair_virial;

                    // Convert to f64 prior to summing.
                    let f: Vec3F64 = f.into();
                    add_to_sink(&mut f_std, &mut f_wat, p.tgt, f);
                    if p.symmetric {
                        add_to_sink(&mut f_std, &mut f_wat, p.src, -f);
                    }

                    // We are not interested, in this point, at potential energy that only involves solvent atoms.
                    // We skip solvent-solvent.
                    let involves_std = matches!(p.tgt, BodyRef::NonWater(_))
                        || matches!(p.src, BodyRef::NonWater(_));

                    if involves_std {
                        energy += e_pair as f64;
                    }

                    if p.alch_interaction {
                        alch_dh_dl += dh_dl_pair as f64;
                    }

                    // todo: QC this!
                    // Experimenting with per-mol potential energy.
                    if let (BodyRef::NonWater(i_tgt), BodyRef::NonWater(i_src)) = (p.tgt, p.src) {
                        let m_t = atom_to_mol[i_tgt];
                        let m_s = atom_to_mol[i_src];
                        let idx_ts = m_t * n_mol + m_s;
                        energy_between_mols[idx_ts] += e_pair as f64;

                        // make it symmetric so callers don't have to
                        if m_t != m_s {
                            let idx_st = m_s * n_mol + m_t;
                            energy_between_mols[idx_st] += e_pair as f64;
                        }
                    }
                }

                (
                    f_std,
                    f_wat,
                    virial,
                    energy,
                    energy_between_mols,
                    alch_dh_dl,
                )
            },
        )
        .reduce(
            || {
                (
                    vec![Vec3F64::new_zero(); n_std],
                    vec![ForcesOnWaterMol::default(); n_wat],
                    0.0_f64,
                    0.0_f64,
                    vec![0.0_f64; mol_start_indices.len().pow(2)],
                    0.0_f64,
                )
            },
            |(mut f_on_std, mut f_on_water, virial_a, e_a, mut em_a, dhdl_a),
             (db, wb, virial_b, e_b, em_b, dhdl_b)| {
                for i in 0..n_std {
                    f_on_std[i] += db[i];
                }
                for i in 0..n_wat {
                    f_on_water[i].f_o += wb[i].f_o;
                    f_on_water[i].f_m += wb[i].f_m;
                    f_on_water[i].f_h0 += wb[i].f_h0;
                    f_on_water[i].f_h1 += wb[i].f_h1;
                }

                // Merge per-molecule energy
                for i in 0..em_a.len() {
                    em_a[i] += em_b[i];
                }

                // (f_on_std, f_on_water, virial_a + virial_b, e_a + e_b)
                (
                    f_on_std,
                    f_on_water,
                    virial_a + virial_b,
                    e_a + e_b,
                    em_a,
                    dhdl_a + dhdl_b,
                )
            },
        )
}

// #[cfg(target_arch = "x86_64")]
// fn calc_force_x8(
//     pairs: &[NonBondedPair],
//     atoms_std: &[AtomDynamicsx8],
//     solvent: &[WaterMolx8],
//     cell: &SimBox,
//     lj_tables: &LjTablesx8,
// ) -> (Vec<Vec3x8>, Vec<ForcesOnWaterMol>, f64, f64) {
// }
//
// #[cfg(target_arch = "x86_64")]
// fn calc_force_x16(
//     pairs: &[NonBondedPair],
//     atoms_std: &[AtomDynamicsx16],
//     solvent: &[WaterMolx16],
//     cell: &SimBox,
//     lj_tables: &LjTablesx16,
// ) -> (Vec<Vec3x16>, Vec<ForcesOnWaterMol>, f64, f64) {
// }

impl MdState {
    /// Run the appropriate force-computation function to get force on non-solvent atoms, force
    /// on solvent atoms, and virial sum for the barostat. Uses GPU if available.
    ///
    /// Applies Coulomb and Van der Waals (Lennard-Jones) forces on non-solvent atoms, in place.
    /// We use the MD-standard [S]PME approach to handle approximated Coulomb forces. This function
    /// applies forces from non-solvent, and solvent sources.
    pub fn apply_nonbonded_forces(&mut self, dev: &ComputationDevice) {
        // Small molecules may have only excluded pairs. Bonded and reciprocal
        // forces still run, but there is no short-range work or CUDA launch.
        if self.nb_pairs.is_empty() {
            return;
        }

        #[cfg(any(feature = "cuda", feature = "hip"))]
        let dev = if self.gpu_kernels.is_some()
            && self.forces_posits_gpu.is_some()
            && self.per_neighbor_gpu.is_some()
        {
            dev
        } else {
            &ComputationDevice::Cpu
        };

        let lj_mod = LjModCoeffs::new(self.cfg.lj_modifier, self.cfg.lj_cutoff);

        let (f_on_non_water, f_on_water, virial, energy, energy_between_mols, alch_dh_dl) =
            match dev {
                ComputationDevice::Cpu => calc_force_cpu(
                    &self.nb_pairs,
                    &self.atoms,
                    &self.water,
                    &self.cell,
                    &self.lj_tables,
                    &self.cfg.overrides,
                    &self.mol_start_indices,
                    self.alchemical.lambda,
                    self.cfg.spme_alpha,
                    self.cfg.coulomb_cutoff,
                    &lj_mod,
                ),
                // CUDA or HIP.
                #[cfg(any(feature = "cuda", feature = "hip"))]
                _ => force_nonbonded_gpu(
                    dev.gpu_stream().unwrap(),
                    self.gpu_kernels.as_ref().unwrap(),
                    &self.nb_pairs,
                    &self.atoms,
                    &self.water,
                    self.cell.extent,
                    self.forces_posits_gpu.as_mut().unwrap(),
                    self.per_neighbor_gpu.as_ref().unwrap(),
                    &self.cfg.overrides,
                    self.alchemical.lambda,
                    &lj_mod,
                ),
            };

        // println!("\nF short-range: {}", f_on_non_water[0]);

        // `.into()` below converts accumulated forces to f32.
        for (i, tgt) in self.atoms.iter_mut().enumerate() {
            let f: Vec3 = f_on_non_water[i].into();
            tgt.force += f;
        }

        for (i, tgt) in self.water.iter_mut().enumerate() {
            let f = f_on_water[i];
            let f_0: Vec3 = f.f_o.into();
            let f_m: Vec3 = f.f_m.into();
            let f_h0: Vec3 = f.f_h0.into();
            let f_h1: Vec3 = f.f_h1.into();

            tgt.o.force += f_0;
            tgt.m.force += f_m;
            tgt.h0.force += f_h0;
            tgt.h1.force += f_h1;
        }

        self.potential_energy += energy;
        self.potential_energy_nonbonded += energy;

        self.barostat.virial.nonbonded_short_range += virial;

        // todo; not sure. For one mol, we get 1 and 0.
        if energy_between_mols.len() == self.potential_energy_between_mols.len() {
            for (i, e) in self.potential_energy_between_mols.iter_mut().enumerate() {
                *e += energy_between_mols[i];
            }
        }

        self.alchemical.dh_dl += alch_dh_dl;
    }

    /// [Re] initialize non-bonded interaction pairs between atoms. Do this whenever we rebuild neighbors.
    /// Build the neighbors set prior to running this.
    pub(crate) fn setup_pairs(&mut self) {
        let atoms = &self.atoms;
        let n_std = self.atoms.len();
        let n_water_mols = self.water.len();
        let atom_to_mol = atom_to_mol_indices(n_std, &self.mol_start_indices);
        let atom_to_mol = atom_to_mol.as_slice();

        let alch_mol_idx = self.alchemical.mol_idx;
        // CHARMM's TIP3P, for example, has LJ on H.
        let water_h_lj = self.water_model.lj_eps_h > 0.;

        let sites = [WaterSite::O, WaterSite::M, WaterSite::H0, WaterSite::H1];

        // todo: You can probably consolidate even further. Instead of calling apply_force
        // todo per each category, you can assemble one big set of pairs, and call it once.
        // todo: This has performance and probably code organization benefits. Maybe try
        // todo after you get the intial version working. Will have to add symmetric to pairs.

        // ------ Forces from other dynamic atoms on dynamic ones ------

        // Exclusions and scaling apply to std-std interactions only.
        let exclusions = &self.pairs_excluded_12_13;
        let scaled_set = &self.pairs_14_scaled;

        // Set up pairs ahead of time; conducive to parallel iteration. We skip excluded pairs,
        // and mark scaled ones. These pairs, in symmetric cases (e.g. std-std), only
        let pairs_std_std: Vec<_> = (0..n_std)
            .flat_map(|i_tgt| {
                self.neighbors_nb.std_std[i_tgt]
                    .iter()
                    .copied()
                    .filter(move |&j| j > i_tgt) // Ensure stable order
                    .filter_map(move |i_src| {
                        if atoms[i_src].bonded_only || atoms[i_tgt].bonded_only {
                            return None;
                        }

                        let key = (i_tgt, i_src);
                        if exclusions.contains(&key) {
                            return None;
                        }
                        let pair_14 = scaled_set.get(&key).copied();
                        let alch_interaction = alch_mol_idx.is_some_and(|m_alch| {
                            let tgt_is_alch = atom_to_mol[i_tgt] == m_alch;
                            let src_is_alch = atom_to_mol[i_src] == m_alch;
                            tgt_is_alch ^ src_is_alch
                        });

                        Some(NonBondedPair {
                            tgt: BodyRef::NonWater(i_tgt),
                            src: BodyRef::NonWater(i_src),
                            pair_14,
                            lj_indices: LjTableIndices::StdStd(key),
                            calc_lj: true,
                            calc_coulomb: true,
                            symmetric: true,
                            alch_interaction,
                        })
                    })
            })
            .collect();

        // todo: Look at water_water
        // todo: In general, your static exclusions will get messed up with this logic.

        // Forces from solvent on non-solvent atoms, and vice-versa
        let mut pairs_std_water: Vec<_> = (0..n_std)
            .flat_map(|i_std| {
                self.neighbors_nb.std_water[i_std]
                    .iter()
                    .copied()
                    .flat_map(move |i_water| {
                        let alch_interaction =
                            alch_mol_idx.is_some_and(|m_alch| atom_to_mol[i_std] == m_alch);
                        sites.into_iter().map(move |site| NonBondedPair {
                            tgt: BodyRef::NonWater(i_std),
                            src: BodyRef::Water { mol: i_water, site },
                            pair_14: None,
                            lj_indices: if site == WaterSite::O {
                                LjTableIndices::StdWater(i_std)
                            } else {
                                LjTableIndices::StdWaterH(i_std)
                            },
                            calc_lj: site == WaterSite::O || (water_h_lj && site != WaterSite::M),
                            calc_coulomb: site != WaterSite::O,
                            symmetric: true,
                            alch_interaction,
                        })
                    })
            })
            .collect();

        // ------ Water on solvent ------
        let mut pairs_water_water = Vec::new();

        for i_0 in 0..n_water_mols {
            for &i_1 in &self.neighbors_nb.water_water[i_0] {
                if i_1 <= i_0 {
                    continue;
                }

                for &site_0 in &sites {
                    for &site_1 in &sites {
                        let is_o = |s: WaterSite| s == WaterSite::O;
                        let is_h = |s: WaterSite| s == WaterSite::H0 || s == WaterSite::H1;
                        let calc_lj = (is_o(site_0) && is_o(site_1))
                            || (water_h_lj
                                && (is_o(site_0) || is_h(site_0))
                                && (is_o(site_1) || is_h(site_1)));
                        let calc_coulomb = site_0 != WaterSite::O && site_1 != WaterSite::O;
                        let lj_indices = match (is_o(site_0), is_o(site_1)) {
                            (true, true) => LjTableIndices::WaterWater,
                            (true, false) | (false, true) => LjTableIndices::WaterWaterOH,
                            _ => LjTableIndices::WaterWaterHH,
                        };

                        if !(calc_lj || calc_coulomb) {
                            continue;
                        }

                        pairs_water_water.push(NonBondedPair {
                            tgt: BodyRef::Water {
                                mol: i_0,
                                site: site_0,
                            },
                            src: BodyRef::Water {
                                mol: i_1,
                                site: site_1,
                            },
                            pair_14: None,
                            lj_indices,
                            calc_lj,
                            calc_coulomb,
                            symmetric: true,
                            alch_interaction: false,
                        });
                    }
                }
            }
        }

        // todo: Consider just removing the functional parts above, and add to `pairs` directly.
        // Combine pairs into a single set; we compute in one parallel pass.
        let len_added = pairs_std_water.len() + pairs_water_water.len();

        let mut pairs = pairs_std_std;
        pairs.reserve(len_added);

        pairs.append(&mut pairs_std_water);
        pairs.append(&mut pairs_water_water);

        self.nb_pairs = pairs;
    }

    /// We return the values for the case of not running SPME every step; store them for application
    /// in future steps.
    pub(crate) fn handle_spme_recip(&mut self, dev: &ComputationDevice) -> (Vec<Vec3>, f64, f64) {
        let (pos_all, q_all) = self.pack_pme_pos_q();
        let schedule = staged_decoupling_schedule(self.alchemical.lambda);
        let scale = schedule.coulomb_scale as f64;
        let alch_atom_range = self.alchemical_atom_range();

        let (f_recip, e_recip, virial_from_kspace, alch_cross_dh_dl) = match &mut self.pme_recip {
            Some(pme_recip) => {
                let mut eval = |charges: &[f32]| -> (Vec<Vec3>, f64, f64) {
                    match dev {
                        ComputationDevice::Cpu => {
                            let (forces, energy, virial) =
                                pme_recip.forces_and_virial(&pos_all, charges);
                            (forces, energy as f64, virial)
                        }
                        // SPME runs on the CPU with HIP, for now.
                        #[cfg(feature = "hip")]
                        ComputationDevice::Hip(_) => {
                            let (forces, energy, virial) =
                                pme_recip.forces_and_virial(&pos_all, charges);
                            (forces, energy as f64, virial)
                        }
                        #[cfg(feature = "cuda")]
                        #[allow(unused)]
                        ComputationDevice::Gpu(stream) => {
                            #[cfg(any(feature = "cufft", feature = "vkfft"))]
                            if pme_recip.gpu_ready() {
                                let (f, e, virial) =
                                    pme_recip.forces_and_virial_gpu(stream, &pos_all, charges);

                                return (f, e as f64, virial);
                            }

                            let (f, e, virial) = pme_recip.forces_and_virial(&pos_all, charges);

                            (f, e as f64, virial)
                        }
                    }
                };

                if let Some((start, end)) = alch_atom_range {
                    let (f_full, e_full, virial_full) = eval(&q_all);

                    let mut q_env = q_all.clone();
                    for q in &mut q_env[start..end] {
                        *q = 0.0;
                    }
                    let (f_env, e_env, virial_env) = eval(&q_env);

                    let mut q_alch = vec![0.0; q_all.len()];
                    q_alch[start..end].copy_from_slice(&q_all[start..end]);
                    let (f_alch, e_alch, virial_alch) = eval(&q_alch);

                    let f_scaled = f_full
                        .iter()
                        .zip(&f_env)
                        .zip(&f_alch)
                        .map(|((f_full, f_env), f_alch)| {
                            let cross = *f_full - *f_env - *f_alch;
                            *f_env + *f_alch + cross * scale as f32
                        })
                        .collect();

                    let cross_energy = e_full - e_env - e_alch;
                    let cross_virial = virial_full - virial_env - virial_alch;
                    let e_scaled = e_env + e_alch + scale * cross_energy;
                    let virial_scaled = virial_env + virial_alch + scale * cross_virial;

                    (
                        f_scaled,
                        e_scaled,
                        virial_scaled,
                        schedule.coulomb_dscale_dlambda as f64 * cross_energy,
                    )
                } else {
                    let (f, e, virial) = eval(&q_all);
                    (f, e, virial, 0.0)
                }
            }
            None => {
                panic!("No PME recip available; not computing SPME recip.");
            }
        };

        // println!("F Recip: {:.6?}", f_recip[0]);

        self.potential_energy += e_recip as f64;
        self.potential_energy_nonbonded += e_recip as f64;
        self.alchemical.dh_dl += alch_cross_dh_dl;

        // Apply forces; virial comes from the analytical k-space formula, not r·F.
        self.unpack_apply_pme_forces(&f_recip);
        self.barostat.virial.nonbonded_long_range += virial_from_kspace;

        (f_recip, e_recip as f64, virial_from_kspace)
    }

    /// The reciprocal-space (SPME) sum includes every pair of charges. Correct it for pairs we treat
    /// differently in real space: Remove the interaction of excluded pairs (bonded 1-2 and 1-3
    /// pairs, and the sites within each rigid water molecule), and scale it for 1-4 pairs.
    /// See `coulomb_recip_pair`.
    ///
    /// These pairs are few and close together, so this is cheap. We run it every step, including
    /// steps that reuse cached reciprocal forces.
    pub(crate) fn apply_ewald_exclusion_corrections(&mut self) {
        let alpha = self.cfg.spme_alpha;
        let mut energy = 0.0;
        let mut virial = 0.0;

        // (pair, change to the pair's interaction). -1 removes it.
        let excluded = self.pairs_excluded_12_13.iter().map(|&pair| (pair, -1.0));
        let scaled_14 = self
            .pairs_14_scaled
            .iter()
            .map(|(&pair, p)| (pair, p.scale.coulomb - 1.0));

        for ((i, j), change) in excluded.chain(scaled_14) {
            let diff = self
                .cell
                .min_image(self.atoms[i].posit - self.atoms[j].posit);
            let q_0 = self.atoms[i].partial_charge;
            let q_1 = self.atoms[j].partial_charge;

            let Some((f, e)) = coulomb_recip_pair(diff, q_0, q_1, alpha) else {
                continue;
            };
            let f = f * change;

            self.atoms[i].force += f;
            self.atoms[j].force -= f;
            energy += e * change as f64;
            virial += diff.dot(f) as f64;
        }

        // O carries no charge; M, H0, and H1 do.
        const WATER_PAIRS: [(WaterSite, WaterSite); 3] = [
            (WaterSite::M, WaterSite::H0),
            (WaterSite::M, WaterSite::H1),
            (WaterSite::H0, WaterSite::H1),
        ];

        for w in &mut self.water {
            for (site_0, site_1) in WATER_PAIRS {
                let (posit_0, q_0) = {
                    let a = w.site(site_0);
                    (a.posit, a.partial_charge)
                };
                let (posit_1, q_1) = {
                    let a = w.site(site_1);
                    (a.posit, a.partial_charge)
                };
                let diff = self.cell.min_image(posit_0 - posit_1);

                let Some((f, e)) = coulomb_recip_pair(diff, q_0, q_1, alpha) else {
                    continue;
                };

                w.site_mut(site_0).force -= f;
                w.site_mut(site_1).force += f;
                energy -= e;
                virial -= diff.dot(f) as f64;
            }
        }

        self.potential_energy += energy;
        self.potential_energy_nonbonded += energy;
        self.barostat.virial.nonbonded_long_range += virial;
    }

    /// Gather all particles that contribute to PME (non-solvent atoms, solvent sites).
    /// Returns positions wrapped to the primary box, and their charges. We pack (and unpack)
    /// in a predictable way: non-solvent atoms, then solvent, with order as defined below.
    fn pack_pme_pos_q(&self) -> (Vec<Vec3>, Vec<f32>) {
        let n_std = self.atoms.len();
        let n_wat = self.water.len();

        let mut pos = Vec::with_capacity(n_std + 3 * n_wat);
        let mut q = Vec::with_capacity(pos.capacity());

        // Ewald's PME mesh is expressed in a local [0, L) coordinate frame. `SimBox::wrap`
        // preserves the simulation box's absolute origin, so remove that origin before passing
        // positions to PME. This matters for cells centered far from world-space zero.
        let origin = self.cell.bounds_low;

        // Non-solvent atoms.
        for a in &self.atoms {
            pos.push(self.cell.wrap(a.posit) - origin);
            q.push(a.partial_charge); // already scaled to Amber units
        }

        // Water sites. We omit O, as it has no charge.
        for w in &self.water {
            pos.push(self.cell.wrap(w.m.posit) - origin);
            q.push(w.m.partial_charge);

            pos.push(self.cell.wrap(w.h0.posit) - origin);
            q.push(w.h0.partial_charge);

            pos.push(self.cell.wrap(w.h1.posit) - origin);
            q.push(w.h1.partial_charge);
        }

        (pos, q)
    }

    /// Apply PME reciprocal forces to atoms and water sites. In the same order as pack_pme_pos_q.
    /// Virial is computed analytically in the ewald library (forces_and_virial), not here.
    pub(crate) fn unpack_apply_pme_forces(&mut self, forces: &[Vec3]) {
        let water_start = self.atoms.len();

        for (i, f) in forces.iter().enumerate() {
            if i < water_start {
                self.atoms[i].force += *f;
            } else {
                let i_wat = i - water_start;
                let i_wat_mol = i_wat / 3;
                match i_wat % 3 {
                    0 => self.water[i_wat_mol].m.force += *f,
                    1 => self.water[i_wat_mol].h0.force += *f,
                    _ => self.water[i_wat_mol].h1.force += *f,
                }
            }
        }
    }

    /// Re-initializes the SPME based on sim box dimensions. Run this at init, and whenever you
    /// update the sim box. Sets FFT planner dimensions.
    pub(crate) fn regen_pme(&mut self, dev: &ComputationDevice) {
        if self.system_potential.is_some() {
            return;
        }

        let [lx, ly, lz] = self.cell.extent.to_arr();
        let l = (lx, ly, lz);
        let n = get_grid_n(l, self.cfg.spme_mesh_spacing);

        self.pme_recip = Some(match dev {
            // SPME runs on the CPU with HIP, for now.
            #[cfg(feature = "hip")]
            ComputationDevice::Hip(_) => return self.regen_pme(&ComputationDevice::Cpu),
            ComputationDevice::Cpu => {
                #[cfg(any(feature = "vkfft", feature = "cufft"))]
                let v = PmeRecip::new(None, n, l, self.cfg.spme_alpha);
                #[cfg(not(any(feature = "vkfft", feature = "cufft")))]
                let v = PmeRecip::new(n, l, self.cfg.spme_alpha);

                v
            }
            #[cfg(feature = "cuda")]
            ComputationDevice::Gpu(stream) => {
                #[cfg(any(feature = "vkfft", feature = "cufft"))]
                let v = PmeRecip::new(Some(stream), n, l, self.cfg.spme_alpha);

                #[cfg(not(any(feature = "vkfft", feature = "cufft")))]
                let v = PmeRecip::new(n, l, self.cfg.spme_alpha);

                v
            }
        });
    }
}

/// Beutler/GROMACS-style soft-core LJ decoupling for a pair with B-state LJ set
/// to zero.
///
/// Returns `(force, energy, dH/dlambda)` for
/// `V_sc(r, lambda) = (1 - lambda) * V_LJ(r_sc)`. The LJ modifier applies at `r_sc`; with a modifier,
/// the interaction is zero once `r_sc` reaches the cutoff.
pub(crate) fn alchemical_lj_soft_core_decouple(
    dir: Vec3,
    dist_sq: f32,
    sigma: f32,
    eps: f32,
    lambda: f32,
    lj_mod: &LjModCoeffs,
) -> (Vec3, f32, f32) {
    if eps == 0.0 || !eps.is_finite() || !sigma.is_finite() || dist_sq < 0.0 {
        return (Vec3::new_zero(), 0.0, 0.0);
    }

    let lambda = lambda.clamp(0.0, 1.0);
    let scale = 1.0 - lambda;

    if SOFT_CORE_ALPHA <= 0.0 {
        let dist = dist_sq.sqrt();
        if dist <= 0.0 {
            return (Vec3::new_zero(), 0.0, 0.0);
        }
        let (force, energy) = force_e_lj_mod(dir, dist, 1.0 / dist, sigma, eps, lj_mod);
        return (force * scale, energy * scale, -energy);
    }

    let soft_sigma = sigma.max(SOFT_CORE_SIGMA_MIN);
    let soft_sigma6 = soft_sigma.powi(6);
    let dist6 = dist_sq * dist_sq * dist_sq;
    let lambda_power = lambda.powi(SOFT_CORE_POWER);
    let r_sc6 = dist6 + SOFT_CORE_ALPHA * soft_sigma6 * lambda_power;

    if r_sc6 <= 0.0 || !r_sc6.is_finite() {
        return (Vec3::new_zero(), 0.0, 0.0);
    }

    let r_sc = r_sc6.powf(1.0 / 6.0);
    if lj_mod.enabled && r_sc >= lj_mod.cutoff {
        return (Vec3::new_zero(), 0.0, 0.0);
    }

    let inv_r_sc = 1.0 / r_sc;
    let sr = sigma * inv_r_sc;
    let sr6 = sr.powi(6);
    let sr12 = sr6 * sr6;
    let mut hard_force_mag = 24.0 * eps * 2.0f32.mul_add(sr12, -sr6) * inv_r_sc;
    let mut hard_energy = 4.0 * eps * (sr12 - sr6);

    if lj_mod.enabled {
        let (f_corr, e_corr) = lj_mod.correction(r_sc, sigma, eps);
        hard_force_mag += f_corr;
        hard_energy -= e_corr;
    }

    let hard_force = dir * hard_force_mag;

    let dist = dist_sq.sqrt();
    let force_softening = (dist * inv_r_sc).powi(5);
    let force = hard_force * (scale * force_softening);
    let energy = hard_energy * scale;

    let lambda_power_deriv = if SOFT_CORE_POWER == 1 {
        1.0
    } else {
        lambda.powi(SOFT_CORE_POWER - 1)
    };
    let dr_sc_dlambda =
        (SOFT_CORE_POWER as f32) * SOFT_CORE_ALPHA * soft_sigma6 * lambda_power_deriv
            / (6.0 * r_sc.powi(5));
    let dh_dl = -hard_energy - scale * hard_force_mag * dr_sc_dlambda;

    (force, energy, dh_dl)
}

#[allow(clippy::too_many_arguments)]
/// Lennard Jones and (short-range) Coulomb forces. Used by solvent and non-solvent.
/// We run long-range SPME Coulomb force separately.
///
/// We use a distance cutoff for Vdw, enabled by its ^-7 falloff, with the configured modifier.
/// Returns force, potential energy, and this pair's alchemical dH/dlambda
/// contribution. The derivative is zero for ordinary pairs.
pub fn f_nonbonded_cpu(
    virial_w: &mut f64,
    tgt: &AtomDynamics,
    src: &AtomDynamics,
    cell: &SimBox,
    pair_14: Option<Pair14>, // Present for 1-4 pairs.
    lj_indices: &LjTableIndices,
    lj_tables: &LjTables,
    // These flags are for use with forces on solvent.
    calc_lj: bool,
    calc_coulomb: bool,
    overrides: &MdOverrides,
    spme_alpha: f32,
    coulomb_cutoff: f32,
    lj_mod: &LjModCoeffs,
    alchemical_lambda: Option<f32>,
) -> (Vec3, f32, f32) {
    let diff = cell.min_image(tgt.posit - src.posit);

    // We compute these dist-related values once, and share them between
    // LJ and Coulomb.
    let dist_sq = diff.magnitude_squared();
    let alchemical_lambda = alchemical_lambda.map(|lambda| lambda.clamp(0.0, 1.0));

    if dist_sq < 1e-12 {
        if let Some(lambda) = alchemical_lambda
            && calc_lj
            && !overrides.lj_disabled
        {
            let schedule = staged_decoupling_schedule(lambda as f64);
            let (σ, ε) = pair_14
                .and_then(|p| p.lj)
                .unwrap_or_else(|| lj_tables.lookup(lj_indices));
            let (mut f, mut e, mut dh_dl) = alchemical_lj_soft_core_decouple(
                Vec3::new_zero(),
                0.0,
                σ,
                ε,
                schedule.lj_lambda,
                lj_mod,
            );
            dh_dl *= schedule.lj_dlambda_dlambda;

            if let Some(p) = pair_14 {
                f *= p.scale.lj;
                e *= p.scale.lj;
                dh_dl *= p.scale.lj;
            }
            return (f, e, dh_dl);
        }
        return (Vec3::new_zero(), 0., 0.);
    }

    let dist = dist_sq.sqrt();
    let inv_dist = 1.0 / dist;
    let dir = diff * inv_dist;

    let schedule = alchemical_lambda.map(|lambda| staged_decoupling_schedule(lambda as f64));

    let (f_lj, energy_lj, dh_dl_lj) = if !calc_lj || dist > lj_mod.cutoff || overrides.lj_disabled {
        (Vec3::new_zero(), 0., 0.)
    } else {
        let (σ, ε) = pair_14
            .and_then(|p| p.lj)
            .unwrap_or_else(|| lj_tables.lookup(lj_indices));

        let (mut f, mut e, mut dh_dl) = if let Some(schedule) = schedule {
            let (f, e, dh_dl) =
                alchemical_lj_soft_core_decouple(dir, dist_sq, σ, ε, schedule.lj_lambda, lj_mod);
            (f, e, dh_dl * schedule.lj_dlambda_dlambda)
        } else {
            let (f, e) = force_e_lj_mod(dir, dist, inv_dist, σ, ε, lj_mod);
            (f, e, 0.)
        };
        if let Some(p) = pair_14 {
            f *= p.scale.lj;
            e *= p.scale.lj;
            dh_dl *= p.scale.lj;
        }
        (f, e, dh_dl)
    };

    // We assume that in the AtomDynamics structs, charges are already scaled to Amber units.
    // (No longer in elementary charge)
    let (mut f_coulomb, mut energy_coulomb) = if !calc_coulomb || overrides.coulomb_disabled {
        (Vec3::new_zero(), 0.)
    } else {
        force_coulomb_short_range(
            dir,
            dist,
            inv_dist,
            tgt.partial_charge,
            src.partial_charge,
            coulomb_cutoff,
            spme_alpha,
        )
    };

    if let Some(p) = pair_14 {
        f_coulomb *= p.scale.coulomb;
        energy_coulomb *= p.scale.coulomb;
    }

    let (force, energy, dh_dl) = if let Some(schedule) = schedule {
        (
            f_lj + f_coulomb * schedule.coulomb_scale,
            energy_lj + energy_coulomb * schedule.coulomb_scale,
            dh_dl_lj + energy_coulomb * schedule.coulomb_dscale_dlambda,
        )
    } else {
        (f_lj + f_coulomb, energy_lj + energy_coulomb, 0.)
    };

    *virial_w += diff.dot(force) as f64;

    (force, energy, dh_dl)
}

/// The reciprocal-space (SPME) share of a pair's Coulomb interaction: q_0 q_1 erf(αr)/r. The
/// real-space share, q_0 q_1 erfc(αr)/r, is the rest. `diff` is posit_0 - posit_1, and charges are
/// in our internal units. Returns (force on 0, energy), or None if there's no interaction.
pub(crate) fn coulomb_recip_pair(
    diff: Vec3,
    q_0: f32,
    q_1: f32,
    alpha: f32,
) -> Option<(Vec3, f64)> {
    let r = diff.magnitude() as f64;
    if r < 1e-6 || q_0 == 0. || q_1 == 0. {
        return None;
    }

    // f64, as the two force terms nearly cancel at the short distances we use this for.
    let alpha = alpha as f64;
    let qq = q_0 as f64 * q_1 as f64;
    let ar = alpha * r;
    let erf_ar = erf(ar);

    let energy = qq * erf_ar / r;
    // -dE/dr
    let f_mag = qq * (erf_ar / (r * r) - 2. * alpha / PI.sqrt() * (-ar * ar).exp() / r);

    Some((diff * (f_mag / r) as f32, energy))
}

fn atom_to_mol_indices(n_atoms: usize, mol_start_indices: &[usize]) -> Vec<usize> {
    validate_mol_start_indices(n_atoms, mol_start_indices).expect("invalid molecule start indices");

    let mut atom_to_mol = vec![0; n_atoms];

    for (mol_idx, &start) in mol_start_indices.iter().enumerate() {
        let end = mol_start_indices
            .get(mol_idx + 1)
            .copied()
            .unwrap_or(n_atoms);

        for atom_idx in start..end {
            atom_to_mol[atom_idx] = mol_idx;
        }
    }

    atom_to_mol
}
