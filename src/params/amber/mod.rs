//! Amber force fields: bundled tables, residue assignments, GAFF2 typing and GeoStd charges.
//!
//! The GeoStd neural network is an Amber ligand charge method, not a general charge model.

pub mod charges;
mod parameterize;
pub mod typing;

use std::{collections::HashMap, io, path::PathBuf};

use bio_files::{
    AtomGeneric, BondGeneric, BondType, ChainGeneric, LipidStandard, MmCif, ResidueEnd,
    ResidueGeneric, ResidueType, create_bonds,
    md_params::{
        ChargeParams, ChargeParamsProtein, ForceFieldParams, NucleotideTemplate,
        load_amino_charges, parse_lib_lipid, parse_lib_nucleic_acid, parse_lib_peptide,
    },
};
use na_seq::{AminoAcid, AminoAcidGeneral, AminoAcidProtenationVariant, AtomTypeInRes, Element};

use crate::{Dihedral, ParamError, merge_params, populate_hydrogens_dihedrals};

pub type ProtFfChargeMap = HashMap<AminoAcidGeneral, Vec<ChargeParamsProtein>>;
pub type LipidFfChargeMap = HashMap<LipidStandard, Vec<ChargeParams>>;
pub type NucleicAcidFfChargeMap = HashMap<NucleotideTemplate, Vec<ChargeParams>>;

// We include Amber parameter files with this package.
// Proteins and amino acids:
const PARM_19: &str = include_str!("../../../param_data/amber/parm19.dat"); // Bonded, and LJ
const FRCMOD_FF19SB: &str = include_str!("../../../param_data/amber/frcmod.ff19SB"); // Bonded, and LJ: overrides and new types
// Experimental CIR extension. ARG template, NH1 replaced by O at 1.23 Å.
// Psi4 HF/6-31G* ESP, chi1 offsets 0 and ±120°. ACE/NME caps fixed where present.
// Four shells (1.4 to 2.0 by 0.2) at 1 point/Å². H/C/N/O radii 1.2/1.7/1.55/1.5 Å.
// Single-stage hyperbolic restraint on heavy atoms (a=0.0005, b=0.1).
// Group equivalent H and terminal O atoms. Fix internal N/H/C/O to peptide values.
pub const AMINO_19: &str = concat!(
    include_str!("../../../param_data/amber/amino19.lib"),
    "\n",
    include_str!("../../../param_data/amber/cir.lib"),
); // Charge; internal residues
pub const AMINO_NT12: &str = concat!(
    include_str!("../../../param_data/amber/aminont12.lib"),
    "\n",
    include_str!("../../../param_data/amber/ncir.lib"),
); // Charge; protonated N-terminus residues
pub const AMINO_CT12: &str = concat!(
    include_str!("../../../param_data/amber/aminoct12.lib"),
    "\n",
    include_str!("../../../param_data/amber/ccir.lib"),
); // Charge; protonated C-terminus residues

// Ligands/small organic molecules: *General Amber Force Fields*.
const GAFF2: &str = include_str!("../../../param_data/amber/gaff2.dat");
// Lipids
const LIPID_21: &str = include_str!("../../../param_data/amber/lipid21.dat"); // Bonded and LJ

// Public, so we can use it for lipid templates.
pub const LIPID_21_LIB: &str = include_str!("../../../param_data/amber/lipid21.lib"); // Charge and FF names

// DNA (OL24) and RNA (OL3)
pub const OL24_LIB: &str = include_str!("../../../param_data/amber/ff-nucleic-OL24.lib");
const OL24_FRCMOD: &str = include_str!("../../../param_data/amber/ff-nucleic-OL24.frcmod");
// todo: frcmod.protonated_nucleic?
// RNA (I believe this is the OL3 Amber's FF page recommends?)
pub const RNA_LIB: &str = include_str!("../../../param_data/amber/RNA.lib");
// todo: RNA.YIL.lib? RNA_CI.lib? RNA_Shaw.lib? These are, I believe, "alternative" libraries,
// todo, and not required. YIL: Yildirim torsion refit. CI: Legacy Cornell-style. SHAW: incomplete,
// todo from a person named Shaw.

// Note: Water parameters are concise; we store them directly. See `WaterModel`.

/// Amber's general parameter tables and residue templates. All bundled data is embedded.
#[derive(Default, Debug)]
pub struct AmberSet {
    pub peptide: Option<ForceFieldParams>,
    pub small_mol: Option<ForceFieldParams>,
    pub dna: Option<ForceFieldParams>,
    pub rna: Option<ForceFieldParams>,
    pub lipids: Option<ForceFieldParams>,
    pub carbohydrates: Option<ForceFieldParams>,
    /// In addition to charge, this also contains the mapping of res type to FF type; required to map
    /// other parameters to protein atoms. E.g. from `amino19.lib`, and its N and C-terminus variants.
    pub peptide_ff_q_map: Option<ProtFfChargeMapSet>,
    pub lipid_ff_q_map: Option<LipidFfChargeMap>,
    // todo: QC these types; lipid as place holder. See how they parse.
    pub dna_ff_q_map: Option<NucleicAcidFfChargeMap>,
    pub rna_ff_q_map: Option<NucleicAcidFfChargeMap>,
}

/// Paths for to general parameter files. Used to create a FfParamSet.
#[derive(Clone, Debug, Default)]
pub struct ParamGeneralPaths {
    /// E.g. parm19.dat
    pub peptide: Option<PathBuf>,
    /// E.g. ff19sb.dat
    pub peptide_mod: Option<PathBuf>,
    /// E.g. amino19.lib
    pub peptide_ff_q: Option<PathBuf>,
    /// E.g. aminoct12.lib
    pub peptide_ff_q_c: Option<PathBuf>,
    /// E.g. aminont12.lib
    pub peptide_ff_q_n: Option<PathBuf>,
    /// e.g. gaff2.dat
    pub small_organic: Option<PathBuf>,
    /// e.g. ff-nucleic-OL24.lib
    pub dna: Option<PathBuf>,
    /// e.g. ff-nucleic-OL24.frcmod
    pub dna_mod: Option<PathBuf>,
    /// e.g. RNA.lib
    pub rna: Option<PathBuf>,
    pub lipid: Option<PathBuf>,
    pub carbohydrate: Option<PathBuf>,
}

impl AmberSet {
    /// Load general parameter files for the most common classes of organic molecules.
    /// This also populates ff type and charge for protein atoms; these are provided by molecule-specific
    /// formats for small molecules.
    ///
    /// These are Amber-format files (.dat, .frcmod, .lib), so we use Amber's conventions.
    pub fn from_paths(paths: &ParamGeneralPaths) -> io::Result<Self> {
        let mut result = Self::default();

        if let Some(p) = &paths.peptide {
            let peptide = ForceFieldParams::load_dat(p)?;

            if let Some(p_mod) = &paths.peptide_mod {
                let frcmod = ForceFieldParams::load_frcmod(p_mod)?;
                result.peptide = Some(merge_params(&peptide, &frcmod));
            } else {
                result.peptide = Some(peptide);
            }
        }

        let mut ff_map = ProtFfChargeMapSet::default();
        if let Some(p) = &paths.peptide_ff_q {
            ff_map.internal = load_amino_charges(p)?;
        }
        if let Some(p) = &paths.peptide_ff_q_c {
            ff_map.c_terminus = load_amino_charges(p)?;
        }
        if let Some(p) = &paths.peptide_ff_q_n {
            ff_map.n_terminus = load_amino_charges(p)?;
        }

        result.peptide_ff_q_map = Some(ff_map);

        if let Some(p) = &paths.small_organic {
            result.small_mol = Some(ForceFieldParams::load_dat(p)?);
        }

        if let Some(p) = &paths.dna {
            let peptide = ForceFieldParams::load_dat(p)?;

            if let Some(p_mod) = &paths.dna_mod {
                let frcmod = ForceFieldParams::load_frcmod(p_mod)?;
                result.dna = Some(merge_params(&peptide, &frcmod));
            } else {
                result.dna = Some(peptide);
            }
        }

        if let Some(p) = &paths.rna {
            result.rna = Some(ForceFieldParams::load_dat(p)?);
        }

        if let Some(p) = &paths.lipid {
            result.lipids = Some(ForceFieldParams::load_dat(p)?);
        }

        if let Some(p) = &paths.carbohydrate {
            result.carbohydrates = Some(ForceFieldParams::load_dat(p)?);
        }

        Ok(result)
    }

    /// Create a parameter set using Amber parameters included with this library. This uses
    /// the param sets recommended by Amber, CAO Sept 2025: ff19SB, OL24, OL3, GLYCAM_06j, lipids21,
    /// and gaff2.
    pub fn bundled() -> io::Result<Self> {
        let mut result = Self::default();

        // We use parm19 for both peptides, and nucleic acids.
        let parm19 = ForceFieldParams::from_dat(PARM_19)?;

        let peptide_frcmod = ForceFieldParams::from_frcmod(FRCMOD_FF19SB)?;
        let mut peptide = merge_params(&parm19, &peptide_frcmod);
        // Urea N-C-N bending term from GAFF2 (n-c-n).
        let urea = bio_files::md_params::AngleBendingParams::from_line(
            "N -C -N    73.03      116.17    CIR urea",
        )?;
        peptide.angle.entry(urea.atom_types.clone()).or_insert(urea);
        result.peptide = Some(peptide);

        {
            let internal = parse_lib_peptide(AMINO_19)?;
            let n_terminus = parse_lib_peptide(AMINO_NT12)?;
            let c_terminus = parse_lib_peptide(AMINO_CT12)?;

            result.peptide_ff_q_map = Some(ProtFfChargeMapSet {
                internal,
                n_terminus,
                c_terminus,
            });
        }

        let lipid_dat = ForceFieldParams::from_dat(LIPID_21)?;
        result.lipids = Some(lipid_dat);

        let lipid_charges = parse_lib_lipid(LIPID_21_LIB)?;
        result.lipid_ff_q_map = Some(lipid_charges);

        result.small_mol = Some(ForceFieldParams::from_dat(GAFF2)?);

        // todo: Load these, and get them working. They currently trigger a mass-parsing error.
        // todo: You must update your Lib parser in bio_files to handle this variant.

        let dna_frcmod = ForceFieldParams::from_frcmod(OL24_FRCMOD)?;
        result.dna = Some(merge_params(&parm19, &dna_frcmod));

        // todo: A/R
        result.rna = Some(parm19.clone());

        // todo: Currently hardcoded peptide/lipid versions for this lib parsing. Generalize?
        let dna_charges = parse_lib_nucleic_acid(OL24_LIB)?;
        result.dna_ff_q_map = Some(dna_charges);

        // todo: Currently hardcoded peptide/lipid versions for this lib parsing. Generalize?
        let rna_charges = parse_lib_nucleic_acid(RNA_LIB)?;
        result.rna_ff_q_map = Some(rna_charges);

        Ok(result)
    }
}

#[derive(Clone, Default, Debug)]
/// Maps type-in-residue (found in, e.g. mmCIF and PDB files) to Amber FF type, and partial charge.
/// We assume that if one of these is loaded, so are the others. So, these aren't `Options`s, but
/// the field that holds this struct should be one.
pub struct ProtFfChargeMapSet {
    pub internal: ProtFfChargeMap,
    pub n_terminus: ProtFfChargeMap,
    pub c_terminus: ProtFfChargeMap,
}

/// Populate forcefield type, and partial charge on atoms. This should be run on mmCIF
/// files prior to running molecular dynamics on them. These files from RCSB PDB do not
/// natively have this data.
///
/// `residues` must be the full set; this is relevant to how we index it.
pub fn populate_peptide_ff_and_q(
    atoms: &mut [AtomGeneric],
    residues: &[ResidueGeneric],
    ff_type_charge: &ProtFfChargeMapSet,
) -> Result<(), ParamError> {
    // Tis is slower than if we had an index map already.
    let mut index_map = HashMap::new();
    for (i, atom) in atoms.iter().enumerate() {
        index_map.insert(atom.serial_number, i);
    }

    for res in residues {
        // e.g. solvent, other hetero atoms, or nucleic acids in a mixed polymer; skip. We check
        // this before requiring an atom type in residue, as non-peptide atoms may not have one.
        let ResidueType::AminoAcid(aa) = &res.res_type else {
            continue;
        };

        let standard = AminoAcidGeneral::Standard(*aa);
        let aa_gen = if *aa == AminoAcid::His {
            use AminoAcidProtenationVariant::{Hid, Hie, Hip};

            let has_h = |name: &str| {
                res.atom_sns.iter().filter_map(|sn| index_map.get(sn)).any(
                    |&i| matches!(&atoms[i].type_in_res, Some(AtomTypeInRes::H(h)) if h == name),
                )
            };
            let variant = match (has_h("HD1"), has_h("HE2")) {
                (true, true) => Hip,
                (false, true) => Hie,
                _ => Hid,
            };
            AminoAcidGeneral::Variant(variant)
        } else {
            standard
        };
        let charge_map = match res.end {
            ResidueEnd::Internal => &ff_type_charge.internal,
            ResidueEnd::NTerminus => &ff_type_charge.n_terminus,
            ResidueEnd::CTerminus => &ff_type_charge.c_terminus,
            ResidueEnd::Hetero => {
                return Err(ParamError::new("Amino acid has a hetero residue end"));
            }
        };
        let charges = charge_map
            .get(&aa_gen)
            .or_else(|| charge_map.get(&standard))
            .ok_or_else(|| {
                ParamError::new(&format!("Unable to find Amber mapping for {aa_gen:?}"))
            })?;

        for sn in &res.atom_sns {
            let atom = match index_map.get(sn).and_then(|&i| atoms.get_mut(i)) {
                Some(a) => a,
                None => {
                    return Err(ParamError::new(&format!(
                        "Unable to populate Charge or FF type for atom {sn}"
                    )));
                }
            };

            if atom.hetero {
                continue;
            }

            let Some(type_in_res) = &atom.type_in_res else {
                return Err(ParamError::new(&format!(
                    "MD failure: Missing type in residue for atom: {atom}"
                )));
            };

            let mut found = false;

            for charge in charges {
                // todo: Note that we have multiple branches in some case, due to Amber names like
                // todo: "HYP" for variants on AAs for different protenation states. Handle this.
                if charge.type_in_res == *type_in_res {
                    atom.force_field_type = Some(charge.ff_type.clone());
                    atom.partial_charge = Some(charge.charge);

                    found = true;
                    break;
                }
            }

            // Code below is mainly for the case of missing data; otherwise, the logic for this operation
            // is complete.

            if !found {
                match type_in_res {
                    // todo: This is a workaround for having trouble with H types. LIkely
                    // todo when we create them. For now, this meets the intent.
                    AtomTypeInRes::H(_) => {
                        // The amber template doesn't have HH23; only 2 Hs on that. I believe
                        // this may be an omission.
                        if aa_gen == AminoAcidGeneral::Standard(AminoAcid::Arg)
                            && *type_in_res == AtomTypeInRes::H("HH23".to_owned())
                        {
                            for charge in charges {
                                if charge.type_in_res == AtomTypeInRes::H("HH22".to_string()) {
                                    atom.force_field_type = Some(charge.ff_type.clone());
                                    atom.partial_charge = Some(charge.charge);

                                    found = true;
                                    break;
                                }
                            }
                            if found {
                                break;
                            }
                        }

                        // Note: We've witnessed this due to errors in the mmCIF file, e.g. on ASP #88 on 9GLS.
                        eprintln!(
                            "Error assigning FF type and q based on atom type in res: Failed to match H type. Res #{}, Atom #{}, {type_in_res}, {aa_gen:?}. \
                         Falling back to a generic H",
                            res.serial_number, atom.serial_number,
                        );

                        for charge in charges {
                            if charge.type_in_res == AtomTypeInRes::H("H".to_string())
                                || charge.type_in_res == AtomTypeInRes::H("HA".to_string())
                            {
                                atom.force_field_type = Some(charge.ff_type.clone());
                                atom.partial_charge = Some(charge.charge);

                                found = true;
                                break;
                            }
                        }
                    }
                    _ => (),
                }

                // i.e. if still not found after our specific workarounds above.
                if !found {
                    eprintln!("Problem populating FF or Q: {}", atom);
                    continue;
                }
            }
        }
    }

    Ok(())
}

/// Add missing carboxylate oxygens to the observed C termini.
pub fn complete_c_termini(
    atoms: &mut Vec<AtomGeneric>,
    residues: &mut [ResidueGeneric],
    chains: &mut [ChainGeneric],
) -> Result<Vec<BondGeneric>, ParamError> {
    use AtomTypeInRes::{C, CA, O, OXT};

    const CARBOXYLATE_CO_LEN: f64 = 1.25; // angstroms
    let by_sn: HashMap<_, _> = atoms.iter().map(|a| (a.serial_number, a)).collect();
    let mut additions = Vec::new();

    for (i, res) in residues.iter().enumerate() {
        if res.end != ResidueEnd::CTerminus || !matches!(res.res_type, ResidueType::AminoAcid(_)) {
            continue;
        }

        let members: Vec<_> = res.atom_sns.iter().filter_map(|sn| by_sn.get(sn)).collect();
        let find = |name| {
            members
                .iter()
                .find(|a| a.type_in_res.as_ref() == Some(&name))
        };
        if find(OXT).is_some()
            || members.iter().any(|a| {
                matches!(&a.type_in_res, Some(AtomTypeInRes::Hetero(name)) if matches!(name.as_str(), "O2" | "OT2"))
            })
        {
            continue;
        }

        let (Some(c), Some(ca), Some(o)) = (find(C), find(CA), find(O)) else {
            continue;
        };

        let c_to_ca = ca.posit - c.posit;
        let c_to_o = o.posit - c.posit;
        let normal_len = c_to_ca.cross(c_to_o).magnitude();
        if !normal_len.is_finite() || normal_len < 1e-6 {
            continue;
        }

        // Place OXT in the CA-C-O plane, opposite the other two bonds.
        let direction = -(c_to_ca.to_normalized() + c_to_o.to_normalized()).to_normalized();
        let posit = c.posit + direction * CARBOXYLATE_CO_LEN;
        additions.push((i, c.serial_number, posit));
    }

    let mut sn = by_sn.keys().copied().max().unwrap_or_default();
    if additions.len() > (u32::MAX - sn) as usize {
        return Err(ParamError::new("No atom serial numbers available for OXT"));
    }

    let mut bonds = Vec::with_capacity(additions.len());
    for (i, carbon_sn, posit) in additions {
        sn += 1;
        atoms.push(AtomGeneric {
            serial_number: sn,
            element: Element::Oxygen,
            type_in_res: Some(OXT),
            posit,
            ..Default::default()
        });
        residues[i].atom_sns.push(sn);

        if let Some(chain) = chains.iter_mut().find(|c| c.atom_sns.contains(&carbon_sn)) {
            chain.atom_sns.push(sn);
        }

        bonds.push(BondGeneric {
            atom_0_sn: carbon_sn,
            atom_1_sn: sn,
            bond_type: BondType::Single,
        });
    }

    Ok(bonds)
}

/// Complete peptide termini, add hydrogens and bonds, and assign Amber types and charges.
pub fn prepare_peptide(
    atoms: &mut Vec<AtomGeneric>,
    bonds: &mut Vec<BondGeneric>,
    residues: &mut Vec<ResidueGeneric>,
    chains: &mut [ChainGeneric],
    ff_map: &ProtFfChargeMapSet,
    ph: f32, // todo: Implement.
) -> Result<Vec<Dihedral>, ParamError> {
    let initial_atom_count = atoms.len();
    let dihedrals = populate_hydrogens_dihedrals(atoms, residues, chains, ff_map, ph)?;
    let hydrogenated_atom_count = atoms.len();
    let terminal_bonds = complete_c_termini(atoms, residues, chains)?;

    // The new oxygens have explicit bonds; do not infer extra bonds from their positions.
    let hydrogenated_atoms = &atoms[..hydrogenated_atom_count];
    if bonds.is_empty() {
        *bonds = create_bonds(hydrogenated_atoms);
    } else if hydrogenated_atom_count > initial_atom_count {
        let first_added_sn = atoms[initial_atom_count].serial_number;
        bonds.extend(
            create_bonds(hydrogenated_atoms).into_iter().filter(|bond| {
                bond.atom_0_sn >= first_added_sn || bond.atom_1_sn >= first_added_sn
            }),
        );
    }
    bonds.extend(terminal_bonds);
    populate_peptide_ff_and_q(atoms, residues, ff_map)?;

    Ok(dihedrals)
}

/// See docs on `prepare_peptide`. This is a convenience variant that uses an `MmCif` file.
pub fn prepare_peptide_mmcif(
    mol: &mut MmCif,
    ff_map: &ProtFfChargeMapSet,
    ph: f32, // todo: Implement.
) -> Result<(Vec<BondGeneric>, Vec<Dihedral>), ParamError> {
    let mut bonds = Vec::new();
    let dihedrals = prepare_peptide(
        &mut mol.atoms,
        &mut bonds,
        &mut mol.residues,
        &mut mol.chains,
        ff_map,
        ph,
    )?;

    Ok((bonds, dihedrals))
}
