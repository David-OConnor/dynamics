//! Handles adding hydrogen atoms to proteins based on geometry (See also aa_coords/mod.rs, which this calls),
//! and assigns H atom names which map to Amber params. In addition to using these types to
//! assign FF params, we can also use them to QC which H atoms should be present on specific
//! parents in each AA. (It has helped us catch several errors, like extra Hs in Proline and Trp rings.)
//!
//! We use Amber templates as the basis of this module.
//!
//! This is also relevant for adjusting protenation basd on pH.
//! This page has atom labels for all AAs; use it as a ref and QC: https://ccpn.ac.uk/manual/v3/NEFAtomNames.html

use std::collections::HashMap;

use bio_files::{AtomGeneric, ChainGeneric, ResidueEnd, ResidueGeneric, ResidueType};
use na_seq::{AminoAcid, AminoAcidGeneral, AminoAcidProtenationVariant, AtomTypeInRes, Element};

use crate::{
    ParamError,
    add_hydrogens::{
        add_hydrogens_2::{Dihedral, aa_data_from_coords},
        bond_vecs::init_local_bond_vecs,
        ph::{PKA_TYR, his_choice, standard_allowed_at_ph, variant_allowed_at_ph},
    },
    params::amber::{ProtFfChargeMap, ProtFfChargeMapSet},
};

pub(crate) mod add_hydrogens_2;
pub mod bond_vecs;
mod ph;
pub mod sidechain;

// We use the normal AA, vice general form here, as that's the one available in the mmCIF files
// we're parsing. This is despite the Amber data we are using for the source using the general versions.
pub type DigitMap = HashMap<AminoAcid, HashMap<char, Vec<u8>>>;
// pub type DigitMap = HashMap<AminoAcidGeneral, HashMap<char, Vec<u8>>>;
// todo: Perhaps we use General here, since that's what we need to adjust protenation based on pH.

/// We use this to validate H atom type assignments. We derive this directly from `amino19.lib` (Amber)
/// Returns `true` if valid.
/// Note that this does not ensure completeness of the H set for a given AA; only if a given
/// value is valid for that AA.
/// h_num=0 means it's just "HE" or similar.
///
/// We use the `digit_map` vice the `ff_map` directly, so we can merge protenation variants, e.g. for  His.
fn validate_h_atom_type(
    depth: char,
    digit: u8,
    aa: AminoAcid,
    digit_map: &DigitMap,
) -> Result<bool, ParamError> {
    let data = digit_map.get(&aa).ok_or_else(|| {
        ParamError::new(&format!(
            "No parm19_data entry for amino acid {:?}",
            AminoAcidGeneral::Standard(aa)
        ))
    })?;

    let data_this_depth = data.get(&depth).ok_or_else(|| {
        ParamError::new(&format!(
            "No parm19_data entry for amino acid (Depth) {:?}",
            AminoAcidGeneral::Standard(aa)
        ))
    })?;
    if data_this_depth.contains(&digit) {
        return Ok(true);
    }

    Ok(false)
}

// todo: Include N and C terminus maps A/R.
/// Helper to get the digit part of the H from what's expected in Amber's naming conventions.
/// E.g. this might map an incrementing `0` and `1` to `2` and `3` for HE2 and HE3.
fn make_h_digit_map(ff_map: &ProtFfChargeMap, ph: f32) -> DigitMap {
    let mut result: DigitMap = HashMap::new();

    // Preselect a single HIS state at this pH so we don't mix HID/HIE/HIP digits.
    let his_selected = his_choice(ph);

    for (&aa_gen, params) in ff_map {
        // Filter by pH:
        let allowed = match aa_gen {
            AminoAcidGeneral::Standard(aa) => standard_allowed_at_ph(aa, ph),
            AminoAcidGeneral::Variant(v) => {
                // Histidine: allow only the chosen tautomer at this pH
                if matches!(
                    v,
                    AminoAcidProtenationVariant::Hid
                        | AminoAcidProtenationVariant::Hie
                        | AminoAcidProtenationVariant::Hip
                ) {
                    matches!(his_selected, Some(sel) if sel == v)
                } else {
                    variant_allowed_at_ph(v, ph)
                }
            }
        };
        if !allowed {
            continue;
        }

        let mut per_heavy: HashMap<char, Vec<u8>> = HashMap::new();

        for cp in params {
            let tir = &cp.type_in_res; // adjust accessor as needed

            match tir {
                AtomTypeInRes::H(name) => {
                    // Split:  H  <designator-char>  <digits...>
                    let mut chars = name.chars();
                    chars.next(); // discard the leading 'H'

                    // Heavy-atom designator is always a single alphabetic char
                    let designator = match chars.next() {
                        Some(c) if c.is_ascii_alphabetic() => c,
                        _ => continue, // malformed – ignore
                    };

                    // Collect *all* trailing digits (handles "11", "21", ...)
                    let digits: String = chars.filter(|c| c.is_ascii_digit()).collect();
                    if digits.is_empty() {
                        // We will handle this designation appropriately downstream. For "HG", for example.
                        per_heavy.entry(designator).or_default().push(0);
                    } else {
                        // Safe because Amber never goes beyond two digits
                        let num: u8 = digits.parse().unwrap();
                        per_heavy.entry(designator).or_default().push(num);
                    }
                }
                // We only care about hydrogens that *do* carry a numeric suffix
                _ => (),
            }
        }

        if per_heavy.is_empty() {
            continue;
        }

        let aa = match aa_gen {
            AminoAcidGeneral::Standard(a) => a,
            AminoAcidGeneral::Variant(av) => av.get_standard().unwrap(), // todo: Unwrap OK?
        };

        // Make the relationship deterministic (ordinal 0 → smallest digit, …)
        for v in per_heavy.values_mut() {
            v.sort_unstable();
            v.dedup();
        }

        // This combines entries in the case of duplicates: This happens in the case of protenation
        // variants, like HIE and HID for HIS.
        if let Some(existing) = result.get_mut(&aa) {
            for (designator, mut digits) in per_heavy {
                existing.entry(designator).or_default().append(&mut digits);
            }
            for v in existing.values_mut() {
                v.sort_unstable();
                v.dedup();
            }
        } else {
            result.insert(aa, per_heavy);
        }
    }

    // Override for His, to combine

    // Tyr phenol OH deprotonates above its pKa (~10.5): remove the 'H' depth entry
    // (which holds HH for the OH parent) so h_type_in_res_sidechain returns None for
    // Tyr OH at high pH.  Ring H atoms use depths 'D', 'E', 'Z', 'B' and are unaffected.
    // (amino19.lib has no TYM variant, so we handle this here directly.)
    if ph > PKA_TYR {
        if let Some(tyr_map) = result.get_mut(&AminoAcid::Tyr) {
            tyr_map.remove(&'H');
        }
    }

    result
}

/// Assign atom-type-in-res for hydrogen atoms in polypeptides. This is not for small molecules,
/// which use GAFF types, nor generally required for them: Files for those tend to include H atoms,
/// while mmCIF and PDF files for proteins generally don't.
///
/// This function is for sidechain only; Backbone H are always "H" for on N, and "HA", "HA2", or "HA3"
/// for on Cα (The latter two for the case of Glycine only, which has no sidechain).
///
/// `neighbors` is atoms bonded to the atom the H is bonded to ?
/// Reference `amino19.lib`, which shows which atom-in-res types we should expect (including)
/// for these H atoms.
///
/// We need to correctly populate these atom-in-res types, to properly assign Amber FF type, and
/// partial charge downstream.
///
/// Example. For Asp, we should have one each of "H", "HA", "HB2", and "HB3".
///
/// `h_num_this_parent` increments from 0. We use a table to map these to digits, e.g. 0 and 1 might mean the
/// `2` and `3` in "HB2" and "HB3". Increments for a given parent that has multiple H.
/// Assigns the numerical value in the result, e.g. the "2" in "NE2". `parent_depth` provides the letter
/// e.g. the "D" in "HD1". (WHere "H" means Hydrogen, and "1" means the first hydrogen attached to this parent.
///
/// This can also be used for hetero atoms, or for that matter, ligands.
///
/// Returns None if the H should be absent due to protonation state. (?)
pub(crate) fn h_type_in_res_sidechain(
    h_num_this_parent: usize,
    parent_tir: &AtomTypeInRes,
    aa: Option<AminoAcid>, // None for hetero/ligand.
    h_digit_map: &DigitMap,
) -> Result<Option<AtomTypeInRes>, ParamError> {
    let Some(aa) = aa else {
        // Hetero. We can determine the naming scheme directly from the parent.
        let val = match parent_tir {
            AtomTypeInRes::Hetero(name_parent) => {
                // if parent looks like "C<digits>" (e.g. "C23"), drop the "C" and append the H‑index
                let mut chars = name_parent.chars();
                let elem = chars.next().unwrap(); // the leading letter, e.g. 'C' or 'O'
                let rest: String = chars.collect(); // the trailing digits, e.g. "23" or "5"

                if elem == 'C' && rest.chars().all(|c| c.is_ascii_digit()) {
                    // C23 → H231, H232, … depending on h_num_this_parent
                    let idx = h_num_this_parent + 1;
                    format!("H{}{}", rest, idx)
                } else {
                    // everything else → just prefix with "H", so "O5" → "HO5"
                    format!("H{}", name_parent)
                }
            }
            _ => {
                return Err(ParamError::new(
                    "Error assigning H type: Non-hetero parent, but missing AA.",
                ));
            }
        };

        return Ok(Some(AtomTypeInRes::Hetero(val)));
    };

    // Methionine's thioether sulfur carries no hydrogen, even when incomplete
    // coordinates or bond inference leave it with only one detected neighbor.
    if aa == AminoAcid::Met && *parent_tir == AtomTypeInRes::SD {
        return Ok(None);
    }

    // todo: Assign the number based on parent type as well??
    let depth = match parent_tir {
        AtomTypeInRes::CB => 'B',
        AtomTypeInRes::CD | AtomTypeInRes::CD1 | AtomTypeInRes::CD2 => 'D',
        AtomTypeInRes::CE | AtomTypeInRes::CE1 | AtomTypeInRes::CE2 | AtomTypeInRes::CE3 => 'E',
        AtomTypeInRes::CG | AtomTypeInRes::CG1 | AtomTypeInRes::CG2 => 'G',
        AtomTypeInRes::CH2 | AtomTypeInRes::CH3 => 'H',
        AtomTypeInRes::CZ | AtomTypeInRes::CZ1 | AtomTypeInRes::CZ2 | AtomTypeInRes::CZ3 => 'Z',
        AtomTypeInRes::OD1 | AtomTypeInRes::OD2 => 'D',
        AtomTypeInRes::OG | AtomTypeInRes::OG1 | AtomTypeInRes::OG2 => 'G',
        AtomTypeInRes::OZ => return Ok(None),
        AtomTypeInRes::OH => 'H',
        AtomTypeInRes::OE1 | AtomTypeInRes::OE2 => 'E',
        AtomTypeInRes::ND1 | AtomTypeInRes::ND2 => 'D',
        AtomTypeInRes::NH1 | AtomTypeInRes::NH2 => 'H',
        AtomTypeInRes::NE | AtomTypeInRes::NE1 | AtomTypeInRes::NE2 => 'E',
        AtomTypeInRes::NZ => 'Z',
        AtomTypeInRes::SE => 'E',
        AtomTypeInRes::SG => 'G',
        AtomTypeInRes::OXT => 'X', // todo: What should this be? Observed in glycine at the C terminus.
        _ => {
            return Err(ParamError::new(&format!(
                "Invalid parent type in res on H assignment. AA: {aa}. {parent_tir:?}",
            )));
        }
    };

    // Manual overrides here. Perhaps a more general algorithm will prevent needing these.
    // The naive approach of always applying 21 incremented to Cx2 doesn't always work,
    // so these individual overrides may be the easiest approach.
    // todo: See teh pattern here? Put in a mechanism to add the 2 prefix.
    match aa {
        AminoAcid::Thr | AminoAcid::Val => {
            if *parent_tir == AtomTypeInRes::CG2 {
                // HG21, 22, 23
                let digit = h_num_this_parent + 21;
                return Ok(Some(AtomTypeInRes::H(format!("HG{digit}"))));
            }
        }
        AminoAcid::Arg | AminoAcid::Cit => {
            if *parent_tir == AtomTypeInRes::NH2 {
                let digit = h_num_this_parent + 21;
                return Ok(Some(AtomTypeInRes::H(format!("HH{digit}"))));
            }
        }
        AminoAcid::Phe => match parent_tir {
            AtomTypeInRes::CD2 => {
                let digit = h_num_this_parent + 2;
                return Ok(Some(AtomTypeInRes::H(format!("HD{digit}"))));
            }
            AtomTypeInRes::CE2 => {
                let digit = h_num_this_parent + 2;
                return Ok(Some(AtomTypeInRes::H(format!("HE{digit}"))));
            }
            _ => (),
        },
        AminoAcid::Leu => {
            if *parent_tir == AtomTypeInRes::CD2 {
                let digit = h_num_this_parent + 21;
                return Ok(Some(AtomTypeInRes::H(format!("HD{digit}"))));
            }
        }
        AminoAcid::Ile => {
            if *parent_tir == AtomTypeInRes::CG2 {
                let digit = h_num_this_parent + 21;
                return Ok(Some(AtomTypeInRes::H(format!("HG{digit}"))));
            }
        }
        // OE1 is a carbonyl oxygen on GLN (HE21/HE22 belong to NE2, not OE1).
        // Without this, depth 'E' → [21,22] from the digit map causes HE21 to be
        // placed on OE1, producing a bogus C-O-H bond and a missing valence angle.
        AminoAcid::Gln if matches!(parent_tir, AtomTypeInRes::OE1 | AtomTypeInRes::OE2) => {
            return Ok(None);
        }
        // Same issue for ASN: OD1 is carbonyl; HD21/HD22 belong to ND2.
        AminoAcid::Asn if matches!(parent_tir, AtomTypeInRes::OD1 | AtomTypeInRes::OD2) => {
            return Ok(None);
        }
        _ => (),
    }

    let Some(digits_this_aa) = h_digit_map.get(&aa) else {
        return Err(ParamError::new(&format!(
            "Missing AA {aa} in digits map, which has {:?}",
            h_digit_map.keys()
        )));
    };

    let Some(digits) = digits_this_aa.get(&depth) else {
        // return Err(ParamError::new(&format!(
        //     "Missing H digits: Depth: {depth} not in {digits_this_aa:?} - {parent_tir:?} , {aa}",
        // )));
        return Ok(None);
    };

    let digit = {
        // Use Debug so variants like CE3/CZ3 carry the numeral
        let suffix_digit = format!("{:?}", parent_tir)
            .chars()
            .rev()
            .find(|c| c.is_ascii_digit())
            .and_then(|c| c.to_digit(10))
            .map(|d| d as usize);

        if let Some(sd) = suffix_digit {
            if let Some(pos) = digits.iter().position(|&d| d == sd as u8) {
                &digits[pos] // exact match: CE3 → 3, CZ3 → 3, CZ2 → 2, etc.
            } else if digits.iter().all(|&d| d < 10) {
                // All H names at this depth are single-digit (e.g. HD1, HD2). The parent's
                // suffix is absent, meaning this H doesn't exist in the current protonation
                // state — e.g. ND1 (suffix=1) has no HD1 in HIE whose 'D'→[2].
                return Ok(None);
            } else {
                // Multi-digit H names (e.g. HG21/22/23): the parent suffix doesn't map
                // directly to the H digit, so fall back to attachment order.
                digits
                    .get(h_num_this_parent)
                    .unwrap_or_else(|| &digits[digits.len() - 1])
            }
        } else {
            // No numeric suffix on parent (e.g., OG, ND, etc.) → use attachment order
            digits
                .get(h_num_this_parent)
                .unwrap_or_else(|| &digits[digits.len() - 1])
        }
    };

    // todo: Handle the N term and C term cases; pass those params in?

    // todo: Consider adding a completeness validator for the AA, ensuring all expected
    // todo: Hs are present.

    let val = if *digit == 0 {
        format!("H{depth}") // e.g. HG. We use 0 as a flag when building the map.
    } else {
        format!("H{depth}{digit}")
    };

    let result = AtomTypeInRes::H(val);

    if !validate_h_atom_type(depth, *digit, aa, h_digit_map)? {
        return Err(ParamError::new(&format!(
            "Invalid H type: {result} on {aa}. Parent: {parent_tir}"
        )));
    }

    Ok(Some(result))
}

/// Find the heavy atom bonded to a hydrogen within its residue.
fn hydrogen_parent<'a>(h: &AtomGeneric, atoms: &[&'a AtomGeneric]) -> Option<&'a AtomGeneric> {
    atoms
        .iter()
        .copied()
        .filter(|a| a.element != Element::Hydrogen)
        .filter_map(|a| {
            let max_distance = if a.element == Element::Sulfur {
                1.55
            } else {
                1.28
            };
            let distance = (h.posit - a.posit).magnitude();

            (distance <= max_distance).then_some((a, distance))
        })
        .min_by(|a, b| a.1.total_cmp(&b.1))
        .map(|(a, _)| a)
}

fn retain_missing_hydrogens(
    atoms: &[&AtomGeneric],
    hydrogens: &mut Vec<AtomGeneric>,
    aa: AminoAcid,
) {
    let existing: Vec<_> = atoms
        .iter()
        .copied()
        .filter(|a| a.element == Element::Hydrogen)
        .collect();

    if existing.is_empty() || hydrogens.is_empty() {
        return;
    }

    let parents: Vec<_> = hydrogens
        .iter()
        .map(|h| hydrogen_parent(h, atoms))
        .collect();
    let mut present = vec![false; hydrogens.len()];
    let mut unmatched_parents = Vec::new();

    let protonation_group = |parent: &AtomGeneric| {
        use AtomTypeInRes::{ND1, NE2, OD1, OD2, OE1, OE2};

        matches!(
            (aa, parent.type_in_res.as_ref()),
            (AminoAcid::His, Some(ND1 | NE2))
                | (AminoAcid::Asp, Some(OD1 | OD2))
                | (AminoAcid::Glu, Some(OE1 | OE2))
        )
    };

    for h in existing {
        let parent = hydrogen_parent(h, atoms);

        // An explicit proton determines the state of these groups, including either His tautomer.
        if parent.is_some_and(protonation_group) {
            for (i, candidate_parent) in parents.iter().enumerate() {
                present[i] |= candidate_parent.is_some_and(protonation_group);
            }
        }

        if let Some(i) = hydrogens.iter().enumerate().find_map(|(i, candidate)| {
            let compatible_parent = match (parent, parents[i]) {
                (Some(actual), Some(expected)) => actual.serial_number == expected.serial_number,
                _ => true,
            };

            (!present[i]
                && compatible_parent
                && h.type_in_res.is_some()
                && h.type_in_res == candidate.type_in_res)
                .then_some(i)
        }) {
            present[i] = true;
        } else if let Some(parent) = parent {
            unmatched_parents.push((h, parent.serial_number));
        }
    }

    // Alternate naming conventions can describe the same site. Match these one-to-one by parent
    // and position after reserving the named sites.
    for (h, parent_sn) in unmatched_parents {
        if let Some((i, _)) = hydrogens
            .iter()
            .enumerate()
            .filter(|(i, _)| {
                !present[*i] && parents[*i].is_some_and(|p| p.serial_number == parent_sn)
            })
            .min_by(|(_, a), (_, b)| {
                (h.posit - a.posit)
                    .magnitude()
                    .total_cmp(&(h.posit - b.posit).magnitude())
            })
        {
            present[i] = true;
        }
    }

    let mut present = present.into_iter();
    hydrogens.retain(|_| present.next() == Some(false));
}

/// Fill missing hydrogen sites and calculate residue dihedrals using the force-field templates.
/// Existing hydrogen coordinates are retained.
pub fn populate_hydrogens_dihedrals(
    atoms: &mut Vec<AtomGeneric>,
    residues: &mut [ResidueGeneric],
    chains: &mut [ChainGeneric],
    ff_map: &ProtFfChargeMapSet,
    ph: f32,
) -> Result<Vec<Dihedral>, ParamError> {
    init_local_bond_vecs();

    let atoms_by_sn: HashMap<_, _> = atoms.iter().map(|a| (a.serial_number, a)).collect();
    let chains_by_sn: HashMap<_, _> = chains
        .iter()
        .enumerate()
        .flat_map(|(i, chain)| chain.atom_sns.iter().map(move |&sn| (sn, i)))
        .collect();
    let chain_of = |res: &ResidueGeneric| {
        res.atom_sns
            .iter()
            .find_map(|sn| chains_by_sn.get(sn).copied())
    };

    // Keep the existing hydrogenation policy for non-protein components.
    let add_hetero_hydrogens = atoms
        .iter()
        .filter(|a| a.element == Element::Hydrogen)
        .take(10)
        .count()
        < 10;
    let digit_map = make_h_digit_map(&ff_map.internal, ph);
    let mut dihedrals = Vec::with_capacity(residues.len());
    let mut additions = Vec::new();
    let mut previous_chain = None;
    let mut prev_cp_ca = None;

    for (res_i, res) in residues.iter().enumerate() {
        let chain_i = chain_of(res);
        if chain_i != previous_chain || res.end == ResidueEnd::NTerminus {
            prev_cp_ca = None;
        }
        previous_chain = chain_i;

        let atoms_this_res: Vec<_> = res
            .atom_sns
            .iter()
            .filter_map(|sn| atoms_by_sn.get(sn).copied())
            .collect();

        if !matches!(res.res_type, ResidueType::AminoAcid(_))
            && (!add_hetero_hydrogens
                || atoms_this_res
                    .iter()
                    .any(|a| a.element == Element::Hydrogen))
        {
            prev_cp_ca = None;
            dihedrals.push(Dihedral::default());
            continue;
        }

        let next_n = residues
            .get(res_i + 1)
            .filter(|next| {
                chain_of(next) == chain_i && matches!(next.res_type, ResidueType::AminoAcid(_))
            })
            .and_then(|next| {
                next.atom_sns
                    .iter()
                    .filter_map(|sn| atoms_by_sn.get(sn))
                    .find(|a| a.type_in_res == Some(AtomTypeInRes::N))
                    .map(|a| a.posit)
            });

        let (dihedral, mut hydrogens, this_cp_ca) = aa_data_from_coords(
            &atoms_this_res,
            residues,
            &res.res_type,
            prev_cp_ca,
            next_n,
            &digit_map,
        )?;

        if let ResidueType::AminoAcid(aa) = res.res_type {
            retain_missing_hydrogens(&atoms_this_res, &mut hydrogens, aa);
        }

        additions.extend(hydrogens.into_iter().map(|h| (res_i, chain_i, h)));
        prev_cp_ca = this_cp_ca;
        dihedrals.push(dihedral);
    }

    // Commit atoms and memberships together after generation succeeds.
    let mut sn = atoms_by_sn.keys().copied().max().unwrap_or_default();
    if additions.len() > (u32::MAX - sn) as usize {
        return Err(ParamError::new(
            "No atom serial numbers available for hydrogens",
        ));
    }

    for (res_i, chain_i, mut h) in additions {
        sn += 1;
        h.serial_number = sn;
        atoms.push(h);
        residues[res_i].atom_sns.push(sn);

        if let Some(i) = chain_i {
            chains[i].atom_sns.push(sn);
        }
    }

    Ok(dihedrals)
}
