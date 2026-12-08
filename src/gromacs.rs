//! Export explicitly parameterized molecules using the same parameters as native
//! dynamics. This preserves OPLS residue torsions and CHARMM's additional terms.

use std::{
    collections::{BTreeMap, BTreeSet, HashMap},
    fmt::Write,
};

use bio_files::gromacs::forcefield::{ForceField, TopologyConfig, WaterModel as GmxWater};

use crate::{
    ForceFieldFamily, LjCombiningRule, MolDynamics, ParamError,
    params::{FfParamSet, charmm::cmap::CmapGrid},
    solvent::WaterModel,
};

/// Water/ion values and conventions shared with native dynamics, converted to
/// the nm and kJ/mol units expected by Bio Files' GROMACS writer.
pub fn topology_config(set: &FfParamSet, water: Option<&WaterModel>) -> TopologyConfig {
    assert!(
        set.backend.system_potential().is_none(),
        "Whole-system potentials cannot be exported as GROMACS classical topologies"
    );

    let w = water.unwrap_or(&set.default_water);
    TopologyConfig {
        force_field: match set.family {
            ForceFieldFamily::Amber => ForceField::Amber,
            ForceFieldFamily::Charmm36 => ForceField::Charmm36,
            ForceFieldFamily::Opls | ForceFieldFamily::OplsNucleic => ForceField::Opls,
            ForceFieldFamily::Custom => ForceField::Amber,
            ForceFieldFamily::Gfnn
            | ForceFieldFamily::GfnffNative
            | ForceFieldFamily::Gfn2
            | ForceFieldFamily::Gfn2Native
            | ForceFieldFamily::Gxtb
            | ForceFieldFamily::GxtbNative
            | ForceFieldFamily::OrcaSurff => {
                unreachable!("Whole-system potentials require their own evaluator")
            }
        },
        // Conventions come from data, including caller-supplied classical force fields.
        defaults_override: Some((
            match set.nonbonded_rules.lj_combining {
                crate::LjCombiningRule::LorentzBerthelot => 2,
                crate::LjCombiningRule::Geometric => 3,
            },
            set.nonbonded_rules.scale_14.small_organic.lj as f64,
            set.nonbonded_rules.scale_14.small_organic.coulomb as f64,
        )),
        water_model: Some(GmxWater {
            mass_o: w.mass_o as f64,
            mass_h: w.mass_h as f64,
            oh: w.o_h_dist as f64 / 10.,
            om: w.o_m_dist as f64 / 10.,
            angle: w.h_o_h_angle as f64,
            q_h: w.q_h as f64,
            sigma_o: w.lj_sigma_o as f64 / 10.,
            epsilon_o: w.lj_eps_o as f64 * 4.184,
            sigma_h: w.lj_sigma_h as f64 / 10.,
            epsilon_h: w.lj_eps_h as f64 * 4.184,
            sodium: (
                w.cation.mass as f64,
                w.cation.lj_sigma as f64 / 10.,
                w.cation.lj_eps as f64 * 4.184,
            ),
            chloride: (
                w.anion.mass as f64,
                w.anion.lj_sigma as f64 / 10.,
                w.anion.lj_eps as f64 * 4.184,
            ),
        }),
    }
}

/// Compatibility wrapper. Parameterization is independent of the export format;
/// prefer `FfParamSet::parameterize` for new callers.
pub fn parameterize(mol: &MolDynamics, set: &FfParamSet) -> Result<MolDynamics, ParamError> {
    if set.backend.system_potential().is_some() {
        return Err(ParamError::new(
            "GFN-FF cannot be exported to GROMACS; use Dynamics",
        ));
    }

    set.parameterize(mol)
}

/// Self-contained topology for already parameterized molecules. `molecules`
/// contains (name, molecule, copy count); atom ordering matches the input.
pub fn make_topology(
    molecules: &[(String, MolDynamics, usize)],
    set: &FfParamSet,
    water: Option<&WaterModel>,
    include_water: bool,
) -> Result<String, ParamError> {
    if set.backend.system_potential().is_some() {
        return Err(ParamError::new(
            "Whole-system potentials cannot be exported as GROMACS classical topologies",
        ));
    }

    let mut cfg = topology_config(set, water);
    let mut mixed_opls = false;
    if set.family == ForceFieldFamily::Opls {
        let mut rules = molecules
            .iter()
            .filter_map(|(_, mol, _)| mol.explicit_params.as_ref().map(|p| p.lj_combining));
        let system_rule = set.nonbonded_rules.lj_combining.for_system(rules.clone());
        if system_rule == LjCombiningRule::LorentzBerthelot {
            cfg.defaults_override.as_mut().unwrap().0 = 2;
        } else {
            mixed_opls = rules.any(|rule| rule == LjCombiningRule::LorentzBerthelot);
        }
    }

    let mut s = cfg.defaults_text();
    s.push_str("[ atomtypes ]\n");
    let mut type_map = HashMap::<String, Vec<String>>::new();
    let mut export_types = Vec::with_capacity(molecules.len());
    let mut nbfix = set.nonbonded_rules.nbfix.clone();
    let mut resp_types = Vec::new();

    // grompp allocates n² tables over atom types, so per-atom types exhaust memory on
    // large proteins. Atoms share a type when everything a type controls matches: the
    // FF label (NBFIX), mass, LJ, and CMAP roles (GROMACS matches grids by atom type).
    let mut shared_types = HashMap::new();
    let mut grids = Vec::new();

    for (mi, (_, mol, _)) in molecules.iter().enumerate() {
        let p = mol
            .explicit_params
            .as_ref()
            .ok_or_else(|| ParamError::new("Export requires explicit molecule parameters"))?;
        if p.masses.len() != mol.atoms.len() || p.lj.len() != mol.atoms.len() {
            return Err(ParamError::new("Invalid explicit parameter lengths"));
        }
        nbfix.extend(p.nbfix.clone());
        let resp_lj = mixed_opls && p.lj_combining == LjCombiningRule::LorentzBerthelot;

        // (grid, position) for each CMAP the atom is in. Grids compare by value across molecules.
        let mut cmap_roles = vec![Vec::new(); mol.atoms.len()];
        for (ids, grid) in &p.cmaps {
            let grid = &p.cmap_grids[*grid];
            let gi = grids.iter().position(|g| *g == grid).unwrap_or_else(|| {
                grids.push(grid);
                grids.len() - 1
            });
            for (pos, i) in [ids[0], ids[1], ids[2], ids[3], ids[7]]
                .into_iter()
                .enumerate()
            {
                cmap_roles[i].push((gi, pos));
            }
        }

        let mut names = Vec::with_capacity(mol.atoms.len());
        for (i, a) in mol.atoms.iter().enumerate() {
            let mut roles = std::mem::take(&mut cmap_roles[i]);
            roles.sort_unstable();
            let key = (
                a.force_field_type.as_deref(),
                p.masses[i].to_bits(),
                p.lj[i].0.to_bits(),
                p.lj[i].1.to_bits(),
                resp_lj,
                roles,
            );
            if let Some(existing) = shared_types.get(&key) {
                names.push(String::clone(existing));
                continue;
            }

            // Named after the first atom using it; LigParGen's cache relies on this.
            let t = format!("DYN_{mi}_{i}");
            shared_types.insert(key, t.clone());
            if resp_lj && p.lj[i].1 > 0. {
                resp_types.push((t.clone(), p.lj[i]));
            }

            if let Some(original) = &a.force_field_type {
                type_map
                    .entry(original.clone())
                    .or_default()
                    .push(t.clone());
            }
            writeln!(
                s,
                "{t} {:.8} 0 A {:.12e} {:.12e}",
                p.masses[i],
                p.lj[i].0 / 10.,
                p.lj[i].1 * 4.184
            )
            .unwrap();
            names.push(t);
        }
        export_types.push(names);
    }
    s.push_str(&cfg.solvent_atomtypes(include_water));
    let w = water.unwrap_or(&set.default_water);
    type_map
        .entry(w.cation.ff_type.to_string())
        .or_default()
        .push("BF_NA".into());
    type_map
        .entry(w.anion.ff_type.to_string())
        .or_default()
        .push("BF_CL".into());
    let mut pair_lj = BTreeMap::new();
    let mut set_lj = |x: &str, y: &str, lj| {
        pair_lj.insert((x.min(y).to_owned(), x.max(y).to_owned()), lj);
    };
    let solvent_types = [
        ("BF_NA", (w.cation.lj_sigma, w.cation.lj_eps)),
        ("BF_CL", (w.anion.lj_sigma, w.anion.lj_eps)),
    ];
    let water_types = [
        ("BF_OW", (w.lj_sigma_o, w.lj_eps_o)),
        ("BF_HW", (w.lj_sigma_h, w.lj_eps_h)),
    ];

    // GROMACS has one default rule. Write overrides for RESP pairs in a mixed system.
    for (i, (a, (sa, ea))) in resp_types.iter().enumerate() {
        let partners = resp_types[i + 1..]
            .iter()
            .map(|(name, lj)| (name.as_str(), *lj))
            .chain(solvent_types)
            .chain(water_types.into_iter().filter(|_| include_water));
        for (b, (sb, eb)) in partners {
            if *sa != sb && eb > 0. {
                set_lj(
                    a,
                    b,
                    LjCombiningRule::LorentzBerthelot.combine(*sa, *ea, sb, eb),
                );
            }
        }
    }

    for ((a, b), (sigma, epsilon)) in nbfix {
        if let (Some(aa), Some(bb)) = (type_map.get(&a), type_map.get(&b)) {
            for x in aa {
                for y in bb {
                    set_lj(x, y, (sigma, epsilon));
                }
            }
        }
    }
    s.push_str("\n[ nonbond_params ]\n");
    for ((x, y), (sigma, epsilon)) in pair_lj {
        writeln!(s, "{x} {y} 1 {:.12e} {:.12e}", sigma / 10., epsilon * 4.184).unwrap();
    }

    // GROMACS CMAP uses five consecutive atoms, and matches grids by their types.
    // Types encode CMAP roles, so each type tuple is written once.
    let mut cmap_types = String::new();
    let mut cmap_written = HashMap::<[&str; 5], &CmapGrid>::new();
    let mut blocks = String::new();
    for (mi, (name, mol, _)) in molecules.iter().enumerate() {
        let p = mol.explicit_params.as_ref().unwrap();
        writeln!(blocks, "\n[ moleculetype ]\n{name} 0\n[ atoms ]").unwrap();
        for (i, a) in mol.atoms.iter().enumerate() {
            let atom_type = &export_types[mi][i];

            // grompp's `constraints = h-bonds` finds hydrogens by a leading 'H' in the name.
            let atom_name = match &a.type_in_res {
                Some(t) if !a.hetero => t.to_string(),
                _ => format!("{}{}", a.element.to_letter(), i + 1),
            };

            writeln!(
                blocks,
                "{} {atom_type} 1 {name} {atom_name} {} {:.12} {:.8}",
                i + 1,
                i + 1,
                a.partial_charge
                    .ok_or_else(|| ParamError::new("Missing export charge"))?,
                p.masses[i]
            )
            .unwrap();
        }
        blocks.push_str("[ bonds ]\n");
        for ((i, j), b) in &p.bonds {
            writeln!(
                blocks,
                "{} {} 1 {:.12} {:.12}",
                i + 1,
                j + 1,
                b.r_0 / 10.,
                b.k_b * 2. * 418.4
            )
            .unwrap();
        }
        blocks.push_str("[ angles ]\n");
        let mut used_ub = BTreeSet::new();
        for ((i, j, k), a) in &p.angles {
            if let Some((ui, (_, (ku, ru)))) = p
                .urey_bradley
                .iter()
                .enumerate()
                .find(|(_, ((u, v), _))| (*u == *i && *v == *k) || (*u == *k && *v == *i))
            {
                used_ub.insert(ui);
                writeln!(
                    blocks,
                    "{} {} {} 5 {:.12} {:.12} {:.12} {:.12}",
                    i + 1,
                    j + 1,
                    k + 1,
                    a.theta_0.to_degrees(),
                    a.k * 2. * 4.184,
                    ru / 10.,
                    ku * 2. * 418.4
                )
                .unwrap();
            } else {
                writeln!(
                    blocks,
                    "{} {} {} 1 {:.12} {:.12}",
                    i + 1,
                    j + 1,
                    k + 1,
                    a.theta_0.to_degrees(),
                    a.k * 2. * 4.184
                )
                .unwrap();
            }
        }
        if used_ub.len() != p.urey_bradley.len() {
            return Err(ParamError::new("Urey-Bradley term has no matching angle"));
        }
        blocks.push_str("[ dihedrals ]\n");
        for (terms, funct) in [(&p.dihedrals, 9), (&p.impropers, 4)] {
            for ((a, b, c, d), v) in terms {
                writeln!(
                    blocks,
                    "{} {} {} {} {funct} {:.12} {:.12} {}",
                    a + 1,
                    b + 1,
                    c + 1,
                    d + 1,
                    v.phase.to_degrees(),
                    v.barrier_height * 4.184,
                    v.periodicity
                )
                .unwrap();
            }
        }
        for ((a, b, c, d), (k, phi)) in &p.harmonic_impropers {
            writeln!(
                blocks,
                "{} {} {} {} 2 {:.12} {:.12}",
                a + 1,
                b + 1,
                c + 1,
                d + 1,
                phi.to_degrees(),
                k * 2. * 4.184
            )
            .unwrap();
        }
        blocks.push_str("[ pairs ]\n");
        let mut excluded: BTreeSet<_> = p.exclusions.iter().copied().collect();
        for ((i, j), pair) in &p.pairs_14 {
            if (pair.scale.coulomb as f64 - cfg.defaults().2).abs() > 1e-6 {
                return Err(ParamError::new(
                    "Export pair has Coulomb scaling inconsistent with the selected family",
                ));
            }
            let (sigma, epsilon) = pair.lj.unwrap_or_else(|| {
                p.lj_combining
                    .combine(p.lj[*i].0, p.lj[*i].1, p.lj[*j].0, p.lj[*j].1)
            });
            writeln!(
                blocks,
                "{} {} 1 {:.12e} {:.12e}",
                i + 1,
                j + 1,
                sigma / 10.,
                epsilon * pair.scale.lj * 4.184
            )
            .unwrap();
            excluded.insert((*i, *j));
        }
        blocks.push_str("[ exclusions ]\n");
        for (i, j) in excluded {
            writeln!(blocks, "{} {}", i + 1, j + 1).unwrap();
        }
        if !p.cmaps.is_empty() {
            blocks.push_str("[ cmap ]\n");
        }
        for (ids, grid) in &p.cmaps {
            if ids[1..4] != ids[4..7] {
                return Err(ParamError::new(
                    "GROMACS export requires consecutive CMAP torsions",
                ));
            }
            let five = [ids[0], ids[1], ids[2], ids[3], ids[7]];
            for i in five {
                write!(blocks, "{} ", i + 1).unwrap();
            }
            blocks.push_str("1\n");

            let grid = &p.cmap_grids[*grid];
            let types = five.map(|i| export_types[mi][i].as_str());
            if let Some(existing) = cmap_written.insert(types, grid) {
                if existing != grid {
                    return Err(ParamError::new(
                        "Two CMAP grids map to the same GROMACS atom types",
                    ));
                }
                continue;
            }

            for t in types {
                write!(cmap_types, "{t} ").unwrap();
            }
            writeln!(cmap_types, "1 {} {} \\", grid.size(), grid.size()).unwrap();
            for row in grid.energies().chunks(grid.size()) {
                for value in row {
                    write!(cmap_types, "{:.12} ", value * 4.184).unwrap();
                }
                cmap_types.push_str("\\\n");
            }
            // End this cmaptypes record without a continuation.
            cmap_types.truncate(cmap_types.len() - 2);
            cmap_types.push('\n');
        }
    }
    if !cmap_types.is_empty() {
        s.push_str("\n[ cmaptypes ]\n");
        s.push_str(&cmap_types);
    }
    s.push_str(&blocks);
    s.push_str(&cfg.solvent_moleculetypes(include_water));
    s.push_str("[ system ]\nMolchanica MD\n\n[ molecules ]\n");
    for (name, _, count) in molecules {
        writeln!(s, "{name} {count}").unwrap();
    }
    Ok(s)
}
