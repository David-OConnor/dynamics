//! xTB-family potentials in-process, through axtb: ports of xTB's GFN-FF and GFN2-xTB, and of
//! g-xTB. No xTB install. GFN-FF is gas phase only; GFN2-xTB and g-xTB take ALPB.

use std::{fmt, thread};

use axtb::{
    Hamiltonian, Method, ReferenceState, SolvationModel, SolvationSpec,
    method::{Restart, ScfSettings, TermKind, Want},
};
use lin_alg::f32::Vec3;

use super::{BOHR_ANGSTROM, GfnffSet, HARTREE_KCAL, XtbMethod};
use crate::{
    ParamError,
    params::potential::{EnergyComponent, PotentialEvaluation, SystemPotential},
};

/// Atoms per thread, below which more threads cost more than they save. An SCF parallelizes at
/// smaller sizes.
const ATOMS_PER_THREAD_FF: usize = 100;
const ATOMS_PER_THREAD_TB: usize = 10;

/// axtb's GFN-FF term names, and xTB's, as in [`super::TERMS`].
const TERM_NAMES: &[(&str, &str)] = &[
    ("bond", "bond energy"),
    ("angle", "angle energy"),
    ("torsion", "torsion energy"),
    ("repulsion", "repulsion energy"),
    ("electrostatic", "electrostat energy"),
    ("dispersion", "dispersion energy"),
    ("hb", "HB energy"),
    ("xb", "XB energy"),
    ("batm", "bonded atm energy"),
    ("external", "external energy"),
];

fn error(e: axtb::Error) -> ParamError {
    ParamError::new(&format!("axtb: {e}"))
}

/// The calculator is set up from the first geometry evaluated, then kept: GFN-FF's topology, as
/// xTB does, and the tight-binding methods' last wavefunction, which starts each SCF.
pub(super) struct NativePotential {
    method: XtbMethod,
    numbers: Vec<usize>,
    charge: f64,
    solvation: Option<SolvationSpec>,
    calculator: Option<Box<dyn Method>>,
}

impl fmt::Debug for NativePotential {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("NativePotential")
            .field("method", &self.method)
            .field("atoms", &self.numbers.len())
            .field("charge", &self.charge)
            .field("solvation", &self.solvation)
            .field("initialized", &self.calculator.is_some())
            .finish()
    }
}

impl NativePotential {
    pub fn new(
        set: &GfnffSet,
        elements: &[na_seq::Element],
        charge: f64,
    ) -> Result<Self, ParamError> {
        set.check_elements(elements)?;
        let solvation = set.validated_alpb_solvent()?.map(|solvent| SolvationSpec {
            model: SolvationModel::Alpb,
            solvent: solvent.to_owned(),
            state: ReferenceState::Gsolv,
        });

        Ok(Self {
            method: set.method,
            numbers: elements
                .iter()
                .map(|e| e.atomic_number() as usize)
                .collect(),
            charge,
            solvation,
            calculator: None,
        })
    }

    fn threads(&self) -> usize {
        let available = thread::available_parallelism().map_or(1, |n| n.get());
        let per_thread = match self.method {
            XtbMethod::Gfnff => ATOMS_PER_THREAD_FF,
            _ => ATOMS_PER_THREAD_TB,
        };

        (self.numbers.len() / per_thread).clamp(1, available)
    }

    fn calculator(&self, bohr: &[[f64; 3]]) -> Result<Box<dyn Method>, ParamError> {
        let (numbers, charge, threads) = (&self.numbers, self.charge, self.threads());
        // Geometries change little between steps, so each SCF starts from the last.
        let scf = ScfSettings {
            restart: Some(Restart::Previous),
            ..Default::default()
        };

        let calculator: Box<dyn Method> = match (self.method, &self.solvation) {
            (XtbMethod::Gfnff, _) => {
                let options = axtb_gfnff::Options {
                    threads,
                    ..Default::default()
                };
                Box::new(
                    axtb_gfnff::Calculator::new(numbers, bohr, charge, options).map_err(error)?,
                )
            }
            (XtbMethod::Gfn2, solvation) => {
                let options = axtb::Options {
                    scf,
                    threads,
                    solvation: solvation.clone(),
                    ..Default::default()
                };
                Box::new(
                    axtb::Calculator::new(Hamiltonian::Gfn2, numbers, bohr, charge, None, options)
                        .map_err(error)?,
                )
            }
            (XtbMethod::Gxtb, None) => {
                let options = axtb_gxtb::Options {
                    scf,
                    threads,
                    ..Default::default()
                };
                Box::new(
                    axtb_gxtb::Calculator::new(
                        axtb_gxtb::Version::V2_0_1,
                        numbers,
                        bohr,
                        charge,
                        None,
                        options,
                    )
                    .map_err(error)?,
                )
            }
            // g-xTB has no implicit solvent: add GFN2-xTB's solvation energy.
            (XtbMethod::Gxtb, Some(solvation)) => {
                let options = axtb_gxtb::CompositeOptions {
                    solvation: solvation.clone(),
                    scf,
                    threads,
                    ..Default::default()
                };
                Box::new(
                    axtb_gxtb::CompositeCalculator::new(numbers, bohr, charge, None, options)
                        .map_err(error)?,
                )
            }
        };

        Ok(calculator)
    }
}

impl SystemPotential for NativePotential {
    fn evaluate(&mut self, positions: &[Vec3]) -> Result<PotentialEvaluation, ParamError> {
        if positions.len() != self.numbers.len()
            || positions
                .iter()
                .flat_map(|p| p.to_arr())
                .any(|v| !v.is_finite())
        {
            return Err(ParamError::new(&format!(
                "{} requires matching, finite coordinates",
                self.method.name()
            )));
        }

        let bohr: Vec<[f64; 3]> = positions
            .iter()
            .map(|p| {
                [
                    p.x as f64 / BOHR_ANGSTROM,
                    p.y as f64 / BOHR_ANGSTROM,
                    p.z as f64 / BOHR_ANGSTROM,
                ]
            })
            .collect();

        if self.calculator.is_none() {
            self.calculator = Some(self.calculator(&bohr)?);
        }
        let calculator = self.calculator.as_mut().unwrap();

        let sp = calculator
            .singlepoint(&bohr, &Want::GRADIENT)
            .map_err(error)?;
        let gradient = sp
            .gradient
            .ok_or_else(|| ParamError::new("axtb returned no gradient"))?;

        let scale = -HARTREE_KCAL / BOHR_ANGSTROM;
        let forces = gradient
            .iter()
            .map(|g| {
                Vec3::new(
                    (g[0] * scale) as f32,
                    (g[1] * scale) as f32,
                    (g[2] * scale) as f32,
                )
            })
            .collect();

        // Subtotals would count their pieces twice.
        let components = sp
            .terms
            .iter()
            .filter(|term| term.kind == TermKind::Piece)
            .map(|term| EnergyComponent {
                name: TERM_NAMES
                    .iter()
                    .find(|(axtb, _)| self.method == XtbMethod::Gfnff && *axtb == term.name)
                    .map_or(term.name, |(_, xtb)| xtb)
                    .to_owned(),
                energy: term.value * HARTREE_KCAL,
            })
            .collect();

        Ok(PotentialEvaluation {
            energy: sp.energy * HARTREE_KCAL,
            forces,
            charges: Some(sp.charges.iter().map(|&q| q as f32).collect()),
            components,
        })
    }
}
