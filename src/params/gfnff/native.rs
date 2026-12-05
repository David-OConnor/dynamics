//! GFN-FF in-process, through `axtb-gfnff`: a port of xTB's GFN-FF. Gas phase only.

use std::{fmt, thread};

use axtb_gfnff::{Calculator, Method, Options, method::Want};
use lin_alg::f32::Vec3;

use super::{BOHR_ANGSTROM, HARTREE_KCAL};
use crate::{
    ParamError,
    params::potential::{EnergyComponent, PotentialEvaluation, SystemPotential},
};

/// Atoms per thread, below which more threads cost more than they save.
const ATOMS_PER_THREAD: usize = 100;

/// axtb's term names, and xTB's, as in [`super::TERMS`].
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

fn error(e: axtb_gfnff::Error) -> ParamError {
    ParamError::new(&format!("GFN-FF: {e}"))
}

/// The topology is set up from the first geometry evaluated, then kept, as xTB does.
pub(super) struct NativePotential {
    numbers: Vec<usize>,
    charge: f64,
    calculator: Option<Calculator>,
}

impl fmt::Debug for NativePotential {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("NativePotential")
            .field("atoms", &self.numbers.len())
            .field("charge", &self.charge)
            .field("topology", &self.calculator.is_some())
            .finish()
    }
}

impl NativePotential {
    pub fn new(elements: &[na_seq::Element], charge: f64) -> Result<Self, ParamError> {
        if elements.is_empty() {
            return Err(ParamError::new("GFN-FF requires atoms"));
        }

        Ok(Self {
            numbers: elements
                .iter()
                .map(|e| e.atomic_number() as usize)
                .collect(),
            charge,
            calculator: None,
        })
    }

    fn threads(&self) -> usize {
        let available = thread::available_parallelism().map_or(1, |n| n.get());

        (self.numbers.len() / ATOMS_PER_THREAD).clamp(1, available)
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
            return Err(ParamError::new(
                "GFN-FF requires matching, finite coordinates",
            ));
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
            let options = Options {
                threads: self.threads(),
                ..Default::default()
            };
            self.calculator =
                Some(Calculator::new(&self.numbers, &bohr, self.charge, options).map_err(error)?);
        }
        let calculator = self.calculator.as_mut().unwrap();

        let sp = calculator
            .singlepoint(&bohr, &Want::GRADIENT)
            .map_err(error)?;
        let gradient = sp
            .gradient
            .ok_or_else(|| ParamError::new("GFN-FF returned no gradient"))?;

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

        let components = sp
            .terms
            .iter()
            .map(|term| EnergyComponent {
                name: TERM_NAMES
                    .iter()
                    .find(|(axtb, _)| *axtb == term.name)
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
